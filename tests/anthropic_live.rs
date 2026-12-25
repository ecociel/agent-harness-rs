//! Runs against the real Messages API. Needs `curl` and a key:
//!
//! ```sh
//! ANTHROPIC_API_KEY=... ANTHROPIC_MODEL=... \
//!     cargo test --all-features --test anthropic_live -- --ignored
//! ```
#![cfg(all(feature = "anthropic", feature = "policies"))]

#[path = "../examples/support/mod.rs"]
mod support;

use std::future::Future;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};

use ecociel_agent_harness::anthropic::{
    Anthropic, Body, Cache, Display, Effort, RawReply, Thinking, Transport,
};
use ecociel_agent_harness::tool::{ToolSource, ToolSpec};
use ecociel_agent_harness::{
    AllowRegistered, CancelToken, Delta, DeltaKind, Effect, ErrorClass, Event, HookList, Journal,
    ModelContext, ModelError, Outcome, RevealPaths, Risk, RunState, Seq, Tool, ToolCtx, ToolError,
    ToolFuture, ToolOutcome, ToolRegistry, Usage,
};

/// Adaptive thinking skips easy questions, so the model has to work out the
/// numbers before it can call the tool.
const PROMPT: &str = "Let p be the smallest positive integer that leaves remainder 4 when \
     divided by 7, 6 when divided by 11 and 9 when divided by 13. Let q be the smallest \
     positive integer that leaves remainder 5 when divided by 9, 7 when divided by 10 and 3 \
     when divided by 17. Work out p and q yourself and check them. Then use the add tool for \
     every sum. First add p and q. Then add 58 to that result in a second call. Answer with \
     the final number, in digits without separators.";
const ANSWER: &str = "1292";

fn env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("set {name}"))
}

/// Posts with `curl`. The key goes in on stdin, out of the process list.
struct Curl {
    key: String,
    sent: Arc<Mutex<Vec<Value>>>,
}

impl Transport for Curl {
    type Body = Output;

    fn post(
        &self,
        _: &ModelContext,
        body: Value,
    ) -> impl Future<Output = Result<RawReply<Output>, ModelError>> + Send {
        let reply = curl(&self.key, &body).map_err(|err| ModelError {
            class: ErrorClass::Transient,
            retry_after: None,
            usage: Usage::default(),
            message: err.to_string(),
        });
        self.sent.lock().unwrap().push(body);
        std::future::ready(reply)
    }
}

fn curl(key: &str, body: &Value) -> io::Result<RawReply<Output>> {
    let mut child = Command::new("curl")
        .args(["--silent", "--show-error", "--no-buffer", "--include"])
        .args(["--suppress-connect-headers", "--config", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let quoted = |text: &str| text.replace('\\', "\\\\").replace('"', "\\\"");
    let config = format!(
        "url = \"https://api.anthropic.com/v1/messages\"\n\
         header = \"content-type: application/json\"\n\
         header = \"anthropic-version: 2026-10-21\"\n\
         header = \"x-api-key: {}\"\n\
         data-binary = \"{}\"\n",
        quoted(key),
        quoted(&body.to_string())
    );
    let mut stdin = child.stdin.take().expect("piped");
    stdin.write_all(config.as_bytes())?;
    drop(stdin);
    let mut out = BufReader::new(child.stdout.take().expect("piped"));
    let status = loop {
        let status = head(&mut out)?;
        if status >= 200 {
            break status;
        }
    };
    Ok(RawReply {
        status,
        retry_after: None,
        body: Output { child, out },
    })
}

/// Reads one block of response headers and returns its status.
fn head(out: &mut impl BufRead) -> io::Result<u16> {
    let mut line = String::new();
    out.read_line(&mut line)?;
    let status = line.split_whitespace().nth(1).and_then(|s| s.parse().ok());
    while !line.trim().is_empty() {
        line.clear();
        out.read_line(&mut line)?;
    }
    status.ok_or_else(|| io::Error::other("curl got no response"))
}

struct Output {
    child: Child,
    out: BufReader<ChildStdout>,
}

impl Body for Output {
    fn chunk(&mut self) -> impl Future<Output = io::Result<Option<Vec<u8>>>> + Send {
        let mut buf = vec![0; 4096];
        let chunk = self.out.read(&mut buf).map(|n| {
            buf.truncate(n);
            (n > 0).then_some(buf)
        });
        std::future::ready(chunk)
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct Add(ToolSpec);

fn add(name: &str) -> Add {
    Add(ToolSpec {
        name: name.into(),
        description: "Adds two numbers.".into(),
        parameters: Some(
            json!({"type": "object", "required": ["a", "b"], "properties": {
            "a": {"type": "number"}, "b": {"type": "number"}}}),
        ),
        risk: Risk::Read,
        effect: Effect::Read,
        reveal: RevealPaths::default(),
        untrusted: false,
    })
}

impl Tool for Add {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn call<'a>(&'a self, _: ToolCtx<'a>, args: &'a Value) -> ToolFuture<'a> {
        let sum = args["a"].as_f64().zip(args["b"].as_f64());
        let sum = sum.map(|(a, b)| (a + b).to_string().into());
        Box::pin(std::future::ready(sum.ok_or_else(|| {
            ToolError::Failed("a and b must be numbers".into())
        })))
    }
}

fn registry(names: &[&str]) -> ToolRegistry {
    let mut tools = ToolRegistry::new();
    for name in names {
        tools.add(Box::new(add(name))).unwrap();
    }
    tools
}

/// Advertises one more tool from the second turn on.
struct Growing(ToolRegistry, ToolRegistry);

impl ToolSource for Growing {
    fn specs<'a>(
        &'a self,
        state: &'a RunState,
    ) -> ToolFuture<'a, Result<Vec<ToolSpec>, ToolError>> {
        if state.turn == 0 {
            self.0.specs(state)
        } else {
            self.1.specs(state)
        }
    }

    fn resolve<'a>(
        &'a self,
        state: &'a RunState,
        name: &'a str,
    ) -> ToolFuture<'a, Result<Option<Arc<dyn Tool>>, ToolError>> {
        self.1.resolve(state, name)
    }
}

/// Runs [`PROMPT`] to its answer and returns the requests sent. Fails when
/// the model did not think before its first call, as the run then shows nothing.
fn run(tools: impl ToolSource + 'static) -> Vec<Value> {
    let sent = Arc::new(Mutex::new(Vec::new()));
    let transport = Curl {
        key: env("ANTHROPIC_API_KEY"),
        sent: sent.clone(),
    };
    let provider = Anthropic::new(transport)
        .with_thinking(Thinking::Adaptive(Display::Summarized))
        .with_effort(Effort::High)
        .with_cache(Cache::FiveMinutes);
    let mut hooks = HookList::new();
    hooks.push_fallback("allow", AllowRegistered);
    let shown = Arc::new(Mutex::new(String::new()));
    let sink = shown.clone();
    let mut agent = support::bare_agent(provider, ToolRegistry::new(), hooks)
        .with_tools(tools)
        .with_delta_sink(move |delta: Delta| {
            if let DeltaKind::Text(text) = delta.kind {
                sink.lock().unwrap().push_str(&text);
            }
        });
    let mut input = support::input("live", PROMPT);
    input.pin.model = env("ANTHROPIC_MODEL");
    let outcome = support::block_on(agent.run(&input, &CancelToken::new()));
    let log = support::block_on(agent.journal().read(&input.run, Seq::new(0))).unwrap();
    let Ok(Outcome::Done(done)) = outcome else {
        panic!("the run did not finish: {log:#?}");
    };
    let answer = &done.history.last().unwrap().content;
    assert!(answer.contains(ANSWER), "{answer:?}: {log:#?}");
    assert!(shown.lock().unwrap().contains(answer.as_str()));
    let calls = log
        .iter()
        .filter(|rec| {
            matches!(
                &rec.event,
                Event::ToolDone {
                    outcome: ToolOutcome::Ok { .. },
                    ..
                }
            )
        })
        .count();
    assert!(calls >= 2, "{log:#?}");
    assert!(done.usage.input > 0 && done.usage.output > 0);
    println!("usage {:?}", done.usage);
    let first = log.iter().find_map(|rec| match &rec.event {
        Event::ModelDone { reply, .. } => Some(reply.opaque.is_some()),
        _ => None,
    });
    assert_eq!(first, Some(true), "the model did not think, run it again");
    sent.lock().unwrap().clone()
}

/// The type of every block in the request's assistant messages.
fn blocks(body: &Value) -> Vec<&str> {
    body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|message| message["role"] == "assistant")
        .flat_map(|message| message["content"].as_array().unwrap())
        .map(|block| block["type"].as_str().unwrap())
        .collect()
}

#[test]
#[ignore = "needs ANTHROPIC_API_KEY and ANTHROPIC_MODEL"]
fn a_streamed_tool_loop_sends_its_thinking_back() {
    let sent = run(registry(&["add"]));
    let second = blocks(&sent[1]);
    println!("{second:?}");
    assert!(second.contains(&"thinking"), "{second:?}");
}

#[test]
#[ignore = "needs ANTHROPIC_API_KEY and ANTHROPIC_MODEL"]
fn a_tool_change_mid_run_is_accepted() {
    let sent = run(Growing(registry(&["add"]), registry(&["add", "add_many"])));
    let second = blocks(&sent[1]);
    println!("{second:?}");
    assert!(!second.contains(&"thinking"), "{second:?}");
    assert!(second.contains(&"tool_use"), "{second:?}");
}
