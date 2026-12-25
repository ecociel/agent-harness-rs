//! Runs through `Anthropic` against an API that binds each thinking block to
//! the conversation it was made in, and rejects one sent back anywhere else.
#![cfg(all(feature = "anthropic", feature = "policies", feature = "redact"))]

#[path = "../examples/support/mod.rs"]
mod support;

use std::collections::VecDeque;
use std::future::Future;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io;
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};

use ecociel_agent_harness::anthropic::{
    Anthropic, Body, Cache, Display, RawReply, Thinking, Transport,
};
use ecociel_agent_harness::tool::{ToolSource, ToolSpec};
use ecociel_agent_harness::{
    Agent, AllowRegistered, CancelToken, Delta, DeltaKind, Effect, Engine, Event, Journal,
    MemJournal, ModelContext, ModelError, NoopWaker, Outcome, Recorded, RevealPaths, Risk, Rules,
    RunState, Seq, SlidingCompactor, Tool, ToolCtx, ToolError, ToolFuture, ToolRegistry, requests,
};

const PLAN: &str = "SECRET plan";

/// Replies with the script, one entry per call. A block `{"think": text}`
/// becomes a thinking block signed for the conversation so far.
#[derive(Clone)]
struct Api {
    script: Arc<Mutex<VecDeque<Vec<Value>>>>,
    received: Arc<Mutex<Vec<Value>>>,
}

impl Api {
    fn new(script: Vec<Vec<Value>>) -> Self {
        Self {
            script: Arc::new(Mutex::new(script.into())),
            received: Arc::default(),
        }
    }

    fn received(&self) -> Vec<Value> {
        self.received.lock().unwrap().clone()
    }

    /// The API's rule: a thinking block is valid only after the `system`,
    /// `tools` and content it was signed for.
    fn answer(&self, body: &Value) -> Result<String, String> {
        let mut prefix = vec![body["system"].clone(), body["tools"].clone()];
        for message in body["messages"].as_array().unwrap() {
            for block in message["content"].as_array().unwrap() {
                if block["type"] == "thinking" {
                    assert_eq!(block["thinking"], "");
                    if block["signature"] != sign(&prefix) {
                        return Err("thinking blocks cannot be modified".into());
                    }
                }
                prefix.push(json!([message["role"], block]));
            }
        }
        let mut events = vec![json!({"type": "message_start",
            "message": {"usage": {"input_tokens": 10, "output_tokens": 1}}})];
        let blocks = self.script.lock().unwrap().pop_front().expect("no script");
        let calls = blocks.iter().any(|block| block["type"] == "tool_use");
        for (index, mut block) in blocks.into_iter().enumerate() {
            let mut deltas = Vec::new();
            if let Some(text) = block.get("think").cloned() {
                let signature = sign(&prefix);
                deltas.push(json!({"type": "thinking_delta", "thinking": text}));
                deltas.push(json!({"type": "signature_delta", "signature": signature}));
                block = json!({"type": "thinking", "thinking": "", "signature": signature});
                prefix.push(json!(["assistant", block]));
                block["signature"] = json!("");
            } else {
                prefix.push(json!(["assistant", block]));
            }
            events.push(json!({"type": "content_block_start", "index": index,
                "content_block": block}));
            events.extend(deltas.into_iter().map(
                |delta| json!({"type": "content_block_delta", "index": index, "delta": delta}),
            ));
            events.push(json!({"type": "content_block_stop", "index": index}));
        }
        events.push(
            json!({"type": "message_delta", "usage": {"output_tokens": 5},
            "delta": {"stop_reason": if calls { "tool_use" } else { "end_turn" }}}),
        );
        events.push(json!({"type": "message_stop"}));
        Ok(events
            .into_iter()
            .map(|event| format!("data: {event}\n\n"))
            .collect())
    }
}

fn sign(prefix: &[Value]) -> String {
    let mut hasher = DefaultHasher::new();
    json!(prefix).to_string().hash(&mut hasher);
    format!("sig-{:x}", hasher.finish())
}

struct Bytes(Option<Vec<u8>>);

impl Body for Bytes {
    fn chunk(&mut self) -> impl Future<Output = io::Result<Option<Vec<u8>>>> + Send {
        std::future::ready(Ok(self.0.take()))
    }
}

impl Transport for Api {
    type Body = Bytes;

    fn post(
        &self,
        _: &ModelContext,
        body: Value,
    ) -> impl Future<Output = Result<RawReply<Bytes>, ModelError>> + Send {
        let (status, bytes) = match self.answer(&body) {
            Ok(stream) => (200, stream),
            Err(message) => (
                400,
                json!({"type": "error", "error": {"type": "invalid_request_error",
                    "message": message}})
                .to_string(),
            ),
        };
        self.received.lock().unwrap().push(body);
        std::future::ready(Ok(RawReply {
            status,
            retry_after: None,
            body: Bytes(Some(bytes.into_bytes())),
        }))
    }
}

/// Answers with its name, and fails when asked to.
struct Say(ToolSpec);

fn say(name: &str) -> Say {
    Say(ToolSpec {
        name: name.into(),
        description: name.into(),
        parameters: None,
        risk: Risk::Read,
        effect: Effect::Read,
        reveal: RevealPaths::default(),
        untrusted: false,
    })
}

impl Tool for Say {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn call<'a>(&'a self, _: ToolCtx<'a>, args: &'a Value) -> ToolFuture<'a> {
        let answer = match args["fail"].as_str() {
            Some(why) => Err(ToolError::Failed(why.into())),
            None => Ok(self.0.name.clone().into()),
        };
        Box::pin(std::future::ready(answer))
    }
}

fn registry(names: &[&str]) -> ToolRegistry {
    let mut tools = ToolRegistry::new();
    for name in names {
        tools.add(Box::new(say(name))).unwrap();
    }
    tools
}

/// Advertises `first` on the first turn and `then` after it.
struct Growing {
    first: ToolRegistry,
    then: ToolRegistry,
}

impl ToolSource for Growing {
    fn specs<'a>(
        &'a self,
        state: &'a RunState,
    ) -> ToolFuture<'a, Result<Vec<ToolSpec>, ToolError>> {
        if state.turn == 0 {
            self.first.specs(state)
        } else {
            self.then.specs(state)
        }
    }

    fn resolve<'a>(
        &'a self,
        state: &'a RunState,
        name: &'a str,
    ) -> ToolFuture<'a, Result<Option<Arc<dyn Tool>>, ToolError>> {
        self.then.resolve(state, name)
    }
}

type Runner = Agent<MemJournal, Anthropic<Api>, support::Fixed, NoopWaker, Rules>;

fn agent(api: &Api, tools: impl ToolSource + 'static) -> Runner {
    let provider = Anthropic::new(api.clone())
        .with_thinking(Thinking::Adaptive(Display::Summarized))
        .with_cache(Cache::FiveMinutes);
    Agent::new(MemJournal::new(), provider, support::Fixed)
        .with_tools(tools)
        .with_fallback_hook("allow", AllowRegistered)
        .with_guard(Rules::new())
}

/// Runs to the end, checks that no thinking text was shown or journaled and
/// that the journal rebuilds every request, and returns the journal.
fn run<G: Engine>(
    agent: Agent<MemJournal, Anthropic<Api>, support::Fixed, NoopWaker, G>,
) -> Vec<Recorded> {
    let shown = Arc::new(Mutex::new(String::new()));
    let sink = shown.clone();
    let mut agent = agent.with_delta_sink(move |delta: Delta| {
        if let DeltaKind::Text(text) = delta.kind {
            sink.lock().unwrap().push_str(&text);
        }
    });
    let input = support::input("r1", "go, mail ada@example.com");
    let Outcome::Done(done) =
        support::block_on(agent.run(&input, &CancelToken::new())).expect("the run fails")
    else {
        panic!("the run did not finish");
    };
    assert_eq!(done.history.last().unwrap().content, "done");
    let log = support::block_on(agent.journal().read(&input.run, Seq::new(0))).unwrap();
    let journal = serde_json::to_string(&log).unwrap();
    assert!(journal.contains("sig-") && !journal.contains("SECRET"));
    assert!(!shown.lock().unwrap().contains("SECRET"));
    requests(&input.run, &log).unwrap();
    log
}

fn think() -> Value {
    json!({"think": PLAN})
}

fn text(text: &str) -> Value {
    json!({"type": "text", "text": text})
}

fn call(id: &str, input: Value) -> Value {
    json!({"type": "tool_use", "id": id, "name": "one", "input": input})
}

/// The type of every block in the request's assistant messages.
fn sent(body: &Value) -> Vec<&str> {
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
fn every_thinking_block_of_a_tool_loop_goes_back() {
    let api = Api::new(vec![
        vec![
            think(),
            text("Looking."),
            think(),
            call("t1", json!({})),
            call("t2", json!({"fail": "no such row"})),
        ],
        vec![think(), call("t3", json!({}))],
        vec![think(), text("done")],
    ]);
    run(agent(&api, registry(&["one"])));
    let received = api.received();
    assert_eq!(received[0]["cache_control"], json!({"type": "ephemeral"}));
    assert_eq!(
        sent(&received[2]),
        [
            "thinking", "text", "thinking", "tool_use", "tool_use", "thinking", "tool_use"
        ]
    );
    assert_eq!(
        received[1]["messages"][2],
        json!({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "one"},
            {"type": "tool_result", "tool_use_id": "t2", "content": "no such row", "is_error": true},
        ]})
    );
}

/// The guard changes the text, so the thinking after it no longer follows what
/// it was made after.
#[test]
fn thinking_after_text_the_guard_masked_is_left_out() {
    let api = Api::new(vec![
        vec![
            think(),
            text("Writing to ada@example.com."),
            think(),
            call("t1", json!({})),
        ],
        vec![think(), text("done")],
    ]);
    run(agent(&api, registry(&["one"])));
    assert_eq!(sent(&api.received()[1]), ["thinking", "text", "tool_use"]);
}

#[test]
fn a_tool_change_mid_run_drops_the_thinking_before_it() {
    let api = Api::new(vec![
        vec![think(), call("t1", json!({}))],
        vec![think(), call("t2", json!({}))],
        vec![think(), text("done")],
    ]);
    run(agent(
        &api,
        Growing {
            first: registry(&["one"]),
            then: registry(&["one", "two"]),
        },
    ));
    let received = api.received();
    assert_eq!(sent(&received[1]), ["tool_use"]);
    assert_eq!(sent(&received[2]), ["tool_use", "thinking", "tool_use"]);
}

#[test]
fn a_compaction_mid_run_drops_the_thinking_before_it() {
    let api = Api::new(vec![
        vec![think(), call("t1", json!({}))],
        vec![think(), call("t2", json!({}))],
        vec![think(), call("t3", json!({}))],
        vec![think(), text("done")],
    ]);
    let summary = support::Script::new(vec![Ok(support::reply("one was called"))]);
    let agent = agent(&api, registry(&["one"])).with_compactor(
        SlidingCompactor::new(summary)
            .with_keep(4)
            .with_part_tokens(0)
            .with_threshold(14),
    );
    let log = run(agent);
    let edits = log
        .iter()
        .filter(|rec| matches!(rec.event, Event::HistoryEdited { .. }))
        .count();
    assert_eq!(edits, 1);
    let received = api.received();
    assert_eq!(
        sent(&received[2]),
        ["thinking", "tool_use", "thinking", "tool_use"]
    );
    // The summary replaced the first turns, and the kept ones lost their thinking.
    assert_eq!(sent(&received[3]), ["tool_use", "tool_use"]);
}
