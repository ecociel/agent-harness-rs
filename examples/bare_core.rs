//! Bare core runner with no optional crates enabled.
//!
//! `Agent::new` starts with `NoopEngine`, `NoCompact`, and an empty `HookList`.
//! Calling a registered tool with no hooks fails closed.
//! Adding a custom `Hooks` implementation allows the tool while `NoopEngine` leaves payloads raw.
//! Plugging a custom `Engine` via `with_guard` masks secrets without enabling the `redact` feature.
//! A custom `ToolSource` offers a tool from the step after another tool connected it.
//!
//! Run `cargo run --no-default-features --example bare_core`.

#[path = "support/mod.rs"]
mod support;

use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use ecociel_agent_harness::{
    Agent, CancelToken, Decision, Effect, Engine, Event, Gate, HarnessError, HookFuture, Hooks,
    Journal, MemJournal, Outcome, Recorded, RevealError, RevealPaths, Risk, RunState, Seq, Tool,
    ToolCall, ToolCtx, ToolError, ToolFuture, ToolOutcome, ToolRegistry, ToolSource, hook_ready,
    tool::ToolSpec,
};
use serde_json::Value;

fn main() {
    fail_closed_without_hooks();
    allow_hook_with_noop_engine();
    custom_engine_masks_secret();
    source_adds_a_tool_mid_run();
}

fn fail_closed_without_hooks() {
    let hits = Arc::new(AtomicUsize::new(0));
    let mut agent = Agent::new(
        MemJournal::new(),
        support::Queue::new(vec![
            support::tool_call("c1", "echo", serde_json::json!({"text": "hi"})),
            support::reply("closed"),
        ]),
        support::Fixed,
    )
    .with_tools(echo_tools(&hits));

    let input = support::input("bare-closed", "hi");
    let Outcome::Done(_) = support::poll(agent.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    let log = support::poll(agent.journal().read(&input.run, Seq::new(0))).unwrap();

    println!("part1 calls {}", hits.load(Ordering::Relaxed));
    assert_eq!(hits.load(Ordering::Relaxed), 0);
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ToolGated {
            decision: Decision::Deny { reason },
            by: None,
            ..
        } if reason == "tool not allowed: echo"
    )));
    assert!(
        log.iter()
            .all(|rec| !matches!(rec.event, Event::ToolStarted { .. }))
    );
}

fn allow_hook_with_noop_engine() {
    let hits = Arc::new(AtomicUsize::new(0));
    let mut agent = Agent::new(
        MemJournal::new(),
        support::Queue::new(vec![
            support::tool_call("c1", "echo", serde_json::json!({"text": "keep SECRET raw"})),
            support::reply("done"),
        ]),
        support::Fixed,
    )
    .with_tools(echo_tools(&hits))
    .with_hook("allow_echo", AllowEcho);

    let input = support::input("bare-noop", "keep SECRET raw");
    let Outcome::Done(_) = support::poll(agent.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    let log = support::poll(agent.journal().read(&input.run, Seq::new(0))).unwrap();
    let started = started_text(&log);
    let output = tool_output(&log);

    println!(
        "part2 calls {} started {:?}",
        hits.load(Ordering::Relaxed),
        started
    );
    assert_eq!(hits.load(Ordering::Relaxed), 1);
    assert_eq!(started, "keep SECRET raw");
    assert_eq!(output, "keep SECRET raw");
}

fn custom_engine_masks_secret() {
    let hits = Arc::new(AtomicUsize::new(0));
    let mut agent = Agent::new(
        MemJournal::new(),
        support::Queue::new(vec![
            support::tool_call("c1", "echo", serde_json::json!({"text": "keep SECRET raw"})),
            support::reply("done"),
        ]),
        support::Fixed,
    )
    .with_tools(echo_tools(&hits))
    .with_hook("allow_echo", AllowEcho)
    .with_guard(MaskSecret);

    let input = support::input("bare-mask", "keep SECRET raw");
    let Outcome::Done(_) = support::poll(agent.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    let log = support::poll(agent.journal().read(&input.run, Seq::new(0))).unwrap();
    let started = started_text(&log);
    let output = tool_output(&log);
    let serialized: String = log
        .iter()
        .map(|rec| serde_json::to_string(&rec.event).unwrap())
        .collect();

    println!(
        "part3 calls {} started {:?}",
        hits.load(Ordering::Relaxed),
        started
    );
    assert_eq!(hits.load(Ordering::Relaxed), 1);
    assert_eq!(started, "keep [masked] raw");
    assert_eq!(output, "keep [masked] raw");
    assert!(!serialized.contains("SECRET"));
    assert!(serialized.contains("[masked]"));
}

fn source_adds_a_tool_mid_run() {
    let hits = Arc::new(AtomicUsize::new(0));
    let connected = Arc::new(AtomicBool::new(false));
    let source = Connectable {
        connect: Arc::new(Connect(connected.clone())),
        echo: Arc::new(Echo::new(hits.clone())),
        connected,
    };
    let mut agent = Agent::new(
        MemJournal::new(),
        support::Script::new(vec![
            Ok(support::tool_call("c1", "connect", serde_json::json!({}))),
            Ok(support::tool_call(
                "c2",
                "echo",
                serde_json::json!({"text": "hi"}),
            )),
            Ok(support::reply("done")),
        ]),
        support::Fixed,
    )
    .with_tools(source)
    .with_hook("allow_echo", AllowEcho);

    let input = support::input("bare-source", "connect, then echo");
    let Outcome::Done(_) = support::poll(agent.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    let advertised: Vec<Vec<String>> = agent
        .model()
        .requests()
        .iter()
        .map(|request| request.tools.iter().map(|t| t.name.clone()).collect())
        .collect();

    println!("part4 advertised {advertised:?}");
    assert_eq!(
        advertised,
        [
            vec!["connect"],
            vec!["connect", "echo"],
            vec!["connect", "echo"]
        ]
    );
    assert_eq!(hits.load(Ordering::Relaxed), 1);
}

/// Offers `echo` once `connect` has run, as a host offers a connector's
/// tools after a person connects it.
struct Connectable {
    connect: Arc<dyn Tool>,
    echo: Arc<dyn Tool>,
    connected: Arc<AtomicBool>,
}

impl Connectable {
    fn offered(&self) -> Vec<&Arc<dyn Tool>> {
        let mut tools = vec![&self.connect];
        if self.connected.load(Ordering::SeqCst) {
            tools.push(&self.echo);
        }
        tools
    }
}

impl ToolSource for Connectable {
    fn specs<'a>(&'a self, _: &'a RunState) -> ToolFuture<'a, Result<Vec<ToolSpec>, ToolError>> {
        let specs = self.offered().iter().map(|t| t.spec().clone()).collect();
        Box::pin(std::future::ready(Ok(specs)))
    }

    fn resolve<'a>(
        &'a self,
        _: &'a RunState,
        name: &'a str,
    ) -> ToolFuture<'a, Result<Option<Arc<dyn Tool>>, ToolError>> {
        let tool = self
            .offered()
            .into_iter()
            .find(|t| t.spec().name == name)
            .cloned();
        Box::pin(std::future::ready(Ok(tool)))
    }
}

struct Connect(Arc<AtomicBool>);

static CONNECT: std::sync::LazyLock<ToolSpec> = std::sync::LazyLock::new(|| ToolSpec {
    name: "connect".into(),
    description: "Connect the echo service.".into(),
    parameters: None,
    risk: Risk::Write,
    effect: Effect::Idempotent,
    reveal: RevealPaths::default(),
    untrusted: false,
});

impl Tool for Connect {
    fn spec(&self) -> &ToolSpec {
        &CONNECT
    }

    fn call<'a>(&'a self, _: ToolCtx<'a>, _: &'a Value) -> ToolFuture<'a> {
        self.0.store(true, Ordering::SeqCst);
        Box::pin(std::future::ready(Ok("connected".into())))
    }
}

fn echo_tools(hits: &Arc<AtomicUsize>) -> ToolRegistry {
    let mut tools = ToolRegistry::new();
    tools.add(Box::new(Echo::new(hits.clone()))).unwrap();
    tools
}

fn started_text(log: &[Recorded]) -> &str {
    log.iter()
        .find_map(|rec| match &rec.event {
            Event::RunStarted { input, .. } => Some(input.messages[0].content.as_str()),
            _ => None,
        })
        .unwrap()
}

fn tool_output(log: &[Recorded]) -> &str {
    log.iter()
        .find_map(|rec| match &rec.event {
            Event::ToolDone {
                outcome: ToolOutcome::Ok { content, .. },
                ..
            } => Some(content.as_str()),
            _ => None,
        })
        .unwrap()
}

struct AllowEcho;

impl Hooks for AllowEcho {
    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        call: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        hook_ready(matches!(call.name.as_str(), "echo" | "connect").then(Gate::allow))
    }
}

struct MaskSecret;

impl MaskSecret {
    fn mask_value(value: &mut Value) {
        match value {
            Value::String(text) => *text = text.replace("SECRET", "[masked]"),
            Value::Array(items) => {
                for item in items {
                    Self::mask_value(item);
                }
            }
            Value::Object(map) => {
                for item in map.values_mut() {
                    Self::mask_value(item);
                }
            }
            Value::Null | Value::Bool(_) | Value::Number(_) => {}
        }
    }
}

impl Engine for MaskSecret {
    fn text<'a>(
        &'a self,
        input: &'a str,
    ) -> impl Future<Output = Result<String, HarnessError>> + Send {
        std::future::ready(Ok(input.replace("SECRET", "[masked]")))
    }

    fn value<'a>(
        &'a self,
        value: &'a mut Value,
    ) -> impl Future<Output = Result<(), HarnessError>> + Send {
        Self::mask_value(value);
        std::future::ready(Ok(()))
    }

    fn reveal<'a>(
        &'a self,
        paths: &'a RevealPaths,
        args: &'a Value,
    ) -> impl Future<Output = Result<Value, RevealError>> + Send {
        std::future::ready(if paths.iter().next().is_none() {
            Ok(args.clone())
        } else {
            Err(RevealError)
        })
    }
}

struct Echo {
    spec: ToolSpec,
    hits: Arc<AtomicUsize>,
}

impl Echo {
    fn new(hits: Arc<AtomicUsize>) -> Self {
        Self {
            spec: ToolSpec {
                name: "echo".into(),
                description: "Return the provided text.".into(),
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": { "text": { "type": "string" } }
                })),
                risk: Risk::Read,
                effect: Effect::Read,
                reveal: RevealPaths::default(),
                untrusted: false,
            },
            hits,
        }
    }
}

impl Tool for Echo {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(&'a self, _: ToolCtx<'a>, args: &'a Value) -> ToolFuture<'a> {
        self.hits.fetch_add(1, Ordering::Relaxed);
        let text = args["text"].as_str().unwrap_or("").to_owned();
        Box::pin(std::future::ready(Ok(text.into())))
    }
}
