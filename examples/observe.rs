//! Async event sink, model observer, and tool observer on a parking executor.
//!
//! `EventSink` receives each event after it is journaled.
//! `WrapModel` runs `ModelObserve` around each model call.
//! `WrapTool` runs `ToolObserve` around each tool call.
//! `ToolObserve::before` receives redacted arguments, while `ToolObserve::after` receives the raw tool result before the runner scrubs `ToolDone`.
//! Real exporters return `Pending`, so this program drives the run with a small parking executor.
//!
//! Run `cargo run --no-default-features --example observe`.

#[path = "support/mod.rs"]
mod support;

use std::future::{Future, poll_fn};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};
use std::time::Instant;

use ecociel_agent_harness::{
    Agent, CallId, Effect, Engine, Event, EventSink, Gate, HarnessError, HookFuture, Hooks,
    IdemKey, Journal, MemJournal, ModelContext, ModelError, ModelObserve, Outcome, Recorded,
    Request, Response, RevealError, RevealPaths, Risk, RunState, Seq, SinkFuture, Tool, ToolCall,
    ToolCallMeta, ToolError, ToolObserve, ToolOutcome, ToolRegistry, WrapModel, WrapTool,
    hook_ready, tool::ToolSpec,
};
use serde_json::Value;

fn main() {
    let export = Exporter::default();
    let before_args = Arc::new(Mutex::new(Value::Null));
    let after_raw = Arc::new(Mutex::new(String::new()));

    let mut tools = ToolRegistry::new();
    tools
        .add(Box::new(WrapTool::new(
            Notify::new(),
            ToolTimer {
                export: export.clone(),
                started: Mutex::new(None),
                before_args: before_args.clone(),
                after_raw: after_raw.clone(),
            },
        )))
        .unwrap();

    let model = WrapModel::new(
        support::Queue::new(vec![
            support::tool_call("c1", "notify", serde_json::json!({"to": "ada@b.ch"})),
            support::reply("done"),
        ]),
        ModelTimer {
            export: export.clone(),
            started: Mutex::new(None),
        },
    );

    let mut agent = Agent::new(MemJournal::new(), model, support::Fixed)
        .with_tools(tools)
        .with_hook("allow_notify", AllowNotify)
        .with_guard(MaskEmail)
        .with_sink(Events(export.clone()));

    let input = support::input("observe", "notify ada@b.ch");
    let Outcome::Done(_) = block_on(agent.run(&input)).unwrap() else {
        panic!("run did not finish");
    };

    let lines = export.lines();
    for line in &lines {
        println!("{line}");
    }

    let log = block_on(agent.journal.read(&input.run, Seq::new(0))).unwrap();
    let journaled: Vec<String> = log.iter().map(event_line).collect();
    let exported: Vec<String> = lines
        .iter()
        .filter(|line| line.starts_with("event "))
        .cloned()
        .collect();
    assert_eq!(exported, journaled);

    let at = |found: fn(&str) -> bool| lines.iter().position(|line| found(line)).unwrap();
    let model_started = at(|line| line.ends_with(" model_started"));
    let model_call = at(|line| line.starts_with("model call"));
    let model_done = at(|line| line.starts_with("model done"));
    let model_stored = at(|line| line.ends_with(" model_done"));
    assert!(model_started < model_call && model_call < model_done && model_done < model_stored);

    let tool_started = at(|line| line.ends_with(" tool_started"));
    let tool_call = at(|line| line.starts_with("tool call"));
    let tool_done = at(|line| line.starts_with("tool done"));
    let tool_stored = at(|line| line.ends_with(" tool_done"));
    assert!(tool_started < tool_call && tool_call < tool_done && tool_done < tool_stored);

    let seen_before = before_args.lock().unwrap().clone();
    let seen_after = after_raw.lock().unwrap().clone();
    let journal_tool = log
        .iter()
        .find_map(|rec| match &rec.event {
            Event::ToolDone {
                outcome: ToolOutcome::Ok { content },
                ..
            } => Some(content.as_str()),
            _ => None,
        })
        .unwrap();
    assert_eq!(seen_before, serde_json::json!({"to": "[masked]"}));
    assert_eq!(seen_after, "sent to ada@b.ch");
    assert_eq!(journal_tool, "sent to [masked]");
    assert!(lines.iter().all(|line| !line.contains("ada@b.ch")));
}

#[derive(Clone, Default)]
struct Exporter(Arc<Mutex<Vec<String>>>);

impl Exporter {
    async fn send(&self, line: String) {
        let mut sent = false;
        poll_fn(|cx| {
            if sent {
                return Poll::Ready(());
            }
            sent = true;
            cx.waker().wake_by_ref();
            Poll::Pending
        })
        .await;
        self.0.lock().unwrap().push(line);
    }

    fn lines(&self) -> Vec<String> {
        self.0.lock().unwrap().clone()
    }
}

fn event_line(recorded: &Recorded) -> String {
    format!(
        "event {} {}",
        recorded.seq.as_u64(),
        recorded.event.kind().as_str()
    )
}

struct Events(Exporter);

impl EventSink for Events {
    fn emit<'a>(&'a mut self, recorded: &'a Recorded) -> SinkFuture<'a> {
        Box::pin(async move {
            self.0.send(event_line(recorded)).await;
            Ok(())
        })
    }
}

struct ModelTimer {
    export: Exporter,
    started: Mutex<Option<Instant>>,
}

impl ModelObserve for ModelTimer {
    async fn before(&self, _ctx: &ModelContext, req: &Request) {
        *self.started.lock().unwrap() = Some(Instant::now());
        let line = format!(
            "model call {} with {} messages",
            req.model,
            req.messages.len()
        );
        self.export.send(line).await;
    }

    async fn after(&self, _ctx: &ModelContext, result: &Result<Response, ModelError>) {
        let took = self
            .started
            .lock()
            .unwrap()
            .take()
            .map_or(0, |start| start.elapsed().as_micros());
        let line = match result {
            Ok(reply) => format!("model done in {took}us, {} chars", reply.text.len()),
            Err(err) => format!("model failed in {took}us, {:?}", err.class),
        };
        self.export.send(line).await;
    }
}

struct ToolTimer {
    export: Exporter,
    started: Mutex<Option<Instant>>,
    before_args: Arc<Mutex<Value>>,
    after_raw: Arc<Mutex<String>>,
}

impl ToolObserve for ToolTimer {
    async fn before(&self, _meta: ToolCallMeta<'_>, redacted: &Value) {
        *self.started.lock().unwrap() = Some(Instant::now());
        *self.before_args.lock().unwrap() = redacted.clone();
        self.export.send(format!("tool call args {redacted}")).await;
    }

    async fn after(&self, _meta: ToolCallMeta<'_>, result: &Result<String, ToolError>) {
        let took = self
            .started
            .lock()
            .unwrap()
            .take()
            .map_or(0, |start| start.elapsed().as_micros());
        let line = match result {
            Ok(raw) => {
                *self.after_raw.lock().unwrap() = raw.clone();
                format!("tool done in {took}us, ok {} bytes", raw.len())
            }
            Err(err) => format!("tool failed in {took}us, {err}"),
        };
        self.export.send(line).await;
    }
}

struct AllowNotify;

impl Hooks for AllowNotify {
    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        call: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        hook_ready((call.name == "notify").then(Gate::allow))
    }
}

struct MaskEmail;

impl MaskEmail {
    fn mask_value(value: &mut Value) {
        match value {
            Value::String(text) => *text = text.replace("ada@b.ch", "[masked]"),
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

impl Engine for MaskEmail {
    fn text<'a>(
        &'a self,
        input: &'a str,
    ) -> impl Future<Output = Result<String, HarnessError>> + Send {
        std::future::ready(Ok(input.replace("ada@b.ch", "[masked]")))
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

struct Notify {
    spec: ToolSpec,
}

impl Notify {
    fn new() -> Self {
        Self {
            spec: ToolSpec {
                name: "notify".into(),
                description: "Send a notification.".into(),
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": { "to": { "type": "string" } }
                })),
                risk: Risk::Write,
                effect: Effect::Once,
                reveal: RevealPaths::default(),
                untrusted: false,
            },
        }
    }
}

impl Tool for Notify {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(
        &'a self,
        _call: &'a CallId,
        _key: &'a IdemKey,
        _args: &'a Value,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send + 'a>> {
        Box::pin(std::future::ready(Ok("sent to ada@b.ch".into())))
    }
}

struct Unpark(Thread);

impl Wake for Unpark {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

fn block_on<F: Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let waker = Waker::from(Arc::new(Unpark(thread::current())));
    let mut cx = Context::from_waker(&waker);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(value) => return value,
            Poll::Pending => thread::park(),
        }
    }
}
