//! Async event sink, model observer, tool observer, and concurrent read tools.
//!
//! `RunMeta` pinned on `Pin` arrives in `ModelObserve::before` and `ModelObserve::after` through `ModelContext`.
//! `WrapTool` passes the `ToolCtx` (run, call, idempotency key, gate tags, resolved waits) to `ToolObserve`.
//! `ToolObserve::before` reads the redacted arguments in `ctx.call`, while `ToolObserve::after` receives the raw tool result before the runner scrubs `ToolDone`.
//! `EventSink` emits each event after it is journaled and interleaves with `WrapModel` and `WrapTool`.
//! Two consecutive `Effect::Read` tool calls execute concurrently while recording `ToolStarted` and `ToolDone` in deterministic batch order.
//!
//! Run `cargo run --no-default-features --example observe`.

#[path = "support/mod.rs"]
mod support;

use std::collections::BTreeMap;
use std::future::{Future, poll_fn};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::Poll;
use std::time::Instant;

use ecociel_agent_harness::{
    Agent, CallId, CancelToken, Effect, Engine, Event, EventKind, EventSink, FinishReason, Gate,
    HarnessError, HookFuture, Hooks, IdemKey, Journal, MemJournal, ModelContext, ModelError,
    ModelObserve, Outcome, Recorded, Request, Response, RevealError, RevealPaths, Risk, Role,
    RunId, RunMeta, RunState, Seq, SinkFuture, Tool, ToolCall, ToolCtx, ToolError, ToolFuture,
    ToolObserve, ToolOutcome, ToolOutput, ToolRegistry, Usage, WrapModel, WrapTool, hook_ready,
    tool::ToolSpec,
};
use serde_json::{Value, json};

fn main() {
    let export = Exporter::default();
    let model_before_meta = Arc::new(Mutex::new(Vec::new()));
    let model_after_meta = Arc::new(Mutex::new(Vec::new()));
    let tool_meta_seen = Arc::new(Mutex::new(Vec::new()));
    let notify_before_args = Arc::new(Mutex::new(Value::Null));
    let notify_after_raw = Arc::new(Mutex::new(String::new()));

    let barrier = Arc::new(BarrierState::default());
    let shared_observer =
        |before_args: Option<Arc<Mutex<Value>>>, after_raw: Option<Arc<Mutex<String>>>| ToolTimer {
            export: export.clone(),
            started: Mutex::new(BTreeMap::new()),
            seen_meta: tool_meta_seen.clone(),
            before_args,
            after_raw,
        };

    let mut tools = ToolRegistry::new();
    tools
        .add(Box::new(WrapTool::new(
            BarrierRead::new("read_a", true, barrier.clone()),
            shared_observer(None, None),
        )))
        .unwrap();
    tools
        .add(Box::new(WrapTool::new(
            BarrierRead::new("read_b", false, barrier.clone()),
            shared_observer(None, None),
        )))
        .unwrap();
    tools
        .add(Box::new(WrapTool::new(
            Notify::new(),
            shared_observer(
                Some(notify_before_args.clone()),
                Some(notify_after_raw.clone()),
            ),
        )))
        .unwrap();

    let batch_reply = Response {
        text: String::new(),
        tool_calls: vec![
            ToolCall {
                id: CallId::new("c1"),
                name: "read_a".into(),
                arguments: json!({"key": "alpha"}),
                invalid: None,
            },
            ToolCall {
                id: CallId::new("c2"),
                name: "read_b".into(),
                arguments: json!({"key": "beta"}),
                invalid: None,
            },
            ToolCall {
                id: CallId::new("c3"),
                name: "notify".into(),
                arguments: json!({"to": "ada@b.ch"}),
                invalid: None,
            },
        ],
        finish: FinishReason::ToolCalls,
        usage: Usage::default(),
        opaque: None,
        source: None,
    };

    let model = WrapModel::new(
        support::Queue::new(vec![batch_reply, support::reply("done")]),
        ModelTimer {
            export: export.clone(),
            started: Mutex::new(None),
            before_meta: model_before_meta.clone(),
            after_meta: model_after_meta.clone(),
        },
    );

    let mut agent = Agent::new(MemJournal::new(), model, support::Fixed)
        .with_tools(tools)
        .with_hook("allow_demo", AllowDemoTools)
        .with_guard(MaskEmail)
        .with_sink(Events(export.clone()));

    let expected_meta = RunMeta {
        owner: Some("alice".into()),
        tenant: Some("acme-ch".into()),
        tags: BTreeMap::from([("env".into(), "staging".into())]),
    };
    let mut input = support::input("observe", "notify ada@b.ch");
    input.pin.meta = expected_meta.clone();

    let Outcome::Done(done) = support::block_on(agent.run(&input, &CancelToken::new())).unwrap()
    else {
        panic!("run did not finish");
    };

    let lines = export.lines();
    for line in &lines {
        println!("{line}");
    }

    let log = support::block_on(agent.journal().read(&input.run, Seq::new(0))).unwrap();
    let journaled: Vec<String> = log.iter().map(|rec| event_line(&input.run, rec)).collect();
    let exported: Vec<String> = lines
        .iter()
        .filter(|line| line.starts_with("event "))
        .cloned()
        .collect();
    assert_eq!(exported, journaled);

    assert_eq!(
        *model_before_meta.lock().unwrap(),
        vec![expected_meta.clone(), expected_meta.clone()]
    );
    assert_eq!(
        *model_after_meta.lock().unwrap(),
        vec![expected_meta.clone(), expected_meta]
    );

    let at = |found: fn(&str) -> bool| lines.iter().position(|line| found(line)).unwrap();
    let model_started = at(|line| line.ends_with(" model_started"));
    let model_call = at(|line| line.starts_with("model before "));
    let model_done = at(|line| line.starts_with("model after "));
    let model_stored = at(|line| line.ends_with(" model_done"));
    assert!(model_started < model_call && model_call < model_done && model_done < model_stored);

    let notify_started = lines
        .iter()
        .rposition(|line| line.ends_with(" tool_started"))
        .unwrap();
    let notify_call = at(|line| line.starts_with("tool before name=notify "));
    let notify_done = at(|line| line.starts_with("tool after name=notify "));
    let notify_stored = lines
        .iter()
        .rposition(|line| line.ends_with(" tool_done"))
        .unwrap();
    assert!(
        notify_started < notify_call && notify_call < notify_done && notify_done < notify_stored
    );

    assert_eq!(barrier.max_in_flight.load(Ordering::SeqCst), 2);
    assert_eq!(
        *barrier.finish_order.lock().unwrap(),
        vec!["read_b", "read_a"]
    );

    let timeline: Vec<(EventKind, String)> = log
        .iter()
        .filter_map(|rec| match &rec.event {
            Event::ToolStarted { call, .. } => Some((EventKind::ToolStarted, call.to_string())),
            Event::ToolDone { call, .. } => Some((EventKind::ToolDone, call.to_string())),
            _ => None,
        })
        .collect();
    assert_eq!(
        timeline,
        vec![
            (EventKind::ToolStarted, "c1".into()),
            (EventKind::ToolStarted, "c2".into()),
            (EventKind::ToolDone, "c1".into()),
            (EventKind::ToolDone, "c2".into()),
            (EventKind::ToolStarted, "c3".into()),
            (EventKind::ToolDone, "c3".into()),
        ]
    );

    let started_keys: BTreeMap<String, String> = log
        .iter()
        .filter_map(|rec| match &rec.event {
            Event::ToolStarted { call, key, .. } => Some((call.to_string(), key.to_string())),
            _ => None,
        })
        .collect();
    let seen_meta = tool_meta_seen.lock().unwrap();
    for (name, call) in [("read_a", "c1"), ("read_b", "c2"), ("notify", "c3")] {
        let want_key = started_keys.get(call).unwrap();
        assert!(seen_meta.iter().any(|entry| {
            entry.0 == "before"
                && entry.1 == name
                && entry.2 == call
                && entry.3 == want_key.as_str()
        }));
        assert!(seen_meta.iter().any(|entry| {
            entry.0 == "after" && entry.1 == name && entry.2 == call && entry.3 == want_key.as_str()
        }));
    }

    let tool_messages: Vec<(&str, &str)> = done
        .history
        .iter()
        .filter(|message| message.role == Role::Tool)
        .map(|message| (message.name.as_deref().unwrap(), message.content.as_str()))
        .collect();
    assert_eq!(
        tool_messages,
        vec![
            ("read_a", "result-read_a"),
            ("read_b", "result-read_b"),
            ("notify", "sent to [masked]"),
        ]
    );

    assert_eq!(
        *notify_before_args.lock().unwrap(),
        json!({"to": "[masked]"})
    );
    assert_eq!(*notify_after_raw.lock().unwrap(), "sent to ada@b.ch");
    let journal_notify = log
        .iter()
        .find_map(|rec| match &rec.event {
            Event::ToolDone {
                call,
                outcome: ToolOutcome::Ok { content, .. },
                ..
            } if call.as_str() == "c3" => Some(content.as_str()),
            _ => None,
        })
        .unwrap();
    assert_eq!(journal_notify, "sent to [masked]");
    assert!(lines.iter().all(|line| !line.contains("ada@b.ch")));
}

#[derive(Clone, Default)]
struct Exporter(Arc<Mutex<Vec<String>>>);

impl Exporter {
    async fn send(&self, line: String) {
        support::yield_once().await;
        self.0.lock().unwrap().push(line);
    }

    fn lines(&self) -> Vec<String> {
        self.0.lock().unwrap().clone()
    }
}

fn event_line(run: &RunId, recorded: &Recorded) -> String {
    format!(
        "event {} {} {}",
        run.as_str(),
        recorded.seq.as_u64(),
        recorded.event.kind().as_str()
    )
}

struct Events(Exporter);

impl EventSink for Events {
    fn emit<'a>(&'a self, run: &'a RunId, recorded: &'a Recorded) -> SinkFuture<'a> {
        Box::pin(async move {
            self.0.send(event_line(run, recorded)).await;
            Ok(())
        })
    }
}

struct ModelTimer {
    export: Exporter,
    started: Mutex<Option<Instant>>,
    before_meta: Arc<Mutex<Vec<RunMeta>>>,
    after_meta: Arc<Mutex<Vec<RunMeta>>>,
}

impl ModelObserve for ModelTimer {
    async fn before(&self, ctx: &ModelContext, req: &Request) {
        *self.started.lock().unwrap() = Some(Instant::now());
        self.before_meta.lock().unwrap().push(ctx.meta.clone());
        let line = format!(
            "model before run={} turn={} owner={} tenant={} env={} model={} messages={}",
            ctx.run.as_ref().map_or("-", |id| id.as_str()),
            ctx.turn,
            ctx.meta.owner.as_deref().unwrap_or("-"),
            ctx.meta.tenant.as_deref().unwrap_or("-"),
            ctx.meta.tags.get("env").map_or("-", String::as_str),
            req.model,
            req.messages.len()
        );
        self.export.send(line).await;
    }

    async fn after(&self, ctx: &ModelContext, result: &Result<Response, ModelError>) {
        self.after_meta.lock().unwrap().push(ctx.meta.clone());
        let took = self
            .started
            .lock()
            .unwrap()
            .take()
            .map_or(0, |start| start.elapsed().as_micros());
        let line = match result {
            Ok(reply) => format!(
                "model after turn={} tenant={} in {took}us, {} chars",
                ctx.turn,
                ctx.meta.tenant.as_deref().unwrap_or("-"),
                reply.text.len()
            ),
            Err(err) => format!("model failed in {took}us, {:?}", err.class),
        };
        self.export.send(line).await;
    }
}

type ToolMetaEntry = (&'static str, String, String, String);

struct ToolTimer {
    export: Exporter,
    started: Mutex<BTreeMap<CallId, Instant>>,
    seen_meta: Arc<Mutex<Vec<ToolMetaEntry>>>,
    before_args: Option<Arc<Mutex<Value>>>,
    after_raw: Option<Arc<Mutex<String>>>,
}

impl ToolObserve for ToolTimer {
    async fn before(&self, ctx: ToolCtx<'_>) {
        let (meta, redacted) = (Meta::of(ctx), &ctx.call.arguments);
        self.started
            .lock()
            .unwrap()
            .insert(meta.call.clone(), Instant::now());
        self.seen_meta.lock().unwrap().push((
            "before",
            meta.name.to_owned(),
            meta.call.to_string(),
            meta.key.to_string(),
        ));
        if let Some(slot) = &self.before_args {
            *slot.lock().unwrap() = redacted.clone();
        }
        self.export
            .send(format!(
                "tool before name={} call={} key={} args={redacted}",
                meta.name, meta.call, meta.key
            ))
            .await;
    }

    async fn after(&self, ctx: ToolCtx<'_>, result: &Result<ToolOutput, ToolError>) {
        let meta = Meta::of(ctx);
        let took = self
            .started
            .lock()
            .unwrap()
            .remove(meta.call)
            .map_or(0, |start| start.elapsed().as_micros());
        self.seen_meta.lock().unwrap().push((
            "after",
            meta.name.to_owned(),
            meta.call.to_string(),
            meta.key.to_string(),
        ));
        let line = match result {
            Ok(ToolOutput { content: raw, .. }) => {
                if let Some(slot) = &self.after_raw {
                    *slot.lock().unwrap() = raw.clone();
                }
                format!(
                    "tool after name={} call={} key={} in {took}us, ok {} bytes",
                    meta.name,
                    meta.call,
                    meta.key,
                    raw.len()
                )
            }
            Err(err) => format!(
                "tool failed name={} call={} in {took}us, {err}",
                meta.name, meta.call
            ),
        };
        self.export.send(line).await;
    }
}

/// The fields of a `ToolCtx` this observer logs.
#[derive(Clone, Copy)]
struct Meta<'a> {
    name: &'a str,
    call: &'a CallId,
    key: &'a IdemKey,
}

impl<'a> Meta<'a> {
    fn of(ctx: ToolCtx<'a>) -> Self {
        Self {
            name: &ctx.call.name,
            call: &ctx.call.id,
            key: ctx.key,
        }
    }
}

#[derive(Default)]
struct BarrierState {
    arrived: AtomicUsize,
    in_flight: AtomicUsize,
    max_in_flight: AtomicUsize,
    second_done: AtomicBool,
    finish_order: Mutex<Vec<&'static str>>,
}

struct BarrierRead {
    spec: ToolSpec,
    name: &'static str,
    is_first: bool,
    barrier: Arc<BarrierState>,
}

impl BarrierRead {
    fn new(name: &'static str, is_first: bool, barrier: Arc<BarrierState>) -> Self {
        Self {
            spec: ToolSpec {
                name: name.into(),
                description: format!("Concurrent read {name}."),
                parameters: Some(json!({
                    "type": "object",
                    "properties": { "key": { "type": "string" } }
                })),
                risk: Risk::Read,
                effect: Effect::Read,
                reveal: RevealPaths::default(),
                untrusted: false,
            },
            name,
            is_first,
            barrier,
        }
    }
}

impl Tool for BarrierRead {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(&'a self, _: ToolCtx<'a>, _args: &'a Value) -> ToolFuture<'a> {
        let name = self.name;
        let is_first = self.is_first;
        let barrier = self.barrier.clone();
        let mut entered = false;
        let mut yielded = false;
        Box::pin(poll_fn(move |cx| {
            if !entered {
                entered = true;
                barrier.arrived.fetch_add(1, Ordering::SeqCst);
                let active = barrier.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                barrier.max_in_flight.fetch_max(active, Ordering::SeqCst);
            }
            if is_first {
                if barrier.second_done.load(Ordering::SeqCst) {
                    barrier.finish_order.lock().unwrap().push(name);
                    barrier.in_flight.fetch_sub(1, Ordering::SeqCst);
                    Poll::Ready(Ok(format!("result-{name}").into()))
                } else {
                    Poll::Pending
                }
            } else if !yielded {
                yielded = true;
                cx.waker().wake_by_ref();
                Poll::Pending
            } else if barrier.arrived.load(Ordering::SeqCst) >= 2 {
                barrier.finish_order.lock().unwrap().push(name);
                barrier.in_flight.fetch_sub(1, Ordering::SeqCst);
                barrier.second_done.store(true, Ordering::SeqCst);
                cx.waker().wake_by_ref();
                Poll::Ready(Ok(format!("result-{name}").into()))
            } else {
                Poll::Pending
            }
        }))
    }
}

struct AllowDemoTools;

impl Hooks for AllowDemoTools {
    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        call: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        hook_ready(matches!(call.name.as_str(), "read_a" | "read_b" | "notify").then(Gate::allow))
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
                parameters: Some(json!({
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

    fn call<'a>(&'a self, _: ToolCtx<'a>, _args: &'a Value) -> ToolFuture<'a> {
        Box::pin(std::future::ready(Ok("sent to ada@b.ch".into())))
    }
}
