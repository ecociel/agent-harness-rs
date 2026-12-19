//! A tool call parks on an approval wait until a typed signal resolves it.
//!
//! `Agent::new` fails closed on tools without the `policies` crate.
//! Returning `Gate::await_wait` from a `before_tool` hook parks the run before tool execution.
//! `Signal::approved` lets the tool run once.
//! `Signal::rejected` records `Resolution::Rejected` and sends the denial reason back to the model.
//! `Signal::expired` denies the call and keeps the tool unrun.
//! `Agent::resolve_wait` records the decision without resuming until a later `Agent::run`.
//!
//! Run `cargo run --no-default-features --example tool_approval`.

#[path = "support/mod.rs"]
mod support;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use ecociel_agent_harness::{
    Agent, CallId, Effect, Event, Gate, HookFuture, Hooks, IdemKey, Journal, MemJournal, Outcome,
    Resolution, RevealPaths, Risk, Role, RunState, Seq, Signal, State, Tool, ToolCall, ToolError,
    ToolRegistry, Wait, WaitId, hook_ready, tool::ToolSpec,
};

fn main() {
    granted_approval();
    rejected_approval();
    expired_approval();
    resolve_wait_then_resume();
}

fn granted_approval() {
    let hits = Arc::new(AtomicUsize::new(0));
    let mut agent = approval_agent(
        &hits,
        vec![
            support::tool_call("c1", "balance", serde_json::json!({})),
            support::reply("done"),
        ],
    );
    let input = support::input("approve-grant", "hi");
    let Outcome::Parked(parked) = support::poll(agent.run(&input)).unwrap() else {
        panic!("run did not park");
    };
    println!(
        "grant parked {} wait {}",
        parked.state.as_str(),
        parked.waits[0].id().as_str()
    );
    assert_eq!(parked.state, State::Suspended);
    assert_eq!(hits.load(Ordering::Relaxed), 0);

    let done = support::poll(agent.signal(
        &input.run,
        parked.waits[0].id(),
        Signal::approved(Some("demo".into())),
    ))
    .unwrap();
    let log = support::poll(agent.journal().read(&input.run, Seq::new(0))).unwrap();
    let answer = tool_message(&done, "balance");
    println!(
        "grant calls {} tool {} state {}",
        hits.load(Ordering::Relaxed),
        answer,
        done.state.as_str()
    );
    assert_eq!(hits.load(Ordering::Relaxed), 1);
    assert_eq!(answer, "12");
    assert_eq!(done.state, State::Done);
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::WaitResolved { signal, .. }
            if signal.resolution == Resolution::Approved
                && signal.by.as_deref() == Some("demo")
    )));
}

fn rejected_approval() {
    let hits = Arc::new(AtomicUsize::new(0));
    let mut agent = approval_agent(
        &hits,
        vec![
            support::tool_call("c1", "balance", serde_json::json!({})),
            support::reply("request declined"),
        ],
    );
    let input = support::input("approve-reject", "hi");
    let Outcome::Parked(parked) = support::poll(agent.run(&input)).unwrap() else {
        panic!("run did not park");
    };
    assert_eq!(parked.state, State::Suspended);
    assert_eq!(hits.load(Ordering::Relaxed), 0);

    let done = support::poll(agent.signal(
        &input.run,
        parked.waits[0].id(),
        Signal::rejected("not authorized", Some("cfo".into())),
    ))
    .unwrap();
    let log = support::poll(agent.journal().read(&input.run, Seq::new(0))).unwrap();
    let answer = tool_message(&done, "balance");
    println!(
        "rejected calls {} tool {:?} state {}",
        hits.load(Ordering::Relaxed),
        answer,
        done.state.as_str()
    );
    assert_eq!(hits.load(Ordering::Relaxed), 0);
    assert_eq!(answer, "denied: not authorized");
    assert_eq!(done.state, State::Done);
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::WaitResolved { signal, .. }
            if matches!(
                &signal.resolution,
                Resolution::Rejected { reason } if reason == "not authorized"
            ) && signal.by.as_deref() == Some("cfo")
    )));
    assert!(
        log.iter()
            .all(|rec| !matches!(rec.event, Event::ToolStarted { .. }))
    );

    let requests = agent.model().requests();
    assert_eq!(requests.len(), 2);
    assert!(requests[1].messages.iter().any(|message| {
        message.role == Role::Tool
            && message.name.as_deref() == Some("balance")
            && message.content == "denied: not authorized"
    }));
}

fn expired_approval() {
    let hits = Arc::new(AtomicUsize::new(0));
    let mut agent = approval_agent(
        &hits,
        vec![
            support::tool_call("c1", "balance", serde_json::json!({})),
            support::reply("skipped"),
        ],
    );
    let input = support::input("approve-expired", "hi");
    let Outcome::Parked(parked) = support::poll(agent.run(&input)).unwrap() else {
        panic!("run did not park");
    };
    assert_eq!(parked.state, State::Suspended);
    assert_eq!(hits.load(Ordering::Relaxed), 0);

    let done =
        support::poll(agent.signal(&input.run, parked.waits[0].id(), Signal::expired())).unwrap();
    let log = support::poll(agent.journal().read(&input.run, Seq::new(0))).unwrap();
    let answer = tool_message(&done, "balance");
    println!(
        "expired calls {} tool {:?} state {}",
        hits.load(Ordering::Relaxed),
        answer,
        done.state.as_str()
    );
    assert_eq!(hits.load(Ordering::Relaxed), 0);
    assert_eq!(answer, "denied: expired");
    assert_eq!(done.state, State::Done);
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::WaitResolved { signal, .. }
            if signal.resolution == Resolution::Expired && signal.by.is_none()
    )));
    assert!(
        log.iter()
            .all(|rec| !matches!(rec.event, Event::ToolStarted { .. }))
    );
}

fn resolve_wait_then_resume() {
    let hits = Arc::new(AtomicUsize::new(0));
    let mut agent = approval_agent(
        &hits,
        vec![
            support::tool_call("c1", "balance", serde_json::json!({})),
            support::reply("resumed"),
        ],
    );
    let input = support::input("approve-resolve-only", "hi");
    let Outcome::Parked(parked) = support::poll(agent.run(&input)).unwrap() else {
        panic!("run did not park");
    };
    assert_eq!(parked.state, State::Suspended);
    assert_eq!(hits.load(Ordering::Relaxed), 0);

    let resolved = support::poll(agent.resolve_wait(
        &input.run,
        parked.waits[0].id(),
        Signal::approved(Some("ops".into())),
    ))
    .unwrap();
    let mid_log = support::poll(agent.journal().read(&input.run, Seq::new(0))).unwrap();
    println!(
        "resolved state {} waits {} calls {}",
        resolved.state.as_str(),
        resolved.waits.len(),
        hits.load(Ordering::Relaxed)
    );
    assert_eq!(resolved.state, State::Tools);
    assert!(resolved.waits.is_empty());
    assert_eq!(hits.load(Ordering::Relaxed), 0);
    assert!(mid_log.iter().any(|rec| matches!(
        &rec.event,
        Event::WaitResolved { signal, .. }
            if signal.resolution == Resolution::Approved
                && signal.by.as_deref() == Some("ops")
    )));
    assert!(
        mid_log
            .iter()
            .all(|rec| !matches!(rec.event, Event::ToolStarted { .. }))
    );

    let Outcome::Done(done) = support::poll(agent.run(&input)).unwrap() else {
        panic!("run did not finish after resolve_wait");
    };
    let answer = tool_message(&done, "balance");
    println!(
        "resumed calls {} tool {} state {}",
        hits.load(Ordering::Relaxed),
        answer,
        done.state.as_str()
    );
    assert_eq!(hits.load(Ordering::Relaxed), 1);
    assert_eq!(answer, "12");
    assert_eq!(done.state, State::Done);
}

fn tool_message<'a>(state: &'a RunState, name: &str) -> &'a str {
    state
        .history
        .iter()
        .find(|message| message.role == Role::Tool && message.name.as_deref() == Some(name))
        .map(|message| message.content.as_str())
        .unwrap()
}

fn approval_agent(
    hits: &Arc<AtomicUsize>,
    replies: Vec<ecociel_agent_harness::Response>,
) -> Agent<MemJournal, support::Script, support::Fixed> {
    let mut tools = ToolRegistry::new();
    tools.add(Box::new(Balance::new(hits.clone()))).unwrap();
    Agent::new(
        MemJournal::new(),
        support::Script::new(replies.into_iter().map(Ok).collect()),
        support::Fixed,
    )
    .with_tools(tools)
    .with_hook("approve", Approve)
}

struct Approve;

impl Hooks for Approve {
    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        call: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        hook_ready(Some(Gate::await_wait(Wait::Approval {
            id: WaitId::new("approve"),
            call: call.id.clone(),
        })))
    }
}

struct Balance {
    spec: ToolSpec,
    hits: Arc<AtomicUsize>,
}

impl Balance {
    fn new(hits: Arc<AtomicUsize>) -> Self {
        Self {
            spec: ToolSpec {
                name: "balance".into(),
                description: "Read the balance.".into(),
                parameters: Some(serde_json::json!({"type": "object", "properties": {}})),
                risk: Risk::Read,
                effect: Effect::Read,
                reveal: RevealPaths::default(),
                untrusted: false,
            },
            hits,
        }
    }
}

impl Tool for Balance {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(
        &'a self,
        _call: &'a CallId,
        _key: &'a IdemKey,
        _args: &'a serde_json::Value,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<String, ToolError>> + Send + 'a>>
    {
        self.hits.fetch_add(1, Ordering::Relaxed);
        Box::pin(std::future::ready(Ok("12".into())))
    }
}
