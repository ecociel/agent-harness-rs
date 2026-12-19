//! A tool call parks on an approval wait until a signal resolves it.
//!
//! `Agent::new` fails closed on tools without the `policies` crate.
//! Returning `Decision::Await` from a `before_tool` hook parks the run before tool execution.
//! A granted signal lets the tool run once.
//! An expired signal denies the call and keeps the tool unrun.
//!
//! Run `cargo run --no-default-features --example tool_approval`.

#[path = "support/mod.rs"]
mod support;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use ecociel_agent_harness::{
    Agent, CallId, Decision, Effect, Event, Hooks, IdemKey, Journal, MemJournal, Outcome,
    RevealPaths, Risk, RunState, Seq, Signal, State, Tool, ToolCall, ToolError, ToolRegistry, Wait,
    WaitId, tool::ToolSpec,
};

fn main() {
    granted_approval();
    expired_approval();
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
        Signal {
            by: Some("demo".into()),
            ..Signal::default()
        },
    ))
    .unwrap();
    let answer = done
        .history
        .iter()
        .find(|message| message.name.as_deref() == Some("balance"))
        .unwrap();
    println!(
        "grant calls {} tool {} state {}",
        hits.load(Ordering::Relaxed),
        answer.content,
        done.state.as_str()
    );
    assert_eq!(hits.load(Ordering::Relaxed), 1);
    assert_eq!(answer.content, "12");
    assert_eq!(done.state, State::Done);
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

    let done = support::poll(agent.signal(
        &input.run,
        parked.waits[0].id(),
        Signal {
            expired: true,
            ..Signal::default()
        },
    ))
    .unwrap();
    let log = support::poll(agent.journal.read(&input.run, Seq::new(0))).unwrap();
    let answer = done
        .history
        .iter()
        .find(|message| message.name.as_deref() == Some("balance"))
        .unwrap();
    println!(
        "expired calls {} tool {} state {}",
        hits.load(Ordering::Relaxed),
        answer.content,
        done.state.as_str()
    );
    assert_eq!(hits.load(Ordering::Relaxed), 0);
    assert_eq!(answer.content, "denied");
    assert_eq!(done.state, State::Done);
    assert!(
        log.iter()
            .all(|rec| !matches!(rec.event, Event::ToolStarted { .. }))
    );
}

fn approval_agent(
    hits: &Arc<AtomicUsize>,
    replies: Vec<ecociel_agent_harness::Response>,
) -> Agent<MemJournal, support::Queue, support::Fixed> {
    let mut tools = ToolRegistry::new();
    tools.add(Box::new(Balance::new(hits.clone()))).unwrap();
    Agent::new(
        MemJournal::new(),
        support::Queue::new(replies),
        support::Fixed,
    )
    .with_tools(tools)
    .with_hook("approve", Approve)
}

struct Approve;

impl Hooks for Approve {
    fn before_tool(&self, _: &RunState, call: &ToolCall) -> Option<Decision> {
        Some(Decision::Await {
            wait: Wait::Approval {
                id: WaitId::new("approve"),
                call: call.id.clone(),
            },
        })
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
