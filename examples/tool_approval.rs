//! A tool call waits until a signal grants it.
//!
//! `before_tool` returns `Decision::Await`. The runner parks and does not call the tool. `Agent::signal` records the grant, then the same hook's await is the grant it already recorded, and the tool runs. Risk does not grant a call by itself.
//!
//! Run `cargo run --example tool_approval`.

#[path = "support/mod.rs"]
mod support;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use ecociel_agent_harness::{
    CallId, Decision, Effect, HookList, Hooks, IdemKey, Outcome, Risk, RunState, Signal, State,
    Tool, ToolCall, ToolError, ToolRegistry, Wait, WaitId, tool::ToolSpec,
};

fn main() {
    let hits = Arc::new(AtomicUsize::new(0));
    let mut tools = ToolRegistry::new();
    tools.add(Box::new(Balance::new(hits.clone()))).unwrap();
    let mut hooks = HookList::new();
    hooks.push("approve", Approve);
    let mut agent = support::agent(
        support::Queue::new(vec![
            support::tool_call("c1", "balance", serde_json::json!({})),
            support::reply("done"),
        ]),
        tools,
        hooks,
    );
    let input = support::input("approve", "hi");
    let Outcome::Parked(parked) = support::poll(agent.run(&input)).unwrap() else {
        panic!("run did not park");
    };
    println!("parked {}", parked.state.as_str());
    println!("wait {}", parked.waits[0].id().as_str());
    println!("calls {}", hits.load(Ordering::Relaxed));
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
    println!("calls {}", hits.load(Ordering::Relaxed));
    println!("tool {}", answer.content);
    println!("state {}", done.state.as_str());
    assert_eq!(hits.load(Ordering::Relaxed), 1);
    assert_eq!(answer.content, "12");
    assert_eq!(done.state, State::Done);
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
                reveal: ecociel_agent_harness::RevealPaths::default(),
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
