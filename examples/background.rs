//! A background child narrows its pin, inherits `RunMeta`, pauses for steering,
//! rolls usage into a live parent parked on `Wait::Child`, and delivers its result on resume.
//!
//! `start_background` is a core builtin enabled through `Pin.tools`.
//! The child id is `child:{parent}:{call}` and inherits a tightened pin together with `Pin.meta`.
//! The parent parks on `Wait::Child`, the host runs the child with `run_child` and steers `Wait::User` with `steer`,
//! and child completion wakes the parent with rolled-up usage.
//! When the parent resumes via `Agent::run`, the runner records `Event::CompletionDelivered` and delivers the child result into parent history.
//!
//! Run `cargo run --no-default-features --features policies --example background`.

#[path = "support/mod.rs"]
mod support;

use std::collections::BTreeMap;

use ecociel_agent_harness::{
    Agent, CallId, Effect, Event, Gate, HookFuture, Hooks, IdemKey, Journal, MemJournal, Outcome,
    RevealPaths, Risk, Role, RunId, RunMeta, RunState, START_BACKGROUND, Seq, State, Tool,
    ToolCall, ToolError, ToolRegistry, Wait, WaitId, child_id, default_hooks, fold, hook_ready,
    tool::ToolSpec, undelivered_parents, unfinished_children,
};
use serde_json::json;

fn main() {
    let mut spawn = support::tool_call(
        "c1",
        START_BACKGROUND,
        json!({
            "prompt": "gather notes",
            "max_turns": 3,
            "budget_tokens": 200
        }),
    );
    spawn.usage = support::tokens(4, 1);
    let mut parent_wait =
        support::tool_call("c2", "await_child", json!({ "child": "child:parent:c1" }));
    parent_wait.usage = support::tokens(2, 1);
    let mut child_pause = support::tool_call("k1", "checkpoint", json!({}));
    child_pause.usage = support::tokens(3, 1);
    let mut child_done = support::reply("noted totals");
    child_done.usage = support::tokens(5, 1);
    let mut parent_final = support::reply("summary: noted totals");
    parent_final.usage = support::tokens(2, 1);

    let mut input = support::input("parent", "hi");
    input.pin.max_turns = 8;
    input.pin.budget_tokens = Some(100);
    input.pin.meta = RunMeta {
        owner: Some("planner".into()),
        tenant: Some("acme".into()),
        tags: BTreeMap::from([("team".into(), "ops".into())]),
    };
    input
        .pin
        .tools
        .insert(START_BACKGROUND.into(), "builtin".into());

    let mut tools = ToolRegistry::new();
    tools.add(Box::new(Checkpoint::new())).unwrap();
    tools.add(Box::new(AwaitChild::new())).unwrap();

    let model = support::Script::new(
        vec![spawn, parent_wait, child_pause, child_done, parent_final]
            .into_iter()
            .map(Ok)
            .collect(),
    );
    let mut agent = Agent::new(MemJournal::new(), model, support::Fixed)
        .with_tools(tools)
        .with_hooks(default_hooks())
        .with_hook("pause_child", PauseChild)
        .with_hook("wait_on_child", WaitOnChild);

    let Outcome::Parked(parked_parent) = support::poll(agent.run(&input)).unwrap() else {
        panic!("parent did not park on Wait::Child");
    };
    let child = child_id(&input.run, &CallId::new("c1"));
    let open = support::poll(unfinished_children(
        &agent.journal,
        &agent.journal.run_ids(),
    ))
    .unwrap();
    let child_start_log = support::poll(agent.journal.read(&child, Seq::new(0))).unwrap();
    let child_pin = fold(&child, &child_start_log).unwrap().pin.unwrap();
    println!(
        "child {child} open={} child_max_turns={} child_budget={:?} child_tenant={:?}",
        open.len(),
        child_pin.max_turns,
        child_pin.budget_tokens,
        child_pin.meta.tenant
    );
    assert_eq!(child.as_str(), "child:parent:c1");
    assert_eq!(parked_parent.state, State::Suspended);
    assert_eq!(
        parked_parent.waits,
        vec![Wait::Child {
            id: WaitId::new("wait-child"),
            child: child.clone(),
        }]
    );
    assert_eq!(open, vec![child.clone()]);
    assert_eq!(parked_parent.usage.total(), 8);
    assert_eq!(child_pin.max_turns, 3);
    assert_eq!(child_pin.budget_tokens, Some(95));
    assert_eq!(child_pin.meta, input.pin.meta);

    let Outcome::Parked(parked_child) = support::poll(agent.run_child(&child)).unwrap() else {
        panic!("child did not park for steering");
    };
    println!(
        "child parked state={} wait={}",
        parked_child.state.as_str(),
        parked_child.waits[0].id().as_str()
    );
    assert_eq!(parked_child.state, State::Suspended);
    assert!(matches!(&parked_child.waits[0], Wait::User { .. }));

    let steered = support::poll(agent.steer(&input.run, &child, "focus on totals")).unwrap();
    assert_eq!(steered.state, State::Suspended);

    let child_log = support::poll(agent.journal.read(&child, Seq::new(0))).unwrap();
    let child_state = fold(&child, &child_log).unwrap();
    let noted = child_state
        .history
        .iter()
        .rev()
        .find(|message| message.role == Role::Assistant)
        .unwrap();
    let mid_parent_log = support::poll(agent.journal.read(&input.run, Seq::new(0))).unwrap();
    let rolled = fold(&input.run, &mid_parent_log).unwrap();
    let pending = support::poll(undelivered_parents(
        &agent.journal,
        &agent.journal.run_ids(),
    ))
    .unwrap();
    let still_open = support::poll(unfinished_children(
        &agent.journal,
        &agent.journal.run_ids(),
    ))
    .unwrap();

    println!(
        "child answer={:?} parent_state={} rolled_usage={} undelivered={} open={}",
        noted.content,
        rolled.state.as_str(),
        rolled.usage.total(),
        pending[0],
        still_open.len()
    );
    assert_eq!(child_state.state, State::Done);
    assert_eq!(noted.content, "noted totals");
    assert!(
        child_state
            .history
            .iter()
            .any(|message| message.role == Role::User && message.content == "focus on totals")
    );
    assert!(mid_parent_log.iter().any(|rec| matches!(
        &rec.event,
        Event::ChildSteered { child: id, message } if id == &child && message == "focus on totals"
    )));
    assert_eq!(rolled.state, State::Compose);
    assert!(rolled.waits.is_empty());
    assert_eq!(rolled.undelivered.len(), 1);
    assert!(rolled.delivered.is_empty());
    assert_eq!(
        rolled.usage.total(),
        parked_parent.usage.total() + child_state.usage.total()
    );
    assert_eq!(rolled.usage.total(), 18);
    assert_eq!(pending, vec![input.run.clone()]);
    assert!(still_open.is_empty());

    let Outcome::Done(done) = support::poll(agent.run(&input)).unwrap() else {
        panic!("parent did not finish after child completion");
    };
    let final_parent_log = support::poll(agent.journal.read(&input.run, Seq::new(0))).unwrap();
    let remaining_undelivered = support::poll(undelivered_parents(
        &agent.journal,
        &agent.journal.run_ids(),
    ))
    .unwrap();
    let expected_source = format!("child:{child}");
    let delivered_message = done
        .history
        .iter()
        .find(|message| message.source.as_deref() == Some(expected_source.as_str()))
        .expect("delivered child message in parent history");
    let final_answer = done
        .history
        .iter()
        .rev()
        .find(|message| message.role == Role::Assistant && message.tool_calls.is_empty())
        .unwrap();

    println!(
        "parent resumed delivered={} undelivered={} source={:?} final={:?} total_usage={}",
        done.delivered.len(),
        done.undelivered.len(),
        delivered_message.source,
        final_answer.content,
        done.usage.total()
    );
    assert_eq!(done.state, State::Done);
    assert!(done.undelivered.is_empty());
    assert_eq!(done.delivered.len(), 1);
    assert_eq!(done.delivered[0].child, child);
    assert!(remaining_undelivered.is_empty());
    assert_eq!(delivered_message.role, Role::User);
    assert_eq!(delivered_message.content, "noted totals");
    assert_eq!(final_answer.content, "summary: noted totals");
    assert_eq!(done.usage.total(), 21);
    assert!(final_parent_log.iter().any(|rec| matches!(
        &rec.event,
        Event::CompletionDelivered { child: id, .. } if id == &child
    )));
    assert_eq!(fold(&input.run, &final_parent_log).unwrap(), done);

    let final_request = agent.model.requests().last().unwrap().clone();
    assert!(final_request.messages.iter().any(|message| {
        message.role == Role::User
            && message.content == "noted totals"
            && message.source.as_deref() == Some(expected_source.as_str())
    }));
}

struct PauseChild;

impl Hooks for PauseChild {
    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        call: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        hook_ready((call.name == "checkpoint").then(|| {
            Gate::await_wait(Wait::User {
                id: WaitId::new("child-input"),
            })
        }))
    }
}

struct WaitOnChild;

impl Hooks for WaitOnChild {
    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        call: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        let gate = (call.name == "await_child").then(|| {
            let child = call
                .arguments
                .get("child")
                .and_then(|value| value.as_str())
                .expect("await_child requires child id");
            Gate::await_wait(Wait::Child {
                id: WaitId::new("wait-child"),
                child: RunId::new(child),
            })
        });
        hook_ready(gate)
    }
}

struct Checkpoint {
    spec: ToolSpec,
}

impl Checkpoint {
    fn new() -> Self {
        Self {
            spec: ToolSpec {
                name: "checkpoint".into(),
                description: "Request steering input.".into(),
                parameters: Some(json!({"type": "object", "properties": {}})),
                risk: Risk::Read,
                effect: Effect::Read,
                reveal: RevealPaths::default(),
                untrusted: false,
            },
        }
    }
}

impl Tool for Checkpoint {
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
        Box::pin(std::future::ready(Ok("checkpoint".into())))
    }
}

struct AwaitChild {
    spec: ToolSpec,
}

impl AwaitChild {
    fn new() -> Self {
        Self {
            spec: ToolSpec {
                name: "await_child".into(),
                description: "Park the parent until the named child completes.".into(),
                parameters: Some(json!({
                    "type": "object",
                    "required": ["child"],
                    "properties": { "child": { "type": "string" } }
                })),
                risk: Risk::Read,
                effect: Effect::Read,
                reveal: RevealPaths::default(),
                untrusted: false,
            },
        }
    }
}

impl Tool for AwaitChild {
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
        Box::pin(std::future::ready(Ok("waited".into())))
    }
}
