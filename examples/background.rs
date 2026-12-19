//! A background child narrows its pin, pauses for steering, and rolls usage into the parent.
//!
//! `start_background` is a core builtin enabled through `Pin.tools`.
//! The child id is `child:{parent}:{call}` and inherits a tightened pin.
//! The host runs the child later with `run_child` and steers a `Wait::User` park with `steer`.
//! Completion rolls child usage into the parent and marks the parent in `undelivered_parents`.
//!
//! Run `cargo run --no-default-features --features policies --example background`.

#[path = "support/mod.rs"]
mod support;

use ecociel_agent_harness::{
    Agent, CallId, Effect, Event, Gate, HookFuture, Hooks, IdemKey, Journal, MemJournal, Outcome,
    RevealPaths, Risk, Role, RunState, START_BACKGROUND, Seq, State, Tool, ToolCall, ToolError,
    ToolRegistry, Wait, WaitId, child_id, default_hooks, fold, hook_ready, tool::ToolSpec,
    undelivered_parents, unfinished_children,
};

fn main() {
    let mut spawn = support::tool_call(
        "c1",
        START_BACKGROUND,
        serde_json::json!({
            "prompt": "gather notes",
            "max_turns": 3,
            "budget_tokens": 200
        }),
    );
    spawn.usage = support::tokens(4, 1);
    let mut parent_done = support::reply("queued");
    parent_done.usage = support::tokens(2, 1);
    let mut child_pause = support::tool_call("k1", "checkpoint", serde_json::json!({}));
    child_pause.usage = support::tokens(3, 1);
    let mut child_done = support::reply("noted totals");
    child_done.usage = support::tokens(5, 1);

    let mut input = support::input("parent", "hi");
    input.pin.max_turns = 8;
    input.pin.budget_tokens = Some(100);
    input
        .pin
        .tools
        .insert(START_BACKGROUND.into(), "builtin".into());

    let mut tools = ToolRegistry::new();
    tools.add(Box::new(Checkpoint::new())).unwrap();

    let mut agent = Agent::new(
        MemJournal::new(),
        support::Queue::new(vec![spawn, parent_done, child_pause, child_done]),
        support::Fixed,
    )
    .with_tools(tools)
    .with_hooks(default_hooks())
    .with_hook("pause_child", PauseChild);

    let Outcome::Done(parent) = support::poll(agent.run(&input)).unwrap() else {
        panic!("parent did not finish");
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
        "child {child} open={} child_max_turns={} child_budget={:?}",
        open.len(),
        child_pin.max_turns,
        child_pin.budget_tokens
    );
    assert_eq!(child.as_str(), "child:parent:c1");
    assert_eq!(open, vec![child.clone()]);
    assert_eq!(parent.usage.total(), 8);
    assert_eq!(child_pin.max_turns, 3);
    assert_eq!(child_pin.budget_tokens, Some(95));

    let Outcome::Parked(parked) = support::poll(agent.run_child(&child)).unwrap() else {
        panic!("child did not park for steering");
    };
    println!(
        "child parked state={} wait={}",
        parked.state.as_str(),
        parked.waits[0].id().as_str()
    );
    assert_eq!(parked.state, State::Suspended);
    assert!(matches!(&parked.waits[0], Wait::User { .. }));

    let steered = support::poll(agent.steer(&input.run, &child, "focus on totals")).unwrap();
    assert_eq!(steered.state, State::Done);

    let child_log = support::poll(agent.journal.read(&child, Seq::new(0))).unwrap();
    let child_state = fold(&child, &child_log).unwrap();
    let noted = child_state
        .history
        .iter()
        .rev()
        .find(|message| message.role == Role::Assistant)
        .unwrap();
    let parent_log = support::poll(agent.journal.read(&input.run, Seq::new(0))).unwrap();
    let rolled = fold(&input.run, &parent_log).unwrap();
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
        "child answer={:?} rolled_usage={} undelivered={} open={}",
        noted.content,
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
    assert!(parent_log.iter().any(|rec| matches!(
        &rec.event,
        Event::ChildSteered { child: id, message } if id == &child && message == "focus on totals"
    )));
    assert_eq!(
        rolled.usage.total(),
        parent.usage.total() + child_state.usage.total()
    );
    assert_eq!(rolled.usage.total(), 18);
    assert_eq!(pending, vec![input.run]);
    assert!(still_open.is_empty());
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

struct Checkpoint {
    spec: ToolSpec,
}

impl Checkpoint {
    fn new() -> Self {
        Self {
            spec: ToolSpec {
                name: "checkpoint".into(),
                description: "Request steering input.".into(),
                parameters: Some(serde_json::json!({"type": "object", "properties": {}})),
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
