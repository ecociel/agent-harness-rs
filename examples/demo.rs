//! End-to-end run through `default_agent` with redaction, recovery, approval, child rollup, and replay trace.
//!
//! `default_agent` installs universal `Rules` redaction plus `DefaultRecover` and `AllowRegistered` in the fallback tier.
//! The first model call fails transiently and retries through `DefaultRecover`.
//! The user prompt contains an email, so the journal stores `[redacted:email]`.
//! The parent starts a background child and parks on the primary `Approve` hook until `signal` grants `balance`.
//! The child runs after the parent finishes and rolls its usage into the parent.
//! `fold_one` then replays both journals to match the final states.
//!
//! Run `cargo run --example demo` or `cargo run --example demo -- --demo`.

#[path = "support/mod.rs"]
mod support;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use ecociel_agent_harness::{
    CallId, CancelToken, Clock, Effect, ErrorClass, Event, Gate, HookFuture, Hooks, IdemKey,
    Journal, MemJournal, Outcome, Recorded, Recovery, RevealPaths, Risk, Role, RunId, RunState,
    START_BACKGROUND, Seq, Signal, State, Tool, ToolCall, ToolError, ToolRegistry, Verdict, Wait,
    WaitId, child_id, default_agent, fold, fold_one, hook_ready, tool::ToolSpec,
    unfinished_children,
};

fn main() {
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        None | Some("--demo") => {
            if args.next().is_some() {
                usage();
                std::process::exit(2);
            }
            run();
        }
        Some("--help") | Some("-h") => usage(),
        Some(_) => {
            usage();
            std::process::exit(2);
        }
    }
}

fn usage() {
    println!("cargo run --example demo");
    println!("cargo run --example demo -- --demo");
}

fn run() {
    let mut spawn = support::tool_call(
        "c1",
        START_BACKGROUND,
        serde_json::json!({"prompt": "note the request"}),
    );
    spawn.usage = support::tokens(2, 1);
    let mut balance = support::tool_call("b1", "balance", serde_json::json!({}));
    balance.usage = support::tokens(4, 1);
    let mut queued = support::reply("queued");
    queued.usage = support::tokens(1, 1);
    let mut noted = support::reply("noted");
    noted.usage = support::tokens(8, 2);

    let hits = Arc::new(AtomicUsize::new(0));
    let mut tools = ToolRegistry::new();
    tools.add(Box::new(Balance::new(hits.clone()))).unwrap();
    let mut input = support::input("demo", "mail ada@b.ch about the balance");
    input
        .pin
        .tools
        .insert(START_BACKGROUND.into(), "builtin".into());

    let mut agent = default_agent(
        MemJournal::new(),
        support::Script::new(vec![
            Err(support::model_error(
                ErrorClass::Transient,
                None,
                "upstream blip",
            )),
            Ok(spawn),
            Ok(balance),
            Ok(queued),
            Ok(noted),
        ]),
        support::Manual::new(0),
    )
    .with_tools(tools)
    .with_hook("approve", Approve);

    let Outcome::Parked(parked) = support::poll(agent.run(&input, &CancelToken::new())).unwrap()
    else {
        panic!("run did not park");
    };
    let slept_ms = agent.clock().now().as_millis();
    println!("retried_ms {slept_ms}");
    println!("parked {}", parked.waits[0].id().as_str());
    assert!(slept_ms >= 200);
    assert_eq!(parked.state, State::Suspended);
    assert_eq!(hits.load(Ordering::Relaxed), 0);

    let parent = support::poll(agent.signal(
        &input.run,
        parked.waits[0].id(),
        Signal::approved(Some("demo".into())),
        &CancelToken::new(),
    ))
    .unwrap();
    let child = child_id(&input.run, &CallId::new("c1"), 1);
    let open = support::poll(unfinished_children(
        agent.journal(),
        &agent.journal().run_ids(),
    ))
    .unwrap();
    let parent_log = support::poll(agent.journal().read(&input.run, Seq::new(0))).unwrap();
    let redacted = started(&parent_log);
    println!("redacted {redacted}");
    println!(
        "tool {}",
        parent
            .history
            .iter()
            .find(|message| message.name.as_deref() == Some("balance"))
            .unwrap()
            .content
    );
    println!(
        "parent {} usage {}",
        assistant(&parent),
        parent.usage.total()
    );
    println!("child open {child}");
    assert_eq!(redacted, "mail [redacted:email] about the balance");
    assert_eq!(parent.state, State::Done);
    assert_eq!(parent.usage.total(), 10);
    assert_eq!(open, vec![child.clone()]);
    assert_eq!(hits.load(Ordering::Relaxed), 1);
    assert!(parent_log.iter().any(|rec| matches!(
        &rec.event,
        Event::ModelFailed {
            class: ErrorClass::Transient,
            recovery: Recovery::Retry { .. },
            hook: Some(name),
            ..
        } if name == "default_recover"
    )));

    let Outcome::Done(child_state) =
        support::poll(agent.run_child(&child, &CancelToken::new())).unwrap()
    else {
        panic!("child did not finish");
    };
    let parent_log = support::poll(agent.journal().read(&input.run, Seq::new(0))).unwrap();
    let rolled = fold(&input.run, &parent_log).unwrap();
    println!("child {}", assistant(&child_state));
    println!("rolled {}", rolled.usage.total());
    assert_eq!(assistant(&child_state), "noted");
    assert_eq!(rolled.usage.total(), 20);
    assert!(
        support::poll(unfinished_children(
            agent.journal(),
            &agent.journal().run_ids(),
        ))
        .unwrap()
        .is_empty()
    );

    println!("trace {}", input.run);
    let replayed_parent = trace(&parent_log, &input.run);
    assert_eq!(replayed_parent, rolled);
    let child_log = support::poll(agent.journal().read(&child, Seq::new(0))).unwrap();
    println!("trace {child}");
    let replayed_child = trace(&child_log, &child);
    assert_eq!(replayed_child, child_state);
}

fn started(log: &[Recorded]) -> &str {
    log.iter()
        .find_map(|rec| match &rec.event {
            Event::RunStarted { input, .. } => Some(input.messages[0].content.as_str()),
            _ => None,
        })
        .unwrap()
}

fn assistant(state: &RunState) -> &str {
    state
        .history
        .iter()
        .rev()
        .find(|message| message.role == Role::Assistant && message.tool_calls.is_empty())
        .unwrap()
        .content
        .as_str()
}

fn trace(log: &[Recorded], run: &RunId) -> RunState {
    let mut state = RunState::new(run.clone());
    for rec in log {
        state = fold_one(state, rec).unwrap();
        println!(
            "{:>3} {:<22} {}",
            rec.seq,
            rec.event.kind().as_str(),
            state.state.as_str()
        );
    }
    state
}

struct Approve;

impl Hooks for Approve {
    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        call: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        if call.name != "balance" {
            return hook_ready(None);
        }
        hook_ready(Some(Gate::await_wait(Wait::Approval {
            id: WaitId::new("approve"),
            call: call.id.clone(),
        })))
    }

    fn check_output<'a>(&'a self, _: &'a RunState, _: &'a str) -> HookFuture<'a, Option<Verdict>> {
        hook_ready(Some(Verdict::Accept))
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
