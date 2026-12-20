//! A tool call parks on an approval wait until a typed signal resolves it.
//!
//! `Agent::new` fails closed on tools without the `policies` crate.
//! Returning `Gate::await_wait` from a `before_tool` hook parks the run before tool execution.
//! `Signal::approved` lets the tool run once.
//! `Signal::rejected` records `Resolution::Rejected` and sends the denial reason back to the model.
//! `Signal::expired` denies the call and keeps the tool unrun.
//! `resolve` records the decision from the journal alone, without an agent,
//! until a later `Agent::run` resumes. A wrong wait or a second answer says
//! why it resolved nothing.
//! A `CancelToken` fired from another thread stops a tool that never returns.
//! `Pin::stop_on_reject` ends the run `Denied` when a person rejects, and
//! `Pin::texts` sets what the model reads for calls that returned nothing.
//! `Gate::propose` settles a call as proposed without running it, and
//! `Agent::run_call` runs the accepted proposal later as a run of its own.
//! `Gate::with_arguments` runs a call with the arguments the gate resolved.
//! A connector tool returns `ToolError::Await` to ask for a sign-in. The run
//! journals `ToolAwaited` with the card's tags, parks, and runs the call
//! again after `Signal::rerun`. A dismissed sign-in reads `Pin::texts`.
//!
//! Run `cargo run --no-default-features --example tool_approval`.

#[path = "support/mod.rs"]
mod support;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use ecociel_agent_harness::{
    Agent, CallId, CancelToken, Decision, Effect, Event, Gate, HookFuture, Hooks, Journal,
    MemJournal, Outcome, Resolution, ResolveError, RevealPaths, Risk, Role, RunState, Seq, Signal,
    State, StopReason, Tag, Tool, ToolCall, ToolCtx, ToolError, ToolFuture, ToolRegistry, Wait,
    WaitId, hook_ready, resolve, tool::ToolSpec,
};

fn main() {
    granted_approval();
    rejected_approval();
    expired_approval();
    rejection_ends_the_run();
    proposal_and_resolved_arguments();
    accepted_proposal_runs_alone();
    resolve_then_resume();
    cancel_a_running_tool();
    sign_in_then_rerun();
}

fn sign_in_then_rerun() {
    for (signal, reads) in [
        (Signal::rerun(Some("ada".into())), "3 unread"),
        (
            Signal::rejected("closed the card", Some("ada".into())),
            "the person dismissed the connector",
        ),
    ] {
        let mut tools = ToolRegistry::new();
        tools.add(Box::new(Inbox(inbox_spec()))).unwrap();
        let replies = vec![
            support::tool_call("c1", "inbox", serde_json::json!({})),
            support::reply("read the inbox"),
        ];
        let mut agent = Agent::new(
            MemJournal::new(),
            support::Script::new(replies.into_iter().map(Ok).collect()),
            support::Fixed,
        )
        .with_tools(tools)
        .with_hook("open", Open);
        let mut input = support::input("mailbox", "hi");
        input.pin.texts.dismissed = Some("the person dismissed the connector".into());
        let Outcome::Parked(parked) =
            support::poll(agent.run(&input, &CancelToken::new())).unwrap()
        else {
            panic!("run did not park");
        };
        let log = support::poll(agent.journal().read(&input.run, Seq::new(0))).unwrap();
        let card = log.iter().find_map(|rec| match &rec.event {
            Event::ToolAwaited { tags, .. } => Some(tags.clone()),
            _ => None,
        });
        let card: Vec<_> = card
            .unwrap()
            .iter()
            .map(|t| format!("{}={}", t.key, t.value))
            .collect();
        println!(
            "sign-in parked wait {} card {}",
            parked.waits[0].id().as_str(),
            card.join(",")
        );
        let done = support::poll(agent.signal(
            &input.run,
            parked.waits[0].id(),
            signal,
            &CancelToken::new(),
        ))
        .unwrap();
        println!(
            "sign-in tool {} state {}",
            tool_message(&done, "inbox"),
            done.state.as_str()
        );
        assert_eq!(tool_message(&done, "inbox"), reads);
        assert_eq!(done.state, State::Done);
    }
}

/// Allows every call.
struct Open;

impl Hooks for Open {
    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        _: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        hook_ready(Some(Gate::allow()))
    }
}

/// Reads a mailbox through a connector. Until the person has signed in, it
/// asks them to, under a wait id made from the call's key, so each ask has
/// its own id.
struct Inbox(ToolSpec);

impl Tool for Inbox {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn call<'a>(&'a self, ctx: ToolCtx<'a>, _: &'a serde_json::Value) -> ToolFuture<'a> {
        let signed_in = ctx
            .resolved
            .iter()
            .any(|r| matches!(r.wait, Wait::Connector { .. }));
        let tag = |key: &str, value: &str| Tag {
            key: key.into(),
            value: value.into(),
        };
        Box::pin(std::future::ready(if signed_in {
            Ok("3 unread".into())
        } else {
            Err(ToolError::Await {
                wait: Wait::Connector {
                    id: WaitId::new(format!("sign-in:{}", ctx.key)),
                    call: ctx.call.id.clone(),
                },
                tags: vec![tag("connector_id", "mail"), tag("title", "Mail")],
            })
        }))
    }
}

fn inbox_spec() -> ToolSpec {
    ToolSpec {
        name: "inbox".into(),
        description: "Read the inbox.".into(),
        parameters: Some(serde_json::json!({"type": "object", "properties": {}})),
        risk: Risk::Read,
        effect: Effect::Read,
        reveal: RevealPaths::default(),
        untrusted: false,
    }
}

fn rejection_ends_the_run() {
    let hits = Arc::new(AtomicUsize::new(0));
    let mut agent = approval_agent(
        &hits,
        vec![
            support::tool_call("c1", "balance", serde_json::json!({})),
            support::reply("never asked"),
        ],
    );
    let mut input = support::input("approve-reject-stops", "hi");
    input.pin.stop_on_reject = true;
    input.pin.texts.rejected = Some("user denied approval".into());
    support::poll(agent.run(&input, &CancelToken::new())).unwrap();
    let done = support::poll(agent.signal(
        &input.run,
        &WaitId::new("approve"),
        Signal::rejected("not this month", Some("cfo".into())),
        &CancelToken::new(),
    ))
    .unwrap();
    println!(
        "reject-stops state {} reason {:?} detail {:?} tool {:?}",
        done.state.as_str(),
        done.stop,
        done.stop_detail,
        tool_message(&done, "balance")
    );
    assert_eq!(done.state, State::Stopped);
    assert_eq!(done.stop, Some(StopReason::Denied));
    assert_eq!(done.stop_detail.as_deref(), Some("not this month"));
    assert_eq!(tool_message(&done, "balance"), "user denied approval");
    assert_eq!(agent.model().requests().len(), 1);
    assert_eq!(hits.load(Ordering::Relaxed), 0);
}

fn proposal_and_resolved_arguments() {
    let hits = Arc::new(AtomicUsize::new(0));
    let mut tools = ToolRegistry::new();
    tools.add(Box::new(Balance::new(hits.clone()))).unwrap();
    tools.add(Box::new(Stuck(stuck_spec()))).unwrap();
    let replies = vec![
        support::tool_call("c1", "balance", serde_json::json!({"account": "ops"})),
        support::tool_call("c2", "export", serde_json::json!({})),
        support::reply("proposed the export"),
    ];
    let mut agent = Agent::new(
        MemJournal::new(),
        support::Script::new(replies.into_iter().map(Ok).collect()),
        support::Fixed,
    )
    .with_tools(tools)
    .with_hook("desk", Desk);
    let input = support::input("propose", "hi");
    let Outcome::Done(done) = support::poll(agent.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    let log = support::poll(agent.journal().read(&input.run, Seq::new(0))).unwrap();
    for rec in &log {
        if let Event::ToolGated { .. } = &rec.event {
            println!("propose {}", serde_json::to_string(&rec.event).unwrap());
        }
    }
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ToolGated { decision: Decision::Propose { approval }, .. } if approval == "prop-c2"
    )));
    assert_eq!(hits.load(Ordering::Relaxed), 1);
    assert_eq!(
        tool_message(&done, "export"),
        "proposed for approval: prop-c2"
    );
    assert_eq!(done.state, State::Done);
}

/// A person accepted the proposal to read the balance. `run_call` runs it as
/// its own run: no model, and the desk, which would propose it again, is not
/// asked.
fn accepted_proposal_runs_alone() {
    let hits = Arc::new(AtomicUsize::new(0));
    let mut tools = ToolRegistry::new();
    tools.add(Box::new(Balance::new(hits.clone()))).unwrap();
    let mut agent = Agent::new(
        MemJournal::new(),
        support::Script::new(vec![]),
        support::Fixed,
    )
    .with_tools(tools)
    .with_hook("desk", Desk);
    let input = support::input("accepted", "Read the ops balance");
    let call = ToolCall {
        id: CallId::new("c1"),
        name: "balance".into(),
        arguments: serde_json::json!({"account": "ops-main"}),
        invalid: None,
    };
    let granted = vec![Tag {
        key: "approval_id".into(),
        value: "prop-c1".into(),
    }];
    let Outcome::Done(done) =
        support::poll(agent.run_call(&input, call, granted, &CancelToken::new())).unwrap()
    else {
        panic!("the accepted proposal did not finish");
    };
    let log = support::poll(agent.journal().read(&input.run, Seq::new(0))).unwrap();
    let Some(Event::RunEnded { output, .. }) = log.last().map(|rec| &rec.event) else {
        panic!("the run did not end");
    };
    println!(
        "accepted proposal {} output {output:?}",
        done.state.as_str()
    );
    assert_eq!(
        (done.state, output.as_deref(), hits.load(Ordering::Relaxed)),
        (State::Done, Some("12"), 1)
    );
}

/// Resolves the account `balance` reads, and proposes every other call
/// for a person to accept later, so the hanging `export` never runs. A real desk creates the proposal once per
/// run, turn and call, and returns the same id when asked again.
struct Desk;

impl Hooks for Desk {
    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        call: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        hook_ready(Some(if call.name == "balance" {
            Gate::allow().with_arguments(serde_json::json!({"account": "ops-main"}))
        } else {
            Gate::propose(format!("prop-{}", call.id))
        }))
    }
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
    let Outcome::Parked(parked) = support::poll(agent.run(&input, &CancelToken::new())).unwrap()
    else {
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
        &CancelToken::new(),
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
    let Outcome::Parked(parked) = support::poll(agent.run(&input, &CancelToken::new())).unwrap()
    else {
        panic!("run did not park");
    };
    assert_eq!(parked.state, State::Suspended);
    assert_eq!(hits.load(Ordering::Relaxed), 0);

    let done = support::poll(agent.signal(
        &input.run,
        parked.waits[0].id(),
        Signal::rejected("not authorized", Some("cfo".into())),
        &CancelToken::new(),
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
    let Outcome::Parked(parked) = support::poll(agent.run(&input, &CancelToken::new())).unwrap()
    else {
        panic!("run did not park");
    };
    assert_eq!(parked.state, State::Suspended);
    assert_eq!(hits.load(Ordering::Relaxed), 0);

    let done = support::poll(agent.signal(
        &input.run,
        parked.waits[0].id(),
        Signal::expired(),
        &CancelToken::new(),
    ))
    .unwrap();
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

fn resolve_then_resume() {
    let hits = Arc::new(AtomicUsize::new(0));
    let mut agent = approval_agent(
        &hits,
        vec![
            support::tool_call("c1", "balance", serde_json::json!({})),
            support::reply("resumed"),
        ],
    );
    let input = support::input("approve-resolve-only", "hi");
    let Outcome::Parked(parked) = support::poll(agent.run(&input, &CancelToken::new())).unwrap()
    else {
        panic!("run did not park");
    };
    assert_eq!(parked.state, State::Suspended);
    assert_eq!(hits.load(Ordering::Relaxed), 0);

    let approve = |wait: &WaitId, signal: Signal| {
        support::poll(resolve(
            agent.journal(),
            agent.guard(),
            agent.clock(),
            &input.run,
            wait,
            signal,
        ))
    };
    let wait = parked.waits[0].id().clone();
    let resolved = approve(&wait, Signal::approved(Some("ops".into()))).unwrap();
    let unknown = approve(&WaitId::new("nope"), Signal::approved(None));
    let changed = approve(&wait, Signal::rejected("too late", None));
    assert!(matches!(unknown, Err(ResolveError::NoSuchWait)));
    assert!(matches!(
        changed,
        Err(ResolveError::AlreadyResolved { signal }) if signal.resolution == Resolution::Approved
    ));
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

    let Outcome::Done(done) = support::poll(agent.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish after resolve");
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

fn cancel_a_running_tool() {
    let mut tools = ToolRegistry::new();
    tools.add(Box::new(Stuck(stuck_spec()))).unwrap();
    let mut agent = Agent::new(
        MemJournal::new(),
        support::Script::new(vec![Ok(support::tool_call(
            "c1",
            "export",
            serde_json::json!({}),
        ))]),
        support::Fixed,
    )
    .with_tools(tools)
    .with_hook("allow", Allow);
    let input = support::input("cancel-running", "hi");
    let token = CancelToken::new();
    let ops = {
        let token = token.clone();
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(20));
            token.cancel(Some("paused by ops"));
        })
    };
    let Outcome::Done(done) = support::block_on(agent.run(&input, &token)).unwrap() else {
        panic!("a cancelled run did not end");
    };
    ops.join().unwrap();
    let log = support::poll(agent.journal().read(&input.run, Seq::new(0))).unwrap();
    for rec in &log[log.len() - 3..] {
        println!("cancel {}", serde_json::to_string(&rec.event).unwrap());
    }
    assert_eq!(done.state, State::Stopped);
    assert_eq!(done.stop_detail.as_deref(), Some("paused by ops"));
    assert_eq!(tool_message(&done, "export"), "cancelled");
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

    fn call<'a>(&'a self, _: ToolCtx<'a>, args: &'a serde_json::Value) -> ToolFuture<'a> {
        self.hits.fetch_add(1, Ordering::Relaxed);
        if let Some(account) = args.get("account") {
            println!("balance reads {account}");
            assert_eq!(account, "ops-main");
        }
        Box::pin(std::future::ready(Ok("12".into())))
    }
}

struct Allow;

impl Hooks for Allow {
    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        _: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        hook_ready(Some(Gate::allow()))
    }
}

/// A tool that never returns, such as a hung export.
struct Stuck(ToolSpec);

fn stuck_spec() -> ToolSpec {
    ToolSpec {
        name: "export".into(),
        description: "Export everything.".into(),
        parameters: Some(serde_json::json!({"type": "object", "properties": {}})),
        risk: Risk::Write,
        effect: Effect::Idempotent,
        reveal: RevealPaths::default(),
        untrusted: false,
    }
}

impl Tool for Stuck {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn call<'a>(&'a self, _: ToolCtx<'a>, _args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(std::future::pending())
    }
}
