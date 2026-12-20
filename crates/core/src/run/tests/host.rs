//! The two host paths that act on a run without a model: running a call a
//! person approved ahead of time, and resolving a wait from the journal.

use std::task::Poll;

use serde_json::{Value, json};

use super::stop::Crash;
use super::*;
use crate::{Tag, resolve};

/// Box-host's dispatch in small. It records the tags and arguments of each
/// run and answers `reply`. With `cancel`, it fires the token and never
/// returns, as a call a person pauses would.
struct Outbox {
    spec: ToolSpec,
    reply: Result<&'static str, &'static str>,
    cancel: Option<CancelToken>,
    seen: Mutex<Vec<(Vec<Tag>, Value)>>,
}

impl Outbox {
    fn seen(&self) -> Vec<(Vec<Tag>, Value)> {
        self.seen.lock().unwrap().clone()
    }

    fn hits(&self) -> usize {
        self.seen.lock().unwrap().len()
    }
}

impl Tool for Arc<Outbox> {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(&'a self, ctx: ToolCtx<'a>, args: &'a Value) -> ToolFuture<'a> {
        self.seen
            .lock()
            .unwrap()
            .push((ctx.tags.to_vec(), args.clone()));
        if let Some(token) = &self.cancel {
            token.cancel(Some("paused"));
            return Box::pin(std::future::poll_fn(|_| Poll::Pending));
        }
        Box::pin(std::future::ready(match self.reply {
            Ok(text) => Ok(text.into()),
            Err(text) => Err(ToolError::Failed(text.into())),
        }))
    }
}

fn outbox(effect: Effect, reply: Result<&'static str, &'static str>) -> Arc<Outbox> {
    Arc::new(Outbox {
        spec: ToolSpec {
            name: "send".into(),
            description: "sends mail".into(),
            parameters: None,
            risk: Risk::Write,
            effect,
            reveal: crate::RevealPaths::default(),
            untrusted: false,
        },
        reply,
        cancel: None,
        seen: Mutex::default(),
    })
}

/// A gate that would propose every call again, and counts what it is asked.
#[derive(Default)]
struct Desk {
    asked: AtomicUsize,
    after: AtomicUsize,
}

impl Hooks for Arc<Desk> {
    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        _: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        self.asked.fetch_add(1, Ordering::SeqCst);
        hook_ready(Some(Gate::propose("ap-again")))
    }

    fn after_tool<'a>(
        &'a self,
        _: &'a RunState,
        _: &'a ToolCall,
        _: &'a mut ToolOutcome,
    ) -> HookFuture<'a, ()> {
        self.after.fetch_add(1, Ordering::SeqCst);
        hook_ready(())
    }
}

fn asked(desk: &Desk) -> (usize, usize) {
    (
        desk.asked.load(Ordering::SeqCst),
        desk.after.load(Ordering::SeqCst),
    )
}

/// An agent with no model replies, so any model call panics.
fn host_agent<J: Journal>(journal: J, tools: ToolRegistry, desk: &Arc<Desk>) -> TestAgent<J> {
    let mut hooks = HookList::new();
    hooks.push("desk", desk.clone());
    Agent::new(
        journal,
        ScriptedProvider::new(vec![]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_tools(tools)
    .with_hooks(hooks)
}

fn shelf(outbox: &Arc<Outbox>) -> ToolRegistry {
    let mut tools = ToolRegistry::new();
    tools.add(Box::new(outbox.clone())).unwrap();
    tools
}

fn stored() -> ToolCall {
    ToolCall {
        id: CallId::new("c1"),
        name: "send".into(),
        arguments: json!({"to": "ada"}),
        invalid: None,
    }
}

/// What box-host's accepted proposal grants.
fn granted() -> Vec<Tag> {
    [
        ("approval_id", "ap-1"),
        ("action_summary", "Send Ada the report"),
    ]
    .map(|(key, value)| Tag {
        key: key.into(),
        value: value.into(),
    })
    .to_vec()
}

fn run_call<J: Journal>(
    worker: &mut TestAgent<J>,
    case: &Input,
    cancel: &CancelToken,
) -> Result<Outcome, HarnessError> {
    ready(worker.run_call(case, stored(), granted(), cancel))
}

fn events<J: Journal>(worker: &TestAgent<J>, run: &RunId) -> Vec<Event> {
    ready(worker.journal.read(run, Seq::new(0)))
        .unwrap()
        .into_iter()
        .map(|rec| rec.event)
        .collect()
}

fn kinds(log: &[Event]) -> Vec<EventKind> {
    log.iter().map(Event::kind).collect()
}

fn allowed() -> Event {
    Event::ToolGated {
        call: CallId::new("c1"),
        decision: Decision::Allow,
        by: None,
        tags: granted(),
        arguments: None,
    }
}

fn ended(reason: StopReason, output: Option<&str>, detail: Option<&str>) -> Event {
    Event::RunEnded {
        reason,
        output: output.map(str::to_owned),
        detail: detail.map(str::to_owned),
    }
}

fn last_reply(state: &RunState) -> (Role, &str) {
    let last = state.history.last().expect("a reply");
    (last.role, last.content.as_str())
}

#[test]
fn a_stored_call_runs_once_with_no_model_and_no_gate_hook() {
    use EventKind as K;
    let case = input("proposal");
    let send = outbox(Effect::Once, Ok("sent"));
    let desk = Arc::new(Desk::default());
    let mut worker = host_agent(MemJournal::new(), shelf(&send), &desk);
    let Outcome::Done(state) = run_call(&mut worker, &case, &CancelToken::new()).unwrap() else {
        panic!("the stored call did not finish");
    };
    let log = events(&worker, &case.run);
    assert_eq!(
        kinds(&log),
        [
            K::RunStarted,
            K::RunClaimed,
            K::ToolGated,
            K::ToolStarted,
            K::ToolDone,
            K::RunEnded
        ]
    );
    let Event::RunStarted { stored: held, .. } = &log[0] else {
        unreachable!()
    };
    assert_eq!(
        held,
        &Some(Box::new(StoredCall {
            call: stored(),
            tags: granted()
        }))
    );
    assert_eq!(log[2], allowed());
    assert_eq!(log[5], ended(StopReason::Completed, Some("sent"), None));
    assert_eq!(send.seen(), [(granted(), json!({"to": "ada"}))]);
    assert_eq!(asked(&desk), (0, 1));
    assert_eq!(
        (state.state, state.stop, last_reply(&state)),
        (
            State::Done,
            Some(StopReason::Completed),
            (Role::Tool, "sent")
        )
    );
    assert_eq!(state.history[1].tool_calls, [stored()]);
    assert!(worker.model.requests().is_empty());

    let again = run_call(&mut worker, &case, &CancelToken::new()).unwrap();
    let driven = ready(worker.run(&case, &CancelToken::new())).unwrap();
    assert_eq!(
        (again, driven),
        (Outcome::Done(state.clone()), Outcome::Done(state))
    );
    assert_eq!((events(&worker, &case.run), send.hits()), (log, 1));
}

#[test]
fn a_stored_call_without_content_fails_the_run_with_its_reply() {
    use EventKind as K;
    let failing = outbox(Effect::Once, Err("mailbox full"));
    let unread = ToolCall {
        invalid: Some("arguments are not JSON".into()),
        ..stored()
    };
    let cases = [
        (
            "tool-failed",
            shelf(&failing),
            stored(),
            "mailbox full",
            vec![
                K::RunStarted,
                K::RunClaimed,
                K::ToolGated,
                K::ToolStarted,
                K::ToolDone,
                K::RunEnded,
            ],
        ),
        (
            "tool-gone",
            ToolRegistry::new(),
            stored(),
            "denied: unknown tool: send",
            vec![K::RunStarted, K::RunClaimed, K::ToolGated, K::RunEnded],
        ),
        (
            "unread",
            shelf(&failing),
            unread,
            "arguments are not JSON",
            vec![K::RunStarted, K::RunClaimed, K::RunEnded],
        ),
    ];
    for (run, tools, call, why, want) in cases {
        let case = input(run);
        let desk = Arc::new(Desk::default());
        let mut worker = host_agent(MemJournal::new(), tools, &desk);
        let done = ready(worker.run_call(&case, call, granted(), &CancelToken::new()));
        let Ok(Outcome::Done(state)) = done else {
            panic!("{run}: {done:?}");
        };
        let log = events(&worker, &case.run);
        assert_eq!(kinds(&log), want, "{run}");
        assert_eq!(
            log.last(),
            Some(&ended(StopReason::Failed, None, Some(why))),
            "{run}"
        );
        assert_eq!(
            (state.state, last_reply(&state), asked(&desk).0),
            (State::Failed, (Role::Tool, why), 0),
            "{run}"
        );
    }
    assert_eq!(failing.hits(), 1);
}

#[test]
fn a_cancel_or_a_host_stop_ends_a_stored_run_with_its_own_reason() {
    let desk = Arc::new(Desk::default());

    let fresh = input("archived-first");
    let send = outbox(Effect::Once, Ok("sent"));
    let mut worker = host_agent(MemJournal::new(), shelf(&send), &desk);
    let token = CancelToken::new();
    token.cancel(Some("space archived"));
    let Outcome::Done(state) = run_call(&mut worker, &fresh, &token).unwrap() else {
        panic!("a fired token did not end the run");
    };
    let log = events(&worker, &fresh.run);
    assert_eq!(
        kinds(&log[1..]),
        [EventKind::RunStopping, EventKind::RunEnded]
    );
    assert_eq!(
        log[2],
        ended(StopReason::Cancelled, None, Some("space archived"))
    );
    assert_eq!(
        (send.hits(), last_reply(&state)),
        (0, (Role::Tool, "skipped"))
    );

    let paused = input("paused-mid-call");
    let token = CancelToken::new();
    let send = Arc::new(Outbox {
        cancel: Some(token.clone()),
        ..Arc::into_inner(outbox(Effect::Idempotent, Ok("sent"))).unwrap()
    });
    let mut worker = host_agent(MemJournal::new(), shelf(&send), &desk);
    let Outcome::Done(state) = run_call(&mut worker, &paused, &token).unwrap() else {
        panic!("a cancelled call did not end the run");
    };
    let log = events(&worker, &paused.run);
    assert_eq!(
        log[log.len() - 3..],
        [
            Event::ToolDone {
                call: CallId::new("c1"),
                outcome: ToolOutcome::Cancelled,
                untrusted: false,
            },
            Event::RunStopping {
                reason: StopReason::Cancelled,
                hook: None,
                detail: Some("paused".into()),
            },
            ended(StopReason::Cancelled, None, Some("paused")),
        ]
    );
    assert_eq!(state.state, State::Stopped);

    // A worker died inside the call. The host's stop settles it as unknown
    // and keeps its own reason, before and after the takeover parks.
    for (run, park) in [("abandoned", false), ("abandoned-parked", true)] {
        let case = input(run);
        let mut worker = host_agent(MemJournal::new(), stuck_send(Effect::Once), &desk);
        die(worker.run_call(&case, stored(), granted(), &CancelToken::new()));
        if park {
            let parked = run_call(&mut worker, &case, &CancelToken::new()).unwrap();
            let Outcome::Parked(state) = parked else {
                panic!("a lost once call did not park: {parked:?}");
            };
            assert!(matches!(state.waits[..], [Wait::UnknownOutcome { .. }]));
        }
        let state = ready(worker.stop(&case.run, StopReason::Failed, Some("abandoned"))).unwrap();
        let log = events(&worker, &case.run);
        assert_eq!(
            log.last(),
            Some(&ended(StopReason::Failed, None, Some("abandoned"))),
            "{run}"
        );
        assert_eq!(
            (state.state, last_reply(&state)),
            (State::Failed, (Role::Tool, "outcome unknown")),
            "{run}"
        );
    }
    assert_eq!(asked(&desk).0, 0);
}

fn stuck_send(effect: Effect) -> ToolRegistry {
    let send = Arc::new(Outbox {
        cancel: Some(CancelToken::new()),
        ..Arc::into_inner(outbox(effect, Ok("sent"))).unwrap()
    });
    shelf(&send)
}

/// Polls a run until it waits on its call, then drops it, as a worker that
/// dies mid-call would.
fn die<F: Future>(run: F) {
    let mut run = std::pin::pin!(run);
    let waker = std::task::Waker::noop();
    let polled = run
        .as_mut()
        .poll(&mut std::task::Context::from_waker(waker));
    assert!(polled.is_pending());
}

/// Ends the run after a crash as box-host would: it resumes the stored
/// call, through `run_call` or a plain `run`, and answers a lost `Once`
/// call with an unknown outcome, read as a failure.
fn recover(worker: &mut TestAgent<Crash>, case: &Input, plain: bool) -> RunState {
    let resumed = if plain {
        ready(worker.run(case, &CancelToken::new()))
    } else {
        run_call(worker, case, &CancelToken::new())
    };
    match resumed.unwrap() {
        Outcome::Done(state) => state,
        Outcome::Parked(state) => {
            let [Wait::UnknownOutcome { id, .. }] = &state.waits[..] else {
                panic!("parked on {:?}", state.waits);
            };
            let unknown = Signal::rejected("outcome unknown", None);
            let (journal, guard, clock) = (worker.journal(), worker.guard(), worker.clock());
            ready(resolve(journal, guard, clock, &case.run, id, unknown)).unwrap();
            let done = ready(worker.run(case, &CancelToken::new())).unwrap();
            let Outcome::Done(state) = done else {
                panic!("the answered run did not end: {done:?}");
            };
            state
        }
        Outcome::Budget(state) => panic!("step budget at {:?}", state.state),
    }
}

#[test]
fn a_crash_at_any_write_of_a_stored_call_ends_the_same_or_reads_as_failed() {
    for effect in [Effect::Once, Effect::Idempotent] {
        let case = input("proposal-sweep");
        let desk = Arc::new(Desk::default());
        let send = outbox(effect, Ok("sent"));
        let mut clean = host_agent(Crash::new(), shelf(&send), &desk);
        let Outcome::Done(want) = run_call(&mut clean, &case, &CancelToken::new()).unwrap() else {
            panic!("{effect:?}: the clean run did not finish");
        };
        let want_log = events(&clean, &case.run);
        let writes = clean.journal.appends.load(Ordering::SeqCst);
        assert_eq!(writes, want_log.len(), "one record per write");

        let mut lost = 0;
        for k in 0..writes {
            for lands in [false, true] {
                let at = format!("{effect:?} k={k} lands={lands}");
                let send = outbox(effect, Ok("sent"));
                let mut worker = host_agent(Crash::new(), shelf(&send), &desk);
                worker.journal.arm(k, lands);
                let crashed = run_call(&mut worker, &case, &CancelToken::new());
                assert!(
                    matches!(crashed, Err(HarnessError::Unavailable(_))),
                    "{at}: {crashed:?}"
                );
                worker.journal.disarm();
                let state = recover(&mut worker, &case, k % 2 == 1);

                let log = events(&worker, &case.run);
                let count = |kind| log.iter().filter(|e| e.kind() == kind).count();
                assert_eq!(
                    (count(EventKind::RunStarted), count(EventKind::RunEnded)),
                    (1, 1),
                    "{at}"
                );
                for gate in log.iter().filter(|e| e.kind() == EventKind::ToolGated) {
                    assert_eq!(gate, &allowed(), "{at}");
                }
                let was_lost = count(EventKind::ToolLost) == 1;
                lost += usize::from(was_lost);
                if was_lost && effect == Effect::Once {
                    assert_eq!(send.hits(), usize::from(!lands), "{at}");
                    assert_eq!(
                        log.last(),
                        Some(&ended(StopReason::Failed, None, Some("outcome unknown"))),
                        "{at}"
                    );
                    assert_eq!(state.state, State::Failed, "{at}");
                } else {
                    assert!(send.hits() <= 1 + usize::from(was_lost), "{at}");
                    assert_eq!(log.last(), want_log.last(), "{at}");
                    assert_eq!(
                        (state.state, state.stop, &state.history),
                        (want.state, want.stop, &want.history),
                        "{at}"
                    );
                }
            }
        }
        assert_eq!(lost, 2, "{effect:?}: ToolStarted landed, ToolDone lost");
        assert_eq!(asked(&desk).0, 0, "{effect:?}");
    }
}

fn paused(run: &str) -> (TestAgent, Input, Arc<AtomicUsize>) {
    let case = input(run);
    let hits = Arc::new(AtomicUsize::new(0));
    let wait = Wait::Approval {
        id: WaitId::new("ap-1"),
        call: CallId::new("c1"),
    };
    let mut worker = agent(
        vec![Ok(call("c1", "grep")), Ok(text("done"))],
        grep(&hits),
        await_hooks(wait),
    );
    let parked = ready(worker.run(&case, &CancelToken::new())).unwrap();
    assert!(matches!(parked, Outcome::Parked(_)), "{parked:?}");
    (worker, case, hits)
}

fn resolutions(log: &[Event]) -> usize {
    log.iter()
        .filter(|e| e.kind() == EventKind::WaitResolved)
        .count()
}

#[test]
fn resolve_needs_only_the_journal_and_says_why_a_signal_resolves_nothing() {
    let (mut worker, case, hits) = paused("answer");
    let ada = Signal::approved(Some("ada".into()));
    let resolved = {
        let (journal, guard, clock) = (worker.journal(), worker.guard(), worker.clock());
        let answer = |run: &RunId, wait: &str, signal: Signal| {
            ready(resolve(
                journal,
                guard,
                clock,
                run,
                &WaitId::new(wait),
                signal,
            ))
        };
        let missing = answer(&case.run, "ap-9", ada.clone());
        assert!(
            matches!(missing, Err(ResolveError::NoSuchWait)),
            "{missing:?}"
        );
        let no_run = answer(&RunId::new("no-run"), "ap-1", ada.clone());
        assert!(
            matches!(no_run, Err(ResolveError::Harness(HarnessError::NoSuchRun))),
            "{no_run:?}"
        );
        let unfit = answer(&case.run, "ap-1", Signal::value("yes", None));
        assert!(
            matches!(
                unfit,
                Err(ResolveError::Harness(HarnessError::IllegalTransition {
                    from: State::Suspended,
                    event: "wait_resolved"
                }))
            ),
            "{unfit:?}"
        );

        let first = answer(&case.run, "ap-1", ada.clone()).unwrap();
        assert_eq!(
            (first.state, first.waits.len()),
            (State::Tools, 0),
            "the approval allows the call"
        );
        let again = answer(&case.run, "ap-1", ada.clone()).unwrap();
        let other = answer(&case.run, "ap-1", Signal::rejected("no", None));
        assert_eq!(again, first);
        assert!(
            matches!(&other, Err(ResolveError::AlreadyResolved { signal }) if signal == &ada),
            "{other:?}"
        );
        first
    };
    let log = events(&worker, &case.run);
    assert_eq!(resolutions(&log), 1);
    assert_eq!(
        resolved,
        fold(
            &case.run,
            &ready(worker.journal.read(&case.run, Seq::new(0))).unwrap()
        )
        .unwrap()
    );

    let done = ready(worker.run(&case, &CancelToken::new())).unwrap();
    let Outcome::Done(state) = done else {
        panic!("the resolved run did not finish: {done:?}");
    };
    assert_eq!((state.state, hits.load(Ordering::SeqCst)), (State::Done, 1));
}

/// Asks for a sign-in under one id until the person has answered twice.
struct SignIn(ToolSpec);

impl Tool for SignIn {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn call<'a>(&'a self, ctx: ToolCtx<'a>, _: &'a Value) -> ToolFuture<'a> {
        let answered = ctx.resolved.len();
        Box::pin(std::future::ready(if answered < 2 {
            Err(ToolError::Await {
                wait: Wait::Connector {
                    id: WaitId::new("sign-in"),
                    call: ctx.call.id.clone(),
                },
                tags: Vec::new(),
            })
        } else {
            Ok("synced".into())
        }))
    }
}

#[test]
fn a_wait_id_that_resolved_twice_names_its_latest_signal() {
    let case = input("sign-in-twice");
    let mut tools = ToolRegistry::new();
    let spec = Arc::into_inner(outbox(Effect::Idempotent, Ok("")))
        .unwrap()
        .spec;
    let spec = ToolSpec {
        name: "connect".into(),
        ..spec
    };
    tools.add(Box::new(SignIn(spec))).unwrap();
    let mut worker = agent(
        vec![Ok(call("c1", "connect")), Ok(text("done"))],
        tools,
        HookList::new(),
    );
    let sign_in = WaitId::new("sign-in");
    let (rerun, approved) = (Signal::rerun(None), Signal::approved(Some("ada".into())));
    for signal in [&rerun, &approved] {
        let parked = ready(worker.run(&case, &CancelToken::new())).unwrap();
        assert!(matches!(parked, Outcome::Parked(_)), "{parked:?}");
        ready(worker.resolve_wait(&case.run, &sign_in, signal.clone())).unwrap();
    }
    let Outcome::Done(done) = ready(worker.run(&case, &CancelToken::new())).unwrap() else {
        panic!("the run did not end");
    };
    let late = ready(worker.resolve_wait(&case.run, &sign_in, Signal::expired()));
    assert!(
        matches!(&late, Err(ResolveError::AlreadyResolved { signal }) if signal == &approved),
        "{late:?}"
    );
    let repeat = ready(worker.resolve_wait(&case.run, &sign_in, rerun)).unwrap();
    assert_eq!(repeat, done);
}

#[test]
fn resolve_wait_hands_its_one_record_to_the_sinks() {
    let (worker, case, _) = paused("sinks");
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut worker = worker.with_sink(Kinds(seen.clone()));
    let ada = Signal::approved(Some("ada".into()));
    for _ in 0..2 {
        ready(worker.resolve_wait(&case.run, &WaitId::new("ap-1"), ada.clone())).unwrap();
    }
    assert_eq!(*seen.lock().unwrap(), [EventKind::WaitResolved]);
}

/// Claims the run at the next epoch just before the first resolution
/// appends, as a takeover worker would between the resolver's read and its
/// write.
struct ClaimFirst {
    inner: MemJournal,
    armed: std::sync::atomic::AtomicBool,
}

impl Journal for ClaimFirst {
    fn append(
        &self,
        run: &RunId,
        expected: Seq,
        epoch: Epoch,
        idem: &IdemKey,
        at: Timestamp,
        events: &[Event],
    ) -> impl Future<Output = Result<Seq, HarnessError>> + Send {
        let resolves = events.iter().any(|e| e.kind() == EventKind::WaitResolved);
        if resolves && self.armed.swap(false, Ordering::SeqCst) {
            let next = Epoch::new(epoch.as_u64() + 1);
            let claim = [Event::RunClaimed { epoch: next }];
            let key = IdemKey::new("takeover");
            ready(self.inner.append(run, expected, next, &key, at, &claim)).unwrap();
        }
        self.inner.append(run, expected, epoch, idem, at, events)
    }

    fn read(
        &self,
        run: &RunId,
        after: Seq,
    ) -> impl Future<Output = Result<Vec<Recorded>, HarnessError>> + Send {
        self.inner.read(run, after)
    }
}

#[test]
fn a_resolution_that_races_a_claim_writes_at_the_new_epoch() {
    let case = input("claimed");
    let wait = Wait::Approval {
        id: WaitId::new("ap-1"),
        call: CallId::new("c1"),
    };
    let journal = ClaimFirst {
        inner: MemJournal::new(),
        armed: Default::default(),
    };
    let mut worker = test_agent(
        journal,
        ScriptedProvider::new(vec![Ok(call("c1", "grep")), Ok(text("done"))]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_tools(grep(&Arc::new(AtomicUsize::new(0))))
    .with_hooks(await_hooks(wait));
    let parked = ready(worker.run(&case, &CancelToken::new())).unwrap();
    assert!(matches!(parked, Outcome::Parked(_)), "{parked:?}");
    worker.journal.armed.store(true, Ordering::SeqCst);

    let ada = Signal::approved(Some("ada".into()));
    let state = ready(worker.resolve_wait(&case.run, &WaitId::new("ap-1"), ada)).unwrap();
    let log = events(&worker, &case.run);
    assert_eq!(
        kinds(&log[log.len() - 2..]),
        [EventKind::RunClaimed, EventKind::WaitResolved]
    );
    assert_eq!((state.epoch, state.waits.len()), (Epoch::new(2), 0));
}

#[test]
fn a_crash_at_the_resolution_resolves_once_on_retry() {
    let ada = Signal::approved(Some("ada".into()));
    let clean = {
        let (mut worker, case, _) = paused("resolve-sweep");
        ready(worker.signal(
            &case.run,
            &WaitId::new("ap-1"),
            ada.clone(),
            &CancelToken::new(),
        ))
        .unwrap()
    };
    for lands in [false, true] {
        let case = input("resolve-sweep");
        let hits = Arc::new(AtomicUsize::new(0));
        let wait = Wait::Approval {
            id: WaitId::new("ap-1"),
            call: CallId::new("c1"),
        };
        let mut worker = test_agent(
            Crash::new(),
            ScriptedProvider::new(vec![Ok(call("c1", "grep")), Ok(text("done"))]),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(grep(&hits))
        .with_hooks(await_hooks(wait));
        let parked = ready(worker.run(&case, &CancelToken::new())).unwrap();
        assert!(matches!(parked, Outcome::Parked(_)), "{parked:?}");

        worker.journal.arm(0, lands);
        let crashed = ready(worker.resolve_wait(&case.run, &WaitId::new("ap-1"), ada.clone()));
        assert!(
            matches!(
                crashed,
                Err(ResolveError::Harness(HarnessError::Unavailable(_)))
            ),
            "lands={lands}: {crashed:?}"
        );
        worker.journal.disarm();
        let state = ready(worker.signal(
            &case.run,
            &WaitId::new("ap-1"),
            ada.clone(),
            &CancelToken::new(),
        ))
        .unwrap();
        let log = events(&worker, &case.run);
        assert_eq!(resolutions(&log), 1, "lands={lands}");
        assert_eq!(
            (state.state, &state.history, hits.load(Ordering::SeqCst)),
            (clean.state, &clean.history, 1),
            "lands={lands}"
        );
    }
}
