//! Waits a tool opens while it runs: a connector call that needs a sign-in
//! parks the run, and the person's answer reruns or settles the call.

use serde_json::Value;

use super::stop::Crash;
use super::*;
use crate::{ResolvedWait, Tag, ToolTexts};

/// Box-host's connector call in small. It asks for a sign-in until the
/// person has signed in `needs` times, under a new id each run. It records
/// what each run saw.
struct Connect {
    spec: ToolSpec,
    needs: usize,
    seen: Mutex<Vec<Seen>>,
}

#[derive(Clone, Debug, PartialEq)]
struct Seen {
    call: CallId,
    key: IdemKey,
    resolved: Vec<ResolvedWait>,
}

impl Connect {
    fn seen(&self, call: &str) -> Vec<Seen> {
        let seen = self.seen.lock().unwrap();
        seen.iter()
            .filter(|s| s.call.as_str() == call)
            .cloned()
            .collect()
    }

    fn hits(&self) -> usize {
        self.seen.lock().unwrap().len()
    }
}

impl Tool for Arc<Connect> {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(&'a self, ctx: ToolCtx<'a>, _: &'a Value) -> ToolFuture<'a> {
        self.seen.lock().unwrap().push(Seen {
            call: ctx.call.id.clone(),
            key: ctx.key.clone(),
            resolved: ctx.resolved.to_vec(),
        });
        let signed_in = ctx
            .resolved
            .iter()
            .filter(|r| matches!(r.wait, Wait::Connector { .. }))
            .count();
        Box::pin(std::future::ready(if signed_in < self.needs {
            Err(ToolError::Await {
                wait: Wait::Connector {
                    id: WaitId::new(format!("sign-in:{}", ctx.key)),
                    call: ctx.call.id.clone(),
                },
                tags: card(),
            })
        } else {
            Ok("synced".into())
        }))
    }
}

/// The calls the run waits on, in the order their waits opened.
fn waiting_on(state: &RunState) -> Vec<&str> {
    state
        .waits
        .iter()
        .filter_map(|w| w.call().map(CallId::as_str))
        .collect()
}

/// The open wait that holds `call`.
fn wait_of(state: &RunState, call: &str) -> Wait {
    let held = |w: &&Wait| w.call().is_some_and(|c| c.as_str() == call);
    state
        .waits
        .iter()
        .find(held)
        .cloned()
        .expect("no open wait")
}

/// What box-host's connector card shows.
fn card() -> Vec<Tag> {
    [
        ("connector_id", "github"),
        ("title", "GitHub"),
        ("auth", "oauth2"),
        ("context", "ctx-1"),
    ]
    .map(|(key, value)| Tag {
        key: key.into(),
        value: value.into(),
    })
    .to_vec()
}

fn spec(name: &str, effect: Effect) -> ToolSpec {
    ToolSpec {
        name: name.into(),
        description: format!("{name} tool"),
        parameters: None,
        risk: Risk::Write,
        effect,
        reveal: crate::RevealPaths::default(),
        untrusted: false,
    }
}

fn connect(effect: Effect, needs: usize) -> Arc<Connect> {
    Arc::new(Connect {
        spec: spec("connect", effect),
        needs,
        seen: Mutex::default(),
    })
}

/// A tool that answers `reply` and counts its runs.
struct Plain {
    spec: ToolSpec,
    reply: &'static str,
    hits: AtomicUsize,
}

impl Tool for Arc<Plain> {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(&'a self, _: ToolCtx<'a>, _: &'a Value) -> ToolFuture<'a> {
        self.hits.fetch_add(1, Ordering::SeqCst);
        Box::pin(std::future::ready(Ok(self.reply.into())))
    }
}

fn plain(name: &str, effect: Effect, reply: &'static str) -> Arc<Plain> {
    Arc::new(Plain {
        spec: spec(name, effect),
        reply,
        hits: AtomicUsize::new(0),
    })
}

fn hits(tool: &Plain) -> usize {
    tool.hits.load(Ordering::SeqCst)
}

fn tools(connect: &Arc<Connect>, others: &[&Arc<Plain>]) -> ToolRegistry {
    let mut tools = ToolRegistry::new();
    tools.add(Box::new(connect.clone())).unwrap();
    for tool in others {
        tools.add(Box::new((*tool).clone())).unwrap();
    }
    tools
}

fn batch(calls: &[(&str, &str)]) -> Response {
    let mut reply = call("unused", "unused");
    reply.tool_calls = calls
        .iter()
        .map(|(id, name)| ToolCall {
            id: CallId::new(*id),
            name: (*name).into(),
            arguments: serde_json::json!({}),
            invalid: None,
        })
        .collect();
    reply
}

fn log_of<J: Journal, G>(
    worker: &Agent<J, ScriptedProvider, Manual, NoopWaker, G>,
    run: &RunId,
) -> Vec<Recorded> {
    ready(worker.journal.read(run, Seq::new(0))).unwrap()
}

fn kinds(log: &[Recorded]) -> Vec<EventKind> {
    log.iter().map(|rec| rec.event.kind()).collect()
}

/// The kinds of the records about call `id` and of every wait resolution.
fn story(log: &[Recorded], id: &str) -> Vec<EventKind> {
    let about = |rec: &&Recorded| match &rec.event {
        Event::ToolGated { call, .. }
        | Event::ToolStarted { call, .. }
        | Event::ToolDone { call, .. }
        | Event::ToolLost { call, .. }
        | Event::ToolAwaited { call, .. } => call.as_str() == id,
        Event::WaitResolved { .. } => true,
        _ => false,
    };
    kinds(&log.iter().filter(about).cloned().collect::<Vec<_>>())
}

fn count(log: &[Recorded], keep: impl Fn(&Event) -> bool) -> usize {
    log.iter().filter(|rec| keep(&rec.event)).count()
}

fn awaited(log: &[Recorded], id: &str) -> usize {
    count(
        log,
        |e| matches!(e, Event::ToolAwaited { call, .. } if call.as_str() == id),
    )
}

fn resolutions(log: &[Recorded]) -> usize {
    count(log, |e| matches!(e, Event::WaitResolved { .. }))
}

fn started_keys(log: &[Recorded], id: &str) -> Vec<IdemKey> {
    log.iter()
        .filter_map(|rec| match &rec.event {
            Event::ToolStarted { call, key, .. } if call.as_str() == id => Some(key.clone()),
            _ => None,
        })
        .collect()
}

/// What the model reads for each call, in history order.
fn replies_of(history: &[Message]) -> Vec<(String, String)> {
    history
        .iter()
        .filter(|m| m.role == Role::Tool)
        .map(|m| {
            let id = m.tool_call_id.as_ref().map(CallId::to_string);
            (id.unwrap_or_default(), m.content.clone())
        })
        .collect()
}

fn read(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    let owned = pairs.iter().map(|(id, t)| (id.to_string(), t.to_string()));
    owned.collect()
}

fn parked<J: Journal>(worker: &mut TestAgent<J>, case: &Input) -> RunState {
    match ready(worker.run(case, &CancelToken::new())).unwrap() {
        Outcome::Parked(state) => state,
        other => panic!("run did not park: {other:?}"),
    }
}

fn ada() -> Option<String> {
    Some("ada".into())
}

#[test]
fn a_tool_asks_for_a_sign_in_and_runs_again_once_the_person_signs_in() {
    let case = input("sign-in");
    let connect = connect(Effect::Idempotent, 1);
    let replies = vec![Ok(call("c1", "connect")), Ok(text("synced it"))];
    let mut worker = agent(replies, tools(&connect, &[]), HookList::new());

    let state = parked(&mut worker, &case);
    assert_eq!(waiting_on(&state), ["c1"]);
    let wait = state.waits[0].clone();
    assert_eq!(state.calls[0].tags, card());
    let log = log_of(&worker, &case.run);
    assert_eq!(
        log.last().map(|rec| &rec.event),
        Some(&Event::ToolAwaited {
            call: CallId::new("c1"),
            wait: wait.clone(),
            tags: card(),
        })
    );

    let state = ready(worker.signal(
        &case.run,
        wait.id(),
        Signal::rerun(ada()),
        &CancelToken::new(),
    ))
    .unwrap();
    let log = log_of(&worker, &case.run);
    use EventKind as K;
    assert_eq!(
        story(&log, "c1"),
        [
            K::ToolGated,
            K::ToolStarted,
            K::ToolAwaited,
            K::WaitResolved,
            K::ToolGated,
            K::ToolStarted,
            K::ToolDone,
        ]
    );
    let keys = started_keys(&log, "c1");
    assert_ne!(keys[0], keys[1]);
    let seen = connect.seen("c1");
    assert_eq!(seen.iter().map(|s| s.key.clone()).collect::<Vec<_>>(), keys);
    let held = ResolvedWait {
        wait,
        signal: Signal::rerun(ada()),
    };
    assert_eq!(
        (&seen[0].resolved, &seen[1].resolved),
        (&vec![], &vec![held])
    );

    let sent = worker.model.requests();
    assert_eq!(replies_of(&sent[1].messages), read(&[("c1", "synced")]));
    assert_eq!(sent_requests(&log, &case.run), sent);
    assert_eq!(
        (state.state, answer(&state).as_deref()),
        (State::Done, Some("synced it"))
    );
    assert_eq!(fold(&case.run, &log).unwrap(), state);
}

#[test]
fn a_worker_that_dies_after_the_wait_resumes_into_the_same_wait() {
    let case = input("sign-in-resume");
    let connect = connect(Effect::Idempotent, 1);
    let replies = vec![Ok(call("c1", "connect")), Ok(text("synced it"))];
    let mut worker = agent(replies, tools(&connect, &[]), HookList::new());
    let first = parked(&mut worker, &case);
    let before = log_of(&worker, &case.run).len();
    for _ in 0..2 {
        assert_eq!(parked(&mut worker, &case).waits, first.waits);
    }
    assert_eq!(log_of(&worker, &case.run).len(), before);
    assert_eq!(connect.hits(), 1);
    let done = ready(worker.signal(
        &case.run,
        first.waits[0].id(),
        Signal::rerun(None),
        &CancelToken::new(),
    ))
    .unwrap();
    let log = log_of(&worker, &case.run);
    assert_eq!((awaited(&log, "c1"), resolutions(&log)), (1, 1));
    assert_eq!((done.state, connect.hits()), (State::Done, 2));

    // The append of the wait is lost: the call is lost, runs again, and
    // opens one wait.
    let case = input("sign-in-lost");
    let connect = self::connect(Effect::Idempotent, 1);
    let replies = vec![Ok(call("c1", "connect")), Ok(text("synced it"))];
    let mut clean = agent(replies.clone(), tools(&connect, &[]), HookList::new());
    parked(&mut clean, &case);
    let cut = log_of(&clean, &case.run)
        .iter()
        .position(|rec| rec.event.kind() == EventKind::ToolAwaited)
        .unwrap();
    let connect = self::connect(Effect::Idempotent, 1);
    let mut worker = Agent::new(
        Crash::new(),
        ScriptedProvider::new(replies),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_tools(tools(&connect, &[]))
    .with_hooks(allow_hooks());
    worker.journal.arm(cut, false);
    assert!(ready(worker.run(&case, &CancelToken::new())).is_err());
    worker.journal.disarm();
    worker.model = ScriptedProvider::new(vec![Ok(text("synced it"))]);
    let state = parked(&mut worker, &case);
    let log = log_of(&worker, &case.run);
    assert_eq!(waiting_on(&state), ["c1"]);
    assert_eq!(
        (
            count(&log, |e| e.kind() == EventKind::ToolLost),
            awaited(&log, "c1")
        ),
        (1, 1)
    );
    assert_eq!(connect.hits(), 2);
}

/// Box-host's pin: a rejected approval stops the turn, a dismissed sign-in
/// does not, and each reads the host's text.
fn host(run: &str) -> Input {
    let mut case = input(run);
    case.pin.stop_on_reject = true;
    case.pin.texts = Box::new(ToolTexts {
        denied: Some("{reason}".into()),
        dismissed: Some("the person dismissed the connector".into()),
        ..ToolTexts::default()
    });
    case
}

#[test]
fn a_dismissed_or_expired_sign_in_settles_the_call_and_the_run_goes_on() {
    let cases = [
        (
            Signal::rejected("closed the card", ada()),
            "the person dismissed the connector",
        ),
        (Signal::expired(), "expired"),
    ];
    for (signal, reads) in cases {
        let case = host("dismiss");
        let connect = connect(Effect::Idempotent, 1);
        let replies = vec![Ok(call("c1", "connect")), Ok(text("after"))];
        let mut worker = agent(replies, tools(&connect, &[]), HookList::new());
        let wait = parked(&mut worker, &case).waits[0].clone();
        let state =
            ready(worker.signal(&case.run, wait.id(), signal, &CancelToken::new())).unwrap();
        assert_eq!(
            (state.state, state.stop, answer(&state).as_deref()),
            (State::Done, Some(StopReason::Completed), Some("after")),
            "{reads}"
        );
        let sent = worker.model.requests();
        assert_eq!(replies_of(&sent[1].messages), read(&[("c1", reads)]));
        assert_eq!(connect.hits(), 1, "{reads}");
    }
}

#[test]
fn allowed_siblings_wait_for_the_sign_in_and_run_however_it_resolves() {
    let cases = [
        (Signal::rerun(None), "synced"),
        (Signal::rejected("no", None), "denied: no"),
    ];
    for (signal, reads) in cases {
        let case = input("siblings");
        let connect = connect(Effect::Idempotent, 1);
        let send = plain("send", Effect::Once, "sent");
        let replies = vec![
            Ok(batch(&[("c1", "connect"), ("c2", "send")])),
            Ok(text("after")),
        ];
        let mut worker = agent(replies, tools(&connect, &[&send]), HookList::new());
        let wait = parked(&mut worker, &case).waits[0].clone();
        assert_eq!(hits(&send), 0, "{reads}");
        assert_eq!(
            story(&log_of(&worker, &case.run), "c2"),
            [EventKind::ToolGated]
        );
        let state =
            ready(worker.signal(&case.run, wait.id(), signal, &CancelToken::new())).unwrap();
        assert_eq!(hits(&send), 1, "{reads}");
        assert_eq!(
            replies_of(&state.history),
            read(&[("c1", reads), ("c2", "sent")])
        );
        assert_eq!(answer(&state).as_deref(), Some("after"));
    }

    // A read that finished beside the waiting one keeps its result.
    let case = input("read-siblings");
    let connect = connect(Effect::Read, 1);
    let lookup = plain("lookup", Effect::Read, "found");
    let replies = vec![
        Ok(batch(&[("c1", "lookup"), ("c2", "connect")])),
        Ok(text("after")),
    ];
    let mut worker = agent(replies, tools(&connect, &[&lookup]), HookList::new());
    let state = parked(&mut worker, &case);
    assert_eq!(waiting_on(&state), ["c2"]);
    let state = ready(worker.signal(
        &case.run,
        state.waits[0].id(),
        Signal::rerun(None),
        &CancelToken::new(),
    ))
    .unwrap();
    assert_eq!((hits(&lookup), connect.hits()), (1, 2));
    assert_eq!(
        replies_of(&state.history),
        read(&[("c1", "found"), ("c2", "synced")])
    );
}

/// Asks a person before `connect`, once per call, as box-host mints
/// approvals.
struct Approve;

impl Hooks for Approve {
    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        call: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        hook_ready((call.name == "connect").then(|| {
            Gate::await_wait(Wait::Approval {
                id: WaitId::new(format!("ap-{}", call.id)),
                call: call.id.clone(),
            })
        }))
    }
}

#[test]
fn an_approved_call_that_needs_a_sign_in_runs_after_it_without_a_second_approval() {
    let case = host("approve-then-sign-in");
    let connect = connect(Effect::Once, 1);
    let mut hooks = HookList::new();
    hooks.push("approve", Approve);
    let replies = vec![Ok(call("c1", "connect")), Ok(text("after"))];
    let mut worker = agent(replies, tools(&connect, &[]), hooks);
    let approval = Wait::Approval {
        id: WaitId::new("ap-c1"),
        call: CallId::new("c1"),
    };
    assert_eq!(
        parked(&mut worker, &case).waits,
        std::slice::from_ref(&approval)
    );
    let state = ready(worker.signal(
        &case.run,
        approval.id(),
        Signal::approved(ada()),
        &CancelToken::new(),
    ))
    .unwrap();
    assert_eq!(waiting_on(&state), ["c1"]);
    let sign_in = state.waits[0].clone();
    let state = ready(worker.signal(
        &case.run,
        sign_in.id(),
        Signal::rerun(ada()),
        &CancelToken::new(),
    ))
    .unwrap();
    assert_eq!(
        (state.state, answer(&state).as_deref()),
        (State::Done, Some("after"))
    );
    let seen = connect.seen("c1");
    assert_eq!(seen.len(), 2);
    assert_eq!(
        seen[1].resolved,
        [
            ResolvedWait {
                wait: approval,
                signal: Signal::approved(ada()),
            },
            ResolvedWait {
                wait: sign_in,
                signal: Signal::rerun(ada()),
            },
        ]
    );
    let log = log_of(&worker, &case.run);
    let asked = count(&log, |e| {
        matches!(
            e,
            Event::ToolGated {
                decision: Decision::Await { .. },
                ..
            }
        )
    });
    assert_eq!((asked, resolutions(&log)), (1, 2));
}

#[test]
fn a_rerun_may_ask_for_a_sign_in_again() {
    let case = input("sign-in-twice");
    let connect = connect(Effect::Idempotent, 2);
    let replies = vec![Ok(call("c1", "connect")), Ok(text("synced it"))];
    let mut worker = agent(replies, tools(&connect, &[]), HookList::new());
    let first = parked(&mut worker, &case).waits[0].clone();
    let again = ready(worker.signal(
        &case.run,
        first.id(),
        Signal::rerun(None),
        &CancelToken::new(),
    ))
    .unwrap();
    assert_eq!(
        (again.state, waiting_on(&again)),
        (State::Suspended, vec!["c1"])
    );
    let second = again.waits[0].clone();
    assert_ne!(second.id(), first.id());

    // A late repeat of the first answer leaves the second sign-in open.
    let late = ready(worker.resolve_wait(&case.run, first.id(), Signal::rerun(None)));
    assert_eq!(late.unwrap(), again);

    let done = ready(worker.signal(
        &case.run,
        second.id(),
        Signal::rerun(None),
        &CancelToken::new(),
    ))
    .unwrap();
    assert_eq!(
        (done.state, answer(&done).as_deref()),
        (State::Done, Some("synced it"))
    );
    let log = log_of(&worker, &case.run);
    assert_eq!((awaited(&log, "c1"), resolutions(&log)), (2, 2));
    let keys = started_keys(&log, "c1");
    assert_eq!(keys.len(), 3);
    assert!(keys[0] != keys[1] && keys[1] != keys[2] && keys[0] != keys[2]);
    assert_eq!(connect.seen("c1")[2].resolved.len(), 2);

    let records = log.len();
    let repeat = ready(worker.resolve_wait(&case.run, second.id(), Signal::rerun(None)));
    assert_eq!(repeat.unwrap(), done);
    let other = ready(worker.resolve_wait(&case.run, second.id(), Signal::expired()));
    assert!(
        matches!(&other, Err(ResolveError::AlreadyResolved { signal }) if signal == &Signal::rerun(None)),
        "{other:?}"
    );
    assert_eq!(log_of(&worker, &case.run).len(), records);
}

/// Before the first append that resolves a wait, writes `rival` at the same
/// epoch, as a second host would between the resolver's read and its write.
struct Rival {
    inner: MemJournal,
    rival: Mutex<Vec<Event>>,
}

impl Journal for Rival {
    fn append(
        &self,
        run: &RunId,
        expected: Seq,
        epoch: Epoch,
        idem: &IdemKey,
        at: Timestamp,
        events: &[Event],
    ) -> impl Future<Output = Result<Seq, HarnessError>> + Send {
        let resolves = events
            .iter()
            .any(|e| matches!(e, Event::WaitResolved { .. }));
        let rival = std::mem::take(&mut *self.rival.lock().unwrap());
        if resolves && !rival.is_empty() {
            let end = ready(self.inner.read(run, Seq::new(0))).unwrap().len();
            let key = IdemKey::new("rival");
            ready(
                self.inner
                    .append(run, Seq::new(end as u64), epoch, &key, at, &rival),
            )
            .unwrap();
        } else if !rival.is_empty() {
            *self.rival.lock().unwrap() = rival;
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
fn a_resolution_that_loses_a_race_reads_what_won() {
    let rival = |wait: &Wait, won: Option<Signal>| match won {
        Some(signal) => vec![
            Event::ChildSteered {
                child: RunId::new("kid"),
                message: "hurry".into(),
            },
            Event::WaitResolved {
                wait: wait.id().clone(),
                signal,
            },
        ],
        None => vec![Event::RunStopping {
            reason: StopReason::Cancelled,
            hook: None,
            detail: None,
        }],
    };
    let rejected = Signal::rejected("no", None);
    let cases = [
        (Some(Signal::rerun(None)), None),
        (Some(rejected.clone()), Some(Some(rejected))),
        (None, Some(None)),
    ];
    for (won, want) in cases {
        let case = input("race");
        let connect = connect(Effect::Idempotent, 1);
        let mut worker = Agent::new(
            Rival {
                inner: MemJournal::new(),
                rival: Mutex::default(),
            },
            ScriptedProvider::new(vec![Ok(call("c1", "connect"))]),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(tools(&connect, &[]))
        .with_hooks(allow_hooks());
        let wait = parked(&mut worker, &case).waits[0].clone();
        *worker.journal.rival.lock().unwrap() = rival(&wait, won);
        let got = ready(worker.resolve_wait(&case.run, wait.id(), Signal::rerun(None)));
        let log = log_of(&worker, &case.run);
        match want {
            None => assert_eq!(got.unwrap(), fold(&case.run, &log).unwrap()),
            Some(Some(signal)) => assert!(
                matches!(&got, Err(ResolveError::AlreadyResolved { signal: latest }) if latest == &signal),
                "{got:?}"
            ),
            Some(None) => assert!(matches!(got, Err(ResolveError::NoSuchWait)), "{got:?}"),
        }
        assert!(resolutions(&log) <= 1);
    }
}

type Sweeper = TestAgent<Crash>;

fn sweep_replies() -> Vec<Result<Response, ModelError>> {
    vec![
        Ok(batch(&[("c1", "connect"), ("c2", "send")])),
        Ok(batch(&[("c3", "connect")])),
        Ok(text("done")),
    ]
}

/// The person signs in for `c1` each time it asks and dismisses `c3`. The
/// host answers a lost `send` with what it would have returned. Every park
/// holds one wait.
fn to_the_end(worker: &mut Sweeper, case: &Input) -> Result<RunState, HarnessError> {
    let mut state = match ready(worker.run(case, &CancelToken::new()))? {
        Outcome::Done(state) | Outcome::Parked(state) => state,
        Outcome::Budget(state) => panic!("step budget at {:?}", state.state),
    };
    for _ in 0..8 {
        if state.state != State::Suspended {
            return Ok(state);
        }
        assert_eq!(state.waits.len(), 1, "{:?}", state.waits);
        let wait = state.waits[0].clone();
        let signal = match &wait {
            Wait::Connector { call, .. } if call.as_str() == "c3" => {
                Signal::rejected("closed the card", ada())
            }
            Wait::Connector { .. } => Signal::rerun(ada()),
            Wait::UnknownOutcome { .. } => Signal::value("sent", None),
            other => panic!("unexpected wait {other:?}"),
        };
        state = ready(worker.signal(&case.run, wait.id(), signal, &CancelToken::new()))
            .map_err(harness)?;
    }
    panic!("the run never ended: {:?}", state.waits)
}

#[test]
fn a_crash_at_any_write_around_a_sign_in_ends_the_same() {
    let case = host("sign-in-sweep");
    let send = plain("send", Effect::Once, "sent");
    let sweeper = |connect: &Arc<Connect>, send: &Arc<Plain>| -> Sweeper {
        Agent::new(
            Crash::new(),
            ScriptedProvider::new(sweep_replies()),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(tools(connect, &[send]))
        .with_hooks(allow_hooks())
    };
    let mut clean = sweeper(&connect(Effect::Idempotent, 2), &send);
    let want = to_the_end(&mut clean, &case).unwrap();
    let want_log = log_of(&clean, &case.run);
    let writes = clean.journal.appends.load(Ordering::SeqCst);
    assert_eq!(writes, want_log.len(), "one record per write");
    assert_eq!(sent_requests(&want_log, &case.run), clean.model.requests());
    assert_eq!(
        replies_of(&want.history),
        read(&[
            ("c1", "synced"),
            ("c2", "sent"),
            ("c3", "the person dismissed the connector"),
        ])
    );
    assert_eq!(answer(&want).as_deref(), Some("done"));
    let signed = |log: &[Recorded]| {
        count(
            log,
            |e| matches!(e, Event::WaitResolved { wait, .. } if wait.as_str().starts_with("sign-in:")),
        )
    };
    let tally = |log: &[Recorded]| (awaited(log, "c1"), awaited(log, "c3"), signed(log));
    assert_eq!(tally(&want_log), (2, 1, 3));

    let lost = |log: &[Recorded], id: &str| {
        count(
            log,
            |e| matches!(e, Event::ToolLost { call, .. } if call.as_str() == id),
        )
    };
    let (mut lost_connect, mut lost_send) = (0, 0);
    for k in 0..writes {
        for lands in [false, true] {
            let at = format!("k={k} lands={lands}");
            let send = plain("send", Effect::Once, "sent");
            let mut worker = sweeper(&connect(Effect::Idempotent, 2), &send);
            worker.journal.arm(k, lands);
            let crashed = to_the_end(&mut worker, &case);
            assert!(
                matches!(crashed, Err(HarnessError::Unavailable(_))),
                "{at}: {crashed:?}"
            );
            let mut sent = worker.model.requests();
            worker.journal.disarm();
            let log = log_of(&worker, &case.run);
            worker.model = ScriptedProvider::new(sweep_replies()[model_skip(&log)..].to_vec());
            let state = to_the_end(&mut worker, &case).expect("the rerun ends the run");
            sent.extend(worker.model.requests());

            let log = log_of(&worker, &case.run);
            let unsent = (lands && matches!(want_log[k].event, Event::ModelStarted { .. }))
                .then(|| want_log[k].seq);
            let rebuilt: Vec<Request> = crate::requests(&case.run, &log)
                .unwrap()
                .into_iter()
                .filter(|(seq, _)| Some(*seq) != unsent)
                .map(|(_, request)| request)
                .collect();
            assert_eq!(rebuilt, sent, "{at}");
            // The dismissed call says so when a crash lost a run of it.
            let mut history = want.history.clone();
            if lost(&log, "c3") > 0 {
                let id = Some(CallId::new("c3"));
                let c3 = history.iter_mut().find(|m| m.tool_call_id == id).unwrap();
                c3.content += "\nan earlier run of this call may have taken effect";
            }
            assert_eq!(
                (state.state, state.stop, &state.history),
                (want.state, want.stop, &history),
                "{at}"
            );
            assert_eq!(tally(&log), tally(&want_log), "{at}");
            assert!(hits(&send) <= 1, "{at}");
            lost_connect += lost(&log, "c1") + lost(&log, "c3");
            lost_send += lost(&log, "c2");

            let records = log.len();
            let Outcome::Done(end) = ready(worker.run(&case, &CancelToken::new())).unwrap() else {
                panic!("{at}: a rerun after the end did not end");
            };
            assert_eq!(end, state, "{at}");
            assert_eq!(log_of(&worker, &case.run).len(), records, "{at}");
        }
    }
    assert_eq!(
        (lost_connect, lost_send),
        (8, 2),
        "two cuts lose each of the four connector runs and the one send"
    );
}

/// A read that asks a person from inside the tool, then answers "asked".
struct Ask(ToolSpec);

impl Tool for Ask {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn call<'a>(&'a self, ctx: ToolCtx<'a>, _: &'a Value) -> ToolFuture<'a> {
        Box::pin(std::future::ready(if ctx.resolved.is_empty() {
            Err(ToolError::Await {
                wait: Wait::Approval {
                    id: WaitId::new(format!("ask:{}", ctx.key)),
                    call: ctx.call.id.clone(),
                },
                tags: Vec::new(),
            })
        } else {
            Ok("asked".into())
        }))
    }
}

type Answer = (&'static str, Signal, StopReason, Vec<(String, String)>);

/// The second call of a read batch `[c1 connect, c2 <tool>]` in which both
/// calls wait, how the person answers c2 after signing in for c1, how the
/// run ends and what the model reads. A rejected approval stops the turn.
fn second_answers() -> [Answer; 2] {
    [
        (
            "connect",
            Signal::rerun(None),
            StopReason::Completed,
            read(&[("c1", "synced"), ("c2", "synced")]),
        ),
        (
            "ask",
            Signal::rejected("no", None),
            StopReason::Denied,
            read(&[("c1", "skipped"), ("c2", "denied: no")]),
        ),
    ]
}

fn two_waits(tool: &str) -> Vec<Result<Response, ModelError>> {
    vec![
        Ok(batch(&[("c1", "connect"), ("c2", tool)])),
        Ok(text("after")),
    ]
}

fn with_ask(mut tools: ToolRegistry) -> ToolRegistry {
    tools.add(Box::new(Ask(spec("ask", Effect::Read)))).unwrap();
    tools
}

#[test]
fn a_second_wait_resolves_while_the_first_call_waits_to_run_again() {
    for (tool, signal, stop, reads) in second_answers() {
        let case = host("two-waits");
        let connect = connect(Effect::Read, 1);
        let tools = with_ask(tools(&connect, &[]));
        let mut worker = agent(two_waits(tool), tools, HookList::new());
        let parked = parked(&mut worker, &case);
        assert_eq!(waiting_on(&parked), ["c1", "c2"]);
        let (c1, c2) = (wait_of(&parked, "c1"), wait_of(&parked, "c2"));
        let first = ready(worker.resolve_wait(&case.run, c1.id(), Signal::rerun(None))).unwrap();
        assert_eq!((first.state, waiting_on(&first)), (State::Gate, vec!["c2"]));

        let second = ready(worker.resolve_wait(&case.run, c2.id(), signal));
        assert!(second.is_ok(), "{tool}: {second:?}");
        let Outcome::Done(end) = ready(worker.run(&case, &CancelToken::new())).unwrap() else {
            panic!("{tool}: the run did not end");
        };
        assert_eq!((end.stop, replies_of(&end.history)), (Some(stop), reads));
        let log = log_of(&worker, &case.run);
        assert_eq!(sent_requests(&log, &case.run), worker.model.requests());
    }
}

/// Runs `then` once, as the gate rules on c1 again after its sign-in.
struct Regating(Mutex<Option<Box<dyn FnOnce() + Send>>>);

impl Hooks for Regating {
    fn before_tool<'a>(
        &'a self,
        state: &'a RunState,
        call: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        let signed_in = state
            .calls
            .iter()
            .any(|c| c.call.id == call.id && !c.resolved.is_empty());
        if call.id.as_str() == "c1"
            && signed_in
            && let Some(then) = self.0.lock().unwrap().take()
        {
            then();
        }
        hook_ready(None)
    }
}

#[test]
fn a_second_wait_resolves_while_the_gate_rules_on_the_first_call_again() {
    for (tool, signal, stop, reads) in second_answers() {
        let case = host("two-waits-regate");
        let journal = Arc::new(MemJournal::new());
        let worker = |replies| {
            Agent::new(
                Shared(journal.clone()),
                ScriptedProvider::new(replies),
                Manual(Mutex::new(Timestamp::new(0))),
            )
        };
        let mut person = worker(Vec::new());
        let seen = Arc::new(Mutex::new(None));
        let (run, got) = (case.run.clone(), seen.clone());
        let regating = Regating(Mutex::new(Some(Box::new(move || {
            let state = ready(person.load(&run)).unwrap();
            let c2 = wait_of(&state, "c2");
            let resolved = ready(person.resolve_wait(&run, c2.id(), signal));
            let resolved = resolved.map(|s| s.state).map_err(|e| e.to_string());
            *got.lock().unwrap() = Some((state.state, resolved));
        }))));
        let mut hooks = HookList::new();
        hooks.push("regating", regating);
        hooks.push_fallback("allow_all", AllowAll);
        let connect = connect(Effect::Read, 1);
        let mut driver = worker(two_waits(tool))
            .with_tools(with_ask(tools(&connect, &[])))
            .with_hooks(hooks);

        let parked = parked(&mut driver, &case);
        let c1 = wait_of(&parked, "c1");
        let end =
            ready(driver.signal(&case.run, c1.id(), Signal::rerun(None), &CancelToken::new()))
                .unwrap();
        let after = match stop {
            StopReason::Completed => State::Gate,
            _ => State::Closing,
        };
        assert_eq!(
            seen.lock().unwrap().take(),
            Some((State::Gate, Ok(after))),
            "{tool}"
        );
        assert_eq!((end.stop, replies_of(&end.history)), (Some(stop), reads));
        let log = log_of(&driver, &case.run);
        assert_eq!(sent_requests(&log, &case.run), driver.model.requests());
    }
}
