//! Background children around a crash, a cancel, a race or a repeated steer:
//! the parent names each child, hears each end, and pays for each once.

use std::sync::atomic::AtomicBool;
use std::task::Poll;

use super::ownership::{Holds, at, poll_once, timer};
use super::stop::held;
use super::*;
use crate::{ChildPin, LineageReader, unfinished_children};

fn worker<J: Journal>(journal: J, replies: Vec<Result<Response, ModelError>>) -> TestAgent<J> {
    let mut tools = ToolRegistry::new();
    tools.add(Box::new(Ping)).unwrap();
    test_agent(journal, ScriptedProvider::new(replies), at(0)).with_tools(tools)
}

fn log_of(journal: &impl Journal, run: &RunId) -> Vec<Recorded> {
    ready(journal.read(run, Seq::new(0))).unwrap()
}

fn state_of(journal: &impl Journal, run: &RunId) -> RunState {
    fold(run, &log_of(journal, run)).unwrap()
}

fn sweep(journal: &impl Journal, inner: &MemJournal) -> Vec<RunId> {
    ready(unfinished_children(journal, &inner.run_ids())).unwrap()
}

fn crash_on(target: &RunId) -> CrashOn {
    CrashOn {
        inner: MemJournal::new(),
        target: target.clone(),
        left: Mutex::new(None),
    }
}

fn spent(mut reply: Response, input: u64) -> Response {
    reply.usage.input = input;
    reply
}

#[test]
fn a_child_that_ran_before_its_parent_recovered_is_still_recorded() {
    const THROUGH_CHILD_RUN_STARTED: usize = 8;
    let replies = vec![
        Ok(spawn_call("c1", "look")),
        Ok(text("child-done")),
        Ok(text("parent-done")),
    ];
    let mut worker = worker(CrashJournal::after(THROUGH_CHILD_RUN_STARTED), replies);
    let (input, token) = (input_background("crashed"), CancelToken::new());
    assert!(ready(worker.run(&input, &token)).is_err());
    worker.journal.clear();
    let child = child_of(&input.run);
    let swept = sweep(&worker.journal, &worker.journal.inner);
    assert_eq!(swept, std::slice::from_ref(&child));
    ready(worker.run_child(&child, &token)).unwrap();

    let end = ready(worker.run(&input, &token));
    assert!(
        matches!(&end, Ok(Outcome::Done(s)) if s.children.contains_key(&child)),
        "{end:?}"
    );
    let starts = count_kind(&log_of(&worker.journal, &child), EventKind::RunStarted);
    assert_eq!(starts, 1);
}

/// Another worker makes the same start just before the first append to an
/// empty child journal, and claims the child when `claims`.
struct StartRace {
    inner: MemJournal,
    claims: bool,
}

impl Journal for StartRace {
    async fn append(
        &self,
        run: &RunId,
        expected: Seq,
        epoch: Epoch,
        idem: &IdemKey,
        at: Timestamp,
        events: &[Event],
    ) -> Result<Seq, HarnessError> {
        if self.inner.read(run, Seq::new(0)).await?.is_empty() {
            let end = self
                .inner
                .append(run, expected, epoch, &IdemKey::new("other"), at, events)
                .await?;
            if self.claims {
                let epoch = Epoch::new(1);
                let claim = [Event::RunClaimed { epoch }];
                let key = IdemKey::new("claim");
                self.inner.append(run, end, epoch, &key, at, &claim).await?;
            }
        }
        self.inner
            .append(run, expected, epoch, idem, at, events)
            .await
    }

    async fn read(&self, run: &RunId, after: Seq) -> Result<Vec<Recorded>, HarnessError> {
        self.inner.read(run, after).await
    }
}

#[test]
fn a_start_that_loses_its_race_to_the_same_start_returns_that_child() {
    for claims in [false, true] {
        let journal = StartRace {
            inner: MemJournal::new(),
            claims,
        };
        let child_pin = ChildPin {
            pin: pin(),
            tainted: false,
        };
        let task = ChildTask {
            prompt: "look".into(),
        };
        let parent = RunId::new("raced");
        let started = ready(start_child(
            &journal,
            &parent,
            &CallId::new("c1"),
            1,
            &task,
            &child_pin,
            Timestamp::new(0),
        ));
        assert_eq!(
            started.map(|s| s.child).map_err(|err| err.to_string()),
            Ok(child_of(&parent)),
            "claims {claims}"
        );
    }
}

#[test]
fn a_child_whose_last_report_was_lost_is_swept_until_its_parent_has_it() {
    let input = input_background("lost-report");
    let child = child_of(&input.run);
    let ask = Wait::Approval {
        id: WaitId::new("ok"),
        call: CallId::new("k1"),
    };
    let replies = vec![
        Ok(spawn_call("c1", "look")),
        Ok(text("parent-done")),
        Ok(call("k1", "ping")),
        Ok(text("child-done")),
    ];
    let mut worker =
        worker(crash_on(&input.run), replies).with_hook("ask", Holds(vec![("k1", ask)]));
    let token = CancelToken::new();
    ready(worker.run(&input, &token)).unwrap();
    assert!(matches!(
        ready(worker.run_child(&child, &token)).unwrap(),
        Outcome::Parked(_)
    ));
    ready(worker.resolve_wait(&child, &WaitId::new("ok"), Signal::approved(None))).unwrap();
    *worker.journal.left.lock().unwrap() = Some(0);
    assert!(ready(worker.run_child(&child, &token)).is_err());
    *worker.journal.left.lock().unwrap() = None;
    assert_eq!(state_of(&worker.journal, &child).state, State::Done);

    let swept = sweep(&worker.journal, &worker.journal.inner);
    assert_eq!(swept, std::slice::from_ref(&child));
    ready(worker.run_child(&child, &token)).unwrap();
    assert_eq!(completions(&log_of(&worker.journal, &input.run)), 2);
    assert_eq!(sweep(&worker.journal, &worker.journal.inner), []);
}

/// The host's sweep drives whatever it finds until it finds nothing. When
/// `lost`, the child's first report does not land, and the grandchild's
/// report lands on the child before the second one.
#[test]
fn a_child_that_ended_before_its_own_child_reports_its_end_once() {
    for lost in [false, true] {
        let replies = vec![
            Ok(spawn_call("c1", "look")),
            Ok(text("parent-done")),
            Ok(spawn_call("c1", "look deeper")),
            Ok(text("child-done")),
            Ok(text("grandchild-done")),
        ];
        let input = input_background("nested");
        let mut worker = worker(crash_on(&input.run), replies);
        let token = CancelToken::new();
        ready(worker.run(&input, &token)).unwrap();
        let child = child_of(&input.run);
        *worker.journal.left.lock().unwrap() = lost.then_some(0);
        assert_eq!(ready(worker.run_child(&child, &token)).is_err(), lost);
        *worker.journal.left.lock().unwrap() = None;

        let mut driven = Vec::new();
        while let Some(run) = sweep(&worker.journal, &worker.journal.inner).first() {
            ready(worker.run_child(run, &token)).unwrap();
            driven.push(run.clone());
            assert!(driven.len() < 9, "the sweep never ends: {driven:?}");
        }
        let mut want = vec![child_of(&child)];
        want.extend(lost.then(|| child.clone()));
        assert_eq!(driven, want, "lost {lost}");
        let heard = |run| completions(&log_of(&worker.journal, run));
        assert_eq!((heard(&child), heard(&input.run)), (1, 1), "lost {lost}");
    }
}

#[test]
fn a_child_reports_to_a_parent_whose_timer_expired_on_a_later_drive() {
    let input = input_background("timer-beside-child");
    let child = child_of(&input.run);
    let join = Wait::Child {
        id: WaitId::new("join"),
        child: child.clone(),
    };
    let mut both = call("k1", "ping");
    both.tool_calls.extend(call("k2", "ping").tool_calls);
    let replies = vec![
        Ok(spawn_call("c1", "look")),
        Ok(both),
        Ok(text("child-done")),
        Ok(text("parent-done")),
    ];
    let holds = vec![
        ("k1", timer("cooldown", "k1", 60_000)),
        ("k2", join.clone()),
    ];
    let mut worker = worker(MemJournal::new(), replies).with_hook("holds", Holds(holds));
    let token = CancelToken::new();
    ready(worker.run(&input, &token)).unwrap();
    worker.clock = at(60_000);
    let Outcome::Parked(state) = ready(worker.run(&input, &token)).unwrap() else {
        panic!("the parent did not wait for its child");
    };
    assert_eq!(state.waits, [join]);
    ready(worker.run_child(&child, &token)).unwrap();
    let end = ready(worker.run(&input, &token)).unwrap();
    assert!(matches!(end, Outcome::Done(_)), "{end:?}");
}

#[test]
fn a_child_whose_parent_has_no_journal_is_not_swept() {
    let mut worker = worker(MemJournal::new(), vec![]);
    let child_pin = ChildPin {
        pin: pin(),
        tainted: false,
    };
    let task = ChildTask {
        prompt: "look".into(),
    };
    let child = ready(start_child(
        &worker.journal,
        &RunId::new("gone"),
        &CallId::new("c1"),
        1,
        &task,
        &child_pin,
        Timestamp::new(0),
    ))
    .unwrap()
    .child;
    assert_eq!(sweep(&worker.journal, &worker.journal), []);
    // The stop lands on the child, and there is no parent to tell.
    ready(worker.stop(&child, StopReason::Cancelled, None)).unwrap_err();
    assert_eq!(state_of(&worker.journal, &child).state, State::Stopped);
    assert_eq!(sweep(&worker.journal, &worker.journal), []);
}

/// Fires `token` when the runner first reads `child`'s journal, or once
/// the child's start has landed.
struct FiresAtSpawn {
    inner: MemJournal,
    child: RunId,
    started: bool,
    token: CancelToken,
}

impl Journal for FiresAtSpawn {
    async fn append(
        &self,
        run: &RunId,
        expected: Seq,
        epoch: Epoch,
        idem: &IdemKey,
        at: Timestamp,
        events: &[Event],
    ) -> Result<Seq, HarnessError> {
        let end = self
            .inner
            .append(run, expected, epoch, idem, at, events)
            .await;
        if self.started && run == &self.child {
            self.token.cancel(None);
        }
        end
    }

    async fn read(&self, run: &RunId, after: Seq) -> Result<Vec<Recorded>, HarnessError> {
        if !self.started && run == &self.child {
            self.token.cancel(None);
        }
        self.inner.read(run, after).await
    }
}

#[test]
fn a_token_fired_during_a_spawn_leaves_no_child_the_parent_does_not_name() {
    for started in [false, true] {
        let (input, token) = (input_background("cancel-at-spawn"), CancelToken::new());
        let child = child_of(&input.run);
        let journal = FiresAtSpawn {
            inner: MemJournal::new(),
            child: child.clone(),
            started,
            token: token.clone(),
        };
        let mut worker = worker(journal, vec![Ok(spawn_call("c1", "look"))]);
        let Outcome::Done(state) = ready(worker.run(&input, &token)).unwrap() else {
            panic!("started {started}: the cancelled run did not end");
        };
        assert_eq!(state.stop, Some(StopReason::Cancelled));
        let named = ready(worker.journal.inner.children(&input.run)).unwrap();
        let exists = !log_of(&worker.journal, &child).is_empty();
        assert_eq!(
            (exists, named),
            (started, if started { vec![child] } else { vec![] }),
            "started {started}"
        );
    }
}

#[test]
fn a_child_that_reports_before_its_spawn_is_recorded_is_billed_once() {
    let reported = Usage {
        input: 10,
        ..Usage::default()
    };
    let replies = vec![
        Ok(spawn_call("c1", "look")),
        Ok(text("parent-done")),
        Ok(spent(text("child-done"), 15)),
    ];
    let mut worker = worker(before_usage(EventKind::ChildSpawned, reported), replies);
    let (input, token) = (input_background("billed"), CancelToken::new());
    ready(worker.run(&input, &token)).unwrap();
    let child = child_of(&input.run);
    assert_eq!(state_of(&worker.journal, &input.run).usage.total(), 10);
    ready(worker.run_child(&child, &token)).unwrap();
    let parent = state_of(&worker.journal, &input.run);
    assert_eq!(completions(&log_of(&worker.journal, &input.run)), 2);
    assert_eq!(
        (
            parent.usage.total(),
            parent.children[&child].usage_credited.total()
        ),
        (15, 15)
    );
}

fn steered(journal: &impl Journal, parent: &RunId) -> Vec<String> {
    log_of(journal, parent)
        .into_iter()
        .filter_map(|rec| match rec.event {
            Event::ChildSteered { message, .. } => Some(message),
            _ => None,
        })
        .collect()
}

#[test]
fn each_opening_of_a_reused_wait_id_records_its_own_steer() {
    let mut both = call("k1", "ping");
    both.tool_calls.extend(call("k2", "ping").tool_calls);
    let reopened = vec![Ok(call("k1", "ping")), Ok(call("k2", "ping"))];
    for asks in [reopened, vec![Ok(both)]] {
        let mut replies = vec![Ok(spawn_call("c1", "look")), Ok(text("parent-done"))];
        replies.extend(asks);
        replies.push(Ok(text("child-done")));
        let mut worker = worker(MemJournal::new(), replies).with_hook("user", AwaitNamed("ping"));
        let (input, token) = (input_background("steered"), CancelToken::new());
        ready(worker.run(&input, &token)).unwrap();
        let child = child_of(&input.run);
        ready(worker.run_child(&child, &token)).unwrap();
        for message in ["use staging", "no, use prod", "no, use prod"] {
            ready(worker.steer(&input.run, &child, message, &token)).unwrap();
        }
        assert_eq!(
            steered(&worker.journal, &input.run),
            ["use staging", "no, use prod"]
        );
        let log = log_of(&worker.journal, &child);
        assert_eq!(count_kind(&log, EventKind::WaitResolved), 2);
        assert_eq!(state_of(&worker.journal, &child).state, State::Done);
    }
}

/// Asks the person a question under a new wait id each run.
struct AskUser;

impl Tool for AskUser {
    fn spec(&self) -> &ToolSpec {
        &PING
    }

    fn call<'a>(&'a self, ctx: ToolCtx<'a>, _: &'a serde_json::Value) -> ToolFuture<'a> {
        let id = WaitId::new(format!("user-{}", ctx.key));
        Box::pin(std::future::ready(Err(ToolError::Await {
            wait: Wait::User { id },
            tags: Vec::new(),
        })))
    }
}

#[test]
fn a_repeated_steer_of_a_wait_a_tool_opened_writes_nothing() {
    let mut tools = ToolRegistry::new();
    tools.add(Box::new(AskUser)).unwrap();
    let replies = vec![
        Ok(spawn_call("c1", "look")),
        Ok(text("parent-done")),
        Ok(call("k1", "ping")),
        Ok(text("child-done")),
    ];
    let mut worker = worker(MemJournal::new(), replies).with_tools(tools);
    let (input, token) = (input_background("steered-tool"), CancelToken::new());
    ready(worker.run(&input, &token)).unwrap();
    let child = child_of(&input.run);
    ready(worker.run_child(&child, &token)).unwrap();
    ready(worker.steer(&input.run, &child, "go", &token)).unwrap();
    let before = [&input.run, &child].map(|run| log_of(&worker.journal, run));
    ready(worker.steer(&input.run, &child, "go", &token)).unwrap();
    let after = [&input.run, &child].map(|run| log_of(&worker.journal, run));
    assert_eq!(after, before);
    assert_eq!(steered(&worker.journal, &input.run), ["go"]);
}

#[test]
fn a_repeated_steer_leaves_the_child_to_its_worker() {
    let (journal, release) = (Arc::new(MemJournal::new()), Arc::default());
    let worker = |replies| {
        let mut tools = held(Effect::Once, &release);
        tools.add(Box::new(Ping)).unwrap();
        worker(Shared(journal.clone()), replies)
            .with_tools(tools)
            .with_hook("user", AwaitNamed("ping"))
    };
    let mut first = worker(vec![
        Ok(spawn_call("c1", "look")),
        Ok(text("parent-done")),
        Ok(call("k1", "ping")),
        Ok(call("k2", "stuck")),
        Ok(text("child-done")),
    ]);
    let (input, token) = (input_background("steered-twice"), CancelToken::new());
    ready(first.run(&input, &token)).unwrap();
    let child = child_of(&input.run);
    ready(first.run_child(&child, &token)).unwrap();
    let mut steer = Box::pin(first.steer(&input.run, &child, "go", &token));
    assert!(poll_once(&mut steer).is_pending());
    let log = log_of(&*journal, &child);
    assert_eq!(log.last().unwrap().event.kind(), EventKind::ToolStarted);

    ready(worker(vec![]).steer(&input.run, &child, "go", &token)).unwrap();
    assert_eq!(log_of(&*journal, &child), log);
    release.store(true, Ordering::SeqCst);
    ready(steer).unwrap();
    let end = state_of(&*journal, &child);
    assert_eq!(answer(&end).as_deref(), Some("child-done"));
}

/// The `stuck` tool of a worker that panics once told to.
struct Panics(ToolSpec, Arc<AtomicBool>);

impl Tool for Panics {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn call<'a>(&'a self, _: ToolCtx<'a>, _: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(std::future::poll_fn(|_| {
            assert!(!self.1.load(Ordering::SeqCst), "the stale worker broke");
            Poll::Pending
        }))
    }
}

#[test]
fn a_stale_workers_panic_leaves_the_child_to_its_takeover() {
    let journal = Arc::new(MemJournal::new());
    let [breaks, release] = [(); 2].map(|()| Arc::new(AtomicBool::new(false)));
    let spec = ToolSpec {
        name: "stuck".into(),
        effect: Effect::Idempotent,
        ..PING.clone()
    };
    let mut tools = ToolRegistry::new();
    tools.add(Box::new(Panics(spec, breaks.clone()))).unwrap();
    let replies = vec![
        Ok(spawn_call("c1", "look")),
        Ok(text("parent-done")),
        Ok(call("k1", "stuck")),
    ];
    let mut stale = worker(Shared(journal.clone()), replies).with_tools(tools);
    let mut takeover = worker(Shared(journal.clone()), vec![Ok(text("child-done"))])
        .with_tools(held(Effect::Idempotent, &release));
    let (input, token) = (input_background("stale-panic"), CancelToken::new());
    ready(stale.run(&input, &token)).unwrap();
    let child = child_of(&input.run);
    let mut broken = Box::pin(stale.run_child(&child, &token));
    assert!(poll_once(&mut broken).is_pending());
    let mut driving = Box::pin(takeover.run_child(&child, &token));
    assert!(poll_once(&mut driving).is_pending());

    breaks.store(true, Ordering::SeqCst);
    let end = ready(broken);
    assert!(
        matches!(end, Err(HarnessError::Fenced(at)) if at == Epoch::new(2)),
        "{end:?}"
    );
    release.store(true, Ordering::SeqCst);
    let end = ready(driving);
    assert!(
        matches!(&end, Ok(Outcome::Done(s)) if answer(s).as_deref() == Some("child-done")),
        "{end:?}"
    );
}

/// The worker dies between the child's start and the parent's record. The
/// run is then ended by a token or a stop, right away or once the next drive
/// has journaled the loss.
#[test]
fn a_cancel_or_stop_after_a_crashed_spawn_names_the_child() {
    const THROUGH_CHILD_RUN_STARTED: usize = 8;
    const CLAIM_AND_LOSS: usize = 2;
    for (by_token, loss_journaled) in [(true, false), (false, false), (true, true), (false, true)] {
        let case = format!("token {by_token}, loss journaled {loss_journaled}");
        let journal = CrashJournal::after(THROUGH_CHILD_RUN_STARTED);
        let mut worker = worker(journal, vec![Ok(spawn_call("c1", "look"))]);
        let (input, token) = (input_background("crashed-stop"), CancelToken::new());
        assert!(ready(worker.run(&input, &token)).is_err());
        if loss_journaled {
            *worker.journal.left.lock().unwrap() = Some(CLAIM_AND_LOSS);
            assert!(ready(worker.run(&input, &token)).is_err());
            assert_eq!(state_of(&worker.journal, &input.run).state, State::Gate);
        }
        worker.journal.clear();
        if by_token {
            token.cancel(Some("paused"));
            ready(worker.run(&input, &token)).unwrap();
        } else {
            ready(worker.stop(&input.run, StopReason::Cancelled, None)).unwrap();
        }
        assert_eq!(
            state_of(&worker.journal, &input.run).state,
            State::Stopped,
            "{case}"
        );
        let child = child_of(&input.run);
        let named = ready(worker.journal.inner.children(&input.run)).unwrap();
        assert_eq!(named, std::slice::from_ref(&child), "{case}");
        let log = log_of(&worker.journal, &input.run);
        let task = log.iter().find_map(|rec| match &rec.event {
            Event::ChildSpawned { key, task, .. } => Some((key.as_str(), task.prompt.as_str())),
            _ => None,
        });
        assert_eq!(task, Some(("1:c1", "look")), "{case}");

        ready(worker.cancel_child(&input.run, &child)).unwrap();
        assert_eq!(state_of(&worker.journal, &child).state, State::Stopped);
        assert_eq!(sweep(&worker.journal, &worker.journal.inner), [], "{case}");
    }
}

/// Stops the parent just before its child's start lands. When `dies`, the
/// parent's worker writes nothing after that start until `dead` clears.
struct StopsBeforeChild {
    inner: Arc<MemJournal>,
    child: RunId,
    parent: RunId,
    dies: bool,
    dead: AtomicBool,
}

impl Journal for StopsBeforeChild {
    async fn append(
        &self,
        run: &RunId,
        expected: Seq,
        epoch: Epoch,
        idem: &IdemKey,
        at: Timestamp,
        events: &[Event],
    ) -> Result<Seq, HarnessError> {
        if self.dead.load(Ordering::SeqCst) {
            return Err(HarnessError::Unavailable("crash".into()));
        }
        if run == &self.child && expected == Seq::new(0) {
            let mut host = worker(Shared(self.inner.clone()), vec![]);
            ready(host.stop(&self.parent, StopReason::Cancelled, None)).unwrap();
            self.dead.store(self.dies, Ordering::SeqCst);
        }
        self.inner
            .append(run, expected, epoch, idem, at, events)
            .await
    }

    async fn read(&self, run: &RunId, after: Seq) -> Result<Vec<Recorded>, HarnessError> {
        self.inner.read(run, after).await
    }
}

#[test]
fn a_child_started_after_its_parent_was_stopped_never_runs() {
    for dies in [false, true] {
        let input = input_background("stopped-first");
        let child = child_of(&input.run);
        let inner = Arc::new(MemJournal::new());
        let journal = StopsBeforeChild {
            inner: inner.clone(),
            child: child.clone(),
            parent: input.run.clone(),
            dies,
            dead: AtomicBool::new(false),
        };
        // No reply is left for the child, so a model call of its own fails it.
        let mut worker = worker(journal, vec![Ok(spawn_call("c1", "look"))]);
        let token = CancelToken::new();
        assert_eq!(ready(worker.run(&input, &token)).is_err(), dies);
        worker.journal.dead.store(false, Ordering::SeqCst);
        let swept = sweep(&*inner, &inner);
        assert_eq!(swept.len(), usize::from(dies));
        for run in &swept {
            ready(worker.run_child(run, &token)).unwrap();
        }

        let log = log_of(&*inner, &child);
        assert_eq!(count_kind(&log, EventKind::RunClaimed), 0, "dies {dies}");
        assert_eq!(
            state_of(&*inner, &child).stop,
            Some(StopReason::Cancelled),
            "dies {dies}"
        );
        let named = ready(inner.children(&input.run)).unwrap();
        assert_eq!(named, [child], "dies {dies}");
        assert_eq!(completions(&log_of(&*inner, &input.run)), 1, "dies {dies}");
        assert_eq!(sweep(&*inner, &inner), [], "dies {dies}");
    }
}

#[test]
fn a_running_parent_gets_an_ended_childs_answer_once() {
    let input = input_background("parked-parent");
    let child = child_of(&input.run);
    let ask = Wait::Approval {
        id: WaitId::new("ok"),
        call: CallId::new("k1"),
    };
    let replies = vec![
        Ok(spawn_call("c1", "look")),
        Ok(call("k1", "ping")),
        Ok(spawn_call("c1", "look deeper")),
        Ok(spent(text("child-done"), 20)),
        Ok(spent(text("grandchild-done"), 5)),
        Ok(text("parent-done")),
    ];
    let mut worker = worker(MemJournal::new(), replies).with_hook("ask", Holds(vec![("k1", ask)]));
    let token = CancelToken::new();
    ready(worker.run(&input, &token)).unwrap();
    ready(worker.run_child(&child, &token)).unwrap();
    ready(worker.run_child(&child_of(&child), &token)).unwrap();
    ready(worker.run_child(&child, &token)).unwrap();
    ready(worker.signal(
        &input.run,
        &WaitId::new("ok"),
        Signal::approved(None),
        &token,
    ))
    .unwrap();

    let parent = state_of(&worker.journal, &input.run);
    assert_eq!(parent.state, State::Done);
    let heard = parent.history.iter().filter(|m| m.content == "child-done");
    assert_eq!(heard.count(), 1);
    assert_eq!(parent.usage.total(), 20);
}

/// Before its first append, starts the parent's child and runs it to its end.
struct ChildEndsFirst {
    inner: Arc<MemJournal>,
    parent: RunId,
    done: AtomicBool,
}

impl Journal for ChildEndsFirst {
    async fn append(
        &self,
        run: &RunId,
        expected: Seq,
        epoch: Epoch,
        idem: &IdemKey,
        at: Timestamp,
        events: &[Event],
    ) -> Result<Seq, HarnessError> {
        if !self.done.swap(true, Ordering::SeqCst) {
            let task = ChildTask {
                prompt: "look".into(),
            };
            let child_pin = ChildPin {
                pin: pin_background(),
                tainted: false,
            };
            let call = CallId::new("c1");
            let started = start_child(&*self.inner, &self.parent, &call, 1, &task, &child_pin, at);
            let child = started.await?.child;
            let mut host = worker(Shared(self.inner.clone()), vec![Ok(text("child-done"))]);
            host.run_child(&child, &CancelToken::new()).await?;
        }
        self.inner
            .append(run, expected, epoch, idem, at, events)
            .await
    }

    async fn read(&self, run: &RunId, after: Seq) -> Result<Vec<Recorded>, HarnessError> {
        self.inner.read(run, after).await
    }
}

/// The stop reads the parent before the child exists. The child's report then
/// makes the stop's write conflict.
#[test]
fn a_stop_that_loses_a_race_to_a_childs_report_names_the_child() {
    const THROUGH_TOOL_STARTED: usize = 7;
    let input = input_background("outrun-stop");
    let journal = CrashJournal::after(THROUGH_TOOL_STARTED);
    let mut first = worker(journal, vec![Ok(spawn_call("c1", "look"))]);
    assert!(ready(first.run(&input, &CancelToken::new())).is_err());
    let inner = Arc::new(first.journal.inner);
    assert_eq!(inner.run_ids(), std::slice::from_ref(&input.run));

    let journal = ChildEndsFirst {
        inner: inner.clone(),
        parent: input.run.clone(),
        done: AtomicBool::new(false),
    };
    ready(worker(journal, vec![]).stop(&input.run, StopReason::Cancelled, None)).unwrap();

    assert_eq!(completions(&log_of(&*inner, &input.run)), 1);
    assert_eq!(state_of(&*inner, &input.run).state, State::Stopped);
    let named = ready(inner.children(&input.run)).unwrap();
    assert_eq!(named, [child_of(&input.run)]);
}
