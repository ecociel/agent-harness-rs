//! Who owns a run: two workers on one journal, a takeover, writes before the
//! claim, and timers and sleeps within one drive.

use std::sync::atomic::AtomicBool;
use std::task::{Context, Poll};

use super::stop::{Crash, held};
use super::*;
use crate::run::write::claim_nonce;

/// [`Shared`], with a yield after each append and each read, so another
/// worker can run between any two journal calls.
struct Yielding(Arc<MemJournal>);

impl Journal for Yielding {
    async fn append(
        &self,
        run: &RunId,
        expected: Seq,
        epoch: Epoch,
        idem: &IdemKey,
        at: Timestamp,
        events: &[Event],
    ) -> Result<Seq, HarnessError> {
        let end = self.0.append(run, expected, epoch, idem, at, events).await;
        yield_once().await;
        end
    }

    async fn read(&self, run: &RunId, after: Seq) -> Result<Vec<Recorded>, HarnessError> {
        let log = self.0.read(run, after).await;
        yield_once().await;
        log
    }
}

/// Calls the `grep` tool until its reply is in the request, then answers.
/// Every worker gets the same reply to the same request.
struct GrepThenDone;

impl ModelProvider for GrepThenDone {
    fn complete(
        &self,
        _: &ModelContext,
        req: Request,
    ) -> impl Future<Output = Result<Response, ModelError>> + Send {
        let ran = req.messages.iter().any(|m| m.role == Role::Tool);
        std::future::ready(Ok(if ran {
            text("done")
        } else {
            call("c1", "grep")
        }))
    }
}

pub(super) struct Holds(pub(super) Vec<(&'static str, Wait)>);

impl Hooks for Holds {
    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        call: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        let held = self.0.iter().find(|(id, _)| *id == call.id.as_str());
        hook_ready(held.map(|(_, wait)| Gate::await_wait(wait.clone())))
    }
}

fn approval(id: &str, call: &str) -> Wait {
    Wait::Approval {
        id: WaitId::new(id),
        call: CallId::new(call),
    }
}

pub(super) fn timer(id: &str, call: &str, until: u64) -> Wait {
    Wait::Timer {
        id: WaitId::new(id),
        until: Timestamp::new(until),
        call: CallId::new(call),
    }
}

pub(super) fn at(ms: u64) -> Manual {
    Manual(Mutex::new(Timestamp::new(ms)))
}

pub(super) fn poll_once<F: Future + ?Sized>(run: &mut std::pin::Pin<Box<F>>) -> Poll<F::Output> {
    run.as_mut()
        .poll(&mut Context::from_waker(std::task::Waker::noop()))
}

fn log_of(journal: &impl Journal, run: &RunId) -> Vec<Recorded> {
    ready(journal.read(run, Seq::new(0))).unwrap()
}

/// A worker whose one tool call has `Effect::Once` and may need approval.
fn payer(
    journal: &Arc<MemJournal>,
    hits: &Arc<AtomicUsize>,
    needs_approval: bool,
) -> Agent<Yielding, GrepThenDone, Manual> {
    let mut worker = test_agent(Yielding(journal.clone()), GrepThenDone, at(0));
    worker.tools = Box::new(grep(hits));
    if needs_approval {
        worker = worker.with_hook("ask", Holds(vec![("c1", approval("ok", "c1"))]));
    }
    worker
}

fn approve(journal: &Arc<MemJournal>, case: &Input) {
    let mut first = payer(journal, &Arc::default(), true);
    let parked = block(first.run(case, &CancelToken::new())).unwrap();
    assert!(matches!(parked, Outcome::Parked(_)));
    let ok = Signal::approved(None);
    block(first.resolve_wait(&case.run, &WaitId::new("ok"), ok)).unwrap();
}

#[test]
fn a_worker_that_read_the_journal_before_another_ended_the_run_runs_nothing() {
    for approved in [false, true] {
        let case = input("read-early");
        let (journal, hits) = (Arc::new(MemJournal::new()), Arc::default());
        if approved {
            approve(&journal, &case);
        }
        let [mut early, mut other] = [(); 2].map(|()| payer(&journal, &hits, approved));
        let token = CancelToken::new();
        let mut late = Box::pin(early.run(&case, &token));
        assert!(poll_once(&mut late).is_pending());
        let ended = block(other.run(&case, &CancelToken::new())).unwrap();
        assert!(matches!(ended, Outcome::Done(_)), "approved {approved}");
        let log = log_of(&*journal, &case.run);

        let end = block(late);
        assert_eq!(hits.load(Ordering::SeqCst), 1, "approved {approved}");
        assert_eq!(log_of(&*journal, &case.run), log, "approved {approved}");
        assert!(
            matches!(end, Ok(Outcome::Done(_)) | Err(HarnessError::Fenced(_))),
            "approved {approved}: {end:?}"
        );
    }
}

/// SplitMix64, so a failing seed replays.
fn random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[test]
fn any_interleaving_of_two_workers_runs_a_once_tool_at_most_once() {
    let (mut fenced, mut unknown) = (0, 0);
    for (seed, approved) in (0..500).flat_map(|seed| [(seed, false), (seed, true)]) {
        let label = format!("seed {seed}, approved {approved}");
        let case = input("two-workers");
        let (journal, hits) = (Arc::new(MemJournal::new()), Arc::default());
        if approved {
            approve(&journal, &case);
        }
        let mut workers = [(); 2].map(|()| payer(&journal, &hits, approved));
        let token = CancelToken::new();
        let mut runs = workers
            .each_mut()
            .map(|worker| Some(Box::pin(worker.run(&case, &token))));
        let mut rng = seed;
        while runs.iter().any(Option::is_some) {
            // One worker runs for 1 to 16 polls, then the schedule picks again.
            let pick = random(&mut rng);
            let slot = &mut runs[(pick & 1) as usize];
            let polls = 1 << ((pick >> 1) % 5);
            for _ in 0..polls {
                let Some(Poll::Ready(end)) = slot.as_mut().map(poll_once) else {
                    continue;
                };
                *slot = None;
                match end {
                    Ok(Outcome::Done(_) | Outcome::Parked(_)) => {}
                    Err(HarnessError::Fenced(_)) => fenced += 1,
                    other => panic!("{label}: {other:?}"),
                }
            }
        }
        drop(runs);
        assert!(hits.load(Ordering::SeqCst) <= 1, "{label}: ran twice");

        let state = fold(&case.run, &log_of(&*journal, &case.run)).unwrap();
        let [worker, _] = &mut workers;
        if let [Wait::UnknownOutcome { id, .. }] = &state.waits[..] {
            unknown += 1;
            let paid = Signal::value("42", None);
            block(worker.resolve_wait(&case.run, id, paid)).unwrap();
        }
        let last = block(worker.run(&case, &CancelToken::new()));
        assert!(
            matches!(&last, Ok(Outcome::Done(s)) if s.stop == Some(StopReason::Completed)),
            "{label}: {last:?}"
        );
        assert_eq!(hits.load(Ordering::SeqCst), 1, "{label}");
    }
    assert!(fenced > 0 && unknown > 0, "no schedule raced the workers");
}

#[test]
fn a_run_waiting_on_an_approval_can_be_approved_after_its_timer_expired() {
    let case = input("timer-beside-approval");
    let hits = Arc::new(AtomicUsize::new(0));
    let mut tools = ToolRegistry::new();
    for name in ["deploy", "pay"] {
        let tool = named(name, Risk::Write, false, &hits);
        tools.add(Box::new(tool)).unwrap();
    }
    let mut both = call("c1", "deploy");
    both.tool_calls.extend(call("c2", "pay").tool_calls);
    let mut hooks = HookList::new();
    let holds = vec![
        ("c1", timer("cooldown", "c1", 60_000)),
        ("c2", approval("ok", "c2")),
    ];
    hooks.push("holds", Holds(holds));
    let mut worker = agent(vec![Ok(both), Ok(text("done"))], tools, hooks);
    let token = CancelToken::new();
    assert!(matches!(
        ready(worker.run(&case, &token)).unwrap(),
        Outcome::Parked(_)
    ));
    worker.clock = at(60_000);
    let Outcome::Parked(state) = ready(worker.run(&case, &token)).unwrap() else {
        panic!("the run did not wait for its approval");
    };
    assert_eq!(state.waits, [approval("ok", "c2")]);

    let ok = Signal::approved(None);
    let state = ready(worker.signal(&case.run, &WaitId::new("ok"), ok, &token)).unwrap();
    assert_eq!((state.state, hits.load(Ordering::SeqCst)), (State::Done, 2));
}

#[test]
fn a_run_whose_worker_died_before_its_claim_can_be_stopped() {
    for fired in [false, true] {
        let case = input("died-unclaimed");
        let mut worker = test_agent(Crash::new(), ScriptedProvider::new(vec![]), at(0));
        worker.journal.arm(1, false);
        assert!(ready(worker.run(&case, &CancelToken::new())).is_err());
        worker.journal.disarm();
        let kinds: Vec<_> = log_of(&worker.journal, &case.run)
            .iter()
            .map(|rec| rec.event.kind())
            .collect();
        assert_eq!(kinds, [EventKind::RunStarted]);

        let state = if fired {
            let token = CancelToken::new();
            token.cancel(None);
            match ready(worker.run(&case, &token)).unwrap() {
                Outcome::Done(state) => state,
                other => panic!("{other:?}"),
            }
        } else {
            ready(worker.stop(&case.run, StopReason::Cancelled, None)).unwrap()
        };
        assert_eq!(
            (state.state, state.stop),
            (State::Stopped, Some(StopReason::Cancelled)),
            "fired {fired}"
        );
    }
}

pub(super) struct CancelAt(pub(super) EventKind, pub(super) CancelToken);

impl EventSink for CancelAt {
    fn emit<'a>(&'a self, _: &'a RunId, recorded: &'a Recorded) -> crate::SinkFuture<'a> {
        if recorded.event.kind() == self.0 {
            self.1.cancel(Some("user pressed stop"));
        }
        Box::pin(std::future::ready(Ok(())))
    }
}

#[test]
fn a_token_fired_between_the_start_and_the_claim_stops_the_run() {
    let (case, token) = (input("early-cancel"), CancelToken::new());
    let mut worker = agent(vec![], ToolRegistry::new(), HookList::new())
        .with_sink(CancelAt(EventKind::RunStarted, token.clone()));
    let end = ready(worker.run(&case, &token)).unwrap();
    assert!(
        matches!(&end, Outcome::Done(s) if s.stop == Some(StopReason::Cancelled)),
        "{end:?}"
    );
}

#[test]
fn a_cancel_before_the_claim_ends_the_run_for_the_worker_that_drives_it() {
    let case = input("cancelled-by-another");
    let (journal, release) = (Arc::new(MemJournal::new()), Arc::default());
    let worker = |replies| {
        test_agent(
            Shared(journal.clone()),
            ScriptedProvider::new(replies),
            at(0),
        )
        .with_tools(held(Effect::Idempotent, &release))
    };
    let mut owner = worker(vec![Ok(call("c1", "stuck"))]);
    let token = CancelToken::new();
    let mut driving = Box::pin(owner.run(&case, &token));
    assert!(poll_once(&mut driving).is_pending());

    let fired = CancelToken::new();
    fired.cancel(Some("user pressed stop"));
    ready(worker(vec![]).run(&case, &fired)).unwrap();
    release.store(true, Ordering::SeqCst);
    let end = ready(driving);
    assert!(
        matches!(&end, Ok(Outcome::Done(s)) if s.stop == Some(StopReason::Cancelled)),
        "{end:?}"
    );
}

/// A clock two workers share. A sleep takes one poll, so the other worker can
/// run meanwhile.
#[derive(Clone)]
struct Nap(Arc<Manual>);

impl Clock for Nap {
    fn now(&self) -> Timestamp {
        self.0.now()
    }

    async fn sleep_until(&self, until: Timestamp) {
        yield_once().await;
        self.0.sleep_until(until).await;
    }
}

#[test]
fn a_worker_taken_over_while_it_sleeps_stops_and_the_takeover_ends_the_run() {
    let case = input("taken-over-asleep");
    let (journal, clock) = (Arc::new(MemJournal::new()), Nap(Arc::new(at(0))));
    let release = Arc::new(AtomicBool::new(false));
    let worker = |replies| {
        Agent::new(
            Shared(journal.clone()),
            ScriptedProvider::new(replies),
            clock.clone(),
        )
        .with_tools(held(Effect::Once, &release))
        .with_hooks(allow_hooks())
        .with_hook("retry", Retry(Duration::from_secs(1)))
    };
    let mut stale = worker(vec![Err(boom()), Ok(text("from the stale worker"))]);
    let mut takeover = worker(vec![Ok(call("c1", "stuck")), Ok(text("done"))]);
    let token = CancelToken::new();
    let mut asleep = Box::pin(stale.run(&case, &token));
    assert!(poll_once(&mut asleep).is_pending());
    *clock.0.0.lock().unwrap() = Timestamp::new(1_000);
    let mut driving = Box::pin(takeover.run(&case, &token));
    assert!(poll_once(&mut driving).is_pending());
    let log = log_of(&*journal, &case.run);
    assert_eq!(
        log.last().map(|rec| rec.event.kind()),
        Some(EventKind::ToolStarted)
    );

    let woken = ready(asleep);
    assert!(
        matches!(woken, Err(HarnessError::Fenced(at)) if at == Epoch::new(2)),
        "{woken:?}"
    );
    assert_eq!(log_of(&*journal, &case.run), log);
    release.store(true, Ordering::SeqCst);
    let end = ready(driving);
    assert!(
        matches!(&end, Ok(Outcome::Done(s)) if answer(s).as_deref() == Some("done")),
        "{end:?}"
    );
}

/// Asks for a timer that is already due, `asks` times for each turn's call.
struct Again {
    asks: usize,
    hits: Arc<AtomicUsize>,
}

impl Tool for Again {
    fn spec(&self) -> &ToolSpec {
        &PING
    }

    fn call<'a>(&'a self, ctx: ToolCtx<'a>, _: &'a serde_json::Value) -> ToolFuture<'a> {
        self.hits.fetch_add(1, Ordering::SeqCst);
        Box::pin(std::future::ready(if ctx.resolved.len() < self.asks {
            Err(ToolError::Await {
                wait: timer(&format!("eta-{}", ctx.key), ctx.call.id.as_str(), 0),
                tags: Vec::new(),
            })
        } else {
            Ok("ready".into())
        }))
    }
}

fn again(asks: usize, replies: Vec<Result<Response, ModelError>>) -> (TestAgent, Arc<AtomicUsize>) {
    let hits = Arc::new(AtomicUsize::new(0));
    let mut tools = ToolRegistry::new();
    let tool = Again {
        asks,
        hits: hits.clone(),
    };
    tools.add(Box::new(tool)).unwrap();
    (agent(replies, tools, HookList::new()), hits)
}

#[test]
fn a_call_that_keeps_asking_for_a_due_timer_reruns_once_per_drive() {
    let case = input("poll-loop");
    let (mut worker, hits) = again(3, vec![Ok(call("c1", "ping")), Ok(text("done"))]);
    for ran in [2, 3] {
        let end = ready(worker.run(&case, &CancelToken::new())).unwrap();
        assert_eq!(hits.load(Ordering::SeqCst), ran);
        assert!(
            matches!(&end, Outcome::Parked(s) if matches!(s.waits[..], [Wait::Timer { .. }])),
            "{end:?}"
        );
    }
    let end = ready(worker.run(&case, &CancelToken::new())).unwrap();
    assert!(matches!(end, Outcome::Done(_)), "{end:?}");
    assert_eq!(hits.load(Ordering::SeqCst), 4);
}

#[test]
fn each_call_of_each_turn_may_use_one_due_timer_in_one_drive() {
    let mut both = call("c1", "ping");
    both.tool_calls.extend(call("c2", "ping").tool_calls);
    let replies = vec![Ok(both), Ok(call("c1", "ping")), Ok(text("done"))];
    let (mut worker, hits) = again(1, replies);
    let end = ready(worker.run(&input("due-timers"), &CancelToken::new())).unwrap();
    assert!(matches!(end, Outcome::Done(_)), "{end:?}");
    assert_eq!(hits.load(Ordering::SeqCst), 6);
}

/// A clock that never moves, such as the one in `examples/one_turn.rs`.
struct Frozen(AtomicUsize);

impl Clock for Frozen {
    fn now(&self) -> Timestamp {
        Timestamp::new(0)
    }

    fn sleep_until(&self, _: Timestamp) -> impl Future<Output = ()> + Send {
        let slept = self.0.fetch_add(1, Ordering::SeqCst);
        assert!(slept < 100, "the retry never ran after {slept} sleeps");
        std::future::ready(())
    }
}

#[test]
fn a_retry_runs_after_its_sleep_even_when_the_clock_stands_still() {
    let mut worker = Agent::new(
        MemJournal::new(),
        ScriptedProvider::new(vec![Err(boom()), Ok(text("done"))]),
        Frozen(AtomicUsize::new(0)),
    )
    .with_hook("retry", Retry(Duration::from_secs(1)));
    let end = ready(worker.run(&input("frozen"), &CancelToken::new())).unwrap();
    assert!(matches!(end, Outcome::Done(_)), "{end:?}");
    assert_eq!(
        (
            worker.model.requests().len(),
            worker.clock.0.load(Ordering::SeqCst)
        ),
        (2, 1)
    );
}

/// A fork copies the thread's `RandomState` seed into every worker.
#[test]
fn claims_of_forked_workers_differ_under_one_seed() {
    use std::time::SystemTime;
    let seed = std::hash::RandomState::new();
    let now = SystemTime::UNIX_EPOCH;
    let nonce = claim_nonce(&seed, 1, now);
    assert_ne!(nonce, claim_nonce(&seed, 2, now));
    assert_ne!(
        nonce,
        claim_nonce(&seed, 1, now + Duration::from_nanos(100))
    );
}
