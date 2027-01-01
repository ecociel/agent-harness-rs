use std::sync::atomic::AtomicBool;
use std::task::{Context, Poll};

use super::*;
use crate::{CompactionPlan, Engine};

/// Masks one address, the way a guard redacts a secret.
struct Mask;

impl Engine for Mask {
    fn text<'a>(
        &'a self,
        input: &'a str,
    ) -> impl Future<Output = Result<String, HarnessError>> + Send {
        std::future::ready(Ok(input.replace("ada@b.ch", "[masked]")))
    }

    fn value<'a>(
        &'a self,
        _: &'a mut serde_json::Value,
    ) -> impl Future<Output = Result<(), HarnessError>> + Send {
        std::future::ready(Ok(()))
    }

    fn reveal<'a>(
        &'a self,
        _: &'a crate::RevealPaths,
        args: &'a serde_json::Value,
    ) -> impl Future<Output = Result<serde_json::Value, crate::RevealError>> + Send {
        std::future::ready(Ok(args.clone()))
    }
}

/// A tool that returns only once its flag is set.
struct Stuck(ToolSpec, Arc<AtomicBool>);

impl Tool for Stuck {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }

    fn call<'a>(&'a self, _: ToolCtx<'a>, _: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(std::future::poll_fn(|_| {
            if self.1.load(Ordering::SeqCst) {
                Poll::Ready(Ok("done".into()))
            } else {
                Poll::Pending
            }
        }))
    }
}

fn stuck(effect: Effect) -> ToolRegistry {
    held(effect, &Arc::new(AtomicBool::new(false)))
}

pub(super) fn held(effect: Effect, release: &Arc<AtomicBool>) -> ToolRegistry {
    let mut tools = ToolRegistry::new();
    let spec = ToolSpec {
        name: "stuck".into(),
        description: "returns once released".into(),
        parameters: None,
        risk: Risk::Write,
        effect,
        reveal: crate::RevealPaths::default(),
        untrusted: false,
    };
    tools.add(Box::new(Stuck(spec, release.clone()))).unwrap();
    tools
}

/// Polls a run until it waits on a call that never returns, then drops it,
/// as a worker that dies mid-call would.
pub(super) fn die_mid_call<F: Future>(run: F) {
    let mut run = std::pin::pin!(run);
    assert!(
        run.as_mut()
            .poll(&mut Context::from_waker(std::task::Waker::noop()))
            .is_pending()
    );
}

fn log_of<J: Journal, M, G>(worker: &Agent<J, M, Manual, NoopWaker, G>, run: &RunId) -> Vec<Event> {
    ready(worker.journal.read(run, Seq::new(0)))
        .unwrap()
        .into_iter()
        .map(|rec| rec.event)
        .collect()
}

fn ending(reason: StopReason, detail: &str) -> [Event; 2] {
    [
        Event::RunStopping {
            reason,
            hook: None,
            detail: Some(detail.into()),
        },
        Event::RunEnded {
            reason,
            output: None,
            detail: Some(detail.into()),
        },
    ]
}

fn unknown(call: &str) -> Event {
    Event::ToolDone {
        call: CallId::new(call),
        outcome: ToolOutcome::Unknown,
        untrusted: false,
    }
}

fn tool_replies(state: &RunState) -> Vec<(&str, &str)> {
    state
        .history
        .iter()
        .filter(|m| m.role == Role::Tool)
        .map(|m| {
            (
                m.tool_call_id.as_ref().unwrap().as_str(),
                m.content.as_str(),
            )
        })
        .collect()
}

fn reads(ids: &[&str]) -> Response {
    let mut reply = call(ids[0], "stuck");
    for id in &ids[1..] {
        reply.tool_calls.extend(call(id, "stuck").tool_calls);
    }
    reply
}

struct RetryTransient;

impl Hooks for RetryTransient {
    fn recover<'a>(
        &'a self,
        _: &'a RunState,
        err: &'a ModelError,
    ) -> HookFuture<'a, Option<Recovery>> {
        hook_ready(
            (err.class == ErrorClass::Transient).then_some(Recovery::Retry {
                after: Duration::ZERO,
            }),
        )
    }
}

#[test]
fn a_failed_model_call_ends_the_run_with_its_message_redacted_then_capped() {
    let input = input("model-fails");
    let long = format!("{}ada@b.ch{}", "x".repeat(995), "y".repeat(2000));
    let mut hooks = HookList::new();
    hooks.push("retry", RetryTransient);
    let mut worker = agent(
        vec![
            Err(fail(ErrorClass::Transient, None)),
            Err(ModelError {
                message: long,
                ..fail(ErrorClass::Auth, None)
            }),
        ],
        ToolRegistry::new(),
        hooks,
    )
    .with_guard(Mask);
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("a failed model call did not end the run");
    };

    let capped = format!("{}[mas…", "x".repeat(995));
    assert_eq!(capped.chars().count(), 1000);
    let log = log_of(&worker, &input.run);
    let messages: Vec<&str> = log
        .iter()
        .filter_map(|event| match event {
            Event::ModelFailed { message, .. } => Some(message.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(messages, ["down", capped.as_str()]);
    assert_eq!(
        log.last(),
        Some(&Event::RunEnded {
            reason: StopReason::Failed,
            output: None,
            detail: Some(capped.clone()),
        })
    );
    assert_eq!(
        (state.state, state.stop_detail),
        (State::Failed, Some(capped))
    );
}

#[test]
fn stop_ends_a_parked_run_once_and_closes_its_wait() {
    let input = input("abandon");
    let hits = Arc::new(AtomicUsize::new(0));
    let wait = Wait::Approval {
        id: WaitId::new("approve"),
        call: CallId::new("c1"),
    };
    let mut worker = agent(vec![Ok(call("c1", "grep"))], grep(&hits), await_hooks(wait));
    let Outcome::Parked(_) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("the approval did not park");
    };

    let detail = "abandoned after 3 takeovers";
    let state = ready(worker.stop(&input.run, StopReason::Failed, Some(detail))).unwrap();
    let log = log_of(&worker, &input.run);
    assert_eq!(log[log.len() - 2..], ending(StopReason::Failed, detail));
    assert_eq!(
        (state.state, state.waits.len(), tool_replies(&state)),
        (State::Failed, 0, vec![("c1", "skipped")])
    );

    let again = ready(worker.stop(&input.run, StopReason::Cancelled, Some("again"))).unwrap();
    let Outcome::Done(driven) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("a stopped run did not stay done");
    };
    let late = ready(worker.signal(
        &input.run,
        &WaitId::new("approve"),
        Signal::approved(None),
        &CancelToken::new(),
    ));
    assert!(matches!(late, Err(ResolveError::NoSuchWait)), "{late:?}");
    assert_eq!((&again, &driven), (&state, &state));
    assert_eq!(
        (log_of(&worker, &input.run), hits.load(Ordering::SeqCst)),
        (log, 0)
    );
}

#[test]
fn stop_settles_the_calls_a_dead_worker_left_open_as_unknown() {
    let detail = "worker lost";

    // A read batch cut short, then a takeover that queued c1 again and died too.
    let batch = input("dead-reads");
    let mut worker = agent(
        vec![Ok(reads(&["c1", "c2"]))],
        stuck(Effect::Read),
        HookList::new(),
    );
    die_mid_call(worker.run(&batch, &CancelToken::new()));
    let start = started(&batch, None);
    let Outcome::Budget(_) =
        ready(worker.drive(&batch.run, &start, 2, &CancelToken::new())).unwrap()
    else {
        panic!("the takeover did not stop at its step budget");
    };
    let state = ready(worker.stop(&batch.run, StopReason::Failed, Some(detail))).unwrap();
    let log = log_of(&worker, &batch.run);
    let [stopping, ended] = ending(StopReason::Failed, detail);
    assert_eq!(
        log[log.len() - 4..],
        [
            Event::ToolLost {
                call: CallId::new("c1"),
                cancelled: None,
                noted: true,
            },
            unknown("c2"),
            stopping.clone(),
            ended.clone(),
        ]
    );
    assert_eq!(
        (state.state, tool_replies(&state)),
        (
            State::Failed,
            vec![("c1", "outcome unknown"), ("c2", "outcome unknown")]
        )
    );
    let again = ready(worker.stop(&batch.run, StopReason::Failed, Some(detail))).unwrap();
    assert_eq!((again, log_of(&worker, &batch.run)), (state, log));

    // A once call the next worker could not settle, so it parked.
    let once = input("dead-once");
    let mut worker = agent(
        vec![Ok(call("c1", "stuck"))],
        stuck(Effect::Once),
        HookList::new(),
    );
    die_mid_call(worker.run(&once, &CancelToken::new()));
    let Outcome::Parked(_) = ready(worker.run(&once, &CancelToken::new())).unwrap() else {
        panic!("the lost once call did not park");
    };
    let state = ready(worker.stop(&once.run, StopReason::Failed, Some(detail))).unwrap();
    let log = log_of(&worker, &once.run);
    assert_eq!(
        log[log.len() - 3..],
        [
            Event::ToolLost {
                call: CallId::new("c1"),
                cancelled: None,
                noted: true,
            },
            stopping,
            ended,
        ]
    );
    assert_eq!(
        (state.state, state.waits.len(), tool_replies(&state)),
        (State::Failed, 0, vec![("c1", "outcome unknown")])
    );
}

#[test]
fn a_worker_still_driving_a_stopped_run_ends_with_the_stop() {
    for effect in [Effect::Read, Effect::Once] {
        let input = input("stopped-under-a-worker");
        let journal = Arc::new(MemJournal::new());
        let release = Arc::new(AtomicBool::new(false));
        let clock = || Manual(Mutex::new(Timestamp::new(0)));
        let mut worker = test_agent(
            Shared(journal.clone()),
            ScriptedProvider::new(vec![Ok(call("c1", "stuck")), Ok(text("after"))]),
            clock(),
        )
        .with_tools(held(effect, &release));
        let mut host = test_agent(
            Shared(journal.clone()),
            ScriptedProvider::new(vec![]),
            clock(),
        );
        let token = CancelToken::new();
        let mut run = std::pin::pin!(worker.run(&input, &token));
        let waker = std::task::Waker::noop();
        assert!(
            run.as_mut()
                .poll(&mut Context::from_waker(waker))
                .is_pending()
        );

        let detail = "abandoned after 3 takeovers";
        let stopped = ready(host.stop(&input.run, StopReason::Failed, Some(detail))).unwrap();
        let log = ready(journal.read(&input.run, Seq::new(0))).unwrap();
        release.store(true, Ordering::SeqCst);
        let Poll::Ready(driven) = run.as_mut().poll(&mut Context::from_waker(waker)) else {
            panic!("{effect:?}: the worker did not finish once its tool returned");
        };

        let [stopping, ended] = ending(StopReason::Failed, detail);
        let tail: Vec<Event> = log[log.len() - 3..]
            .iter()
            .map(|r| r.event.clone())
            .collect();
        assert_eq!(tail, [unknown("c1"), stopping, ended], "{effect:?}");
        assert_eq!(
            ready(journal.read(&input.run, Seq::new(0))).unwrap(),
            log,
            "{effect:?}: the worker wrote after the stop"
        );
        assert_eq!(fold(&input.run, &log).unwrap(), stopped, "{effect:?}");
        assert!(
            matches!(driven, Ok(Outcome::Done(ref state)) if *state == stopped),
            "{effect:?}: {driven:?}"
        );
    }
}

#[test]
fn stop_on_a_missing_run_writes_nothing() {
    let mut worker = agent(vec![], ToolRegistry::new(), HookList::new());
    let missing = RunId::new("missing");
    let err = ready(worker.stop(&missing, StopReason::Cancelled, None)).unwrap_err();
    assert!(
        matches!(err, HarnessError::NoSuchRun)
            && ready(worker.journal.read(&missing, Seq::new(0)))
                .unwrap()
                .is_empty()
    );
}

#[test]
fn refuse_journals_a_failed_run_and_calls_no_model() {
    let input = input("refused");
    let detail = "unknown provider: acme";
    let mut worker = agent(vec![], ToolRegistry::new(), HookList::new());
    let state = ready(worker.refuse(&input, StopReason::Failed, Some(detail))).unwrap();
    let log = log_of(&worker, &input.run);
    let [stopping, ended] = ending(StopReason::Failed, detail);
    assert_eq!(log, [started(&input, None), stopping, ended]);
    assert_eq!(
        (state.state, state.stop_detail.as_deref()),
        (State::Failed, Some(detail))
    );

    let again = ready(worker.refuse(&input, StopReason::Failed, Some("other"))).unwrap();
    let Outcome::Done(driven) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("a refused run did not stay done");
    };
    assert_eq!((&again, &driven), (&state, &state));
    assert_eq!(
        (log_of(&worker, &input.run), worker.model.requests().len()),
        (log, 0)
    );
}

#[test]
fn refuse_stops_a_run_that_already_started() {
    let input = input("late-refusal");
    let wait = Wait::User {
        id: WaitId::new("user"),
    };
    let mut hooks = HookList::new();
    hooks.push("await", AlwaysAwait(wait));
    let mut worker = agent(
        vec![Ok(call("c1", "grep"))],
        grep(&Arc::new(AtomicUsize::new(0))),
        hooks,
    );
    let Outcome::Parked(_) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("the user wait did not park");
    };
    let state = ready(worker.refuse(&input, StopReason::Failed, Some("space gone"))).unwrap();
    let log = log_of(&worker, &input.run);
    assert_eq!(
        log[log.len() - 2..],
        ending(StopReason::Failed, "space gone")
    );
    assert_eq!(
        log.iter()
            .filter(|event| matches!(event, Event::RunStarted { .. }))
            .count(),
        1
    );
    assert_eq!(state.state, State::Failed);
}

/// Fails the append `left` appends from now, and every one after it, as a
/// worker that dies there would. When `lands`, that append is written first.
pub(super) struct Crash {
    inner: MemJournal,
    plan: Mutex<Option<(usize, bool)>>,
    pub(super) appends: AtomicUsize,
}

impl Crash {
    pub(super) fn new() -> Self {
        Self {
            inner: MemJournal::new(),
            plan: Mutex::new(None),
            appends: AtomicUsize::new(0),
        }
    }

    pub(super) fn arm(&self, left: usize, lands: bool) {
        *self.plan.lock().unwrap() = Some((left, lands));
    }

    pub(super) fn disarm(&self) {
        *self.plan.lock().unwrap() = None;
    }
}

impl Journal for Crash {
    fn append(
        &self,
        run: &RunId,
        expected: Seq,
        epoch: Epoch,
        idem: &IdemKey,
        at: Timestamp,
        events: &[Event],
    ) -> impl Future<Output = Result<Seq, HarnessError>> + Send {
        let mut plan = self.plan.lock().unwrap();
        let append = || {
            let seq = ready(self.inner.append(run, expected, epoch, idem, at, events))?;
            self.appends.fetch_add(1, Ordering::SeqCst);
            Ok(seq)
        };
        std::future::ready(match plan.as_mut() {
            Some((0, lands)) => {
                if std::mem::take(lands) {
                    append().unwrap();
                }
                Err(HarnessError::Unavailable("crash".into()))
            }
            Some((left, _)) => {
                *left -= 1;
                append()
            }
            None => append(),
        })
    }

    fn read(
        &self,
        run: &RunId,
        after: Seq,
    ) -> impl Future<Output = Result<Vec<Recorded>, HarnessError>> + Send {
        self.inner.read(run, after)
    }
}

type Crashing = Agent<Crash, ScriptedProvider, Manual, NoopWaker, NoopEngine>;

#[derive(Clone, Copy, Debug)]
enum Case {
    Refuse,
    Parked,
    DeadReads,
    Child,
}

/// A worker holding the run `case` ends, and every run whose log it changes.
fn before(case: Case) -> (Crashing, Vec<RunId>) {
    let worker = |replies: Vec<Result<Response, ModelError>>, tools: ToolRegistry| {
        test_agent(
            Crash::new(),
            ScriptedProvider::new(replies),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(tools)
    };
    match case {
        Case::Refuse => (
            worker(vec![], ToolRegistry::new()),
            vec![RunId::new("sweep")],
        ),
        Case::Parked => {
            let wait = Wait::Approval {
                id: WaitId::new("approve"),
                call: CallId::new("c1"),
            };
            let hits = Arc::new(AtomicUsize::new(0));
            let mut parked =
                worker(vec![Ok(call("c1", "grep"))], grep(&hits)).with_hooks(await_hooks(wait));
            ready(parked.run(&input("sweep"), &CancelToken::new())).unwrap();
            (parked, vec![RunId::new("sweep")])
        }
        Case::DeadReads => {
            let mut dead = worker(vec![Ok(reads(&["c1", "c2"]))], stuck(Effect::Read));
            die_mid_call(dead.run(&input("sweep"), &CancelToken::new()));
            (dead, vec![RunId::new("sweep")])
        }
        Case::Child => {
            let replies = vec![Ok(spawn_call("c1", "look")), Ok(text("parent"))];
            let mut parent = worker(replies, ToolRegistry::new());
            let input = input_background("sweep");
            ready(parent.run(&input, &CancelToken::new())).unwrap();
            (parent, vec![input.run, RunId::new("child:sweep:1:c1")])
        }
    }
}

fn end(case: Case, worker: &mut Crashing) -> Result<RunState, HarnessError> {
    let why = Some("gone");
    match case {
        Case::Refuse => ready(worker.refuse(&input("sweep"), StopReason::Failed, why)),
        Case::Parked | Case::DeadReads => {
            ready(worker.stop(&RunId::new("sweep"), StopReason::Failed, why))
        }
        Case::Child => {
            ready(worker.stop(&RunId::new("child:sweep:1:c1"), StopReason::Cancelled, why))
        }
    }
}

#[test]
fn a_crash_at_any_write_of_a_stop_or_refusal_ends_the_run_the_same() {
    for case in [Case::Refuse, Case::Parked, Case::DeadReads, Case::Child] {
        let (mut clean, runs) = before(case);
        let at = clean.journal.appends.load(Ordering::SeqCst);
        let want = end(case, &mut clean).unwrap();
        let writes = clean.journal.appends.load(Ordering::SeqCst) - at;
        let logs = |worker: &Crashing| -> Vec<Vec<Event>> {
            runs.iter().map(|run| log_of(worker, run)).collect()
        };
        let want_logs = logs(&clean);
        assert!(
            writes >= 2 + usize::from(matches!(case, Case::Child)),
            "{case:?}: {writes}"
        );

        for k in 0..writes {
            for lands in [false, true] {
                let (mut worker, _) = before(case);
                worker.journal.arm(k, lands);
                let crashed = end(case, &mut worker);
                assert!(
                    matches!(crashed, Err(HarnessError::Unavailable(_))),
                    "{case:?} k={k} lands={lands}: {crashed:?}"
                );
                worker.journal.disarm();
                let state = end(case, &mut worker).expect("the rerun ends the run");
                assert_eq!(state, want, "{case:?} k={k} lands={lands}");
                assert_eq!(logs(&worker), want_logs, "{case:?} k={k} lands={lands}");
                let again = end(case, &mut worker).unwrap();
                assert_eq!(
                    (again, logs(&worker)),
                    (want.clone(), want_logs.clone()),
                    "{case:?} k={k} lands={lands}: a second rerun wrote"
                );
            }
        }
    }
}

#[test]
fn a_cancelled_child_with_spend_reports_to_its_parent_once() {
    let mut reply = call("c1", "grep");
    reply.usage = Usage {
        input: 5,
        output: 2,
        ..Usage::default()
    };
    let mut worker = test_agent(
        MemJournal::new(),
        ScriptedProvider::new(vec![
            Ok(spawn_call("c1", "look")),
            Ok(text("parent")),
            Ok(reply),
        ]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_tools(grep(&Arc::new(AtomicUsize::new(0))))
    .with_hook("await-grep", AwaitSeq("grep"));
    let input = input_background("parent");
    ready(worker.run(&input, &CancelToken::new())).unwrap();
    let child = RunId::new("child:parent:1:c1");
    let Outcome::Parked(_) = ready(worker.run_child(&child, &CancelToken::new())).unwrap() else {
        panic!("the child did not park on its user wait");
    };

    ready(worker.cancel_child(&input.run, &child)).unwrap();
    let Outcome::Done(ended) = ready(worker.run_child(&child, &CancelToken::new())).unwrap() else {
        panic!("a cancelled child did not stay done");
    };
    let reported: Vec<(StopReason, u64)> = log_of(&worker, &input.run)
        .iter()
        .filter_map(|event| match event {
            Event::ChildCompleted { completion } => {
                Some((completion.reason, completion.usage.total()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        (ended.stop, reported),
        (
            Some(StopReason::Cancelled),
            vec![(StopReason::Cancelled, 7)]
        )
    );
}

/// Plans a compaction only when one is due now, and cannot summarize.
struct Unsummarizable;

impl crate::Compactor for Unsummarizable {
    fn plan(&self, state: &RunState, now: bool) -> Option<CompactionPlan> {
        now.then(|| CompactionPlan {
            from: 0,
            to: 1,
            request: Request {
                model: "m".into(),
                messages: state.history[..1].to_vec(),
                tools: Vec::new(),
                max_tokens: None,
                temperature: None,
                response_format: None,
            },
        })
    }

    fn summarize<'a>(
        &'a self,
        _: &'a ModelContext,
        _: Request,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<Response, ModelError>> + Send + 'a>> {
        Box::pin(std::future::ready(Err(ModelError {
            message: "summary model down".into(),
            ..fail(ErrorClass::Transient, None)
        })))
    }
}

struct Block(&'static str);

impl Hooks for Block {
    fn check_output<'a>(&'a self, _: &'a RunState, _: &'a str) -> HookFuture<'a, Option<Verdict>> {
        hook_ready(Some(Verdict::Block {
            reason: self.0.into(),
        }))
    }
}

#[test]
fn each_failure_stop_journals_why() {
    let too_long = || Err(fail(ErrorClass::ContextLength, None));
    let retry = || {
        let mut hooks = HookList::new();
        hooks.push("retry", Retry(Duration::ZERO));
        hooks
    };
    let mut block = HookList::new();
    block.push("block", Block("names a customer"));
    let cases: [(&str, TestAgent, StopReason, &str); 3] = [
        (
            "no-plan",
            agent(vec![too_long()], ToolRegistry::new(), retry()),
            StopReason::Failed,
            "context too long: nothing to compact",
        ),
        (
            "summary-fails",
            agent(vec![too_long()], ToolRegistry::new(), retry()).with_compactor(Unsummarizable),
            StopReason::Failed,
            "compaction failed: transient: summary model down",
        ),
        (
            "blocked",
            agent(vec![Ok(text("ada"))], ToolRegistry::new(), block),
            StopReason::Guardrail,
            "names a customer",
        ),
    ];
    for (name, mut worker, reason, detail) in cases {
        let input = input(name);
        let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
            panic!("{name}: the run did not end");
        };
        assert_eq!(
            log_of(&worker, &input.run).last(),
            Some(&Event::RunEnded {
                reason,
                output: None,
                detail: Some(detail.into()),
            }),
            "{name}"
        );
        assert_eq!(state.stop_detail.as_deref(), Some(detail), "{name}");
    }
}
