use std::sync::atomic::AtomicBool;
use std::task::{Context, Poll, Wake};
use std::time::Instant;

use super::*;
use crate::{Delta, DeltaKind};

/// Polls on this thread and parks until a waker fires, so a token fired from
/// another thread is what wakes the run.
fn block_on<F: Future>(fut: F) -> F::Output {
    struct Unpark(std::thread::Thread);
    impl Wake for Unpark {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = std::task::Waker::from(Arc::new(Unpark(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut fut = std::pin::pin!(fut);
    loop {
        if let Poll::Ready(value) = fut.as_mut().poll(&mut cx) {
            return value;
        }
        std::thread::park();
    }
}

type OnCall = Box<dyn Fn(&ModelContext) + Send + Sync>;

/// Replays `replies`, except call `stall`, which runs `on_stall` and never returns.
struct Stall {
    replies: ScriptedProvider,
    stall: usize,
    calls: AtomicUsize,
    on_stall: OnCall,
}

impl Stall {
    fn new(
        replies: Vec<Result<Response, ModelError>>,
        stall: usize,
        on_stall: impl Fn(&ModelContext) + Send + Sync + 'static,
    ) -> Self {
        Self {
            replies: ScriptedProvider::new(replies),
            stall,
            calls: AtomicUsize::new(0),
            on_stall: Box::new(on_stall),
        }
    }
}

impl ModelProvider for Stall {
    fn complete(
        &self,
        ctx: &ModelContext,
        req: Request,
    ) -> impl Future<Output = Result<Response, ModelError>> + Send {
        let stalls = self.calls.fetch_add(1, Ordering::SeqCst) == self.stall;
        if stalls {
            (self.on_stall)(ctx);
        }
        let reply = (!stalls).then(|| self.replies.complete(ctx, req));
        async move {
            match reply {
                Some(reply) => reply.await,
                None => std::future::pending().await,
            }
        }
    }
}

/// A tool that runs `on_call` and never returns.
struct Hang {
    spec: ToolSpec,
    hits: Arc<AtomicUsize>,
    on_call: Box<dyn Fn() + Send + Sync>,
}

fn hang(
    effect: Effect,
    hits: &Arc<AtomicUsize>,
    on_call: impl Fn() + Send + Sync + 'static,
) -> Hang {
    Hang {
        spec: ToolSpec {
            name: "hang".into(),
            description: "never returns".into(),
            parameters: None,
            risk: Risk::Write,
            effect,
            reveal: crate::RevealPaths::default(),
            untrusted: false,
        },
        hits: hits.clone(),
        on_call: Box::new(on_call),
    }
}

impl Tool for Hang {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(
        &'a self,
        _: &'a CallId,
        _: &'a IdemKey,
        _: &'a serde_json::Value,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send + 'a>> {
        self.hits.fetch_add(1, Ordering::SeqCst);
        (self.on_call)();
        Box::pin(std::future::pending())
    }
}

fn tools(list: Vec<Box<dyn Tool>>) -> ToolRegistry {
    let mut tools = ToolRegistry::new();
    for tool in list {
        tools.add(tool).unwrap();
    }
    tools
}

fn calls(ids: &[(&str, &str)]) -> Response {
    let mut reply = call(ids[0].0, ids[0].1);
    for (id, name) in &ids[1..] {
        reply.tool_calls.extend(call(id, name).tool_calls);
    }
    reply
}

fn fires(token: &CancelToken, detail: &'static str) -> impl Fn() + Send + Sync + 'static {
    let token = token.clone();
    move || token.cancel(Some(detail))
}

fn log_of<J: Journal, M>(
    worker: &Agent<J, M, Manual, NoopWaker, NoopEngine>,
    run: &RunId,
) -> Vec<Recorded> {
    ready(worker.journal.read(run, Seq::new(0))).unwrap()
}

fn events(log: &[Recorded]) -> Vec<Event> {
    log.iter().map(|rec| rec.event.clone()).collect()
}

fn stop(detail: &str) -> [Event; 2] {
    [
        Event::RunStopping {
            reason: StopReason::Cancelled,
            hook: None,
            detail: Some(detail.into()),
        },
        Event::RunEnded {
            reason: StopReason::Cancelled,
            output: None,
            detail: Some(detail.into()),
        },
    ]
}

fn cancelled(call: &str) -> Event {
    Event::ToolDone {
        call: CallId::new(call),
        outcome: ToolOutcome::Cancelled,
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

#[test]
fn a_tool_that_never_returns_ends_cancelled_when_the_token_fires() {
    let input = input("cancel-tool");
    let (token, hits) = (CancelToken::new(), Arc::new(AtomicUsize::new(0)));
    let mut worker = agent(
        vec![Ok(calls(&[("c1", "hang"), ("c2", "ping")]))],
        tools(vec![
            Box::new(hang(Effect::Idempotent, &hits, || {})),
            Box::new(Ping),
        ]),
        HookList::new(),
    );
    let firing = {
        let token = token.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            token.cancel(Some("paused"));
        })
    };
    let started = Instant::now();
    let Outcome::Done(state) = block_on(worker.run(&input, &token)).unwrap() else {
        panic!("a cancelled run did not end");
    };
    assert!(started.elapsed() < Duration::from_secs(5));
    firing.join().unwrap();

    let log = log_of(&worker, &input.run);
    let [stopping, ended] = stop("paused");
    assert_eq!(
        events(&log[log.len() - 3..]),
        [cancelled("c1"), stopping, ended]
    );
    assert_eq!(
        (state.state, state.stop, state.stop_detail.as_deref()),
        (State::Stopped, Some(StopReason::Cancelled), Some("paused"))
    );
    assert_eq!(
        tool_replies(&state),
        [("c1", "cancelled"), ("c2", "skipped")]
    );
    assert_eq!(hits.load(Ordering::SeqCst), 1);

    let Outcome::Done(again) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("an ended run did not stay done");
    };
    assert_eq!((again, log_of(&worker, &input.run)), (state, log));
}

#[test]
fn a_cancelled_model_call_records_no_model_done_and_is_not_retried() {
    let input = input("cancel-model");
    let token = CancelToken::new();
    let provider = Stall::new(vec![], 0, {
        let token = token.clone();
        move |_| token.cancel(Some("person spoke"))
    });
    let mut worker = test_agent(
        MemJournal::new(),
        provider,
        Manual(Mutex::new(Timestamp::new(0))),
    );
    let Outcome::Done(state) = ready(worker.run(&input, &token)).unwrap() else {
        panic!("a cancelled model call did not end the run");
    };
    let log = log_of(&worker, &input.run);
    let kinds: Vec<EventKind> = log.iter().map(|rec| rec.event.kind()).collect();
    assert_eq!(
        kinds,
        [
            EventKind::RunStarted,
            EventKind::RunClaimed,
            EventKind::BeforeRunPassed,
            EventKind::ModelStarted,
            EventKind::RunStopping,
            EventKind::RunEnded,
        ]
    );
    assert_eq!(events(&log[log.len() - 2..]), stop("person spoke"));
    assert_eq!(state.stop, Some(StopReason::Cancelled));

    let Outcome::Done(_) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("a rerun did not stay done");
    };
    assert_eq!(worker.model.calls.load(Ordering::SeqCst), 1);
    assert_eq!(log_of(&worker, &input.run), log);
}

#[test]
fn a_cancelled_once_tool_parks_on_its_unknown_outcome_until_answered() {
    let input = input("cancel-once");
    let (token, hits) = (CancelToken::new(), Arc::new(AtomicUsize::new(0)));
    let mut worker = agent(
        vec![Ok(call("c1", "hang"))],
        tools(vec![Box::new(hang(
            Effect::Once,
            &hits,
            fires(&token, "redirect"),
        ))]),
        HookList::new(),
    );
    let Outcome::Parked(parked) = ready(worker.run(&input, &token)).unwrap() else {
        panic!("a cancelled once tool did not park");
    };
    let log = log_of(&worker, &input.run);
    assert_eq!(
        log.last().unwrap().event,
        Event::ToolLost {
            call: CallId::new("c1")
        }
    );
    let [Wait::UnknownOutcome { id, call }] = parked.waits.as_slice() else {
        panic!("no unknown outcome wait: {:?}", parked.waits);
    };
    assert_eq!(call.as_str(), "c1");

    let Outcome::Parked(_) = ready(worker.run(&input, &token)).unwrap() else {
        panic!("a fired token ended the run over an unanswered unknown outcome");
    };
    assert_eq!(log_of(&worker, &input.run), log);

    ready(worker.resolve_wait(&input.run, id, Signal::value("outcome unknown", None))).unwrap();
    let Outcome::Done(state) = ready(worker.run(&input, &token)).unwrap() else {
        panic!("an answered unknown outcome did not let the cancel end the run");
    };
    let log = log_of(&worker, &input.run);
    assert_eq!(events(&log[log.len() - 2..]), stop("redirect"));
    assert_eq!(tool_replies(&state), [("c1", "outcome unknown")]);
    assert_eq!(hits.load(Ordering::SeqCst), 1);
}

#[test]
fn a_cancelled_call_streams_nothing_more_to_the_sink() {
    let input = input("cancel-deltas");
    let token = CancelToken::new();
    let (pushed, quit) = (
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicBool::new(false)),
    );
    let provider = Stall::new(vec![], 0, {
        let (pushed, quit) = (pushed.clone(), quit.clone());
        move |ctx| {
            let (deltas, pushed, quit) = (ctx.deltas.clone(), pushed.clone(), quit.clone());
            std::thread::spawn(move || {
                while !quit.load(Ordering::SeqCst) {
                    deltas.text("x");
                    pushed.fetch_add(1, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(1));
                }
            });
        }
    });
    let seen = Arc::new(AtomicUsize::new(0));
    let sink = {
        let (seen, token) = (seen.clone(), token.clone());
        move |_: Delta| {
            if seen.fetch_add(1, Ordering::SeqCst) + 1 == 3 {
                token.cancel(Some("paused"));
            }
        }
    };
    let mut worker = test_agent(
        MemJournal::new(),
        provider,
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_delta_sink(sink);
    let Outcome::Done(_) = block_on(worker.run(&input, &token)).unwrap() else {
        panic!("a cancelled streaming call did not end the run");
    };
    let (shown, sent) = (seen.load(Ordering::SeqCst), pushed.load(Ordering::SeqCst));
    std::thread::sleep(Duration::from_millis(50));
    let more = pushed.load(Ordering::SeqCst);
    quit.store(true, Ordering::SeqCst);
    assert!(shown >= 3, "{shown}");
    assert!(
        more > sent,
        "the provider stopped pushing, so the test proves nothing"
    );
    assert_eq!(seen.load(Ordering::SeqCst), shown);
}

#[test]
fn a_dropped_run_streams_nothing_more_to_the_sink() {
    let input = input("drop-deltas");
    let held = Arc::new(Mutex::new(None::<Deltas>));
    let provider = Stall::new(vec![], 0, {
        let held = held.clone();
        move |ctx| *held.lock().unwrap() = Some(ctx.deltas.clone())
    });
    let seen = Arc::new(Mutex::new(Vec::new()));
    let sink = {
        let seen = seen.clone();
        move |delta: Delta| {
            let DeltaKind::Text(text) = delta.kind;
            seen.lock().unwrap().push(text);
        }
    };
    let mut worker = test_agent(
        MemJournal::new(),
        provider,
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_delta_sink(sink);
    let token = CancelToken::new();
    let mut run = Box::pin(worker.run(&input, &token));
    let waker = std::task::Waker::noop();
    assert!(
        run.as_mut()
            .poll(&mut Context::from_waker(waker))
            .is_pending()
    );
    let deltas = held.lock().unwrap().clone().expect("the model was called");
    deltas.text("a");
    drop(run);
    deltas.text("b");
    assert_eq!(*seen.lock().unwrap(), ["a"]);
}

/// Records each delta's text.
fn text_sink() -> (
    Arc<Mutex<Vec<String>>>,
    impl Fn(Delta) + Send + Sync + 'static,
) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let sink = {
        let seen = seen.clone();
        move |delta: Delta| {
            let DeltaKind::Text(text) = delta.kind;
            seen.lock().unwrap().push(text);
        }
    };
    (seen, sink)
}

#[test]
fn text_pushed_after_cancel_returns_skips_the_sink_before_the_runner_polls() {
    let input = input("cancel-unpolled");
    let held = Arc::new(Mutex::new(None::<Deltas>));
    let provider = Stall::new(vec![], 0, {
        let held = held.clone();
        move |ctx| *held.lock().unwrap() = Some(ctx.deltas.clone())
    });
    let (seen, sink) = text_sink();
    let mut worker = test_agent(
        MemJournal::new(),
        provider,
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_delta_sink(sink);
    let token = CancelToken::new();
    let mut run = Box::pin(worker.run(&input, &token));
    let waker = std::task::Waker::noop();
    assert!(
        run.as_mut()
            .poll(&mut Context::from_waker(waker))
            .is_pending()
    );
    let deltas = held.lock().unwrap().clone().expect("the model was called");
    deltas.text("a");
    token.cancel(Some("paused"));
    deltas.text("b");
    assert_eq!(*seen.lock().unwrap(), ["a"]);
}

/// Pushes "a", fires the token as a host thread would mid-poll, pushes "b"
/// and finishes, all in one poll, as a provider reading buffered chunks does.
struct FireMidPoll(CancelToken);

impl ModelProvider for FireMidPoll {
    fn complete(
        &self,
        ctx: &ModelContext,
        _: Request,
    ) -> impl Future<Output = Result<Response, ModelError>> + Send {
        let (deltas, token) = (ctx.deltas.clone(), self.0.clone());
        async move {
            deltas.text("a");
            token.cancel(Some("STOP"));
            deltas.text("b");
            Ok(text("ab"))
        }
    }
}

#[test]
fn a_call_that_finishes_in_the_poll_the_token_fires_sends_no_more_text_or_tail() {
    let input = input("cancel-in-poll");
    let token = CancelToken::new();
    let (seen, sink) = text_sink();
    let mut worker = test_agent(
        MemJournal::new(),
        FireMidPoll(token.clone()),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_guard(super::Shout { streams: true })
    .with_delta_sink(sink);
    let Outcome::Done(_) = ready(worker.run(&input, &token)).unwrap() else {
        panic!("a cancelled run did not end");
    };
    assert_eq!(*seen.lock().unwrap(), ["A"]);
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    assert!(log.iter().all(|r| r.event.kind() != EventKind::ModelDone));
    assert_eq!(events(&log[log.len() - 2..]), stop("STOP"));
}

#[test]
fn cancel_returns_only_after_a_delta_in_delivery_reached_the_sink() {
    let input = input("cancel-in-delivery");
    let held = Arc::new(Mutex::new(None::<Deltas>));
    let provider = Stall::new(vec![], 0, {
        let held = held.clone();
        move |ctx| *held.lock().unwrap() = Some(ctx.deltas.clone())
    });
    let (entered, delivered) = (
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicBool::new(false)),
    );
    let sink = {
        let (entered, delivered) = (entered.clone(), delivered.clone());
        move |_: Delta| {
            entered.store(true, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(100));
            delivered.store(true, Ordering::SeqCst);
        }
    };
    let mut worker = test_agent(
        MemJournal::new(),
        provider,
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_delta_sink(sink);
    let token = CancelToken::new();
    let mut run = Box::pin(worker.run(&input, &token));
    let waker = std::task::Waker::noop();
    assert!(
        run.as_mut()
            .poll(&mut Context::from_waker(waker))
            .is_pending()
    );
    let deltas = held.lock().unwrap().clone().expect("the model was called");
    let pushing = std::thread::spawn(move || deltas.text("a"));
    while !entered.load(Ordering::SeqCst) {
        std::thread::yield_now();
    }
    token.cancel(Some("paused"));
    assert!(delivered.load(Ordering::SeqCst));
    pushing.join().unwrap();
}

/// A [`MemJournal`] that a second worker in the test can append to.
struct Shared(Arc<MemJournal>);

impl Journal for Shared {
    fn append(
        &self,
        run: &RunId,
        expected: Seq,
        epoch: Epoch,
        idem: &IdemKey,
        at: Timestamp,
        events: &[Event],
    ) -> impl Future<Output = Result<Seq, HarnessError>> + Send {
        self.0.append(run, expected, epoch, idem, at, events)
    }

    fn read(
        &self,
        run: &RunId,
        after: Seq,
    ) -> impl Future<Output = Result<Vec<Recorded>, HarnessError>> + Send {
        self.0.read(run, after)
    }
}

#[test]
fn a_takeover_claim_fences_the_cancel_bookkeeping() {
    let input = input("lease-lost");
    let (token, hits) = (CancelToken::new(), Arc::new(AtomicUsize::new(0)));
    let journal = Arc::new(MemJournal::new());
    let takeover = {
        let (journal, run, token) = (journal.clone(), input.run.clone(), token.clone());
        move || {
            let state = fold(&run, &ready(journal.read(&run, Seq::new(0))).unwrap()).unwrap();
            let epoch = Epoch::new(state.epoch.as_u64() + 1);
            let claim = [Event::RunClaimed { epoch }];
            let key = IdemKey::new("takeover");
            ready(journal.append(&run, state.seq, epoch, &key, Timestamp::new(0), &claim)).unwrap();
            token.cancel(Some("lease lost"));
        }
    };
    let mut worker = test_agent(
        Shared(journal.clone()),
        ScriptedProvider::new(vec![Ok(call("c1", "hang"))]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_tools(tools(vec![Box::new(hang(
        Effect::Idempotent,
        &hits,
        takeover,
    ))]));
    let err = ready(worker.run(&input, &token)).unwrap_err();
    let log = ready(journal.read(&input.run, Seq::new(0))).unwrap();
    let Event::RunClaimed { epoch } = log.last().unwrap().event else {
        panic!(
            "the fenced worker wrote after the takeover: {:?}",
            log.last()
        );
    };
    assert!(
        matches!(err, HarnessError::Fenced(at) if at == epoch),
        "{err}"
    );
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum At {
    BeforeRun,
    Context,
    BeforeModel,
    AfterModel,
    Recover,
    BeforeTool,
    AfterTool,
    CheckOutput,
}

/// Fires the token from inside one hook and decides nothing.
struct FireAt(At, CancelToken);

impl FireAt {
    fn fire(&self, at: At) {
        if self.0 == at {
            self.1.cancel(Some("from a hook"));
        }
    }
}

impl Hooks for FireAt {
    fn before_run<'a>(
        &'a self,
        _: &'a RunState,
        _: &'a RunInput,
    ) -> HookFuture<'a, Option<StopReason>> {
        self.fire(At::BeforeRun);
        hook_ready(None)
    }

    fn context<'a>(
        &'a self,
        _: &'a RunState,
        _: &'a [Message],
    ) -> HookFuture<'a, Option<HistoryEdit>> {
        self.fire(At::Context);
        hook_ready(None)
    }

    fn before_model<'a>(&'a self, _: &'a RunState, _: &'a mut Request) -> HookFuture<'a, ()> {
        self.fire(At::BeforeModel);
        hook_ready(())
    }

    fn after_model<'a>(&'a self, _: &'a RunState, _: &'a mut Message) -> HookFuture<'a, ()> {
        self.fire(At::AfterModel);
        hook_ready(())
    }

    fn recover<'a>(
        &'a self,
        _: &'a RunState,
        _: &'a ModelError,
    ) -> HookFuture<'a, Option<Recovery>> {
        self.fire(At::Recover);
        hook_ready(None)
    }

    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        _: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        self.fire(At::BeforeTool);
        hook_ready(None)
    }

    fn after_tool<'a>(
        &'a self,
        _: &'a RunState,
        _: &'a ToolCall,
        _: &'a mut ToolOutcome,
    ) -> HookFuture<'a, ()> {
        self.fire(At::AfterTool);
        hook_ready(())
    }

    fn check_output<'a>(&'a self, _: &'a RunState, _: &'a str) -> HookFuture<'a, Option<Verdict>> {
        self.fire(At::CheckOutput);
        hook_ready(None)
    }
}

/// Records each event a sink sees and whether the token had fired by then.
struct Watch(Arc<Mutex<Vec<(bool, Event)>>>, CancelToken);

impl EventSink for Watch {
    fn emit<'a>(&'a self, _: &'a RunId, recorded: &'a Recorded) -> crate::SinkFuture<'a> {
        let fired = self.1.is_cancelled();
        self.0.lock().unwrap().push((fired, recorded.event.clone()));
        Box::pin(std::future::ready(Ok(())))
    }
}

#[test]
fn once_the_token_fires_only_the_stop_is_appended() {
    let [stopping, ended] = stop("from a hook");
    let tail = vec![stopping, ended];
    let ping_cancelled = [vec![cancelled("c1")], tail.clone()].concat();
    let cases = [
        (At::BeforeRun, Ok(text("done")), tail.clone()),
        (At::Context, Ok(text("done")), tail.clone()),
        (At::BeforeModel, Ok(text("done")), tail.clone()),
        (At::AfterModel, Ok(text("done")), tail.clone()),
        (At::Recover, Err(boom()), tail.clone()),
        (At::BeforeTool, Ok(call("c1", "ping")), tail.clone()),
        (At::AfterTool, Ok(call("c1", "ping")), ping_cancelled),
        (At::CheckOutput, Ok(text("done")), tail.clone()),
    ];
    for (at, reply, want) in cases {
        let input = input("hooked");
        let token = CancelToken::new();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut hooks = HookList::new();
        hooks.push("fire", FireAt(at, token.clone()));
        let mut worker = agent(
            vec![reply, Ok(text("done"))],
            tools(vec![Box::new(Ping)]),
            hooks,
        )
        .with_sink(Watch(seen.clone(), token.clone()));
        let Outcome::Done(state) = ready(worker.run(&input, &token)).unwrap() else {
            panic!("{at:?}: the run did not end");
        };
        let after: Vec<Event> = seen
            .lock()
            .unwrap()
            .iter()
            .filter(|(fired, _)| *fired)
            .map(|(_, event)| event.clone())
            .collect();
        assert_eq!(after, want, "{at:?}");
        assert_eq!(state.stop, Some(StopReason::Cancelled), "{at:?}");
    }
}

#[test]
fn a_fired_token_stops_a_run_that_has_not_started_or_waits_for_approval() {
    let token = CancelToken::new();
    token.cancel(Some("space archived"));
    let fresh = input("never-started");
    let mut worker = agent(vec![], ToolRegistry::new(), HookList::new());
    let Outcome::Done(state) = ready(worker.run(&fresh, &token)).unwrap() else {
        panic!("a fired token did not end a fresh run");
    };
    let [stopping, ended] = stop("space archived");
    assert_eq!(
        events(&log_of(&worker, &fresh.run)),
        [started(&fresh), stopping.clone(), ended.clone()]
    );
    assert_eq!(
        (state.state, worker.model.requests().len()),
        (State::Stopped, 0)
    );

    let parked = input("awaits-approval");
    let wait = Wait::Approval {
        id: WaitId::new("approve"),
        call: CallId::new("c1"),
    };
    let mut worker = agent(
        vec![Ok(call("c1", "grep"))],
        grep(&Arc::new(AtomicUsize::new(0))),
        await_hooks(wait),
    );
    let Outcome::Parked(_) = ready(worker.run(&parked, &CancelToken::new())).unwrap() else {
        panic!("the approval did not park");
    };
    let Outcome::Done(state) = ready(worker.run(&parked, &token)).unwrap() else {
        panic!("a fired token did not end a parked run");
    };
    let log = log_of(&worker, &parked.run);
    assert_eq!(events(&log[log.len() - 2..]), [stopping, ended]);
    assert_eq!(
        (state.waits.len(), tool_replies(&state)),
        (0, vec![("c1", "skipped")])
    );
}

/// Drives a cancelled run to its end, answering an unknown outcome the way
/// box-host does, with the same token each time.
fn cancel_to_end<J: Journal>(
    worker: &mut Agent<J, Stall, Manual, NoopWaker, NoopEngine>,
    input: &Input,
    token: &CancelToken,
) -> Result<RunState, HarnessError> {
    loop {
        match ready(worker.run(input, token))? {
            Outcome::Done(state) => return Ok(state),
            Outcome::Parked(state) => {
                let wait = state.waits[0].id().clone();
                let answer = Signal::value("outcome unknown", None);
                ready(worker.resolve_wait(&input.run, &wait, answer))?;
            }
            Outcome::Budget(state) => panic!("step budget at {:?}", state.state),
        }
    }
}

#[test]
fn a_crash_around_the_cancel_resumes_to_the_same_stop() {
    type Build = fn(&CancelToken, &Arc<AtomicUsize>) -> (ToolRegistry, usize);
    let tool_cancel: Build = |token, hits| {
        let tool = hang(Effect::Idempotent, hits, fires(token, "stop"));
        (tools(vec![Box::new(tool)]), usize::MAX)
    };
    let once_cancel: Build = |token, hits| {
        let tool = hang(Effect::Once, hits, fires(token, "stop"));
        (tools(vec![Box::new(tool)]), usize::MAX)
    };
    let model_cancel: Build = |_, _| (ToolRegistry::new(), 0);
    let cases: [(&str, Build); 3] = [
        ("tool", tool_cancel),
        ("once", once_cancel),
        ("model", model_cancel),
    ];
    let replies = vec![Ok(call("c1", "hang"))];
    let provider = |replies: Vec<_>, stall: usize, token: &CancelToken| {
        Stall::new(replies, stall, {
            let token = token.clone();
            move |_| token.cancel(Some("stop"))
        })
    };
    let worker = |journal: CrashJournal,
                  build: Build,
                  replies: Vec<_>,
                  token: &CancelToken,
                  hits: &Arc<AtomicUsize>| {
        let (tools, stall) = build(token, hits);
        test_agent(
            journal,
            provider(replies, stall, token),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(tools)
    };

    for (case, build) in cases {
        let (token, hits) = (CancelToken::new(), Arc::new(AtomicUsize::new(0)));
        let journal = CrashJournal::after(usize::MAX);
        let mut clean = worker(journal, build, replies.clone(), &token, &hits);
        let want = cancel_to_end(&mut clean, &input(case), &token).unwrap();
        let want_log = log_of(&clean, &input(case).run);
        assert_eq!(
            (want.state, want.stop, want.stop_detail.as_deref()),
            (State::Stopped, Some(StopReason::Cancelled), Some("stop")),
            "{case}"
        );

        for k in 0..want_log.len() {
            let (token, hits) = (CancelToken::new(), Arc::new(AtomicUsize::new(0)));
            let input = input(case);
            let mut crashed = worker(
                CrashJournal::after(k),
                build,
                replies.clone(),
                &token,
                &hits,
            );
            let state = match cancel_to_end(&mut crashed, &input, &token) {
                Ok(state) => state,
                Err(HarnessError::Unavailable(_)) => {
                    let log = log_of(&crashed, &input.run);
                    fold(&input.run, &log).expect("a crashed log folds");
                    crashed.journal.clear();
                    let (_, stall) = build(&token, &hits);
                    let left = replies[model_skip(&log).min(replies.len())..].to_vec();
                    crashed.model = provider(left, stall, &token);
                    cancel_to_end(&mut crashed, &input, &token).expect("resume")
                }
                Err(err) => panic!("{case} k={k}: {err}"),
            };
            let log = log_of(&crashed, &input.run);
            assert_eq!(fold(&input.run, &log).unwrap(), state, "{case} k={k}");
            assert_eq!(
                (state.state, state.stop, &state.stop_detail, &state.history),
                (want.state, want.stop, &want.stop_detail, &want.history),
                "{case} k={k}"
            );
            assert_eq!(
                events(&log[log.len() - 2..]),
                events(&want_log[want_log.len() - 2..]),
                "{case} k={k}"
            );
            let ran = hits.load(Ordering::SeqCst);
            assert_eq!(ran, usize::from(case != "model"), "{case} k={k}");
        }
    }
}

/// Asks to fold the first three entries, and every summary hits a rate limit
/// that asks the runner to back off for a minute.
struct RateLimited(Arc<AtomicUsize>);

impl crate::Compactor for RateLimited {
    fn plan(&self, state: &RunState, _: bool) -> Option<CompactionPlan> {
        (state.history.len() >= 5).then(|| CompactionPlan {
            from: 0,
            to: 3,
            request: Request {
                model: "m".into(),
                messages: state.history[..3].to_vec(),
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
        self.0.fetch_add(1, Ordering::SeqCst);
        Box::pin(std::future::ready(Err(ModelError {
            class: crate::ErrorClass::RateLimit,
            retry_after: Some(Duration::from_secs(60)),
            usage: Usage::default(),
            message: "slow down".into(),
        })))
    }
}

/// A clock whose every sleep fires the token and never wakes.
struct Asleep(CancelToken);

impl Clock for Asleep {
    fn now(&self) -> Timestamp {
        Timestamp::new(0)
    }

    fn sleep_until(&self, _: Timestamp) -> impl Future<Output = ()> + Send {
        self.0.cancel(Some("person spoke"));
        std::future::pending()
    }
}

#[test]
fn a_token_fired_during_a_compaction_backoff_stops_the_run_without_waiting() {
    let mut input = input("cancel-compact-backoff");
    input.input.messages = (0..5)
        .map(|i| message(Role::User, format!("m{i}")))
        .collect();
    let token = CancelToken::new();
    let summaries = Arc::new(AtomicUsize::new(0));
    let mut worker = Agent::new(
        MemJournal::new(),
        ScriptedProvider::new(vec![Ok(text("unused"))]),
        Asleep(token.clone()),
    )
    .with_hooks(allow_hooks())
    .with_compactor(RateLimited(summaries.clone()));
    let Outcome::Done(state) = ready(worker.run(&input, &token)).unwrap() else {
        panic!("a cancelled backoff did not end the run");
    };
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    assert_eq!(events(&log[log.len() - 2..]), stop("person spoke"));
    assert_eq!(state.stop, Some(StopReason::Cancelled));
    assert!(
        !log.iter()
            .any(|rec| matches!(rec.event, Event::HistoryEdited { .. }))
    );
    assert_eq!(summaries.load(Ordering::SeqCst), 1);
    assert_eq!(worker.model.remaining(), 1);
}
