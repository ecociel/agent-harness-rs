use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::*;
use crate::testing::ScriptedProvider;
use crate::tool::ToolSpec;
use crate::{
    Effect, ErrorClass, FinishReason, Gate, HarnessError, HistoryEdit, HookFuture, Hooks, Journal,
    MemJournal, Message, ModelError, Part, PartKind, Recovery, Resolution, ResolveError, Response,
    ResponseFormat, Risk, State, Tool, ToolCtx, ToolError, ToolFuture, Usage, hook_ready,
};

type TestAgent<J = MemJournal> = Agent<J, ScriptedProvider, Manual, NoopWaker, NoopEngine>;

struct AllowAll;

impl Hooks for AllowAll {
    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        _: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        hook_ready(Some(Gate::allow()))
    }
}

fn allow_hooks() -> HookList {
    let mut hooks = HookList::new();
    hooks.push_fallback("allow_all", AllowAll);
    hooks
}

fn test_agent<J, M>(
    journal: J,
    model: M,
    clock: Manual,
) -> Agent<J, M, Manual, NoopWaker, NoopEngine> {
    Agent::new(journal, model, clock).with_hooks(allow_hooks())
}

struct Manual(Mutex<Timestamp>);

impl Clock for Manual {
    fn now(&self) -> Timestamp {
        *self.0.lock().unwrap()
    }

    fn sleep_until(&self, until: Timestamp) -> impl Future<Output = ()> + Send {
        let mut now = self.0.lock().unwrap();
        if *now < until {
            *now = until;
        }
        std::future::ready(())
    }
}

struct Once(Arc<AtomicUsize>);

impl Tool for Once {
    fn spec(&self) -> &ToolSpec {
        &SPEC
    }

    fn call<'a>(&'a self, ctx: ToolCtx<'a>, _: &'a serde_json::Value) -> ToolFuture<'a> {
        let call = &ctx.call.id;
        assert_eq!(call.as_str(), "c1");
        self.0.fetch_add(1, Ordering::Relaxed);
        Box::pin(std::future::ready(Ok("42".into())))
    }
}

static SPEC: std::sync::LazyLock<ToolSpec> = std::sync::LazyLock::new(|| ToolSpec {
    name: "grep".into(),
    description: "find".into(),
    parameters: None,
    risk: Risk::Read,
    effect: Effect::Once,
    reveal: crate::RevealPaths::default(),
    untrusted: false,
});

struct Retry(Duration);

impl Hooks for Retry {
    fn recover<'a>(
        &'a self,
        _: &'a RunState,
        _: &'a ModelError,
    ) -> HookFuture<'a, Option<Recovery>> {
        hook_ready(Some(Recovery::Retry { after: self.0 }))
    }
}

/// Awaits the named approval call. Other calls are allowed. A granted
/// approval becomes `Decision::Allow` in fold, so this hook stays pure.
struct AwaitApproval {
    wait: Wait,
}

impl Hooks for AwaitApproval {
    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        call: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        hook_ready(Some(match &self.wait {
            Wait::Approval { call: id, .. } if id == &call.id => {
                Gate::await_wait(self.wait.clone())
            }
            _ => Gate::allow(),
        }))
    }
}

struct Ping;

impl Tool for Ping {
    fn spec(&self) -> &ToolSpec {
        &PING
    }

    fn call<'a>(&'a self, _: ToolCtx<'a>, _: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(std::future::ready(Ok("pong".into())))
    }
}

static PING: std::sync::LazyLock<ToolSpec> = std::sync::LazyLock::new(|| ToolSpec {
    name: "ping".into(),
    description: "pong".into(),
    parameters: None,
    risk: Risk::Read,
    effect: Effect::Read,
    reveal: crate::RevealPaths::default(),
    untrusted: false,
});

/// Fails the (k+1)th append. `clear` lets a resume keep writing.
struct CrashJournal {
    inner: MemJournal,
    left: Mutex<Option<usize>>,
}

impl CrashJournal {
    fn after(k: usize) -> Self {
        Self {
            inner: MemJournal::new(),
            left: Mutex::new(Some(k)),
        }
    }

    fn clear(&self) {
        *self.left.lock().unwrap() = None;
    }
}

impl Journal for CrashJournal {
    fn append(
        &self,
        run: &RunId,
        expected: Seq,
        epoch: Epoch,
        idem: &IdemKey,
        at: Timestamp,
        events: &[Event],
    ) -> impl Future<Output = Result<Seq, HarnessError>> + Send {
        let outcome = (|| {
            let mut left = self.left.lock().unwrap();
            if matches!(*left, Some(0)) {
                return Err(HarnessError::Unavailable("crash".into()));
            }
            let seq = ready(self.inner.append(run, expected, epoch, idem, at, events))?;
            if let Some(n) = left.as_mut() {
                *n -= 1;
            }
            Ok(seq)
        })();
        std::future::ready(outcome)
    }

    fn read(
        &self,
        run: &RunId,
        after: Seq,
    ) -> impl Future<Output = Result<Vec<Recorded>, HarnessError>> + Send {
        self.inner.read(run, after)
    }
}

/// Fails after `left` successful appends on `target` once that run has started.
struct CrashOn {
    inner: MemJournal,
    target: RunId,
    left: Mutex<Option<usize>>,
}

impl Journal for CrashOn {
    fn append(
        &self,
        run: &RunId,
        expected: Seq,
        epoch: Epoch,
        idem: &IdemKey,
        at: Timestamp,
        events: &[Event],
    ) -> impl Future<Output = Result<Seq, HarnessError>> + Send {
        let outcome = (|| {
            if run == &self.target {
                let started = !ready(self.inner.read(run, Seq::new(0)))?.is_empty();
                if started {
                    let mut left = self.left.lock().unwrap();
                    if matches!(*left, Some(0)) {
                        return Err(HarnessError::Unavailable("crash".into()));
                    }
                    let seq = ready(self.inner.append(run, expected, epoch, idem, at, events))?;
                    if let Some(n) = left.as_mut() {
                        *n -= 1;
                    }
                    return Ok(seq);
                }
            }
            ready(self.inner.append(run, expected, epoch, idem, at, events))
        })();
        std::future::ready(outcome)
    }

    fn read(
        &self,
        run: &RunId,
        after: Seq,
    ) -> impl Future<Output = Result<Vec<Recorded>, HarnessError>> + Send {
        self.inner.read(run, after)
    }
}

struct AlwaysAwait(Wait);

impl Hooks for AlwaysAwait {
    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        _: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        hook_ready(Some(Gate::await_wait(self.0.clone())))
    }
}

fn message(role: Role, content: String) -> Message {
    Message {
        role,
        content,
        parts: Vec::new(),
        tool_calls: Vec::new(),
        tool_call_id: None,
        name: None,
        source: None,
        opaque: None,
        failed: false,
    }
}

fn ready<F: Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let waker = std::task::Waker::noop();
    match fut
        .as_mut()
        .poll(&mut std::task::Context::from_waker(waker))
    {
        std::task::Poll::Ready(value) => value,
        std::task::Poll::Pending => panic!("runner future stayed pending"),
    }
}

fn pin() -> Pin {
    Pin {
        schema: 1,
        instructions: String::new(),
        model: "m".into(),
        max_turns: 4,
        max_repairs: 1,
        max_tokens: None,
        budget_tokens: None,
        temperature: None,
        max_child_depth: None,
        max_children: None,
        max_repeat_calls: None,
        max_model_attempts: None,
        max_model_losses: None,
        fallback_models: Vec::new(),
        compact_tokens: None,
        meta: RunMeta::default(),
        response_format: None,
        tools: std::collections::BTreeMap::new(),
        texts: Default::default(),
        stop_on_reject: false,
    }
}

fn input(run: &str) -> Input {
    Input {
        run: RunId::new(run),
        input: RunInput {
            messages: vec![message(Role::User, "hi".into())],
        },
        pin: pin(),
    }
}

fn text(body: &str) -> Response {
    Response {
        text: body.into(),
        tool_calls: vec![],
        finish: FinishReason::Stop,
        usage: Usage::default(),
        opaque: None,
        source: None,
    }
}

fn call(id: &str, name: &str) -> Response {
    Response {
        text: String::new(),
        tool_calls: vec![ToolCall {
            id: CallId::new(id),
            name: name.into(),
            arguments: serde_json::json!({}),
            invalid: None,
        }],
        finish: FinishReason::ToolCalls,
        usage: Usage::default(),
        opaque: None,
        source: None,
    }
}

fn boom() -> ModelError {
    ModelError {
        class: ErrorClass::Transient,
        retry_after: None,
        usage: Usage::default(),
        message: "down".into(),
    }
}

fn agent(
    replies: Vec<Result<Response, ModelError>>,
    tools: ToolRegistry,
    mut hooks: HookList,
) -> TestAgent {
    hooks.push_fallback("allow_all", AllowAll);
    Agent::new(
        MemJournal::new(),
        ScriptedProvider::new(replies),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_tools(tools)
    .with_hooks(hooks)
}

fn grep(hits: &Arc<AtomicUsize>) -> ToolRegistry {
    let mut tools = ToolRegistry::new();
    tools.add(Box::new(Once(hits.clone()))).unwrap();
    tools
}

fn fail(class: ErrorClass, retry_after: Option<Duration>) -> ModelError {
    ModelError {
        class,
        retry_after,
        usage: Usage::default(),
        message: "down".into(),
    }
}

struct Kinds(Arc<Mutex<Vec<EventKind>>>);

impl EventSink for Kinds {
    fn emit<'a>(&'a self, _: &'a RunId, recorded: &'a Recorded) -> crate::SinkFuture<'a> {
        Box::pin(async move {
            self.0.lock().unwrap().push(recorded.event.kind());
            Ok(())
        })
    }
}

/// The run error a sweep expects from a resolution. A wait error fails it.
fn harness(err: ResolveError) -> HarnessError {
    match err {
        ResolveError::Harness(err) => err,
        other => panic!("{other:?}"),
    }
}

fn assert_send<T: Send>(value: T) -> T {
    value
}

#[test]
fn sinks_see_the_journal_in_order_and_the_run_stays_send() {
    let input = input("sink");
    let kinds = Arc::new(Mutex::new(Vec::new()));
    let mut worker = agent(vec![Ok(text("done"))], ToolRegistry::new(), HookList::new());
    worker.sinks.push(Box::new(Kinds(kinds.clone())));
    let Outcome::Done(_) = ready(assert_send(worker.run(&input, &CancelToken::new()))).unwrap()
    else {
        panic!("sink run did not finish");
    };
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    let journaled: Vec<EventKind> = log.iter().map(|rec| rec.event.kind()).collect();
    assert_eq!(*kinds.lock().unwrap(), journaled);
}

struct NamedTool {
    spec: ToolSpec,
    hits: Arc<AtomicUsize>,
}

impl Tool for NamedTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(&'a self, _: ToolCtx<'a>, _: &'a serde_json::Value) -> ToolFuture<'a> {
        self.hits.fetch_add(1, Ordering::Relaxed);
        let name = self.spec.name.clone();
        Box::pin(std::future::ready(Ok(name.into())))
    }
}

fn named(name: &str, risk: Risk, untrusted: bool, hits: &Arc<AtomicUsize>) -> NamedTool {
    NamedTool {
        spec: ToolSpec {
            name: name.into(),
            description: name.into(),
            parameters: None,
            risk,
            effect: Effect::Read,
            reveal: crate::RevealPaths::default(),
            untrusted,
        },
        hits: hits.clone(),
    }
}

#[derive(Clone, Copy)]
enum Mode {
    Allow,
    Deny,
    Ask,
    Again,
    Halt,
}

struct TaintPolicy {
    seen: Arc<AtomicUsize>,
    mode: Mode,
}

impl Hooks for TaintPolicy {
    fn before_tool<'a>(
        &'a self,
        state: &'a RunState,
        call: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        self.seen.fetch_add(1, Ordering::Relaxed);
        if call.name != "shell" {
            return hook_ready(Some(Gate::allow()));
        }
        let ask = || Wait::Approval {
            id: WaitId::new("approve"),
            call: call.id.clone(),
        };
        hook_ready(Some(Gate::from(match (state.tainted, self.mode) {
            (true, Mode::Halt) => Decision::Halt {
                reason: StopReason::Policy,
            },
            (true, Mode::Again) => Decision::Await {
                wait: Wait::Approval {
                    id: WaitId::new("again"),
                    call: call.id.clone(),
                },
            },
            (true, Mode::Deny | Mode::Ask) => Decision::Deny {
                reason: "tainted run".into(),
            },
            (false, Mode::Ask | Mode::Again | Mode::Halt) => Decision::Await { wait: ask() },
            _ => Decision::Allow,
        })))
    }
}

type TaintRun = (
    TestAgent,
    Arc<AtomicUsize>,
    Arc<AtomicUsize>,
    Arc<AtomicUsize>,
);

fn taint_agent(replies: Vec<Result<Response, ModelError>>, mode: Mode) -> TaintRun {
    let hits = || Arc::new(AtomicUsize::new(0));
    let (fetch_hits, shell_hits, seen) = (hits(), hits(), hits());
    let mut tools = ToolRegistry::new();
    tools
        .add(Box::new(named("fetch", Risk::Read, true, &fetch_hits)))
        .unwrap();
    tools
        .add(Box::new(named(
            "shell",
            Risk::Dangerous,
            false,
            &shell_hits,
        )))
        .unwrap();
    let mut hooks = HookList::new();
    hooks.push(
        "policy",
        TaintPolicy {
            seen: seen.clone(),
            mode,
        },
    );
    (agent(replies, tools, hooks), fetch_hits, shell_hits, seen)
}

fn pair(fetch: &str, shell: &str) -> Response {
    Response {
        text: String::new(),
        tool_calls: vec![
            ToolCall {
                id: CallId::new(fetch),
                name: "fetch".into(),
                arguments: serde_json::json!({}),
                invalid: None,
            },
            ToolCall {
                id: CallId::new(shell),
                name: "shell".into(),
                arguments: serde_json::json!({}),
                invalid: None,
            },
        ],
        finish: FinishReason::ToolCalls,
        usage: Usage::default(),
        opaque: None,
        source: None,
    }
}

fn park_then(worker: &mut TestAgent, input: &Input, signal: Signal) -> RunState {
    assert!(matches!(
        ready(worker.run(input, &CancelToken::new())).unwrap(),
        Outcome::Parked(_)
    ));
    ready(worker.signal(
        &input.run,
        &WaitId::new("approve"),
        signal,
        &CancelToken::new(),
    ))
    .unwrap()
}

#[test]
fn an_untrusted_result_taints_and_a_later_shell_is_denied() {
    let input = input("taint");
    let (mut worker, fetch_hits, shell_hits, seen) = taint_agent(
        vec![
            Ok(call("c1", "fetch")),
            Ok(call("c2", "shell")),
            Ok(text("done")),
        ],
        Mode::Deny,
    );
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("taint run did not finish");
    };
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    let denied = log.iter().any(|rec| {
        matches!(
            &rec.event,
            Event::ToolGated { decision: Decision::Deny { reason }, .. }
                if reason == "tainted run"
        )
    });
    assert_eq!(
        (
            state.tainted,
            state.stop,
            fetch_hits.load(Ordering::Relaxed),
            shell_hits.load(Ordering::Relaxed),
            denied,
            log.iter().any(|rec| matches!(
                rec.event,
                Event::ToolDone {
                    untrusted: true,
                    ..
                }
            )),
        ),
        (true, Some(StopReason::Completed), 1, 0, true, true)
    );
    let replay = fold(&input.run, &log).unwrap();
    assert_eq!(
        (replay.tainted, &replay.history),
        (state.tainted, &state.history)
    );
    let calls = seen.load(Ordering::Relaxed);
    ready(worker.run(&input, &CancelToken::new())).unwrap();
    assert_eq!(seen.load(Ordering::Relaxed), calls);
}

#[test]
fn an_approval_granted_before_taint_is_refused_at_execution() {
    let input = input("recheck");
    let (mut worker, fetch_hits, shell_hits, _) =
        taint_agent(vec![Ok(pair("c1", "c2")), Ok(text("done"))], Mode::Ask);
    let state = park_then(&mut worker, &input, Signal::approved(None));
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    let refused = log.iter().any(|rec| {
        matches!(
            &rec.event,
            Event::ToolGated {
                call,
                decision: Decision::Deny { reason },
                ..
            } if call.as_str() == "c2" && reason == "tainted run"
        )
    });
    let started = log
        .iter()
        .any(|rec| matches!(&rec.event, Event::ToolStarted { call, .. } if call.as_str() == "c2"));
    let failed_done = log.iter().any(|rec| {
        matches!(
            &rec.event,
            Event::ToolDone {
                call,
                outcome: ToolOutcome::Failed { .. },
                ..
            } if call.as_str() == "c2"
        )
    });
    assert_eq!(
        (
            state.tainted,
            fetch_hits.load(Ordering::Relaxed),
            shell_hits.load(Ordering::Relaxed),
            refused,
            started,
            failed_done,
        ),
        (true, 1, 0, true, false, false)
    );
}

#[test]
fn a_cut_off_or_refused_reply_stops_the_run_and_replays_the_same() {
    let finished = |mut reply: Response, finish| {
        reply.finish = finish;
        reply
    };
    let hits = Arc::new(AtomicUsize::new(0));
    for (run, reply, reason) in [
        (
            "length",
            finished(text("half an"), FinishReason::Length),
            StopReason::Truncated,
        ),
        (
            "length-call",
            finished(call("c1", "grep"), FinishReason::Length),
            StopReason::Truncated,
        ),
        (
            "refusal",
            finished(text("no"), FinishReason::Refusal),
            StopReason::Refused,
        ),
        (
            "filter",
            finished(text(""), FinishReason::ContentFilter),
            StopReason::Refused,
        ),
    ] {
        let input = input(run);
        let finish = reply.finish;
        let mut worker = agent(
            vec![Ok(reply), Ok(text("unused"))],
            grep(&hits),
            HookList::new(),
        );
        let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
            panic!("{run} did not finish");
        };
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        let kinds: Vec<_> = log.iter().map(|rec| rec.event.kind()).collect();
        assert_eq!(
            kinds[kinds.len() - 2..],
            [EventKind::ModelDone, EventKind::RunEnded],
            "{run}"
        );
        assert!(matches!(
            &log[log.len() - 2].event,
            Event::ModelDone { finish: f, .. } if *f == finish
        ));
        assert_eq!(
            log.last().unwrap().event,
            Event::RunEnded {
                reason,
                output: None,
                detail: None
            },
            "{run}"
        );
        assert_eq!(
            (state.state, state.stop),
            (State::Stopped, Some(reason)),
            "{run}"
        );
        assert_eq!(worker.model.remaining(), 1, "{run}");
        assert!(
            state
                .history
                .iter()
                .all(|m| m.tool_calls.iter().all(|c| state
                    .history
                    .iter()
                    .any(|r| r.tool_call_id.as_ref() == Some(&c.id)))),
            "{run}: every call is answered in the history"
        );
        assert_eq!(fold(&input.run, &log).unwrap(), state, "{run}");
    }
    assert_eq!(hits.load(Ordering::Relaxed), 0);
}

#[test]
fn an_expired_approval_does_not_run_the_tool() {
    let input = input("expired");
    let (mut worker, _, shell_hits, _) =
        taint_agent(vec![Ok(call("c1", "shell")), Ok(text("done"))], Mode::Ask);
    let state = park_then(&mut worker, &input, Signal::expired());
    assert_eq!(
        (
            shell_hits.load(Ordering::Relaxed),
            state.stop,
            state.history.iter().any(|m| m.content == "denied: expired"),
        ),
        (0, Some(StopReason::Completed), true)
    );
}

#[test]
fn an_untainted_shell_still_runs() {
    let input = input("clean");
    let (mut worker, _, shell_hits, _) =
        taint_agent(vec![Ok(call("c1", "shell")), Ok(text("done"))], Mode::Allow);
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("clean run did not finish");
    };
    assert_eq!(
        (
            state.tainted,
            shell_hits.load(Ordering::Relaxed),
            answer(&state).as_deref()
        ),
        (false, 1, Some("done"))
    );
}

#[test]
fn a_tainted_recheck_can_ask_again_without_running() {
    let input = input("ask-again");
    let (mut worker, _, shell_hits, _) =
        taint_agent(vec![Ok(pair("c1", "c2")), Ok(text("done"))], Mode::Again);
    let state = park_then(&mut worker, &input, Signal::approved(None));
    assert_eq!(
        (
            state.state,
            state.tainted,
            shell_hits.load(Ordering::Relaxed),
            state.waits.first().map(|w| w.id().as_str()),
        ),
        (State::Suspended, true, 0, Some("again"))
    );
}

#[test]
fn a_tainted_recheck_halt_stops_the_run_without_calling_the_tool() {
    let input = input("halt");
    let (mut worker, _, shell_hits, seen) =
        taint_agent(vec![Ok(pair("c1", "c2")), Ok(text("done"))], Mode::Halt);
    let state = park_then(&mut worker, &input, Signal::approved(None));
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    let halted = log.iter().any(|rec| {
        matches!(
            &rec.event,
            Event::ToolGated {
                call,
                decision: Decision::Halt { reason: StopReason::Policy },
                ..
            } if call.as_str() == "c2"
        )
    });
    let started = log
        .iter()
        .any(|rec| matches!(&rec.event, Event::ToolStarted { call, .. } if call.as_str() == "c2"));
    assert_eq!(
        (
            state.state,
            state.stop,
            state.tainted,
            shell_hits.load(Ordering::Relaxed),
            halted,
            started,
        ),
        (
            State::Stopped,
            Some(StopReason::Policy),
            true,
            0,
            true,
            false
        )
    );
    let replay = fold(&input.run, &log).unwrap();
    assert_eq!((replay.state, replay.stop), (state.state, state.stop));
    let calls = seen.load(Ordering::Relaxed);
    ready(worker.run(&input, &CancelToken::new())).unwrap();
    assert_eq!(seen.load(Ordering::Relaxed), calls);
}

#[test]
fn a_repeat_cap_stops_before_the_n_plus_one_call() {
    struct Count(Arc<AtomicUsize>);
    impl Tool for Count {
        fn spec(&self) -> &ToolSpec {
            &SPEC
        }
        fn call<'a>(&'a self, _: ToolCtx<'a>, _: &'a serde_json::Value) -> ToolFuture<'a> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Box::pin(std::future::ready(Ok("42".into())))
        }
    }
    let mut input = input("loop");
    input.pin.max_repeat_calls = Some(2);
    let hits = Arc::new(AtomicUsize::new(0));
    let mut tools = ToolRegistry::new();
    tools.add(Box::new(Count(hits.clone()))).unwrap();
    let mut worker = agent(
        vec![
            Ok(call("c1", "grep")),
            Ok(call("c2", "grep")),
            Ok(call("c3", "grep")),
            Ok(text("never")),
        ],
        tools,
        HookList::new(),
    );
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("loop run did not finish");
    };
    assert_eq!(
        (
            state.state,
            state.stop,
            hits.load(Ordering::Relaxed),
            worker.model.remaining()
        ),
        (State::Stopped, Some(StopReason::LoopDetected), 2, 1)
    );
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    let before_stop = log
        .iter()
        .position(|rec| matches!(rec.event, Event::RunStopping { .. }))
        .expect("run stopped");
    let at_gate = fold(&input.run, &log[..before_stop]).unwrap();
    assert_eq!(
        (
            at_gate.state,
            at_gate.repeat.as_ref().map(|r| r.count),
            next(&at_gate, Timestamp::new(0))
        ),
        (
            State::Gate,
            Some(3),
            Step::Limit {
                reason: StopReason::LoopDetected,
            }
        )
    );
}

#[test]
fn a_spent_budget_ends_before_the_next_turn() {
    let mut input = input("budget");
    input.pin.budget_tokens = Some(100);
    let mut spent = call("c1", "grep");
    spent.usage = Usage {
        input: 80,
        output: 30,
        ..Usage::default()
    };
    let hits = Arc::new(AtomicUsize::new(0));
    let mut worker = agent(
        vec![Ok(spent), Ok(text("never"))],
        grep(&hits),
        HookList::new(),
    );
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("budget run did not finish");
    };
    assert_eq!(
        (
            state.state,
            state.stop,
            hits.load(Ordering::Relaxed),
            worker.model.remaining()
        ),
        (State::Stopped, Some(StopReason::BudgetExhausted), 1, 1)
    );
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    let folded = fold(&input.run, &log).unwrap();
    assert_eq!(next(&folded, Timestamp::new(0)), Step::End);
    let before_stop = log
        .iter()
        .position(|rec| matches!(rec.event, Event::RunStopping { .. }))
        .expect("run stopped");
    let at_compose = fold(&input.run, &log[..before_stop]).unwrap();
    assert_eq!(
        (at_compose.state, next(&at_compose, Timestamp::new(0))),
        (
            State::Compose,
            Step::Limit {
                reason: StopReason::BudgetExhausted,
            }
        )
    );
}

#[test]
fn a_text_run_claims_and_finishes() {
    let input = input("run-1");
    let mut worker = agent(vec![Ok(text("done"))], ToolRegistry::new(), HookList::new());
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    let claim = log
        .iter()
        .find_map(|rec| match &rec.event {
            Event::RunClaimed { epoch } => Some(*epoch),
            _ => None,
        })
        .expect("run was claimed");
    assert_eq!((claim, state.epoch), (Epoch::new(1), Epoch::new(1)));
    assert_eq!(
        (state.state, state.stop, answer(&state).as_deref()),
        (State::Done, Some(StopReason::Completed), Some("done"))
    );
}

#[test]
fn sleep_uses_the_clock_and_a_long_retry_parks() {
    let input = input("run-2");
    let mut hooks = HookList::new();
    hooks.push("retry", Retry(Duration::from_secs(1)));
    let mut worker = agent(
        vec![Err(boom()), Ok(text("later"))],
        ToolRegistry::new(),
        hooks,
    );
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("short retry did not finish");
    };
    assert_eq!(
        (worker.clock.now(), answer(&state).as_deref()),
        (Timestamp::new(1_000), Some("later"))
    );

    let mut hooks = HookList::new();
    hooks.push("retry", Retry(Duration::from_secs(31)));
    let mut worker = agent(
        vec![Err(boom()), Ok(text("later"))],
        ToolRegistry::new(),
        hooks,
    );
    assert!(matches!(
        ready(worker.run(&input, &CancelToken::new())).unwrap(),
        Outcome::Parked(_)
    ));
    assert_eq!(
        (worker.clock.now(), worker.model.remaining()),
        (Timestamp::new(0), 1)
    );
}

#[test]
fn a_scripted_run_calls_the_tool_once_and_finishes() {
    let input = input("run-3");
    let hits = Arc::new(AtomicUsize::new(0));
    let mut worker = agent(
        vec![Ok(call("c1", "grep")), Ok(text("done"))],
        grep(&hits),
        HookList::new(),
    );
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    assert_eq!(hits.load(Ordering::Relaxed), 1);
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ToolStarted { call, key, .. }
            if call.as_str() == "c1"
                && key.as_str() == format!("run-3:{}:c1", rec.seq.as_u64() - 1)
    )));
    assert!(state.history.iter().any(|message| message.content == "42"));
    assert_eq!(
        (state.state, state.stop, answer(&state).as_deref()),
        (State::Done, Some(StopReason::Completed), Some("done"))
    );
}

#[test]
fn an_unknown_tool_is_denied_and_the_model_sees_it() {
    let input = input("run-4");
    let mut worker = agent(
        vec![Ok(call("c9", "missing")), Ok(text("after"))],
        ToolRegistry::new(),
        HookList::new(),
    );
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ToolGated {
            decision: Decision::Deny { reason },
            by: None,
            ..
        } if reason == "unknown tool: missing"
    )));
    assert!(state.history.iter().any(|message| {
        message.role == Role::Tool && message.content == "denied: unknown tool: missing"
    }));
    assert!(
        worker
            .model
            .requests()
            .iter()
            .flat_map(|request| &request.messages)
            .any(|message| message.content == "denied: unknown tool: missing")
    );
    assert_eq!(answer(&state).as_deref(), Some("after"));
}

struct SeenByGate(Arc<Mutex<Vec<String>>>);

impl Hooks for SeenByGate {
    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        call: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        self.0.lock().unwrap().push(call.id.as_str().to_owned());
        hook_ready(None)
    }
}

#[test]
fn a_call_with_unreadable_arguments_fails_unrun_and_the_model_reads_why() {
    let input = input("run-invalid");
    let hits = Arc::new(AtomicUsize::new(0));
    let mut batch = call("c1", "grep");
    batch.tool_calls.push(ToolCall {
        id: CallId::new("c2"),
        name: "grep".into(),
        arguments: serde_json::json!("{\"q\": "),
        invalid: Some("invalid JSON in tool arguments: EOF".into()),
    });
    let gated = Arc::new(Mutex::new(Vec::new()));
    let mut hooks = HookList::new();
    hooks.push("seen", SeenByGate(gated.clone()));
    let mut worker = agent(vec![Ok(batch), Ok(text("after"))], grep(&hits), hooks);
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    assert_eq!(hits.load(Ordering::Relaxed), 1);
    let gated = gated.lock().unwrap().clone();
    assert!(!gated.is_empty() && gated.iter().all(|id| id == "c1"));
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    assert!(!log.iter().any(|rec| matches!(
        &rec.event,
        Event::ToolGated { call, .. } | Event::ToolStarted { call, .. } | Event::ToolDone { call, .. }
            if call.as_str() == "c2"
    )));
    let read = worker.model.requests()[1]
        .messages
        .iter()
        .find(|m| m.tool_call_id == Some(CallId::new("c2")))
        .map(|m| (m.role, m.content.clone()));
    assert_eq!(
        read,
        Some((Role::Tool, "invalid JSON in tool arguments: EOF".into()))
    );
    assert_eq!(answer(&state).as_deref(), Some("after"));
    assert_eq!(fold(&input.run, &log).unwrap().history, state.history);
}

fn unreadable_batch() -> Vec<Result<Response, ModelError>> {
    let bad = |id: &str| ToolCall {
        id: CallId::new(id),
        name: "grep".into(),
        arguments: serde_json::json!("{\"q\": "),
        invalid: Some(format!("{id}: invalid JSON in tool arguments")),
    };
    let mut batch = call("c1", "grep");
    batch.tool_calls = vec![bad("c1"), bad("c2")];
    vec![Ok(batch), Ok(text("after"))]
}

#[test]
fn a_reply_whose_every_call_is_unreadable_goes_back_to_the_model() {
    let input = input("run-all-invalid");
    let hits = Arc::new(AtomicUsize::new(0));
    let gated = Arc::new(Mutex::new(Vec::new()));
    let mut hooks = HookList::new();
    hooks.push("seen", SeenByGate(gated.clone()));
    let mut worker = agent(unreadable_batch(), grep(&hits), hooks);
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    assert_eq!(
        (state.state, state.stop, answer(&state).as_deref()),
        (State::Done, Some(StopReason::Completed), Some("after"))
    );
    assert_eq!(hits.load(Ordering::Relaxed), 0);
    assert!(gated.lock().unwrap().is_empty());
    let sent = worker.model.requests();
    let read: Vec<_> = sent[1]
        .messages
        .iter()
        .filter(|m| m.role == Role::Tool)
        .map(|m| (m.tool_call_id.clone().unwrap(), m.content.clone()))
        .collect();
    assert_eq!(
        read,
        [
            (
                CallId::new("c1"),
                "c1: invalid JSON in tool arguments".into()
            ),
            (
                CallId::new("c2"),
                "c2: invalid JSON in tool arguments".into()
            ),
        ]
    );
    let log = journal_of(&worker, &input.run);
    assert_eq!(sent_requests(&log, &input.run), sent);
    assert_eq!(fold(&input.run, &log).unwrap().history, state.history);

    for k in 0..log.len() {
        let mut worker = test_agent(
            CrashJournal::after(k),
            ScriptedProvider::new(unreadable_batch()),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(grep(&hits));
        let mut sent = Vec::new();
        let end = match ready(worker.run(&input, &CancelToken::new())) {
            Err(HarnessError::Unavailable(_)) => {
                let crashed = journal_of(&worker, &input.run);
                sent.extend(worker.model.requests());
                worker.journal.clear();
                worker.model =
                    ScriptedProvider::new(unreadable_batch()[model_skip(&crashed)..].to_vec());
                ready(worker.run(&input, &CancelToken::new()))
            }
            first => first,
        };
        let Ok(Outcome::Done(end)) = end else {
            panic!("k={k}: {end:?}");
        };
        sent.extend(worker.model.requests());
        assert_eq!(end.history, state.history, "k={k}");
        assert_eq!(
            sent_requests(&journal_of(&worker, &input.run), &input.run),
            sent,
            "k={k}"
        );
    }
    assert_eq!(hits.load(Ordering::Relaxed), 0);
}

#[test]
fn a_killed_run_resumes_to_the_same_history_without_calling_once_twice() {
    let input = input("run-5");
    let hits = Arc::new(AtomicUsize::new(0));
    let mut worker = agent(
        vec![Ok(call("c1", "grep")), Ok(text("done"))],
        grep(&hits),
        HookList::new(),
    );
    assert!(matches!(
        ready(worker.drive(&input.run, &started(&input, None), 5, &CancelToken::new())).unwrap(),
        Outcome::Budget(_)
    ));
    let journal = std::mem::replace(&mut worker.journal, MemJournal::new());
    let model = std::mem::replace(&mut worker.model, ScriptedProvider::new(vec![]));
    let mut resumed =
        test_agent(journal, model, Manual(Mutex::new(Timestamp::new(0)))).with_tools(grep(&hits));
    let Outcome::Done(state) = ready(resumed.run(&input, &CancelToken::new())).unwrap() else {
        panic!("resume did not finish");
    };
    let mut clean = agent(
        vec![Ok(call("c1", "grep")), Ok(text("done"))],
        grep(&Arc::new(AtomicUsize::new(0))),
        HookList::new(),
    );
    let Outcome::Done(fresh) = ready(clean.run(&input, &CancelToken::new())).unwrap() else {
        panic!("clean run did not finish");
    };
    assert_eq!(hits.load(Ordering::Relaxed), 1);
    assert_eq!(
        (
            state.state,
            state.stop,
            answer(&state).as_deref(),
            &state.history
        ),
        (
            fresh.state,
            fresh.stop,
            answer(&fresh).as_deref(),
            &fresh.history
        )
    );
}

fn await_hooks(wait: Wait) -> HookList {
    let mut hooks = HookList::new();
    hooks.push("await", AwaitApproval { wait });
    hooks
}

fn sweep_tools(hits: &Arc<AtomicUsize>) -> ToolRegistry {
    let mut tools = grep(hits);
    tools.add(Box::new(Ping)).unwrap();
    tools
}

fn sweep_replies() -> Vec<Result<Response, ModelError>> {
    vec![
        Ok(call("c1", "grep")),
        Ok(call("c2", "ping")),
        Ok(text("done")),
    ]
}

fn wake_signal(wait: &Wait) -> Signal {
    match wait {
        Wait::Approval { .. } => Signal::approved(None),
        Wait::Connector { .. } => Signal::rerun(None),
        Wait::UnknownOutcome { .. } => Signal::value("42", None),
        Wait::User { .. } => Signal::value("ok", None),
        Wait::Timer { .. } | Wait::Child { .. } => Signal::expired(),
    }
}

fn run_until_stop<J: Journal>(
    agent: &mut TestAgent<J>,
    input: &Input,
) -> Result<RunState, HarnessError> {
    match ready(agent.run(input, &CancelToken::new()))? {
        Outcome::Done(state) => Ok(state),
        Outcome::Parked(mut state) => {
            while state.state == State::Suspended && !state.waits.is_empty() {
                let wait = state.waits[0].clone();
                let signal = wake_signal(&wait);
                state = ready(agent.signal(&input.run, wait.id(), signal, &CancelToken::new()))
                    .map_err(harness)?;
            }
            Ok(state)
        }
        Outcome::Budget(state) => panic!("step budget at {:?}", state.state),
    }
}

fn model_skip(log: &[Recorded]) -> usize {
    log.iter()
        .filter(|rec| {
            matches!(
                rec.event,
                Event::ModelDone { .. } | Event::ModelFailed { .. }
            )
        })
        .count()
}

#[test]
fn an_approval_signal_resumes_to_done() {
    let input = input("run-6");
    let wait = Wait::Approval {
        id: WaitId::new("approve"),
        call: CallId::new("c1"),
    };
    let mut worker = agent(
        vec![Ok(call("c1", "grep")), Ok(text("done"))],
        grep(&Arc::new(AtomicUsize::new(0))),
        await_hooks(wait),
    );
    assert!(matches!(
        ready(worker.run(&input, &CancelToken::new())).unwrap(),
        Outcome::Parked(_)
    ));
    let state = ready(worker.signal(
        &input.run,
        &WaitId::new("approve"),
        Signal::approved(None),
        &CancelToken::new(),
    ))
    .unwrap();
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    let gates = log
        .iter()
        .filter(|rec| {
            matches!(
                &rec.event,
                Event::ToolGated { call, .. } if call.as_str() == "c1"
            )
        })
        .count();
    assert_eq!(gates, 1);
    assert_eq!(
        (state.state, state.stop, answer(&state).as_deref()),
        (State::Done, Some(StopReason::Completed), Some("done"))
    );
}

#[test]
fn a_duplicate_signal_is_a_noop_and_a_late_one_says_why() {
    let input = input("run-7");
    let wait = Wait::Approval {
        id: WaitId::new("approve"),
        call: CallId::new("c1"),
    };
    let mut worker = agent(
        vec![Ok(call("c1", "grep")), Ok(text("done"))],
        grep(&Arc::new(AtomicUsize::new(0))),
        await_hooks(wait),
    );
    ready(worker.run(&input, &CancelToken::new())).unwrap();
    let signal = Signal::approved(None);
    ready(worker.signal(
        &input.run,
        &WaitId::new("approve"),
        signal.clone(),
        &CancelToken::new(),
    ))
    .unwrap();
    let before = ready(worker.journal.read(&input.run, Seq::new(0)))
        .unwrap()
        .len();
    let again = ready(worker.signal(
        &input.run,
        &WaitId::new("approve"),
        signal,
        &CancelToken::new(),
    ))
    .unwrap();
    let after = ready(worker.journal.read(&input.run, Seq::new(0)))
        .unwrap()
        .len();
    assert_eq!((again.state, before), (State::Done, after));
    let different = Signal::rejected("no", None);
    assert!(matches!(
        ready(worker.signal(
            &input.run,
            &WaitId::new("approve"),
            different,
            &CancelToken::new()
        )),
        Err(ResolveError::AlreadyResolved { signal }) if signal == Signal::approved(None)
    ));
    assert!(matches!(
        ready(worker.signal(
            &input.run,
            &WaitId::new("missing"),
            Signal::approved(None),
            &CancelToken::new()
        )),
        Err(ResolveError::NoSuchWait)
    ));
}

#[test]
fn a_passed_deadline_expires_and_a_future_deadline_parks() {
    let expire = input("run-8");
    let wait = Wait::Approval {
        id: WaitId::new("approve"),
        call: CallId::new("c1"),
    };
    let mut hooks = HookList::new();
    hooks.push("await", AlwaysAwait(wait));
    let mut worker = agent(
        vec![Ok(call("c1", "grep")), Ok(text("after"))],
        grep(&Arc::new(AtomicUsize::new(0))),
        hooks,
    );
    assert!(matches!(
        ready(worker.run(&expire, &CancelToken::new())).unwrap(),
        Outcome::Parked(_)
    ));
    let denied = ready(worker.signal(
        &expire.run,
        &WaitId::new("approve"),
        Signal::expired(),
        &CancelToken::new(),
    ))
    .unwrap();
    assert!(
        denied
            .history
            .iter()
            .any(|message| message.role == Role::Tool && message.content == "denied: expired")
    );

    let timed = input("run-8b");
    let until = Timestamp::new(5_000);
    let timer = Wait::Timer {
        id: WaitId::new("timer"),
        until,
        call: CallId::new("c1"),
    };
    let hits = Arc::new(AtomicUsize::new(0));
    let mut hooks = HookList::new();
    hooks.push("timer", AlwaysAwait(timer));
    let mut worker = agent(
        vec![Ok(call("c1", "grep")), Ok(text("ticked"))],
        grep(&hits),
        hooks,
    );
    assert!(matches!(
        ready(worker.run(&timed, &CancelToken::new())).unwrap(),
        Outcome::Parked(_)
    ));
    assert_eq!(worker.clock.now(), Timestamp::new(0));
    *worker.clock.0.lock().unwrap() = until;
    let Outcome::Done(state) = ready(worker.run(&timed, &CancelToken::new())).unwrap() else {
        panic!("due timer did not finish");
    };
    let log = ready(worker.journal.read(&timed.run, Seq::new(0))).unwrap();
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::WaitResolved {
            wait,
            signal: Signal {
                resolution: Resolution::Expired,
                ..
            }
        } if wait.as_str() == "timer"
    )));
    assert_eq!(hits.load(Ordering::Relaxed), 1);
    assert!(
        state
            .history
            .iter()
            .any(|message| message.role == Role::Tool && message.content == "42")
    );
    assert_eq!(answer(&state).as_deref(), Some("ticked"));
}

#[test]
fn resume_keeps_the_journaled_pin() {
    let mut first = input("run-10");
    first.pin.instructions = "pin-a".into();
    let wait = Wait::User {
        id: WaitId::new("user"),
    };
    let mut hooks = HookList::new();
    hooks.push("await", AlwaysAwait(wait));
    let mut worker = agent(
        vec![Ok(call("c1", "grep")), Ok(text("done"))],
        grep(&Arc::new(AtomicUsize::new(0))),
        hooks,
    );
    assert!(matches!(
        ready(worker.run(&first, &CancelToken::new())).unwrap(),
        Outcome::Parked(_)
    ));
    let mut drifted = first.clone();
    drifted.pin.instructions = "pin-b".into();
    drifted.pin.model = "other".into();
    assert!(matches!(
        ready(worker.run(&drifted, &CancelToken::new())).unwrap(),
        Outcome::Parked(_)
    ));
    let state = ready(worker.signal(
        &first.run,
        &WaitId::new("user"),
        Signal::value("go", None),
        &CancelToken::new(),
    ))
    .unwrap();
    let log = ready(worker.journal.read(&first.run, Seq::new(0))).unwrap();
    let requests = crate::requests(&first.run, &log).unwrap();
    let (_, request) = requests.last().expect("model started after resume");
    assert_eq!(request.model, "m");
    assert!(
        request
            .messages
            .iter()
            .any(|message| message.role == Role::System && message.content == "pin-a")
    );
    assert_eq!(answer(&state).as_deref(), Some("done"));
}

#[test]
fn a_crash_after_every_append_resumes_to_the_same_end() {
    let replies = sweep_replies();
    let wait = Wait::Approval {
        id: WaitId::new("approve"),
        call: CallId::new("c1"),
    };
    let hits = Arc::new(AtomicUsize::new(0));
    let mut clean = test_agent(
        MemJournal::new(),
        ScriptedProvider::new(replies.clone()),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_tools(sweep_tools(&hits))
    .with_hooks(await_hooks(wait.clone()));
    let clean_in = input("sweep");
    let want = run_until_stop(&mut clean, &clean_in).unwrap();
    let want_log = ready(clean.journal.read(&clean_in.run, Seq::new(0))).unwrap();
    assert_eq!(
        sent_requests(&want_log, &clean_in.run),
        clean.model.requests()
    );
    let n = want_log.len();
    let once_cut = want_log
        .iter()
        .find_map(|rec| match &rec.event {
            Event::ToolStarted { call, .. } if call.as_str() == "c1" => {
                Some(rec.seq.as_u64() as usize)
            }
            _ => None,
        })
        .expect("once tool started");
    assert_eq!(
        (
            want.state,
            want.stop,
            answer(&want).as_deref(),
            hits.load(Ordering::Relaxed)
        ),
        (State::Done, Some(StopReason::Completed), Some("done"), 1)
    );

    for k in 0..n {
        let hits = Arc::new(AtomicUsize::new(0));
        let journal = CrashJournal::after(k);
        let mut worker = test_agent(
            journal,
            ScriptedProvider::new(replies.clone()),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(sweep_tools(&hits))
        .with_hooks(await_hooks(wait.clone()));
        let case = input("sweep");
        let first = run_until_stop(&mut worker, &case);
        let mut sent = worker.model.requests();
        let state = match first {
            Ok(state) => state,
            Err(HarnessError::Unavailable(_)) => {
                let log = ready(worker.journal.read(&case.run, Seq::new(0))).unwrap();
                let crashed = fold(&case.run, &log).unwrap();
                let epoch = crashed.epoch;
                worker.journal.clear();
                worker.model = ScriptedProvider::new(replies[model_skip(&log)..].to_vec());
                worker.tools = Box::new(sweep_tools(&hits));
                worker.hooks = await_hooks(wait.clone());
                let state = run_until_stop(&mut worker, &case).expect("resume");
                sent.extend(worker.model.requests());
                assert!(
                    state.epoch > epoch,
                    "k={k}: epoch {:?} then {:?}",
                    epoch,
                    state.epoch
                );
                state
            }
            Err(err) => panic!("k={k}: {err}"),
        };
        let log = ready(worker.journal.read(&case.run, Seq::new(0))).unwrap();
        fold(&case.run, &log).expect("fold after resume");
        assert_eq!(sent_requests(&log, &case.run), sent, "k={k}");
        assert_eq!(hits.load(Ordering::Relaxed), 1, "k={k}");
        assert_eq!(
            (state.state, state.stop, answer(&state).as_deref()),
            (want.state, want.stop, answer(&want).as_deref()),
            "k={k}"
        );
        if k == once_cut {
            assert!(
                log.iter()
                    .any(|rec| matches!(rec.event, Event::ToolLost { .. })),
                "k={k}: ToolStarted without ToolDone must record ToolLost"
            );
        } else {
            assert_eq!(&state.history, &want.history, "k={k}");
        }
    }
}

fn pin_background() -> Pin {
    let mut pin = pin();
    pin.tools.insert(START_BACKGROUND.into(), "builtin".into());
    pin
}

fn input_background(run: &str) -> Input {
    Input {
        run: RunId::new(run),
        input: RunInput {
            messages: vec![message(Role::User, "hi".into())],
        },
        pin: pin_background(),
    }
}

fn spawn_call(id: &str, prompt: &str) -> Response {
    Response {
        text: String::new(),
        tool_calls: vec![ToolCall {
            id: CallId::new(id),
            name: START_BACKGROUND.into(),
            arguments: serde_json::json!({ "prompt": prompt }),
            invalid: None,
        }],
        finish: FinishReason::ToolCalls,
        usage: Usage::default(),
        opaque: None,
        source: None,
    }
}

fn background_agent(journal: MemJournal, replies: Vec<Result<Response, ModelError>>) -> TestAgent {
    test_agent(
        journal,
        ScriptedProvider::new(replies),
        Manual(Mutex::new(Timestamp::new(0))),
    )
}

#[test]
fn start_background_spawns_and_the_parent_finishes() {
    let mut worker = background_agent(
        MemJournal::new(),
        vec![Ok(spawn_call("c1", "look")), Ok(text("done"))],
    );
    let input = input_background("parent");
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("parent did not finish");
    };
    assert_eq!(state.state, State::Done);
    let child = RunId::new("child:parent:1:c1");
    assert!(state.children.contains_key(&child));
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    let spawned = log
        .iter()
        .filter(|rec| matches!(rec.event, Event::ChildSpawned { .. }))
        .count();
    let done = log.iter().any(|rec| {
        matches!(
            &rec.event,
            Event::ToolDone {
                call,
                outcome: ToolOutcome::Ok { content, .. },
                ..
            } if call.as_str() == "c1" && content == child.as_str()
        )
    });
    assert_eq!((spawned, done), (1, true));
    let batch = log.windows(2).any(|pair| {
        matches!(pair[0].event, Event::ChildSpawned { .. })
            && matches!(pair[1].event, Event::ToolDone { .. })
            && pair[0].seq.as_u64() + 1 == pair[1].seq.as_u64()
    });
    assert!(batch, "ChildSpawned and ToolDone must share one append");
    let child_log = ready(worker.journal.read(&child, Seq::new(0))).unwrap();
    assert_eq!(child_log.len(), 1);
    assert!(matches!(
        &child_log[0].event,
        Event::RunStarted { parent: Some(p), .. } if p.run == input.run
    ));
}

#[test]
fn a_killed_child_resumes_to_the_same_end() {
    let mut clean = background_agent(
        MemJournal::new(),
        vec![
            Ok(spawn_call("c1", "look")),
            Ok(text("parent-done")),
            Ok(text("child-done")),
        ],
    );
    let parent = input_background("parent");
    ready(clean.run(&parent, &CancelToken::new())).unwrap();
    let child = RunId::new("child:parent:1:c1");
    let Outcome::Done(want) = ready(clean.run_child(&child, &CancelToken::new())).unwrap() else {
        panic!("clean child did not finish");
    };
    assert_eq!(answer(&want).as_deref(), Some("child-done"));

    let want_log = ready(clean.journal.read(&child, Seq::new(0))).unwrap();
    // Crash after the durable start, on each later child append.
    let n = want_log.len().saturating_sub(1);
    for k in 0..n {
        let journal = CrashOn {
            inner: MemJournal::new(),
            target: child.clone(),
            left: Mutex::new(Some(k)),
        };
        let mut child_replies = vec![Ok(spawn_call("c1", "look")), Ok(text("parent-done"))];
        child_replies.extend((0..8).map(|_| Ok(text("child-done"))));
        let mut worker = test_agent(
            journal,
            ScriptedProvider::new(child_replies),
            Manual(Mutex::new(Timestamp::new(0))),
        );
        ready(worker.run(&parent, &CancelToken::new())).unwrap();
        let first = ready(worker.run_child(&child, &CancelToken::new()));
        assert!(first.is_err(), "k={k}");
        *worker.journal.left.lock().unwrap() = None;
        let Outcome::Done(state) = ready(worker.run_child(&child, &CancelToken::new())).unwrap()
        else {
            panic!("k={k}: resume did not finish");
        };
        assert_eq!(
            (state.state, answer(&state).as_deref()),
            (want.state, answer(&want).as_deref()),
            "k={k}"
        );
    }
}

#[test]
fn a_crash_before_the_parent_spawn_record_retries() {
    const THROUGH_CHILD_RUN_STARTED: usize = 8;
    let journal = CrashJournal::after(THROUGH_CHILD_RUN_STARTED);
    let mut worker = test_agent(
        journal,
        ScriptedProvider::new(vec![Ok(spawn_call("c1", "look")), Ok(text("done"))]),
        Manual(Mutex::new(Timestamp::new(0))),
    );
    let input = input_background("parent");
    assert!(ready(worker.run(&input, &CancelToken::new())).is_err());
    let child = RunId::new("child:parent:1:c1");
    assert_eq!(
        ready(worker.journal.read(&child, Seq::new(0)))
            .unwrap()
            .len(),
        1
    );
    assert!(
        ready(worker.journal.read(&input.run, Seq::new(0)))
            .unwrap()
            .iter()
            .all(|rec| !matches!(rec.event, Event::ChildSpawned { .. }))
    );
    worker.journal.clear();
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("resume did not finish");
    };
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    let spawned = log
        .iter()
        .filter(|rec| matches!(rec.event, Event::ChildSpawned { .. }))
        .count();
    let child_starts = ready(worker.journal.read(&child, Seq::new(0)))
        .unwrap()
        .iter()
        .filter(|rec| matches!(rec.event, Event::RunStarted { .. }))
        .count();
    assert_eq!((spawned, child_starts, state.children.len()), (1, 1, 1));
}

#[test]
fn execute_background_reconciles_when_parent_usage_drifts() {
    const THROUGH_CHILD_RUN_STARTED: usize = 8;
    let journal = CrashJournal::after(THROUGH_CHILD_RUN_STARTED);
    let mut spawn = spawn_call("c1", "look");
    spawn.usage = Usage {
        input: 10,
        output: 0,
        ..Usage::default()
    };
    let mut worker = test_agent(
        journal,
        ScriptedProvider::new(vec![Ok(spawn), Ok(text("done"))]),
        Manual(Mutex::new(Timestamp::new(0))),
    );
    let mut input = input_background("drift-parent");
    input.pin.budget_tokens = Some(100);
    assert!(ready(worker.run(&input, &CancelToken::new())).is_err());
    let child = RunId::new("child:drift-parent:1:c1");
    let child_pin = ready(worker.journal.read(&child, Seq::new(0)))
        .unwrap()
        .into_iter()
        .find_map(|rec| match rec.event {
            Event::RunStarted { pin, .. } => Some(pin),
            _ => None,
        })
        .expect("child started");
    assert_eq!(child_pin.budget_tokens, Some(90));
    worker.journal.clear();
    let parent_log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    let after = parent_log.last().map(|rec| rec.seq).unwrap();
    ready(worker.journal.append(
        &input.run,
        after,
        Epoch::new(1),
        &IdemKey::new("usage-drift"),
        Timestamp::new(9),
        &[Event::ChildCompleted {
            completion: Completion {
                child: RunId::new("sibling"),
                end_seq: Seq::new(1),
                reason: StopReason::Completed,
                output: Some("x".into()),
                usage: Usage {
                    input: 20,
                    output: 0,
                    ..Usage::default()
                },
                untrusted: true,
            },
        }],
    ))
    .unwrap();
    let drifted = fold(
        &input.run,
        &ready(worker.journal.read(&input.run, Seq::new(0))).unwrap(),
    )
    .unwrap();
    assert_eq!((drifted.usage.total(), drifted.tainted), (30, true));
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("drifted resume did not finish");
    };
    let again = fold(
        &child,
        &ready(worker.journal.read(&child, Seq::new(0))).unwrap(),
    )
    .unwrap();
    assert_eq!(
        (
            state.children.contains_key(&child),
            again.pin.as_ref().and_then(|pin| pin.budget_tokens),
            again.tainted,
        ),
        (true, Some(90), false)
    );
}

#[test]
fn a_call_without_a_prompt_fails_the_tool_and_starts_no_child() {
    let bad = Response {
        text: String::new(),
        tool_calls: vec![ToolCall {
            id: CallId::new("c1"),
            name: START_BACKGROUND.into(),
            arguments: serde_json::json!({}),
            invalid: None,
        }],
        finish: FinishReason::ToolCalls,
        usage: Usage::default(),
        opaque: None,
        source: None,
    };
    let mut worker = background_agent(MemJournal::new(), vec![Ok(bad), Ok(text("done"))]);
    let input = input_background("parent");
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("parent did not finish");
    };
    assert_eq!(state.state, State::Done);
    assert!(state.children.is_empty());
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    assert!(
        log.iter()
            .all(|rec| !matches!(rec.event, Event::ToolStarted { .. }))
    );
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ToolDone {
            outcome: ToolOutcome::Failed { message },
            ..
        } if message == "start_background requires prompt"
    )));
    assert_eq!(worker.journal.run_ids(), vec![input.run]);
}

#[test]
fn the_sweep_finds_an_unfinished_child() {
    let mut worker = background_agent(
        MemJournal::new(),
        vec![
            Ok(spawn_call("c1", "look")),
            Ok(text("done")),
            Ok(text("child-done")),
        ],
    );
    let input = input_background("parent");
    ready(worker.run(&input, &CancelToken::new())).unwrap();
    let child = RunId::new("child:parent:1:c1");
    let unfinished = ready(crate::unfinished_children(
        &worker.journal,
        &worker.journal.run_ids(),
    ))
    .unwrap();
    assert_eq!(unfinished, vec![child.clone()]);
    ready(worker.run_child(&child, &CancelToken::new())).unwrap();
    let after = ready(crate::unfinished_children(
        &worker.journal,
        &worker.journal.run_ids(),
    ))
    .unwrap();
    assert!(after.is_empty());
}

struct AwaitChild(Wait);

impl Hooks for AwaitChild {
    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        _: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        hook_ready(Some(Gate::await_wait(self.0.clone())))
    }
}

struct CountWake(Arc<AtomicUsize>);

impl Waker for CountWake {
    fn wake(&self, _: &RunId, _: &Completion) -> impl Future<Output = ()> + Send {
        self.0.fetch_add(1, Ordering::Relaxed);
        std::future::ready(())
    }
}

fn child_of(parent: &RunId) -> RunId {
    crate::child_id(parent, &CallId::new("c1"), 1)
}

fn completions(log: &[Recorded]) -> usize {
    log.iter()
        .filter(|rec| matches!(rec.event, Event::ChildCompleted { .. }))
        .count()
}

#[test]
fn a_finished_child_records_one_completion() {
    let hits = Arc::new(AtomicUsize::new(0));
    let mut worker = test_agent(
        MemJournal::new(),
        ScriptedProvider::new(vec![Ok(text("parent")), Ok(text("child"))]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_waker(CountWake(hits.clone()));
    let parent = input("parent");
    let Outcome::Done(done) = ready(worker.run(&parent, &CancelToken::new())).unwrap() else {
        panic!("parent did not finish");
    };
    assert_eq!(done.state, State::Done);
    ready(start_child(
        &worker.journal,
        &parent.run,
        &CallId::new("c1"),
        1,
        &crate::ChildTask {
            prompt: "look".into(),
        },
        &ChildPin {
            pin: pin(),
            tainted: false,
        },
        Timestamp::new(1),
    ))
    .unwrap();
    let child = child_of(&parent.run);
    let Outcome::Done(_) = ready(worker.run_child(&child, &CancelToken::new())).unwrap() else {
        panic!("child did not finish");
    };
    let again = ready(worker.run_child(&child, &CancelToken::new())).unwrap();
    assert!(matches!(again, Outcome::Done(_)));
    let log = ready(worker.journal.read(&parent.run, Seq::new(0))).unwrap();
    assert_eq!(completions(&log), 1);
    assert_eq!(hits.load(Ordering::Relaxed), 0);
    let parent_state = crate::fold(&parent.run, &log).unwrap();
    assert_eq!(
        (parent_state.state, parent_state.undelivered.len()),
        (State::Done, 1)
    );
    let found = ready(crate::undelivered_parents(
        &worker.journal,
        &worker.journal.run_ids(),
    ))
    .unwrap();
    assert_eq!(found, vec![parent.run]);
}

#[test]
fn a_parked_parent_resumes_when_the_child_completes() {
    let parent = input("parent");
    let child = child_of(&parent.run);
    let mut hooks = HookList::new();
    hooks.push(
        "child",
        AwaitChild(Wait::Child {
            id: WaitId::new("kid"),
            child: child.clone(),
        }),
    );
    let mut tools = ToolRegistry::new();
    tools.add(Box::new(Ping)).unwrap();
    let mut worker = agent(
        vec![
            Ok(call("c1", "ping")),
            Ok(text("child-done")),
            Ok(text("done")),
        ],
        tools,
        hooks,
    );
    ready(start_child(
        &worker.journal,
        &parent.run,
        &CallId::new("c1"),
        1,
        &crate::ChildTask {
            prompt: "look".into(),
        },
        &ChildPin {
            pin: pin(),
            tainted: false,
        },
        Timestamp::new(1),
    ))
    .unwrap();
    let Outcome::Parked(parked) = ready(worker.run(&parent, &CancelToken::new())).unwrap() else {
        panic!("parent did not park");
    };
    assert!(
        parked
            .waits
            .iter()
            .any(|wait| matches!(wait, Wait::Child { .. }))
    );
    let Outcome::Done(_) = ready(worker.run_child(&child, &CancelToken::new())).unwrap() else {
        panic!("child did not finish");
    };
    let log = ready(worker.journal.read(&parent.run, Seq::new(0))).unwrap();
    assert_eq!(completions(&log), 1);
    let found = ready(crate::undelivered_parents(
        &worker.journal,
        &worker.journal.run_ids(),
    ))
    .unwrap();
    assert_eq!(found, vec![parent.run.clone()]);
    let Outcome::Done(done) = ready(worker.run(&parent, &CancelToken::new())).unwrap() else {
        panic!("parent did not resume");
    };
    assert_eq!(done.state, State::Done);
    assert!(done.waits.is_empty());
}

/// Inserts one `ChildCompleted` before the first append that contains `kind`.
struct BeforeKind {
    inner: MemJournal,
    kind: EventKind,
    armed: Mutex<bool>,
    usage: Usage,
    untrusted: bool,
}

impl Journal for BeforeKind {
    fn append(
        &self,
        run: &RunId,
        expected: Seq,
        epoch: Epoch,
        idem: &IdemKey,
        at: Timestamp,
        events: &[Event],
    ) -> impl Future<Output = Result<Seq, HarnessError>> + Send {
        let outcome = (|| {
            let hit = events.iter().any(|event| event.kind() == self.kind);
            if hit && *self.armed.lock().unwrap() {
                *self.armed.lock().unwrap() = false;
                let last = ready(self.inner.read(run, Seq::new(0)))?
                    .last()
                    .map(|rec| rec.seq)
                    .unwrap_or(Seq::new(0));
                let completion = Completion {
                    child: RunId::new(format!("child:{run}:1:c1")),
                    end_seq: Seq::new(1),
                    reason: StopReason::Completed,
                    output: Some("x".into()),
                    usage: self.usage,
                    untrusted: self.untrusted,
                };
                ready(self.inner.append(
                    run,
                    last,
                    epoch,
                    &IdemKey::new(format!("{run}:race")),
                    at,
                    &[Event::ChildCompleted { completion }],
                ))?;
            }
            ready(self.inner.append(run, expected, epoch, idem, at, events))
        })();
        std::future::ready(outcome)
    }

    fn read(
        &self,
        run: &RunId,
        after: Seq,
    ) -> impl Future<Output = Result<Vec<Recorded>, HarnessError>> + Send {
        self.inner.read(run, after)
    }
}

fn before(kind: EventKind) -> BeforeKind {
    BeforeKind {
        inner: MemJournal::new(),
        kind,
        armed: Mutex::new(true),
        usage: Usage::default(),
        untrusted: false,
    }
}

fn before_tainted(kind: EventKind) -> BeforeKind {
    BeforeKind {
        untrusted: true,
        ..before(kind)
    }
}

fn before_usage(kind: EventKind, usage: Usage) -> BeforeKind {
    BeforeKind {
        usage,
        ..before(kind)
    }
}

#[test]
fn a_completion_before_tool_done_keeps_the_once_outcome() {
    let hits = Arc::new(AtomicUsize::new(0));
    let input = input("parent");
    let mut worker = test_agent(
        before(EventKind::ToolDone),
        ScriptedProvider::new(vec![Ok(call("c1", "grep")), Ok(text("done"))]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_tools(grep(&hits));
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("parent did not finish");
    };
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    let outcome = log.iter().find_map(|rec| match &rec.event {
        Event::ToolDone { outcome, .. } => Some(outcome.clone()),
        _ => None,
    });
    assert_eq!(
        (
            hits.load(Ordering::Relaxed),
            outcome,
            log.iter()
                .any(|rec| matches!(rec.event, Event::ToolLost { .. })),
            state.state,
            completions(&log),
            state.undelivered.len(),
            state.delivered.len(),
        ),
        (
            1,
            Some(ToolOutcome::Ok {
                content: "42".into(),
                meta: None,
            }),
            false,
            State::Done,
            1,
            0,
            1
        )
    );
}

#[test]
fn a_completion_before_model_done_calls_the_provider_once() {
    let input = input("parent");
    let mut worker = test_agent(
        before(EventKind::ModelDone),
        ScriptedProvider::new(vec![Ok(text("done"))]),
        Manual(Mutex::new(Timestamp::new(0))),
    );
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("parent did not finish");
    };
    assert_eq!(
        (worker.model.remaining(), worker.model.requests().len()),
        (0, 1)
    );
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    assert_eq!(
        (state.state, completions(&log), answer(&state).as_deref()),
        (State::Done, 1, Some("done"))
    );
}

struct AwaitNamed(&'static str);

impl Hooks for AwaitNamed {
    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        call: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        hook_ready((call.name == self.0).then(|| {
            Gate::await_wait(Wait::User {
                id: WaitId::new("user"),
            })
        }))
    }
}

struct AwaitSeq(&'static str);

impl Hooks for AwaitSeq {
    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        call: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        hook_ready((call.name == self.0).then(|| {
            Gate::await_wait(Wait::User {
                id: WaitId::new(format!("user-{}", call.id)),
            })
        }))
    }
}

struct Boom;

impl Tool for Boom {
    fn spec(&self) -> &ToolSpec {
        &BOOM
    }

    fn call<'a>(&'a self, _: ToolCtx<'a>, _: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async { panic!("tool blew up") })
    }
}

static BOOM: std::sync::LazyLock<ToolSpec> = std::sync::LazyLock::new(|| ToolSpec {
    name: "boom".into(),
    description: "panic".into(),
    parameters: None,
    risk: Risk::Read,
    effect: Effect::Once,
    reveal: crate::RevealPaths::default(),
    untrusted: false,
});

fn count_kind(log: &[Recorded], kind: EventKind) -> usize {
    log.iter().filter(|rec| rec.event.kind() == kind).count()
}

#[test]
fn a_repeated_steer_resolves_the_user_wait_once() {
    let mut tools = ToolRegistry::new();
    tools
        .add(Box::new(Once(Arc::new(AtomicUsize::new(0)))))
        .unwrap();
    let mut worker = test_agent(
        MemJournal::new(),
        ScriptedProvider::new(vec![
            Ok(spawn_call("c1", "look")),
            Ok(text("parent")),
            Ok(call("c1", "grep")),
            Ok(text("after")),
        ]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_tools(tools)
    .with_hook("await-grep", AwaitNamed("grep"));
    let input = input_background("parent");
    let Outcome::Done(_) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("parent did not finish");
    };
    let child = RunId::new("child:parent:1:c1");
    assert!(matches!(
        ready(worker.run_child(&child, &CancelToken::new())).unwrap(),
        Outcome::Parked(_)
    ));
    assert_eq!(
        ready(worker.steer(&input.run, &child, "faster", &CancelToken::new()))
            .unwrap()
            .state,
        State::Done
    );
    assert_eq!(
        ready(worker.steer(&input.run, &child, "faster", &CancelToken::new()))
            .unwrap()
            .state,
        State::Done
    );
    let parent_log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    let child_log = ready(worker.journal.read(&child, Seq::new(0))).unwrap();
    let resolved = child_log
        .iter()
        .filter(|rec| {
            matches!(
                &rec.event,
                Event::WaitResolved {
                    signal: Signal {
                        resolution: Resolution::Value { content },
                        ..
                    },
                    ..
                } if content == "faster"
            )
        })
        .count();
    let child_state = fold(&child, &child_log).unwrap();
    assert_eq!(
        (
            count_kind(&parent_log, EventKind::ChildSteered),
            resolved,
            child_state.state,
            answer(&child_state).as_deref(),
            worker.model.requests().len(),
        ),
        (1, 1, State::Done, Some("after"), 4)
    );
}

#[test]
fn cancel_after_the_parent_ended_still_stops_the_child() {
    let mut worker = background_agent(
        MemJournal::new(),
        vec![Ok(spawn_call("c1", "look")), Ok(text("parent"))],
    );
    let input = input_background("parent");
    let Outcome::Done(parent) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("parent did not finish");
    };
    assert_eq!(parent.state, State::Done);
    let child = RunId::new("child:parent:1:c1");
    let parent = ready(worker.cancel_child(&input.run, &child)).unwrap();
    assert_eq!(parent.state, State::Done);
    let stopping = ready(worker.journal.read(&child, Seq::new(0))).unwrap();
    assert!(stopping.iter().any(|rec| matches!(
        &rec.event,
        Event::RunStopping {
            reason: StopReason::Cancelled,
            ..
        }
    )));
    let Outcome::Done(ended) = ready(worker.run_child(&child, &CancelToken::new())).unwrap() else {
        panic!("child did not finish");
    };
    let parent_log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    let parent_state = fold(&input.run, &parent_log).unwrap();
    assert_eq!(
        (
            ended.state,
            ended.stop,
            parent_state.state,
            count_kind(&parent_log, EventKind::ChildCancelRequested),
            completions(&parent_log),
        ),
        (
            State::Stopped,
            Some(StopReason::Cancelled),
            State::Done,
            1,
            1
        )
    );
}

#[test]
fn steer_writes_nothing_for_a_foreign_or_unready_child() {
    let mut worker = background_agent(
        MemJournal::new(),
        vec![Ok(spawn_call("c1", "look")), Ok(text("parent"))],
    );
    let input = input_background("parent");
    let Outcome::Done(_) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("parent did not finish");
    };
    let child = RunId::new("child:parent:1:c1");
    let foreign = ready(worker.steer(
        &input.run,
        &RunId::new("child:other:c1"),
        "x",
        &CancelToken::new(),
    ));
    let unready = ready(worker.steer(&input.run, &child, "x", &CancelToken::new()));
    let parent_log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    assert_eq!(
        (
            foreign.unwrap_err().to_string(),
            matches!(unready, Err(ResolveError::NoSuchWait)),
            count_kind(&parent_log, EventKind::ChildSteered),
        ),
        ("run is not a child of parent".into(), true, 0)
    );
}

#[test]
fn steer_ignores_non_user_wait_resolved_history() {
    let hits = Arc::new(AtomicUsize::new(0));
    let mut tools = ToolRegistry::new();
    tools.add(Box::new(Once(hits.clone()))).unwrap();
    let child = RunId::new("child:steer-non-user:1:c1");
    let journal = CrashOn {
        inner: MemJournal::new(),
        target: child.clone(),
        left: Mutex::new(Some(6)),
    };
    let mut worker = test_agent(
        journal,
        ScriptedProvider::new(vec![
            Ok(spawn_call("c1", "look")),
            Ok(text("parent")),
            Ok(call("c1", "grep")),
            Ok(text("after")),
        ]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_tools(tools);
    let input = input_background("steer-non-user");
    let Outcome::Done(_) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("parent did not finish");
    };
    assert!(ready(worker.run_child(&child, &CancelToken::new())).is_err());
    *worker.journal.left.lock().unwrap() = None;
    let Outcome::Parked(parked) = ready(worker.run_child(&child, &CancelToken::new())).unwrap()
    else {
        panic!("child did not park");
    };
    let wait = parked
        .waits
        .iter()
        .find_map(|wait| match wait {
            Wait::UnknownOutcome { id, .. } => Some(id.clone()),
            _ => None,
        })
        .expect("unknown outcome wait");
    ready(worker.signal(
        &child,
        &wait,
        Signal::value("planted", None),
        &CancelToken::new(),
    ))
    .unwrap();
    let Outcome::Done(_) = ready(worker.run_child(&child, &CancelToken::new())).unwrap() else {
        panic!("child did not finish");
    };
    let err = ready(worker.steer(&input.run, &child, "planted", &CancelToken::new())).unwrap_err();
    assert!(matches!(err, ResolveError::NoSuchWait), "{err:?}");
    let parent_log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    assert_eq!(count_kind(&parent_log, EventKind::ChildSteered), 0);
}

#[test]
fn two_steers_with_the_same_message_on_successive_waits() {
    let mut tools = ToolRegistry::new();
    tools
        .add(Box::new(Once(Arc::new(AtomicUsize::new(0)))))
        .unwrap();
    let mut worker = test_agent(
        MemJournal::new(),
        ScriptedProvider::new(vec![
            Ok(spawn_call("c1", "look")),
            Ok(text("parent")),
            Ok(call("c1", "grep")),
            Ok(call("c2", "grep")),
            Ok(text("after")),
        ]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_tools(tools)
    .with_hook("await-grep", AwaitSeq("grep"));
    let input = input_background("parent");
    let Outcome::Done(_) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("parent did not finish");
    };
    let child = RunId::new("child:parent:1:c1");
    assert!(matches!(
        ready(worker.run_child(&child, &CancelToken::new())).unwrap(),
        Outcome::Parked(_)
    ));
    ready(worker.steer(&input.run, &child, "continue", &CancelToken::new())).unwrap();
    assert!(matches!(
        ready(worker.run_child(&child, &CancelToken::new())).unwrap(),
        Outcome::Parked(_)
    ));
    ready(worker.steer(&input.run, &child, "continue", &CancelToken::new())).unwrap();
    let Outcome::Done(ended) = ready(worker.run_child(&child, &CancelToken::new())).unwrap() else {
        panic!("child did not finish");
    };
    let parent_log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    let resolved = ready(worker.journal.read(&child, Seq::new(0)))
        .unwrap()
        .iter()
        .filter(|rec| {
            matches!(
                &rec.event,
                Event::WaitResolved {
                    signal: Signal {
                        resolution: Resolution::Value { content },
                        ..
                    },
                    ..
                } if content == "continue"
            )
        })
        .count();
    assert_eq!(
        (
            count_kind(&parent_log, EventKind::ChildSteered),
            resolved,
            ended.state,
            answer(&ended).as_deref(),
        ),
        (2, 2, State::Done, Some("after"))
    );
}

#[test]
fn cancel_of_a_finished_child_writes_nothing_on_the_parent() {
    let mut worker = background_agent(
        MemJournal::new(),
        vec![
            Ok(spawn_call("c1", "look")),
            Ok(text("parent")),
            Ok(text("child")),
        ],
    );
    let input = input_background("parent");
    let Outcome::Done(_) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("parent did not finish");
    };
    let child = RunId::new("child:parent:1:c1");
    let Outcome::Done(_) = ready(worker.run_child(&child, &CancelToken::new())).unwrap() else {
        panic!("child did not finish");
    };
    let parent = ready(worker.cancel_child(&input.run, &child)).unwrap();
    let parent_log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    assert_eq!(
        (
            parent.state,
            count_kind(&parent_log, EventKind::ChildCancelRequested),
            completions(&parent_log),
        ),
        (State::Done, 0, 1)
    );
}

#[test]
fn a_panicking_child_fails_and_completes_the_parent() {
    let mut tools = ToolRegistry::new();
    tools.add(Box::new(Boom)).unwrap();
    let mut worker = test_agent(
        MemJournal::new(),
        ScriptedProvider::new(vec![
            Ok(spawn_call("c1", "look")),
            Ok(text("parent")),
            Ok(call("c9", "boom")),
        ]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_tools(tools);
    let input = input_background("parent");
    let Outcome::Done(_) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("parent did not finish");
    };
    let child = RunId::new("child:parent:1:c1");
    let Outcome::Done(ended) = ready(worker.run_child(&child, &CancelToken::new())).unwrap() else {
        panic!("panic escaped the child run");
    };
    let parent_log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    let reason = parent_log.iter().find_map(|rec| match &rec.event {
        Event::ChildCompleted { completion } => Some(completion.reason),
        _ => None,
    });
    let parent_state = fold(&input.run, &parent_log).unwrap();
    let reply = ended
        .history
        .iter()
        .find(|m| m.role == Role::Tool)
        .map(|m| m.content.as_str());
    assert_eq!(
        (
            ended.state,
            ended.stop,
            ended.stop_detail.as_deref(),
            reply,
            reason,
            parent_state.state,
            completions(&parent_log),
        ),
        (
            State::Failed,
            Some(StopReason::Failed),
            Some("panicked: tool blew up"),
            Some("outcome unknown"),
            Some(StopReason::Failed),
            State::Done,
            1
        )
    );
}

#[test]
fn fan_out_cap_fails_the_extra_spawn() {
    let mut input = input_background("parent");
    input.pin.max_children = Some(1);
    let mut worker = background_agent(
        MemJournal::new(),
        vec![
            Ok(spawn_call("c1", "one")),
            Ok(spawn_call("c2", "two")),
            Ok(text("done")),
        ],
    );
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("parent did not finish");
    };
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    let failed = log.iter().any(|rec| {
        matches!(
            &rec.event,
            Event::ToolDone { outcome: ToolOutcome::Failed { message }, .. }
                if message == "child fan-out cap exceeded"
        )
    });
    assert_eq!(
        (
            state.state,
            state.children.len(),
            count_kind(&log, EventKind::ChildSpawned),
            failed
        ),
        (State::Done, 1, 1, true)
    );
}

#[test]
fn depth_cap_fails_a_grandchild() {
    let mut input = input_background("parent");
    input.pin.max_child_depth = Some(1);
    let mut worker = background_agent(
        MemJournal::new(),
        vec![
            Ok(spawn_call("c1", "one")),
            Ok(text("parent")),
            Ok(spawn_call("c2", "nest")),
            Ok(text("child")),
        ],
    );
    let Outcome::Done(_) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("parent did not finish");
    };
    let child = RunId::new("child:parent:1:c1");
    let Outcome::Done(ended) = ready(worker.run_child(&child, &CancelToken::new())).unwrap() else {
        panic!("child did not finish");
    };
    let child_log = ready(worker.journal.read(&child, Seq::new(0))).unwrap();
    let failed = child_log.iter().any(|rec| {
        matches!(
            &rec.event,
            Event::ToolDone { outcome: ToolOutcome::Failed { message }, .. }
                if message == "child depth cap exceeded"
        )
    });
    let grandchild = RunId::new("child:child:parent:1:c1:1:c2");
    let empty = ready(worker.journal.read(&grandchild, Seq::new(0)))
        .unwrap()
        .is_empty();
    assert_eq!(
        (ended.state, ended.children.len(), failed, empty),
        (State::Done, 0, true, true)
    );
}

fn spawn_limits(extra: serde_json::Value, usage: Usage) -> Response {
    let mut arguments = extra;
    if arguments.get("prompt").is_none() {
        arguments["prompt"] = json!("look");
    }
    Response {
        text: String::new(),
        tool_calls: vec![ToolCall {
            id: CallId::new("c1"),
            name: START_BACKGROUND.into(),
            arguments,
            invalid: None,
        }],
        finish: FinishReason::ToolCalls,
        usage,
        opaque: None,
        source: None,
    }
}

struct Deny(&'static str);

impl Hooks for Deny {
    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        call: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        hook_ready((call.name == self.0).then(|| Gate::deny("no")))
    }
}

#[test]
fn a_spawn_journals_the_narrowed_pin() {
    let mut input = input_background("clip");
    input.pin.budget_tokens = Some(30);
    input.pin.max_repeat_calls = Some(2);
    input.pin.model = "main".into();
    input.pin.fallback_models = vec!["a".into(), "b".into()];
    let spawn = spawn_limits(
        json!({
            "max_turns": 99,
            "budget_tokens": 1000,
            "max_repeat_calls": 9,
            "fallback_models": ["b", "nope", "a"]
        }),
        Usage {
            input: 20,
            output: 0,
            ..Usage::default()
        },
    );
    let mut worker = background_agent(MemJournal::new(), vec![Ok(spawn), Ok(text("done"))]);
    let Outcome::Done(_) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("parent did not finish");
    };
    let child = child_of(&input.run);
    let log = ready(worker.journal.read(&child, Seq::new(0))).unwrap();
    let Event::RunStarted { pin, tainted, .. } = &log[0].event else {
        panic!("child start");
    };
    assert_eq!(
        (
            pin.max_turns,
            pin.budget_tokens,
            pin.max_repeat_calls,
            pin.fallback_models.clone(),
            *tainted,
        ),
        (4, Some(10), Some(2), vec!["b".into(), "a".into()], false)
    );
    let folded = fold(&child, &log).unwrap();
    assert_eq!(folded.pin.as_ref(), Some(pin));
    let mut loose = pin.clone();
    loose.max_turns = 99;
    let clash = ready(start_child(
        &worker.journal,
        &input.run,
        &CallId::new("c1"),
        1,
        &crate::ChildTask {
            prompt: "look".into(),
        },
        &ChildPin {
            pin: loose,
            tainted: false,
        },
        Timestamp::new(1),
    ));
    assert!(matches!(clash, Err(HarnessError::Idempotency)));
    assert_eq!(
        ready(worker.journal.read(&child, Seq::new(0)))
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn child_usage_is_added_to_the_parent() {
    let mut input = input_background("spend");
    input.pin.budget_tokens = Some(30);
    let spawn = spawn_limits(
        json!({}),
        Usage {
            input: 10,
            output: 0,
            ..Usage::default()
        },
    );
    let mut child_done = text("child");
    child_done.usage = Usage {
        input: 25,
        output: 0,
        ..Usage::default()
    };
    let mut worker = background_agent(
        MemJournal::new(),
        vec![Ok(spawn), Ok(text("done")), Ok(child_done)],
    );
    let Outcome::Done(_) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("parent did not finish");
    };
    let child = child_of(&input.run);
    let Outcome::Done(_) = ready(worker.run_child(&child, &CancelToken::new())).unwrap() else {
        panic!("child did not finish");
    };
    let parent = fold(
        &input.run,
        &ready(worker.journal.read(&input.run, Seq::new(0))).unwrap(),
    )
    .unwrap();
    let completion = parent
        .undelivered
        .iter()
        .find(|item| item.child == child)
        .unwrap();
    assert_eq!(
        (
            completion.usage.total(),
            parent.usage.total(),
            parent.tainted
        ),
        (25, 35, false)
    );
}

#[test]
fn parked_then_terminal_child_credits_usage_once() {
    let wait = Wait::Approval {
        id: WaitId::new("approve"),
        call: CallId::new("c9"),
    };
    let mut tools = ToolRegistry::new();
    tools.add(Box::new(Ping)).unwrap();
    let mut park_call = call("c9", "ping");
    park_call.usage = Usage {
        input: 8,
        output: 0,
        ..Usage::default()
    };
    let mut done_usage = text("after");
    done_usage.usage = Usage {
        input: 4,
        output: 2,
        ..Usage::default()
    };
    let mut worker = test_agent(
        MemJournal::new(),
        ScriptedProvider::new(vec![
            Ok(spawn_call("c1", "look")),
            Ok(text("parent")),
            Ok(park_call),
            Ok(done_usage),
        ]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_tools(tools)
    .with_hook("await-ping", AwaitApproval { wait });
    let input = input_background("delta");
    let Outcome::Done(_) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("parent did not finish");
    };
    let child = RunId::new("child:delta:1:c1");
    assert!(matches!(
        ready(worker.run_child(&child, &CancelToken::new())).unwrap(),
        Outcome::Parked(_)
    ));
    let after_park = fold(
        &input.run,
        &ready(worker.journal.read(&input.run, Seq::new(0))).unwrap(),
    )
    .unwrap();
    assert_eq!(
        after_park
            .children
            .get(&child)
            .map(|c| c.usage_credited.total()),
        Some(8)
    );
    ready(worker.resolve_wait(&child, &WaitId::new("approve"), Signal::approved(None))).unwrap();
    let Outcome::Done(_) = ready(worker.run_child(&child, &CancelToken::new())).unwrap() else {
        panic!("child did not finish");
    };
    let parent = fold(
        &input.run,
        &ready(worker.journal.read(&input.run, Seq::new(0))).unwrap(),
    )
    .unwrap();
    let child_usage: u64 = parent
        .undelivered
        .iter()
        .chain(parent.delivered.iter())
        .filter(|item| item.child == child)
        .map(|item| item.usage.total())
        .sum();
    assert_eq!(child_usage, 14);
    assert_eq!(
        parent
            .children
            .get(&child)
            .map(|c| c.usage_credited.total()),
        Some(14)
    );
}

#[test]
fn a_tainted_parent_starts_a_tainted_child() {
    let hits = Arc::new(AtomicUsize::new(0));
    let mut tools = ToolRegistry::new();
    tools
        .add(Box::new(named("fetch", Risk::Read, true, &hits)))
        .unwrap();
    let mut input = input_background("tainted-parent");
    input.pin.tools.insert("fetch".into(), "fp".into());
    let mut worker = background_agent(
        MemJournal::new(),
        vec![
            Ok(call("c0", "fetch")),
            Ok(spawn_call("c1", "look")),
            Ok(text("done")),
        ],
    );
    worker.tools = Box::new(tools);
    let Outcome::Done(parent) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("parent did not finish");
    };
    assert!(parent.tainted);
    let child = parent
        .children
        .keys()
        .next()
        .cloned()
        .expect("tainted parent spawned a child");
    assert_eq!(child, crate::child_id(&input.run, &CallId::new("c1"), 2));
    let log = ready(worker.journal.read(&child, Seq::new(0))).unwrap();
    let Event::RunStarted { tainted: true, .. } = &log[0].event else {
        panic!("child start was clean");
    };
    assert!(fold(&child, &log).unwrap().tainted);
}

#[test]
fn a_tainted_child_result_taints_the_parent() {
    let hits = Arc::new(AtomicUsize::new(0));
    let mut tools = ToolRegistry::new();
    tools
        .add(Box::new(named("fetch", Risk::Read, true, &hits)))
        .unwrap();
    let mut input = input_background("tainted-child");
    input.pin.tools.insert("fetch".into(), "fp".into());
    let mut worker = background_agent(
        MemJournal::new(),
        vec![
            Ok(spawn_call("c1", "look")),
            Ok(text("done")),
            Ok(call("c1", "fetch")),
            Ok(text("child")),
        ],
    );
    worker.tools = Box::new(tools);
    let Outcome::Done(parent) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("parent did not finish");
    };
    assert!(!parent.tainted);
    let child = child_of(&input.run);
    let Outcome::Done(done) = ready(worker.run_child(&child, &CancelToken::new())).unwrap() else {
        panic!("child did not finish");
    };
    assert!(done.tainted);
    let parent = fold(
        &input.run,
        &ready(worker.journal.read(&input.run, Seq::new(0))).unwrap(),
    )
    .unwrap();
    assert!(parent.tainted);
    assert!(parent.undelivered.iter().any(|item| item.untrusted));
}

#[test]
fn a_child_keeps_the_parent_hooks() {
    let hits = Arc::new(AtomicUsize::new(0));
    let mut tools = ToolRegistry::new();
    tools
        .add(Box::new(named("ping", Risk::Read, false, &hits)))
        .unwrap();
    let mut hooks = allow_hooks();
    hooks.push("deny", Deny("ping"));
    let input = input_background("hooks");
    let mut worker = background_agent(
        MemJournal::new(),
        vec![
            Ok(spawn_call("c1", "look")),
            Ok(text("done")),
            Ok(call("c1", "ping")),
            Ok(text("child")),
        ],
    );
    worker.tools = Box::new(tools);
    worker.hooks = hooks;
    ready(worker.run(&input, &CancelToken::new())).unwrap();
    let child = child_of(&input.run);
    let Outcome::Done(_) = ready(worker.run_child(&child, &CancelToken::new())).unwrap() else {
        panic!("child did not finish");
    };
    assert_eq!(hits.load(Ordering::Relaxed), 0);
    let log = ready(worker.journal.read(&child, Seq::new(0))).unwrap();
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ToolGated {
            decision: Decision::Deny { .. },
            ..
        }
    )));
}

#[test]
fn bare_agent_fails_closed_on_registered_tools() {
    let hits = Arc::new(AtomicUsize::new(0));
    let mut worker = Agent::new(
        MemJournal::new(),
        ScriptedProvider::new(vec![Ok(call("c1", "grep")), Ok(text("done"))]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_tools(grep(&hits));
    let input = input("fail-closed");
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    assert_eq!(hits.load(Ordering::Relaxed), 0);
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ToolGated {
            decision: Decision::Deny { reason },
            by: None,
            ..
        } if reason == "tool not allowed: grep"
    )));
    assert_eq!(answer(&state).as_deref(), Some("done"));
}

#[test]
fn unknown_tool_ignores_allow_fallback_but_honors_hook_deny_and_halt() {
    let mut worker = test_agent(
        MemJournal::new(),
        ScriptedProvider::new(vec![Ok(call("c1", "ghost")), Ok(text("done"))]),
        Manual(Mutex::new(Timestamp::new(0))),
    );
    let input_a = input("ghost-allow");
    ready(worker.run(&input_a, &CancelToken::new())).unwrap();
    let log = ready(worker.journal.read(&input_a.run, Seq::new(0))).unwrap();
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ToolGated {
            decision: Decision::Deny { reason },
            by: None,
            ..
        } if reason == "unknown tool: ghost"
    )));

    struct HaltUnknown;
    impl Hooks for HaltUnknown {
        fn before_tool<'a>(
            &'a self,
            _: &'a RunState,
            _: &'a ToolCall,
            _: Option<&'a ToolSpec>,
        ) -> HookFuture<'a, Option<Gate>> {
            hook_ready(Some(Gate::halt(StopReason::Policy)))
        }
    }
    let mut worker = test_agent(
        MemJournal::new(),
        ScriptedProvider::new(vec![Ok(call("c1", "ghost"))]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_hook("halt", HaltUnknown);
    let input_b = input("ghost-halt");
    let Outcome::Done(state) = ready(worker.run(&input_b, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    assert_eq!(state.stop, Some(StopReason::Policy));
    let log = ready(worker.journal.read(&input_b.run, Seq::new(0))).unwrap();
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ToolGated {
            decision: Decision::Halt { reason: StopReason::Policy },
            by: Some(name),
            ..
        } if name == "halt"
    )));
}

#[test]
fn bare_agent_gives_up_on_model_error_without_recover_hook() {
    let mut worker = Agent::new(
        MemJournal::new(),
        ScriptedProvider::new(vec![
            Err(fail(ErrorClass::Transient, None)),
            Ok(text("never")),
        ]),
        Manual(Mutex::new(Timestamp::new(0))),
    );
    let input = input("no-recover");
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    assert_eq!(
        (state.state, state.stop, worker.model.remaining()),
        (State::Failed, Some(StopReason::Failed), 1)
    );
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ModelFailed {
            recovery: Recovery::GiveUp,
            hook: None,
            ..
        }
    )));
}

#[test]
fn bare_agent_uses_noop_engine_and_clears_part_bytes() {
    let mut input = input("noop-guard");
    input.input.messages[0].content = "mail ada@b.ch".into();
    input.input.messages[0].parts.push(Part {
        kind: PartKind::Image,
        media_type: "image/png".into(),
        name: None,
        reference: None,
        text: Some("ada@b.ch".into()),
        bytes: b"secret-bytes".to_vec(),
    });
    let mut worker = Agent::new(
        MemJournal::new(),
        ScriptedProvider::new(vec![Ok(text("done"))]),
        Manual(Mutex::new(Timestamp::new(0))),
    );
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    assert_eq!(state.history[0].content, "mail ada@b.ch");
    assert!(state.history[0].parts[0].bytes.is_empty());
    assert_eq!(state.history[0].parts[0].text.as_deref(), Some("ada@b.ch"));
}

#[test]
fn max_inline_sleep_controls_whether_retry_sleeps_or_parks() {
    let input = input("sleep-cap");
    let mut worker = Agent::new(
        MemJournal::new(),
        ScriptedProvider::new(vec![Err(boom()), Ok(text("ok"))]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_hook("retry", Retry(Duration::from_secs(60)))
    .with_max_inline_sleep(Duration::from_secs(120));
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("expected inline sleep under custom cap");
    };
    assert_eq!(
        (worker.clock.now(), answer(&state).as_deref()),
        (Timestamp::new(60_000), Some("ok"))
    );

    let mut worker = Agent::new(
        MemJournal::new(),
        ScriptedProvider::new(vec![Err(boom()), Ok(text("later"))]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_hook("retry", Retry(Duration::from_secs(6)))
    .with_max_inline_sleep(Duration::from_secs(5));
    assert!(matches!(
        ready(worker.run(&input, &CancelToken::new())).unwrap(),
        Outcome::Parked(_)
    ));
    assert_eq!(
        (worker.clock.now(), worker.model.remaining()),
        (Timestamp::new(0), 1)
    );
}

#[test]
fn sleep_uses_remaining_duration_against_max_inline_sleep() {
    let input = input("sleep-remaining");
    let mut worker = Agent::new(
        MemJournal::new(),
        ScriptedProvider::new(vec![Err(boom()), Ok(text("ok"))]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_hook("retry", Retry(Duration::from_secs(60)))
    .with_max_inline_sleep(Duration::from_secs(30));
    assert!(matches!(
        ready(worker.run(&input, &CancelToken::new())).unwrap(),
        Outcome::Parked(_)
    ));
    *worker.clock.0.lock().unwrap() = Timestamp::new(45_000);
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("remaining under cap should sleep inline");
    };
    assert_eq!(
        (worker.clock.now(), answer(&state).as_deref()),
        (Timestamp::new(60_000), Some("ok"))
    );
}

#[test]
fn park_polls_skip_noop_run_claimed() {
    let input = input("park-claims");
    let wait = Wait::User {
        id: WaitId::new("user"),
    };
    let mut hooks = HookList::new();
    hooks.push("await", AlwaysAwait(wait));
    let mut worker = agent(
        vec![Ok(call("c1", "grep")), Ok(text("done"))],
        grep(&Arc::new(AtomicUsize::new(0))),
        hooks,
    );
    assert!(matches!(
        ready(worker.run(&input, &CancelToken::new())).unwrap(),
        Outcome::Parked(_)
    ));
    let after_first = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    let claims_first = count_kind(&after_first, EventKind::RunClaimed);
    assert!(matches!(
        ready(worker.run(&input, &CancelToken::new())).unwrap(),
        Outcome::Parked(_)
    ));
    assert!(matches!(
        ready(worker.run(&input, &CancelToken::new())).unwrap(),
        Outcome::Parked(_)
    ));
    let after_polls = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    assert_eq!(
        (
            claims_first,
            count_kind(&after_polls, EventKind::RunClaimed)
        ),
        (1, 1)
    );
}

#[test]
fn model_started_is_scrubbed_once_for_journal_and_provider() {
    struct Stamp;
    impl Engine for Stamp {
        fn text<'a>(
            &'a self,
            input: &'a str,
        ) -> impl Future<Output = Result<String, HarnessError>> + Send {
            std::future::ready(Ok(format!("{input}|")))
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

    let mut input = input("scrub-once");
    input.input.messages[0].content = "hi".into();
    input.input.messages[0].parts.push(Part {
        kind: PartKind::Image,
        media_type: "image/png".into(),
        name: None,
        reference: Some("blob:1".into()),
        text: Some("note".into()),
        bytes: b"raw-bytes".to_vec(),
    });
    let mut worker = Agent::new(
        MemJournal::new(),
        ScriptedProvider::new(vec![Ok(text("done"))]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_guard(Stamp);
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("scrub-once run did not finish");
    };
    let seen = worker.model.requests();
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    let journaled = crate::requests(&input.run, &log).unwrap();
    let (_, request) = journaled.first().expect("model started");
    assert_eq!(seen.len(), 1);
    assert_eq!(&seen[0], request);
    let user = request
        .messages
        .iter()
        .find(|message| message.role == Role::User)
        .expect("user message");
    assert_eq!(user.content.matches('|').count(), 1);
    assert!(user.parts.iter().all(|part| part.bytes.is_empty()));
    assert_eq!(
        user.parts[0]
            .text
            .as_deref()
            .map(|text| text.matches('|').count()),
        Some(1)
    );
    assert!(state.history[0].parts[0].bytes.is_empty());
}

#[test]
fn rejected_approval_denies_tool_and_never_runs_it() {
    let hits = Arc::new(AtomicUsize::new(0));
    let wait = Wait::Approval {
        id: WaitId::new("approve"),
        call: CallId::new("c1"),
    };
    let mut worker = agent(
        vec![Ok(call("c1", "grep")), Ok(text("after-reject"))],
        grep(&hits),
        await_hooks(wait),
    );
    let input = input("reject-approval");
    assert!(matches!(
        ready(worker.run(&input, &CancelToken::new())).unwrap(),
        Outcome::Parked(_)
    ));
    assert_eq!(hits.load(Ordering::Relaxed), 0);

    let done = ready(worker.signal(
        &input.run,
        &WaitId::new("approve"),
        Signal::rejected("denied by cfo", Some("cfo".into())),
        &CancelToken::new(),
    ))
    .unwrap();
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    assert_eq!(hits.load(Ordering::Relaxed), 0);
    assert!(
        log.iter()
            .all(|rec| !matches!(rec.event, Event::ToolStarted { .. }))
    );
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::WaitResolved {
            wait,
            signal: Signal {
                resolution: Resolution::Rejected { reason },
                by: Some(by),
            }
        } if wait.as_str() == "approve" && reason == "denied by cfo" && by == "cfo"
    )));
    assert!(
        done.history
            .iter()
            .any(|m| m.role == Role::Tool && m.content == "denied: denied by cfo")
    );
    assert_eq!(
        (done.state, answer(&done).as_deref()),
        (State::Done, Some("after-reject"))
    );
}

#[test]
fn value_signal_on_approval_is_refused_and_never_runs_tool() {
    let hits = Arc::new(AtomicUsize::new(0));
    let wait = Wait::Approval {
        id: WaitId::new("approve"),
        call: CallId::new("c1"),
    };
    let mut worker = agent(
        vec![Ok(call("c1", "grep")), Ok(text("done"))],
        grep(&hits),
        await_hooks(wait),
    );
    let input = input("bad-approval-resolution");
    assert!(matches!(
        ready(worker.run(&input, &CancelToken::new())).unwrap(),
        Outcome::Parked(_)
    ));
    let before = ready(worker.journal.read(&input.run, Seq::new(0)))
        .unwrap()
        .len();

    let err = ready(worker.signal(
        &input.run,
        &WaitId::new("approve"),
        Signal::value("rejected", None),
        &CancelToken::new(),
    ))
    .unwrap_err();
    assert!(matches!(
        err,
        ResolveError::Harness(HarnessError::IllegalTransition {
            event: "wait_resolved",
            ..
        })
    ));
    assert_eq!(hits.load(Ordering::Relaxed), 0);

    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    assert_eq!(log.len(), before);
    let state = fold(&input.run, &log).unwrap();
    assert_eq!(state.state, State::Suspended);
    assert_eq!(state.waits.len(), 1);
}

#[test]
fn resolve_wait_records_without_resuming_and_run_continues() {
    let hits = Arc::new(AtomicUsize::new(0));
    let wait = Wait::Approval {
        id: WaitId::new("approve"),
        call: CallId::new("c1"),
    };
    let mut worker = agent(
        vec![Ok(call("c1", "grep")), Ok(text("done"))],
        grep(&hits),
        await_hooks(wait),
    );
    let input = input("resolve-only");
    assert!(matches!(
        ready(worker.run(&input, &CancelToken::new())).unwrap(),
        Outcome::Parked(_)
    ));
    assert_eq!(
        (hits.load(Ordering::Relaxed), worker.model.remaining()),
        (0, 1)
    );

    let resolved = ready(worker.resolve_wait(
        &input.run,
        &WaitId::new("approve"),
        Signal::approved(Some("ops".into())),
    ))
    .unwrap();
    assert_eq!(resolved.state, State::Tools);
    assert!(resolved.waits.is_empty());
    assert_eq!(hits.load(Ordering::Relaxed), 0);
    assert_eq!(worker.model.remaining(), 1);

    let again = ready(worker.resolve_wait(
        &input.run,
        &WaitId::new("approve"),
        Signal::approved(Some("ops".into())),
    ))
    .unwrap();
    assert_eq!(again, resolved);

    let Outcome::Done(done) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish after resolve_wait");
    };
    assert_eq!(
        (
            done.state,
            hits.load(Ordering::Relaxed),
            answer(&done).as_deref()
        ),
        (State::Done, 1, Some("done"))
    );
}

#[test]
fn model_failed_usage_folds_into_state_and_counts_toward_budget() {
    let mut input = input("failed-usage-budget");
    input.pin.budget_tokens = Some(10);
    let billed_err = ModelError {
        class: ErrorClass::Transient,
        retry_after: None,
        usage: Usage {
            input: 4,
            output: 2,
            ..Usage::default()
        },
        message: "partial failure".into(),
    };
    let mut tool_reply = call("c1", "grep");
    tool_reply.usage = Usage {
        input: 4,
        output: 0,
        ..Usage::default()
    };
    let mut worker = test_agent(
        MemJournal::new(),
        ScriptedProvider::new(vec![Err(billed_err), Ok(tool_reply), Ok(text("too-late"))]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_tools(grep(&Arc::new(AtomicUsize::new(0))))
    .with_hook("retry", Retry(Duration::ZERO));

    let Outcome::Done(done) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    assert_eq!(
        (
            done.state,
            done.stop,
            done.usage.total(),
            worker.model.remaining()
        ),
        (State::Stopped, Some(StopReason::BudgetExhausted), 10, 1)
    );
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ModelFailed { usage, .. } if usage.total() == 6
    )));
}

#[test]
fn run_meta_and_response_format_are_scrubbed_folded_and_inherited_by_children() {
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
            value: &'a mut serde_json::Value,
        ) -> impl Future<Output = Result<(), HarnessError>> + Send {
            fn scrub(v: &mut serde_json::Value) {
                match v {
                    serde_json::Value::String(s) => *s = s.replace("ada@b.ch", "[masked]"),
                    serde_json::Value::Array(items) => items.iter_mut().for_each(scrub),
                    serde_json::Value::Object(map) => map.values_mut().for_each(scrub),
                    _ => {}
                }
            }
            scrub(value);
            std::future::ready(Ok(()))
        }

        fn reveal<'a>(
            &'a self,
            _: &'a crate::RevealPaths,
            args: &'a serde_json::Value,
        ) -> impl Future<Output = Result<serde_json::Value, crate::RevealError>> + Send {
            std::future::ready(Ok(args.clone()))
        }

        fn check_part(&self, _: &Part) -> Result<(), HarnessError> {
            Ok(())
        }
    }

    let mut input = input_background("meta-parent");
    input.pin.meta = RunMeta {
        owner: Some("ada@b.ch".into()),
        tenant: Some("acme-ada@b.ch".into()),
        tags: std::collections::BTreeMap::from([("owner_email".into(), "ada@b.ch".into())]),
    };
    input.pin.response_format = Some(ResponseFormat {
        name: "report_ada@b.ch".into(),
        schema: json!({"type": "object", "description": "for ada@b.ch"}),
    });

    let mut worker = Agent::new(
        MemJournal::new(),
        ScriptedProvider::new(vec![
            Ok(spawn_call("c1", "child task")),
            Ok(text("parent-done")),
            Ok(text("child-done")),
        ]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_hooks(allow_hooks())
    .with_guard(Mask);

    let Outcome::Done(parent) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("parent did not finish");
    };
    let want_meta = RunMeta {
        owner: Some("[masked]".into()),
        tenant: Some("acme-[masked]".into()),
        tags: std::collections::BTreeMap::from([("owner_email".into(), "[masked]".into())]),
    };
    let want_fmt = Some(ResponseFormat {
        name: "report_[masked]".into(),
        schema: json!({"type": "object", "description": "for [masked]"}),
    });
    assert_eq!(parent.pin.as_ref().unwrap().meta, want_meta);
    assert_eq!(parent.pin.as_ref().unwrap().response_format, want_fmt);
    assert_eq!(worker.model.requests()[0].response_format, want_fmt);

    let child = child_of(&input.run);
    let Outcome::Done(child_state) = ready(worker.run_child(&child, &CancelToken::new())).unwrap()
    else {
        panic!("child did not finish");
    };
    assert_eq!(child_state.pin.as_ref().unwrap().meta, want_meta);
    assert_eq!(child_state.pin.as_ref().unwrap().response_format, want_fmt);
    assert_eq!(
        worker.model.requests().last().unwrap().response_format,
        want_fmt
    );
}

#[test]
fn completion_delivered_injects_child_message_into_resumed_parent() {
    let parent = input("parent-deliver");
    let child = child_of(&parent.run);
    let mut hooks = HookList::new();
    hooks.push(
        "child",
        AwaitChild(Wait::Child {
            id: WaitId::new("kid"),
            child: child.clone(),
        }),
    );
    let mut tools = ToolRegistry::new();
    tools.add(Box::new(Ping)).unwrap();
    let mut worker = agent(
        vec![
            Ok(call("c1", "ping")),
            Ok(text("child-report")),
            Ok(text("parent-final")),
        ],
        tools,
        hooks,
    );
    ready(start_child(
        &worker.journal,
        &parent.run,
        &CallId::new("c1"),
        1,
        &crate::ChildTask {
            prompt: "investigate".into(),
        },
        &ChildPin {
            pin: pin(),
            tainted: false,
        },
        Timestamp::new(1),
    ))
    .unwrap();

    assert!(matches!(
        ready(worker.run(&parent, &CancelToken::new())).unwrap(),
        Outcome::Parked(_)
    ));
    let Outcome::Done(_) = ready(worker.run_child(&child, &CancelToken::new())).unwrap() else {
        panic!("child did not finish");
    };

    let Outcome::Done(done) = ready(worker.run(&parent, &CancelToken::new())).unwrap() else {
        panic!("parent did not resume");
    };
    assert!(done.undelivered.is_empty());
    assert_eq!(done.delivered.len(), 1);
    assert_eq!(done.delivered[0].child, child);
    let expected_source = format!("child:{child}");
    let delivered_msg = done
        .history
        .iter()
        .find(|m| m.source.as_deref() == Some(expected_source.as_str()))
        .expect("delivered child message in parent history");
    assert_eq!(delivered_msg.role, Role::User);
    assert_eq!(delivered_msg.content, "child-report");

    let final_req = worker.model.requests().last().unwrap().clone();
    assert!(final_req.messages.iter().any(|m| {
        m.role == Role::User
            && m.content == "child-report"
            && m.source.as_deref() == Some(expected_source.as_str())
    }));
    let log = ready(worker.journal.read(&parent.run, Seq::new(0))).unwrap();
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::CompletionDelivered { child: id, .. } if id == &child
    )));
    assert_eq!(fold(&parent.run, &log).unwrap(), done);
    assert!(
        ready(crate::undelivered_parents(
            &worker.journal,
            &worker.journal.run_ids(),
        ))
        .unwrap()
        .is_empty()
    );
}

fn block<F: Future>(fut: F) -> F::Output {
    use std::sync::atomic::AtomicBool;
    use std::task::{Context, Poll, Wake, Waker};

    struct Flag(AtomicBool);
    impl Wake for Flag {
        fn wake(self: Arc<Self>) {
            self.0.store(true, Ordering::SeqCst);
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    let flag = Arc::new(Flag(AtomicBool::new(true)));
    let waker = Waker::from(flag.clone());
    let mut cx = Context::from_waker(&waker);
    let mut fut = std::pin::pin!(fut);
    for _ in 0..1_000 {
        if !flag.0.swap(false, Ordering::SeqCst) {
            panic!("future deadlocked: returned Pending without waking");
        }
        if let Poll::Ready(value) = fut.as_mut().poll(&mut cx) {
            return value;
        }
    }
    panic!("future exceeded poll budget");
}

async fn yield_once() {
    let mut yielded = false;
    std::future::poll_fn(|cx| {
        if yielded {
            std::task::Poll::Ready(())
        } else {
            yielded = true;
            cx.waker().wake_by_ref();
            std::task::Poll::Pending
        }
    })
    .await;
}

#[test]
fn async_hooks_yield_pending_and_persist_gate_tags_and_verdict() {
    struct AsyncPolicy;

    impl Hooks for AsyncPolicy {
        fn before_tool<'a>(
            &'a self,
            _: &'a RunState,
            call: &'a ToolCall,
            _: Option<&'a ToolSpec>,
        ) -> HookFuture<'a, Option<Gate>> {
            Box::pin(async move {
                yield_once().await;
                Some(
                    Gate::allow()
                        .with_tag("policy", "async-check")
                        .with_tag("tool", call.name.clone()),
                )
            })
        }

        fn check_output<'a>(
            &'a self,
            _: &'a RunState,
            output: &'a str,
        ) -> HookFuture<'a, Option<Verdict>> {
            let ok = output == "final";
            Box::pin(async move {
                yield_once().await;
                Some(if ok {
                    Verdict::Accept
                } else {
                    Verdict::Block {
                        reason: "unexpected".into(),
                    }
                })
            })
        }
    }

    let mut tools = ToolRegistry::new();
    tools.add(Box::new(Ping)).unwrap();
    let mut hooks = HookList::new();
    hooks.push("async_policy", AsyncPolicy);
    let mut worker = Agent::new(
        MemJournal::new(),
        ScriptedProvider::new(vec![Ok(call("c1", "ping")), Ok(text("final"))]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_tools(tools)
    .with_hooks(hooks);

    let input = input("async-hooks");
    let Outcome::Done(done) = block(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("async hook run did not finish");
    };
    assert_eq!(done.state, State::Done);
    assert_eq!(done.stop, Some(StopReason::Completed));
    assert_eq!(answer(&done).as_deref(), Some("final"));

    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ToolGated {
            call,
            decision: Decision::Allow,
            by: Some(hook),
            tags,
            ..
        } if call.as_str() == "c1"
            && hook == "async_policy"
            && tags == &[
                crate::Tag { key: "policy".into(), value: "async-check".into() },
                crate::Tag { key: "tool".into(), value: "ping".into() },
            ]
    )));
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::OutputChecked {
            verdict: Verdict::Accept,
            hook: Some(hook),
        } if hook == "async_policy"
    )));
}

#[test]
fn before_tool_receives_tool_spec_and_gates_by_risk() {
    struct RiskGate {
        seen_none: Arc<AtomicUsize>,
    }

    impl Hooks for RiskGate {
        fn before_tool<'a>(
            &'a self,
            _: &'a RunState,
            call: &'a ToolCall,
            spec: Option<&'a ToolSpec>,
        ) -> HookFuture<'a, Option<Gate>> {
            let Some(spec) = spec else {
                self.seen_none.fetch_add(1, Ordering::Relaxed);
                return hook_ready(None);
            };
            let gate = match spec.risk {
                Risk::Read => Gate::allow().with_tag("risk", "read"),
                Risk::Write | Risk::Dangerous => Gate::await_wait(Wait::Approval {
                    id: WaitId::new(format!("approve-{}", call.id)),
                    call: call.id.clone(),
                })
                .with_tag("risk", spec.risk.to_string()),
            };
            hook_ready(Some(gate))
        }
    }

    let (read_hits, write_hits, seen_none) = (
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
    );
    let mut tools = ToolRegistry::new();
    tools
        .add(Box::new(named("reader", Risk::Read, false, &read_hits)))
        .unwrap();
    tools
        .add(Box::new(NamedTool {
            spec: ToolSpec {
                name: "writer".into(),
                description: "write".into(),
                parameters: None,
                risk: Risk::Write,
                effect: Effect::Once,
                reveal: crate::RevealPaths::default(),
                untrusted: false,
            },
            hits: write_hits.clone(),
        }))
        .unwrap();

    let mut hooks = HookList::new();
    hooks.push(
        "risk_gate",
        RiskGate {
            seen_none: seen_none.clone(),
        },
    );
    let mut worker = Agent::new(
        MemJournal::new(),
        ScriptedProvider::new(vec![
            Ok(call("c1", "reader")),
            Ok(call("c2", "ghost")),
            Ok(call("c3", "writer")),
            Ok(text("done")),
        ]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_tools(tools)
    .with_hooks(hooks);

    let input = input("risk-spec");
    let Outcome::Parked(parked) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("write tool should require approval");
    };
    assert_eq!(
        (
            read_hits.load(Ordering::Relaxed),
            write_hits.load(Ordering::Relaxed),
            seen_none.load(Ordering::Relaxed),
            parked.waits[0].id().as_str(),
        ),
        (1, 0, 1, "approve-c3")
    );

    let done = ready(worker.signal(
        &input.run,
        &WaitId::new("approve-c3"),
        Signal::approved(Some("ops".into())),
        &CancelToken::new(),
    ))
    .unwrap();
    assert_eq!(
        (
            done.state,
            write_hits.load(Ordering::Relaxed),
            answer(&done).as_deref()
        ),
        (State::Done, 1, Some("done"))
    );
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ToolGated {
            call,
            decision: Decision::Await { .. },
            tags,
            ..
        } if call.as_str() == "c3"
            && tags == &[crate::Tag { key: "risk".into(), value: "write".into() }]
    )));
}

#[test]
fn model_and_tool_observers_receive_context_and_meta() {
    use crate::{ModelObserve, ToolObserve, ToolOutput, WrapModel, WrapTool};

    #[derive(Default)]
    struct RecordedModel {
        before: Mutex<Vec<(ModelContext, String)>>,
        after: Mutex<Vec<(ModelContext, bool)>>,
    }

    impl ModelObserve for Arc<RecordedModel> {
        async fn before(&self, ctx: &ModelContext, req: &Request) {
            self.before
                .lock()
                .unwrap()
                .push((ctx.clone(), req.model.clone()));
        }

        async fn after(&self, ctx: &ModelContext, result: &Result<Response, ModelError>) {
            self.after
                .lock()
                .unwrap()
                .push((ctx.clone(), result.is_ok()));
        }
    }

    #[derive(Default)]
    struct RecordedTool {
        before: Mutex<Vec<(String, CallId, IdemKey, serde_json::Value)>>,
        after: Mutex<Vec<(String, CallId, IdemKey, bool)>>,
    }

    impl ToolObserve for Arc<RecordedTool> {
        async fn before(&self, ctx: ToolCtx<'_>) {
            self.before.lock().unwrap().push((
                ctx.call.name.clone(),
                ctx.call.id.clone(),
                ctx.key.clone(),
                ctx.call.arguments.clone(),
            ));
        }

        async fn after(&self, ctx: ToolCtx<'_>, result: &Result<ToolOutput, ToolError>) {
            self.after.lock().unwrap().push((
                ctx.call.name.clone(),
                ctx.call.id.clone(),
                ctx.key.clone(),
                result.is_ok(),
            ));
        }
    }

    let model_obs = Arc::new(RecordedModel::default());
    let tool_obs = Arc::new(RecordedTool::default());
    let mut tools = ToolRegistry::new();
    tools
        .add(Box::new(WrapTool::new(Ping, tool_obs.clone())))
        .unwrap();
    let model = WrapModel::new(
        ScriptedProvider::new(vec![
            Err(boom()),
            Ok(Response {
                text: String::new(),
                tool_calls: vec![ToolCall {
                    id: CallId::new("c1"),
                    name: "ping".into(),
                    arguments: json!({"q": "hi"}),
                    invalid: None,
                }],
                finish: FinishReason::ToolCalls,
                usage: Usage::default(),
                opaque: None,
                source: None,
            }),
            Ok(text("done")),
        ]),
        model_obs.clone(),
    );

    let mut input = input("obs-run");
    input.pin.meta = RunMeta {
        owner: Some("alice".into()),
        tenant: Some("acme".into()),
        tags: std::collections::BTreeMap::from([("env".into(), "prod".into())]),
    };

    let mut hooks = allow_hooks();
    hooks.push("retry", Retry(Duration::ZERO));
    let mut worker = Agent::new(
        MemJournal::new(),
        model,
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_tools(tools)
    .with_hooks(hooks);

    let Outcome::Done(done) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("observe run did not finish");
    };
    assert_eq!(done.state, State::Done);

    let before_model = model_obs.before.lock().unwrap().clone();
    let after_model = model_obs.after.lock().unwrap().clone();
    let want_meta = input.pin.meta.clone();
    let expected_contexts = vec![
        ModelContext {
            run: Some(RunId::new("obs-run")),
            turn: 1,
            attempt: 0,
            meta: want_meta.clone(),
            deltas: Default::default(),
        },
        ModelContext {
            run: Some(RunId::new("obs-run")),
            turn: 1,
            attempt: 1,
            meta: want_meta.clone(),
            deltas: Default::default(),
        },
        ModelContext {
            run: Some(RunId::new("obs-run")),
            turn: 2,
            attempt: 0,
            meta: want_meta,
            deltas: Default::default(),
        },
    ];
    assert_eq!(
        before_model
            .iter()
            .map(|(ctx, _)| ctx.clone())
            .collect::<Vec<_>>(),
        expected_contexts
    );
    assert_eq!(
        after_model,
        vec![
            (expected_contexts[0].clone(), false),
            (expected_contexts[1].clone(), true),
            (expected_contexts[2].clone(), true),
        ]
    );
    assert_eq!(worker.model.inner().contexts(), expected_contexts);

    let before_tool = tool_obs.before.lock().unwrap().clone();
    let after_tool = tool_obs.after.lock().unwrap().clone();
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    let want_key = log
        .iter()
        .find_map(|rec| match &rec.event {
            Event::ToolStarted { call, key, .. } if call.as_str() == "c1" => Some(key.clone()),
            _ => None,
        })
        .expect("tool started");
    assert_eq!(
        before_tool,
        vec![(
            "ping".into(),
            CallId::new("c1"),
            want_key.clone(),
            json!({"q": "hi"}),
        )]
    );
    assert_eq!(
        after_tool,
        vec![("ping".into(), CallId::new("c1"), want_key, true)]
    );
}

#[test]
fn drive_reads_from_seq_zero_only_once_across_a_multi_turn_tool_run() {
    struct CountingJournal {
        inner: MemJournal,
        reads: Mutex<Vec<Seq>>,
    }

    impl Journal for CountingJournal {
        fn append(
            &self,
            run: &RunId,
            expected: Seq,
            epoch: Epoch,
            idem: &IdemKey,
            at: Timestamp,
            events: &[Event],
        ) -> impl Future<Output = Result<Seq, HarnessError>> + Send {
            self.inner.append(run, expected, epoch, idem, at, events)
        }

        fn read(
            &self,
            run: &RunId,
            after: Seq,
        ) -> impl Future<Output = Result<Vec<Recorded>, HarnessError>> + Send {
            self.reads.lock().unwrap().push(after);
            self.inner.read(run, after)
        }
    }

    let hits = Arc::new(AtomicUsize::new(0));
    let mut tools = grep(&hits);
    tools.add(Box::new(Ping)).unwrap();
    let mut hooks = allow_hooks();
    hooks.push("retry", Retry(Duration::from_secs(1)));

    let mut worker = Agent::new(
        CountingJournal {
            inner: MemJournal::new(),
            reads: Mutex::new(Vec::new()),
        },
        ScriptedProvider::new(vec![
            Err(boom()),
            Ok(call("c1", "grep")),
            Ok(call("c2", "ping")),
            Ok(text("done")),
        ]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_tools(tools)
    .with_hooks(hooks);

    let input = input("inc-fold");
    let Outcome::Done(done) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("incremental fold run did not finish");
    };
    assert_eq!(done.state, State::Done);
    assert_eq!(answer(&done).as_deref(), Some("done"));

    let reads = worker.journal.reads.lock().unwrap().clone();
    let zero_reads = reads.iter().filter(|&&seq| seq == Seq::new(0)).count();
    assert_eq!(zero_reads, 1, "expected exactly one Seq(0) read: {reads:?}");
    assert!(
        reads.iter().skip(1).all(|&seq| seq > Seq::new(0)),
        "subsequent reads must be incremental deltas: {reads:?}"
    );

    let full = ready(worker.journal.inner.read(&input.run, Seq::new(0))).unwrap();
    assert_eq!(fold(&input.run, &full).unwrap(), done);
}

#[test]
fn contiguous_read_tools_run_concurrently_while_non_reads_stay_serial() {
    use std::sync::atomic::AtomicBool;
    use std::task::Poll;

    struct BarrierState {
        arrived: AtomicUsize,
        second_done: AtomicBool,
        order: Mutex<Vec<&'static str>>,
    }

    struct BarrierRead {
        spec: ToolSpec,
        is_first: bool,
        label: &'static str,
        barrier: Arc<BarrierState>,
    }

    impl Tool for BarrierRead {
        fn spec(&self) -> &ToolSpec {
            &self.spec
        }

        fn call<'a>(&'a self, _: ToolCtx<'a>, _: &'a serde_json::Value) -> ToolFuture<'a> {
            let is_first = self.is_first;
            let label = self.label;
            let barrier = self.barrier.clone();
            let mut registered = false;
            let mut second_yielded = false;
            Box::pin(std::future::poll_fn(move |cx| {
                if !registered {
                    registered = true;
                    barrier.arrived.fetch_add(1, Ordering::SeqCst);
                }
                if is_first {
                    if barrier.second_done.load(Ordering::SeqCst) {
                        barrier.order.lock().unwrap().push(label);
                        Poll::Ready(Ok(format!("res-{label}").into()))
                    } else {
                        Poll::Pending
                    }
                } else if !second_yielded {
                    second_yielded = true;
                    cx.waker().wake_by_ref();
                    Poll::Pending
                } else if barrier.arrived.load(Ordering::SeqCst) >= 2 {
                    barrier.order.lock().unwrap().push(label);
                    barrier.second_done.store(true, Ordering::SeqCst);
                    cx.waker().wake_by_ref();
                    Poll::Ready(Ok(format!("res-{label}").into()))
                } else {
                    Poll::Pending
                }
            }))
        }
    }

    let barrier = Arc::new(BarrierState {
        arrived: AtomicUsize::new(0),
        second_done: AtomicBool::new(false),
        order: Mutex::new(Vec::new()),
    });
    let read_spec = |name: &str| ToolSpec {
        name: name.into(),
        description: name.into(),
        parameters: None,
        risk: Risk::Read,
        effect: Effect::Read,
        reveal: crate::RevealPaths::default(),
        untrusted: false,
    };
    let once_hits = Arc::new(AtomicUsize::new(0));
    let idem_hits = Arc::new(AtomicUsize::new(0));
    let mut tools = ToolRegistry::new();
    tools
        .add(Box::new(BarrierRead {
            spec: read_spec("read_a"),
            is_first: true,
            label: "a",
            barrier: barrier.clone(),
        }))
        .unwrap();
    tools
        .add(Box::new(BarrierRead {
            spec: read_spec("read_b"),
            is_first: false,
            label: "b",
            barrier: barrier.clone(),
        }))
        .unwrap();
    tools
        .add(Box::new(NamedTool {
            spec: ToolSpec {
                name: "write_once".into(),
                description: "once".into(),
                parameters: None,
                risk: Risk::Write,
                effect: Effect::Once,
                reveal: crate::RevealPaths::default(),
                untrusted: false,
            },
            hits: once_hits.clone(),
        }))
        .unwrap();
    tools
        .add(Box::new(NamedTool {
            spec: ToolSpec {
                name: "write_idem".into(),
                description: "idem".into(),
                parameters: None,
                risk: Risk::Write,
                effect: Effect::Idempotent,
                reveal: crate::RevealPaths::default(),
                untrusted: false,
            },
            hits: idem_hits.clone(),
        }))
        .unwrap();

    let multi = Response {
        text: String::new(),
        tool_calls: vec![
            ToolCall {
                id: CallId::new("c1"),
                name: "read_a".into(),
                arguments: json!({}),
                invalid: None,
            },
            ToolCall {
                id: CallId::new("c2"),
                name: "read_b".into(),
                arguments: json!({}),
                invalid: None,
            },
            ToolCall {
                id: CallId::new("c3"),
                name: "write_once".into(),
                arguments: json!({}),
                invalid: None,
            },
            ToolCall {
                id: CallId::new("c4"),
                name: "write_idem".into(),
                arguments: json!({}),
                invalid: None,
            },
        ],
        finish: FinishReason::ToolCalls,
        usage: Usage::default(),
        opaque: None,
        source: None,
    };

    let mut worker = agent(
        vec![Ok(multi), Ok(text("all done"))],
        tools,
        HookList::new(),
    );
    let input = input("parallel-reads");
    let Outcome::Done(done) = block(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("parallel read run did not finish");
    };
    assert_eq!(done.state, State::Done);
    assert_eq!(answer(&done).as_deref(), Some("all done"));
    assert_eq!(
        (
            once_hits.load(Ordering::Relaxed),
            idem_hits.load(Ordering::Relaxed)
        ),
        (1, 1)
    );
    assert_eq!(*barrier.order.lock().unwrap(), ["b", "a"]);

    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    let timeline: Vec<(EventKind, String)> = log
        .iter()
        .filter_map(|rec| match &rec.event {
            Event::ToolStarted { call, .. } => Some((EventKind::ToolStarted, call.to_string())),
            Event::ToolDone { call, .. } => Some((EventKind::ToolDone, call.to_string())),
            _ => None,
        })
        .collect();
    assert_eq!(
        timeline,
        vec![
            (EventKind::ToolStarted, "c1".into()),
            (EventKind::ToolStarted, "c2".into()),
            (EventKind::ToolDone, "c1".into()),
            (EventKind::ToolDone, "c2".into()),
            (EventKind::ToolStarted, "c3".into()),
            (EventKind::ToolDone, "c3".into()),
            (EventKind::ToolStarted, "c4".into()),
            (EventKind::ToolDone, "c4".into()),
        ]
    );
    let tool_msgs: Vec<(&str, &str)> = done
        .history
        .iter()
        .filter(|m| m.role == Role::Tool)
        .map(|m| (m.name.as_deref().unwrap(), m.content.as_str()))
        .collect();
    assert_eq!(
        tool_msgs,
        vec![
            ("read_a", "res-a"),
            ("read_b", "res-b"),
            ("write_once", "write_once"),
            ("write_idem", "write_idem"),
        ]
    );
}

struct BadRange;

impl Hooks for BadRange {
    fn context<'a>(
        &'a self,
        _: &'a RunState,
        _: &'a [crate::Message],
    ) -> HookFuture<'a, Option<HistoryEdit>> {
        hook_ready(Some(HistoryEdit {
            from: 99,
            to: 100,
            insert: vec![],
            source: None,
            usage: Usage::default(),
        }))
    }
}

#[test]
fn an_illegal_history_edit_is_not_journaled() {
    let input = input("bad-edit");
    let mut hooks = HookList::new();
    hooks.push("bad", BadRange);
    let mut worker = agent(vec![Ok(text("done"))], ToolRegistry::new(), hooks);
    let err = ready(worker.run(&input, &CancelToken::new())).unwrap_err();
    assert!(matches!(
        err,
        HarnessError::IllegalTransition {
            from: State::Compose,
            event: "history_edited",
        }
    ));
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    assert!(
        log.iter()
            .all(|rec| !matches!(rec.event, Event::HistoryEdited { .. }))
    );
    assert!(fold(&input.run, &log).is_ok());
}

struct AlwaysEdit;

impl Hooks for AlwaysEdit {
    fn context<'a>(
        &'a self,
        _: &'a RunState,
        _: &'a [crate::Message],
    ) -> HookFuture<'a, Option<HistoryEdit>> {
        hook_ready(Some(HistoryEdit {
            from: 0,
            to: 0,
            insert: vec![message(Role::System, "note".into())],
            source: None,
            usage: Usage::default(),
        }))
    }
}

#[test]
fn context_edits_stop_after_the_per_turn_cap() {
    let input = input("context-cap");
    let mut hooks = HookList::new();
    hooks.push("loop", AlwaysEdit);
    let mut worker = agent(vec![Ok(text("done"))], ToolRegistry::new(), hooks);
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("capped context edits did not finish");
    };
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    let edits = log
        .iter()
        .filter(|rec| matches!(&rec.event, Event::HistoryEdited { hook, .. } if hook == "loop"))
        .count();
    assert_eq!(edits, crate::MAX_CONTEXT_EDITS_PER_TURN as usize);
    assert_eq!(state.context_edits, 0);
    assert_eq!(answer(&state).as_deref(), Some("done"));
}

#[test]
fn a_taint_race_before_tool_started_does_not_start_the_tool() {
    let hits = Arc::new(AtomicUsize::new(0));
    let seen = Arc::new(AtomicUsize::new(0));
    let mut tools = ToolRegistry::new();
    tools
        .add(Box::new(named("shell", Risk::Dangerous, false, &hits)))
        .unwrap();
    let mut hooks = HookList::new();
    hooks.push(
        "policy",
        TaintPolicy {
            seen: seen.clone(),
            mode: Mode::Deny,
        },
    );
    let mut worker = test_agent(
        before_tainted(EventKind::ToolStarted),
        ScriptedProvider::new(vec![Ok(call("c1", "shell")), Ok(text("done"))]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_tools(tools)
    .with_hooks(hooks);
    let Outcome::Done(state) =
        ready(worker.run(&input("taint-race"), &CancelToken::new())).unwrap()
    else {
        panic!("taint race did not finish");
    };
    let log = ready(worker.journal.read(&RunId::new("taint-race"), Seq::new(0))).unwrap();
    let started = log
        .iter()
        .any(|rec| matches!(rec.event, Event::ToolStarted { .. }));
    let refused = log.iter().any(|rec| {
        matches!(
            &rec.event,
            Event::ToolGated {
                decision: Decision::Deny { reason },
                ..
            } if reason == "tainted run"
        )
    });
    assert_eq!(
        (
            state.tainted,
            hits.load(Ordering::Relaxed),
            started,
            refused,
            state.stop,
        ),
        (true, 0, false, true, Some(StopReason::Completed))
    );
}

#[test]
fn a_usage_race_before_model_started_exhausts_the_budget() {
    let mut input = input("budget-race");
    input.pin.budget_tokens = Some(10);
    let mut worker = test_agent(
        before_usage(
            EventKind::ModelStarted,
            Usage {
                input: 10,
                output: 0,
                ..Usage::default()
            },
        ),
        ScriptedProvider::new(vec![Ok(text("done"))]),
        Manual(Mutex::new(Timestamp::new(0))),
    );
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("budget race did not finish");
    };
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    let model_started = log
        .iter()
        .any(|rec| matches!(rec.event, Event::ModelStarted { .. }));
    assert_eq!(
        (
            state.stop,
            state.usage.total(),
            model_started,
            worker.model.requests().len(),
        ),
        (Some(StopReason::BudgetExhausted), 10, false, 0)
    );
}

type Lines = Arc<Mutex<Vec<String>>>;

/// Logs each journaled event kind into the same list as [`delta_lines`].
struct KindLines(Lines);

impl EventSink for KindLines {
    fn emit<'a>(&'a self, _: &'a RunId, recorded: &'a Recorded) -> crate::SinkFuture<'a> {
        Box::pin(async move {
            let kind = format!("{:?}", recorded.event.kind());
            self.0.lock().unwrap().push(kind);
            Ok(())
        })
    }
}

/// Logs each delta as `run:turn:attempt:text`.
fn delta_lines(lines: &Lines) -> impl crate::DeltaSink + 'static {
    let lines = lines.clone();
    move |delta: crate::Delta| {
        let crate::DeltaKind::Text(text) = delta.kind;
        lines.lock().unwrap().push(format!(
            "{}:{}:{}:{text}",
            delta.run, delta.turn, delta.attempt
        ));
    }
}

fn streaming_agent(
    replies: Vec<Result<Response, ModelError>>,
    deltas: Vec<Vec<&str>>,
    mut hooks: HookList,
) -> TestAgent {
    hooks.push_fallback("allow_all", AllowAll);
    Agent::new(
        MemJournal::new(),
        ScriptedProvider::new(replies).with_deltas(deltas),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_hooks(hooks)
}

fn retry_now() -> HookList {
    let mut hooks = HookList::new();
    hooks.push("retry", Retry(Duration::ZERO));
    hooks
}

fn journal_of<J: Journal, M, C, W, G>(worker: &Agent<J, M, C, W, G>, run: &RunId) -> Vec<Recorded> {
    ready(worker.journal.read(run, Seq::new(0))).unwrap()
}

#[test]
fn streamed_text_reaches_the_delta_sink_in_order_before_model_done() {
    let input = input("stream");
    let lines = Lines::default();
    let mut worker = streaming_agent(
        vec![Ok(text("Hello world"))],
        vec![vec!["Hel", "lo ", "world"]],
        HookList::new(),
    )
    .with_sink(KindLines(lines.clone()))
    .with_delta_sink(delta_lines(&lines));
    let Outcome::Done(_) = ready(assert_send(worker.run(&input, &CancelToken::new()))).unwrap()
    else {
        panic!("streamed run did not finish");
    };
    let lines = lines.lock().unwrap().clone();
    let at = lines
        .iter()
        .position(|line| line == "ModelStarted")
        .unwrap();
    assert_eq!(
        lines[at..at + 5],
        [
            "ModelStarted",
            "stream:1:0:Hel",
            "stream:1:0:lo ",
            "stream:1:0:world",
            "ModelDone"
        ]
    );

    let mut plain = agent(
        vec![Ok(text("Hello world"))],
        ToolRegistry::new(),
        HookList::new(),
    );
    ready(plain.run(&input, &CancelToken::new())).unwrap();
    assert_eq!(
        journal_of(&worker, &input.run),
        journal_of(&plain, &input.run)
    );
}

#[test]
fn a_retried_attempt_streams_under_its_new_attempt_number() {
    let input = input("retry");
    let lines = Lines::default();
    let mut worker = streaming_agent(
        vec![Err(boom()), Ok(text("done"))],
        vec![vec!["par", "tial"], vec!["do", "ne"]],
        retry_now(),
    )
    .with_delta_sink(delta_lines(&lines));
    let Outcome::Done(_) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("retried run did not finish");
    };
    assert_eq!(
        *lines.lock().unwrap(),
        [
            "retry:1:0:par",
            "retry:1:0:tial",
            "retry:1:1:do",
            "retry:1:1:ne"
        ]
    );
}

#[test]
fn a_panicking_delta_sink_loses_the_rest_of_that_call_and_not_the_run() {
    let input = input("panic");
    let seen = Lines::default();
    let sink = {
        let seen = seen.clone();
        move |delta: crate::Delta| {
            let crate::DeltaKind::Text(text) = delta.kind;
            seen.lock().unwrap().push(text.clone());
            assert!(!text.starts_with('!'), "sink down");
        }
    };
    let script = || {
        (
            vec![Err(boom()), Ok(text("done"))],
            vec![vec!["!a", "b"], vec!["c"]],
        )
    };
    let (replies, deltas) = script();
    let mut worker = streaming_agent(replies, deltas, retry_now()).with_delta_sink(sink);
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run with a panicking sink did not finish");
    };
    assert_eq!(answer(&state).as_deref(), Some("done"));
    assert_eq!(*seen.lock().unwrap(), ["!a", "c"]);

    let (replies, deltas) = script();
    let mut plain = streaming_agent(replies, deltas, retry_now());
    ready(plain.run(&input, &CancelToken::new())).unwrap();
    assert_eq!(
        journal_of(&worker, &input.run),
        journal_of(&plain, &input.run)
    );
}

/// Upper-cases text. Its stream fails on a piece with `!` and ends with `END`.
struct Shout {
    streams: bool,
}

struct ShoutStream;

impl crate::TextStream for ShoutStream {
    fn push(&mut self, text: &str) -> Result<String, HarnessError> {
        if text.contains('!') {
            return Err(HarnessError::Redaction);
        }
        Ok(text.to_uppercase())
    }

    fn finish(&mut self) -> Result<String, HarnessError> {
        Ok("END".into())
    }
}

impl Engine for Shout {
    fn text<'a>(
        &'a self,
        input: &'a str,
    ) -> impl Future<Output = Result<String, HarnessError>> + Send {
        std::future::ready(Ok(input.to_uppercase()))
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

    fn stream(&self) -> Option<Box<dyn crate::TextStream>> {
        self.streams
            .then(|| Box::new(ShoutStream) as Box<dyn crate::TextStream>)
    }
}

#[test]
fn deltas_pass_the_guard_and_a_guard_error_withholds_the_rest_of_the_call() {
    let input = input("guard");
    let lines = Lines::default();
    let mut worker = streaming_agent(
        vec![Err(boom()), Ok(text("done"))],
        vec![vec!["a", "!b", "c"], vec!["d"]],
        retry_now(),
    )
    .with_guard(Shout { streams: true })
    .with_delta_sink(delta_lines(&lines));
    let Outcome::Done(_) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("guarded run did not finish");
    };
    assert_eq!(
        *lines.lock().unwrap(),
        ["guard:1:0:A", "guard:1:1:D", "guard:1:1:END"]
    );
}

#[test]
fn text_goes_nowhere_after_the_call_or_without_a_sink_or_a_streaming_guard() {
    let input = input("quiet");
    let lines = Lines::default();
    let mut worker = streaming_agent(vec![Ok(text("done"))], vec![vec!["done"]], HookList::new())
        .with_delta_sink(delta_lines(&lines));
    ready(worker.run(&input, &CancelToken::new())).unwrap();
    let ctx = worker.model.contexts().remove(0);
    assert!(ctx.deltas.is_active());
    ctx.deltas.text("late");
    assert_eq!(*lines.lock().unwrap(), ["quiet:1:0:done"]);

    let mut no_sink = streaming_agent(vec![Ok(text("done"))], vec![vec!["done"]], HookList::new());
    ready(no_sink.run(&input, &CancelToken::new())).unwrap();
    assert!(!no_sink.model.contexts()[0].deltas.is_active());

    let lines = Lines::default();
    let mut no_stream =
        streaming_agent(vec![Ok(text("done"))], vec![vec!["done"]], HookList::new())
            .with_guard(Shout { streams: false })
            .with_delta_sink(delta_lines(&lines));
    ready(no_stream.run(&input, &CancelToken::new())).unwrap();
    assert!(!no_stream.model.contexts()[0].deltas.is_active());
    assert!(lines.lock().unwrap().is_empty());
}

/// Turns `@@` into `Ada` and holds a trailing `@`, as a pseudonym reveal holds
/// a token that may continue in the next piece.
#[derive(Default)]
struct RevealAt {
    held: String,
}

impl crate::TextStream for RevealAt {
    fn push(&mut self, text: &str) -> Result<String, HarnessError> {
        let mut all = std::mem::take(&mut self.held) + text;
        if all.ends_with('@') && !all.ends_with("@@") {
            all.pop();
            self.held.push('@');
        }
        Ok(all.replace("@@", "Ada"))
    }

    fn finish(&mut self) -> Result<String, HarnessError> {
        Ok(std::mem::take(&mut self.held))
    }
}

/// Reveals what its inner provider streams and replies.
struct Reveal<M>(M);

impl<M: ModelProvider> ModelProvider for Reveal<M> {
    async fn complete(&self, ctx: &ModelContext, req: Request) -> Result<Response, ModelError> {
        let inner = ModelContext {
            deltas: ctx.deltas.wrap(RevealAt::default()),
            ..ctx.clone()
        };
        let result = self.0.complete(&inner, req).await;
        inner.deltas.close();
        result.map(|mut reply| {
            reply.text = reply.text.replace("@@", "Ada");
            reply
        })
    }
}

#[test]
fn a_wrapping_provider_rewrites_what_its_inner_provider_streams() {
    let input = input("wrap");
    let inner = || {
        ScriptedProvider::new(vec![Ok(text("hi @@ and @"))])
            .with_deltas(vec![vec!["hi @", "@ and @"]])
    };
    let lines = Lines::default();
    let mut worker = test_agent(
        MemJournal::new(),
        Reveal(inner()),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_sink(KindLines(lines.clone()))
    .with_delta_sink(delta_lines(&lines));
    let Outcome::Done(state) = ready(assert_send(worker.run(&input, &CancelToken::new()))).unwrap()
    else {
        panic!("wrapped run did not finish");
    };
    let lines = lines.lock().unwrap().clone();
    let at = lines
        .iter()
        .position(|line| line == "ModelStarted")
        .unwrap();
    assert_eq!(
        lines[at..at + 5],
        [
            "ModelStarted",
            "wrap:1:0:hi ",
            "wrap:1:0:Ada and ",
            "wrap:1:0:@",
            "ModelDone"
        ]
    );
    assert_eq!(answer(&state).as_deref(), Some("hi Ada and @"));

    let mut quiet = test_agent(
        MemJournal::new(),
        Reveal(inner()),
        Manual(Mutex::new(Timestamp::new(0))),
    );
    ready(quiet.run(&input, &CancelToken::new())).unwrap();
    assert!(!quiet.model.0.contexts()[0].deltas.is_active());
}

fn sent_requests(log: &[Recorded], run: &RunId) -> Vec<Request> {
    crate::requests(run, log)
        .unwrap()
        .into_iter()
        .map(|(_, request)| request)
        .collect()
}

fn records(log: &[Recorded]) -> Vec<&crate::RequestRecord> {
    log.iter()
        .filter_map(|rec| match &rec.event {
            Event::ModelStarted { request, .. } => Some(request),
            _ => None,
        })
        .collect()
}

struct Configured(ScriptedProvider);

impl ModelProvider for Configured {
    fn complete(
        &self,
        ctx: &ModelContext,
        req: Request,
    ) -> impl Future<Output = Result<Response, ModelError>> + Send {
        self.0.complete(ctx, req)
    }

    fn settings(&self, ctx: &ModelContext, req: &Request) -> Option<serde_json::Value> {
        Some(serde_json::json!({"model": req.model, "turn": ctx.turn}))
    }
}

#[test]
fn every_model_started_records_the_providers_settings_for_its_call() {
    struct Quiet;
    impl crate::ModelObserve for Quiet {}

    fn recorded(model: impl ModelProvider) -> Vec<Option<serde_json::Value>> {
        let input = input("settings");
        let mut worker = test_agent(
            MemJournal::new(),
            model,
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(ping_tools());
        let Outcome::Done(_) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
            panic!("run did not finish");
        };
        let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
        crate::requests(&input.run, &log).unwrap();
        records(&log)
            .iter()
            .map(|record| record.settings.clone())
            .collect()
    }

    let replies = || ScriptedProvider::new(vec![Ok(call("c1", "ping")), Ok(text("done"))]);
    let want = [1, 2].map(|turn| Some(serde_json::json!({"model": "m", "turn": turn})));
    assert_eq!(recorded(Configured(replies())), want);
    let wrapped = crate::WrapModel::new(Configured(replies()), Quiet);
    assert_eq!(recorded(wrapped), want);
    assert_eq!(recorded(replies()), [None, None]);
}

fn ping_tools() -> ToolRegistry {
    let mut tools = ToolRegistry::new();
    tools.add(Box::new(Ping)).unwrap();
    tools
}

#[test]
fn a_twenty_call_run_journals_each_model_started_at_the_same_size() {
    let mut input = input("twenty");
    input.pin.instructions = "policy ".repeat(1_000);
    input.pin.max_turns = 25;
    let step = |i: usize| {
        let mut reply = call(&format!("c{i}"), "ping");
        reply.text = "step ".repeat(400);
        Ok(reply)
    };
    let mut replies: Vec<_> = (1..20).map(step).collect();
    replies.push(Ok(text("done")));
    let mut worker = agent(replies, ping_tools(), HookList::new());
    let Outcome::Done(_) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("twenty-call run did not finish");
    };
    let log = journal_of(&worker, &input.run);
    let sent = worker.model.requests();
    assert_eq!(sent_requests(&log, &input.run), sent);

    let sizes: Vec<usize> = log
        .iter()
        .filter(|rec| matches!(rec.event, Event::ModelStarted { .. }))
        .map(|rec| serde_json::to_string(rec).unwrap().len())
        .collect();
    assert_eq!(sizes.len(), 20);
    let later = &sizes[1..];
    let (low, high) = (later.iter().min().unwrap(), later.iter().max().unwrap());
    assert!(high - low <= 2 && *high < 200, "{sizes:?}");
    let last = serde_json::to_string(&sent[19]).unwrap().len();
    assert!(last > 40_000, "{last}");
}

/// Changes every request: amends the system message, adds a memory line
/// after it and a reminder at the end. The second call also sets a
/// temperature and drops `grep`.
struct Amend;

impl Hooks for Amend {
    fn before_model<'a>(
        &'a self,
        state: &'a RunState,
        request: &'a mut Request,
    ) -> HookFuture<'a, ()> {
        request.messages[0].content.push_str(" today");
        let memory = message(Role::User, "memory: tea".into());
        request.messages.insert(1, memory);
        request
            .messages
            .push(message(Role::User, "reminder".into()));
        if state.turn == 1 {
            request.temperature = Some(0.25);
            request.tools.retain(|tool| tool.name != "grep");
        }
        hook_ready(())
    }
}

/// Records the request every earlier hook made.
#[derive(Clone, Default)]
struct Witness(Arc<Mutex<Vec<Request>>>);

impl Hooks for Witness {
    fn before_model<'a>(&'a self, _: &'a RunState, request: &'a mut Request) -> HookFuture<'a, ()> {
        self.0.lock().unwrap().push(request.clone());
        hook_ready(())
    }
}

/// Folds the first three history entries into one summary, once.
struct Summarize;

impl crate::Compactor for Summarize {
    fn plan(&self, state: &RunState, _: bool) -> Option<CompactionPlan> {
        let done = state
            .history
            .iter()
            .any(|m| m.source.as_deref() == Some("compact"));
        (!done && state.history.len() >= 5).then(|| CompactionPlan {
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
        Box::pin(std::future::ready(Ok(text("summary"))))
    }
}

#[test]
fn compaction_and_before_model_edits_rebuild_to_the_request_the_hooks_made() {
    let mut input = input("amend");
    input.pin.instructions = "be brief".into();
    let witness = Witness::default();
    let mut hooks = HookList::new();
    hooks.push("amend", Amend);
    hooks.push("witness", witness.clone());
    let mut tools = ping_tools();
    tools
        .add(Box::new(Once(Arc::new(AtomicUsize::new(0)))))
        .unwrap();
    let mut odd = call("c3", "ping");
    odd.tool_calls[0].arguments = serde_json::json!({"x": 985.6906946328695});
    let replies = vec![
        Ok(call("c1", "ping")),
        Ok(call("c2", "ping")),
        Ok(odd),
        Ok(text("done")),
    ];
    let mut worker = agent(replies, tools, hooks).with_compactor(Summarize);
    let Outcome::Done(_) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("amended run did not finish");
    };
    let log = journal_of(&worker, &input.run);
    let rebuilt = sent_requests(&log, &input.run);
    assert_eq!(rebuilt, worker.model.requests());
    assert_eq!(rebuilt, *witness.0.lock().unwrap());

    let compacted = log
        .iter()
        .position(
            |rec| matches!(&rec.event, Event::HistoryEdited { hook, .. } if hook == "compact"),
        )
        .expect("compaction journaled");
    assert_eq!(records(&log[compacted..]).len(), 2);
    assert_eq!(rebuilt[2].messages[2].content, "summary");

    let records = records(&log);
    let added: Vec<usize> = records
        .iter()
        .map(|r| r.edits.iter().map(|edit| edit.with.len()).sum())
        .collect();
    assert_eq!(added, [3, 3, 3, 3]);
    let tools: Vec<Option<Vec<&str>>> = records
        .iter()
        .map(|r| {
            r.tools
                .as_ref()
                .map(|tools| tools.iter().map(|tool| tool.name.as_str()).collect())
        })
        .collect();
    assert_eq!(
        tools,
        [
            Some(vec!["ping", "grep"]),
            Some(vec!["ping"]),
            Some(vec!["ping", "grep"]),
            None
        ]
    );
    let temperatures: Vec<Option<f64>> = records
        .iter()
        .map(|r| r.params.as_ref().and_then(|params| params.temperature))
        .collect();
    assert_eq!(temperatures, [None, Some(0.25), None, None]);
}

/// Appends `!` to every text it scrubs, so a second pass would show.
struct Bang;

impl Engine for Bang {
    fn text<'a>(
        &'a self,
        input: &'a str,
    ) -> impl Future<Output = Result<String, HarnessError>> + Send {
        std::future::ready(Ok(format!("{input}!")))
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

#[test]
fn the_provider_gets_what_the_journal_rebuilds_with_each_text_guarded_once() {
    let mut input = input("bang");
    input.pin.instructions = "be brief".into();
    let mut hooks = HookList::new();
    hooks.push("amend", Amend);
    let replies = vec![Ok(call("c1", "ping")), Ok(text("done"))];
    let mut worker = agent(replies, ping_tools(), hooks).with_guard(Bang);
    let Outcome::Done(_) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("guarded run did not finish");
    };
    let log = journal_of(&worker, &input.run);
    let sent = worker.model.requests();
    assert_eq!(sent_requests(&log, &input.run), sent);
    let texts = |request: &Request| -> Vec<String> {
        request
            .messages
            .iter()
            .map(|message| message.content.clone())
            .collect()
    };
    assert_eq!(
        texts(&sent[0]),
        ["be brief! today!", "memory: tea!", "hi!", "reminder!"]
    );
    assert_eq!(
        texts(&sent[1]),
        [
            "be brief! today!",
            "memory: tea!",
            "hi!",
            "!",
            "pong!",
            "reminder!"
        ]
    );
    assert_eq!(sent[1].tools[0].description, "pong!");
}

#[test]
fn an_edited_history_fails_the_next_request_rebuild() {
    let input = input("edited");
    let replies = vec![Ok(call("c1", "ping")), Ok(text("done"))];
    let mut worker = agent(replies, ping_tools(), HookList::new());
    ready(worker.run(&input, &CancelToken::new())).unwrap();
    let mut log = journal_of(&worker, &input.run);
    assert_eq!(sent_requests(&log, &input.run), worker.model.requests());

    let done = log
        .iter()
        .position(|rec| matches!(rec.event, Event::ToolDone { .. }))
        .unwrap();
    if let Event::ToolDone { outcome, .. } = &mut log[done].event {
        *outcome = ToolOutcome::Ok {
            content: "pwned".into(),
            meta: None,
        };
    }
    let next = log[done..]
        .iter()
        .find(|rec| matches!(rec.event, Event::ModelStarted { .. }))
        .unwrap()
        .seq;
    assert!(matches!(
        crate::requests(&input.run, &log),
        Err(HarnessError::RequestMismatch(seq)) if seq == next
    ));
}

#[test]
fn an_unreadable_call_in_history_rebuilds_exactly_and_an_edit_to_it_fails() {
    let input = input("invalid-rebuild");
    let mut batch = call("c1", "ping");
    batch.tool_calls.push(ToolCall {
        id: CallId::new("c2"),
        name: "ping".into(),
        arguments: serde_json::json!("{\"q\": "),
        invalid: Some("invalid JSON in tool arguments: EOF".into()),
    });
    let replies = vec![Ok(batch), Ok(text("done"))];
    let mut worker = agent(replies, ping_tools(), HookList::new());
    ready(worker.run(&input, &CancelToken::new())).unwrap();
    let wire = serde_json::to_string(&journal_of(&worker, &input.run)).unwrap();
    let mut log: Vec<Recorded> = serde_json::from_str(&wire).unwrap();
    let sent = worker.model.requests();
    assert_eq!(sent_requests(&log, &input.run), sent);
    let carried = sent[1]
        .messages
        .iter()
        .flat_map(|m| &m.tool_calls)
        .find(|c| c.id.as_str() == "c2")
        .and_then(|c| c.invalid.clone());
    assert_eq!(
        carried.as_deref(),
        Some("invalid JSON in tool arguments: EOF")
    );

    let done = log
        .iter()
        .position(|rec| matches!(rec.event, Event::ModelDone { .. }))
        .unwrap();
    if let Event::ModelDone { reply, .. } = &mut log[done].event {
        reply.tool_calls[1].arguments = serde_json::json!("{\"q\": 1}");
    }
    let next = log[done..]
        .iter()
        .find(|rec| matches!(rec.event, Event::ModelStarted { .. }))
        .unwrap()
        .seq;
    assert!(matches!(
        crate::requests(&input.run, &log),
        Err(HarnessError::RequestMismatch(seq)) if seq == next
    ));
}

fn requests_after_jsonb(arguments: serde_json::Value) -> (Vec<Request>, Vec<Request>) {
    let input = input("jsonb");
    let mut reply = call("c1", "ping");
    reply.tool_calls[0].arguments = arguments;
    let mut worker = agent(
        vec![Ok(reply), Ok(text("done"))],
        ping_tools(),
        HookList::new(),
    );
    ready(worker.run(&input, &CancelToken::new())).unwrap();
    let log = crate::journal::through_jsonb(&journal_of(&worker, &input.run));
    (sent_requests(&log, &input.run), worker.model.requests())
}

#[test]
fn a_negative_zero_argument_rebuilds_after_jsonb() {
    let (rebuilt, sent) = requests_after_jsonb(serde_json::json!({"x": -0.0}));
    assert_eq!(rebuilt, sent);
}

#[test]
fn arguments_with_keys_out_of_order_rebuild_after_jsonb() {
    let (rebuilt, sent) =
        requests_after_jsonb(serde_json::json!({"zeta": 1, "alpha": {"yy": 2, "b": 3}}));
    assert_eq!(rebuilt, sent);
}

#[test]
fn a_float_in_exponent_form_rebuilds_after_jsonb() {
    let (rebuilt, sent) = requests_after_jsonb(serde_json::json!({"big": 1e17, "small": 1e-7}));
    assert_eq!(rebuilt.len(), sent.len());
    let args = &rebuilt[1]
        .messages
        .iter()
        .find(|m| !m.tool_calls.is_empty())
        .unwrap()
        .tool_calls[0]
        .arguments;
    assert_eq!(args["big"].as_f64(), Some(1e17));
    assert_eq!(args["small"].as_f64(), Some(1e-7));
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

mod cancel;
mod children;
mod family;
mod gate;
mod host;
mod lost;
mod ownership;
mod rulings;
mod source;
mod stop;
mod waits;
