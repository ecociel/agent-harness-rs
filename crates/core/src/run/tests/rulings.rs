//! What a run does once a gate, a person or a cap has ruled: a cancel holds,
//! a rerun keeps its key, and no cap lets the run go on for ever.

use serde_json::{Value, json};

use super::ownership::CancelAt;
use super::*;
use crate::{Completion, Engine, ParentRef, Tag};

type Act = Box<dyn Fn(&ToolCtx<'_>) -> Result<&'static str, ToolError> + Send + Sync>;

struct Fun {
    spec: ToolSpec,
    keys: Mutex<Vec<IdemKey>>,
    act: Act,
}

impl Fun {
    fn keys(&self) -> Vec<IdemKey> {
        self.keys.lock().unwrap().clone()
    }

    fn hits(&self) -> usize {
        self.keys.lock().unwrap().len()
    }
}

impl Tool for Arc<Fun> {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(&'a self, ctx: ToolCtx<'a>, _: &'a Value) -> ToolFuture<'a> {
        self.keys.lock().unwrap().push(ctx.key.clone());
        Box::pin(std::future::ready((self.act)(&ctx).map(Into::into)))
    }
}

fn fun(
    name: &str,
    effect: Effect,
    act: impl Fn(&ToolCtx<'_>) -> Result<&'static str, ToolError> + Send + Sync + 'static,
) -> Arc<Fun> {
    Arc::new(Fun {
        spec: ToolSpec {
            name: name.into(),
            description: name.into(),
            parameters: None,
            risk: Risk::Write,
            effect,
            reveal: crate::RevealPaths::default(),
            untrusted: false,
        },
        keys: Mutex::default(),
        act: Box::new(act),
    })
}

fn tools(list: &[&Arc<Fun>]) -> ToolRegistry {
    let mut tools = ToolRegistry::new();
    for tool in list {
        tools.add(Box::new((*tool).clone())).unwrap();
    }
    tools
}

/// Masks one address, and fails on a receipt.
struct Desk;

impl Engine for Desk {
    fn text<'a>(
        &'a self,
        input: &'a str,
    ) -> impl Future<Output = Result<String, HarnessError>> + Send {
        std::future::ready(if input.contains("receipt") {
            Err(HarnessError::Redaction)
        } else {
            Ok(input.replace("ada@b.ch", "[masked]"))
        })
    }

    fn value<'a>(
        &'a self,
        _: &'a mut Value,
    ) -> impl Future<Output = Result<(), HarnessError>> + Send {
        std::future::ready(Ok(()))
    }

    fn reveal<'a>(
        &'a self,
        _: &'a crate::RevealPaths,
        args: &'a Value,
    ) -> impl Future<Output = Result<Value, crate::RevealError>> + Send {
        std::future::ready(Ok(args.clone()))
    }
}

fn batch(calls: &[(&str, &str)]) -> Response {
    let mut reply = call("unused", "unused");
    reply.tool_calls = calls
        .iter()
        .flat_map(|(id, name)| call(id, name).tool_calls)
        .collect();
    reply
}

fn spent(mut reply: Response, input: u64) -> Response {
    reply.usage.input = input;
    reply
}

fn log_of<J: Journal, G>(
    worker: &Agent<J, ScriptedProvider, Manual, NoopWaker, G>,
    run: &RunId,
) -> Vec<Recorded> {
    ready(worker.journal.read(run, Seq::new(0))).unwrap()
}

fn started_keys(log: &[Recorded]) -> Vec<IdemKey> {
    log.iter()
        .filter_map(|rec| match &rec.event {
            Event::ToolStarted { key, .. } => Some(key.clone()),
            _ => None,
        })
        .collect()
}

fn done(outcome: Result<Outcome, HarnessError>) -> RunState {
    match outcome {
        Ok(Outcome::Done(state)) => state,
        other => panic!("the run did not end: {other:?}"),
    }
}

fn parked(outcome: Result<Outcome, HarnessError>) -> RunState {
    match outcome {
        Ok(Outcome::Parked(state)) => state,
        other => panic!("the run did not park: {other:?}"),
    }
}

/// The last two events of a cancelled run.
fn cancelled(detail: &str) -> [Event; 2] {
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

fn last_two(log: &[Recorded]) -> Vec<Event> {
    let tail = &log[log.len() - 2..];
    tail.iter().map(|rec| rec.event.clone()).collect()
}

#[test]
fn a_tool_that_waits_on_a_finished_child_settles_as_a_gates_wait_does() {
    let kid = RunId::new("kid");
    let wait = || Wait::Child {
        id: WaitId::new("join"),
        child: RunId::new("kid"),
    };
    let ends = |run: &str, effect, gate: Option<Wait>| {
        let case = input(run);
        let join = fun("join", effect, move |_| {
            Err(ToolError::Await {
                wait: wait(),
                tags: vec![],
            })
        });
        let mut hooks = HookList::new();
        if let Some(wait) = gate {
            hooks.push("join", AlwaysAwait(wait));
        }
        let replies = vec![Ok(call("c1", "join")), Ok(text("done"))];
        let mut worker = agent(replies, tools(&[&join]), hooks);
        let completed = Event::ChildCompleted {
            completion: Completion {
                child: kid.clone(),
                end_seq: Seq::new(9),
                reason: StopReason::Completed,
                output: Some("found it".into()),
                usage: Usage::default(),
                untrusted: false,
            },
        };
        ready(worker.journal.append(
            &case.run,
            Seq::new(0),
            Epoch::new(0),
            &IdemKey::new("seed"),
            Timestamp::new(0),
            &[started(&case, None), completed],
        ))
        .unwrap();
        let state = done(ready(worker.run(&case, &CancelToken::new())));
        assert_eq!(answer(&state).as_deref(), Some("done"), "{run}");
        (state.history, join.hits())
    };
    let (gated, _) = ends("gated", Effect::Read, Some(wait()));
    for effect in [Effect::Read, Effect::Idempotent, Effect::Once] {
        assert_eq!(ends(&effect.to_string(), effect, None), (gated.clone(), 1));
    }
}

/// Sets each call's id to its name, so two calls of one tool collide.
struct ByName;

impl Hooks for ByName {
    fn after_model<'a>(&'a self, _: &'a RunState, reply: &'a mut Message) -> HookFuture<'a, ()> {
        for call in &mut reply.tool_calls {
            call.id = CallId::new(call.name.clone());
        }
        hook_ready(())
    }
}

#[test]
fn a_reply_with_unusable_call_ids_is_a_failed_call_that_is_billed() {
    let grep = fun("grep", Effect::Read, |_| Ok("hit"));
    let twice = || Ok(spent(batch(&[("a", "grep"), ("b", "grep")]), 60));
    let blank = || Ok(spent(call("", "grep"), 60));
    let by_name = |retry: bool| {
        let mut hooks = HookList::new();
        hooks.push("by_name", ByName);
        if retry {
            hooks.push("retry", Retry(Duration::ZERO));
        }
        hooks
    };
    for (run, reply, hooks) in [
        ("repeated", twice(), by_name(false)),
        ("empty", blank(), HookList::new()),
    ] {
        let case = input(run);
        let mut worker = agent(vec![reply], tools(&[&grep]), hooks);
        let state = done(ready(worker.run(&case, &CancelToken::new())));
        assert_eq!(
            (state.stop, state.usage.total()),
            (Some(StopReason::Failed), 60),
            "{run}"
        );
        let log = log_of(&worker, &case.run);
        let Event::ModelFailed {
            class: ErrorClass::Invalid,
            usage,
            message,
            ..
        } = &log[log.len() - 2].event
        else {
            panic!("{run}: {:?}", log[log.len() - 2].event);
        };
        assert_eq!(usage.total(), 60, "{run}");
        assert!(message.contains("tool call id"), "{run}: {message}");
        assert_eq!(state.stop_detail.as_ref(), Some(message), "{run}");
    }

    let case = input("retried");
    let replies = vec![twice(), Ok(spent(text("done"), 5))];
    let mut worker = agent(replies, tools(&[&grep]), by_name(true));
    let state = done(ready(worker.run(&case, &CancelToken::new())));
    assert_eq!(
        (answer(&state).as_deref(), state.usage.total(), state.turn),
        (Some("done"), 65, 1)
    );
    assert_eq!(state.model_attempts, 2);
    assert_eq!(grep.hits(), 0);
}

/// A `pay` that a person cancels while it runs, so its outcome is unknown.
fn cancelled_pay(cancel: &CancelToken, detail: &str) -> Arc<Fun> {
    let (cancel, detail) = (cancel.clone(), detail.to_owned());
    fun("pay", Effect::Once, move |_| {
        cancel.cancel(Some(&detail));
        Ok("paid")
    })
}

#[test]
fn a_cancelled_run_stops_once_its_unknown_outcome_is_answered() {
    for (run, signal) in [
        ("value", Signal::value("paid", None)),
        ("rejected", Signal::rejected("not paid", None)),
        ("expired", Signal::expired()),
        ("rerun", Signal::rerun(None)),
    ] {
        let (case, cancel) = (input(run), CancelToken::new());
        let pay = cancelled_pay(&cancel, "user pressed stop");
        let mail = fun("mail", Effect::Once, |_| Ok("sent"));
        let replies = vec![
            Ok(batch(&[("c1", "pay"), ("c2", "mail")])),
            Ok(text("went on")),
        ];
        let mut worker = agent(replies, tools(&[&pay, &mail]), HookList::new());
        let state = parked(ready(worker.run(&case, &cancel)));
        let [Wait::UnknownOutcome { id, .. }] = &state.waits[..] else {
            panic!("{run}: {:?}", state.waits);
        };
        ready(worker.resolve_wait(&case.run, id, signal)).unwrap();

        let state = done(ready(worker.run(&case, &CancelToken::new())));
        assert_eq!(
            (state.stop, pay.hits(), mail.hits()),
            (Some(StopReason::Cancelled), 1, 0),
            "{run}"
        );
        let log = log_of(&worker, &case.run);
        assert_eq!(last_two(&log), cancelled("user pressed stop"), "{run}");
        assert_eq!(worker.model.remaining(), 1, "{run}");
    }
}

#[test]
fn a_cancelled_stored_call_ends_cancelled_once_its_outcome_is_answered() {
    let (case, cancel) = (input("stored"), CancelToken::new());
    let pay = cancelled_pay(&cancel, "space archived");
    let mut worker = agent(vec![], tools(&[&pay]), HookList::new());
    let stored = call("c1", "pay").tool_calls.remove(0);
    let granted: Vec<Tag> = Vec::new();
    let state = parked(ready(worker.run_call(
        &case,
        stored.clone(),
        granted.clone(),
        &cancel,
    )));
    let paid = Signal::value("paid", None);
    ready(worker.resolve_wait(&case.run, state.waits[0].id(), paid)).unwrap();
    done(ready(worker.run_call(
        &case,
        stored,
        granted,
        &CancelToken::new(),
    )));
    let log = log_of(&worker, &case.run);
    assert_eq!(last_two(&log), cancelled("space archived"));
    assert_eq!(pay.hits(), 1);
}

#[test]
fn the_detail_of_a_cancel_that_waits_is_journaled_redacted_then_capped() {
    let (case, cancel) = (input("detail"), CancelToken::new());
    let pay = cancelled_pay(&cancel, &format!("ada@b.ch left {}", "x".repeat(2_000)));
    let mut worker =
        agent(vec![Ok(call("c1", "pay"))], tools(&[&pay]), HookList::new()).with_guard(Desk);
    let state = parked(ready(worker.run(&case, &cancel)));
    let want: String = format!("[masked] left {}", "x".repeat(2_000))
        .chars()
        .take(999)
        .chain(['…'])
        .collect();
    let lost = serde_json::to_value(&log_of(&worker, &case.run).last().unwrap().event).unwrap();
    assert_eq!(
        lost,
        json!({"kind": "tool_lost", "call": "c1", "cancelled": {"detail": want}, "noted": true})
    );

    let answer = Signal::value("paid", None);
    ready(worker.resolve_wait(&case.run, state.waits[0].id(), answer)).unwrap();
    done(ready(worker.run(&case, &CancelToken::new())));
    assert_eq!(last_two(&log_of(&worker, &case.run)), cancelled(&want));
}

/// Appends up to the end of `ToolStarted` for the first call of a run.
const STARTED: usize = 7;

/// A worker that ran the first call and died before it could journal the result.
fn died_mid_call(
    case: &Input,
    tools: ToolRegistry,
    hooks: HookList,
    replies: Vec<Result<Response, ModelError>>,
) -> TestAgent<CrashJournal> {
    let mut worker = test_agent(
        CrashJournal::after(STARTED),
        ScriptedProvider::new(replies),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_tools(tools)
    .with_hooks(hooks)
    .with_fallback_hook("allow_all", AllowAll);
    let died = ready(worker.run(case, &CancelToken::new()));
    assert!(
        matches!(died, Err(HarnessError::Unavailable(_))),
        "{died:?}"
    );
    worker.journal.clear();
    worker
}

#[test]
fn a_call_rerun_after_a_crash_keeps_its_key_unless_it_runs_once() {
    let replies = || vec![Ok(call("c1", "charge")), Ok(text("done"))];
    for effect in [Effect::Read, Effect::Idempotent, Effect::Atomic] {
        let case = input(&effect.to_string());
        let charge = fun("charge", effect, |_| Ok("charged"));
        let mut worker = died_mid_call(&case, tools(&[&charge]), HookList::new(), replies());
        done(ready(worker.run(&case, &CancelToken::new())));
        let keys = charge.keys();
        assert_eq!(keys, started_keys(&log_of(&worker, &case.run)));
        assert_eq!(keys.len(), 2, "{effect}");
        assert_eq!(keys[0], keys[1], "{effect}");
    }

    let case = input("once");
    let charge = fun("charge", Effect::Once, |_| Ok("charged"));
    let mut worker = died_mid_call(&case, tools(&[&charge]), HookList::new(), replies());
    let state = parked(ready(worker.run(&case, &CancelToken::new())));
    let rerun = Signal::rerun(None);
    ready(worker.resolve_wait(&case.run, state.waits[0].id(), rerun)).unwrap();
    done(ready(worker.run(&case, &CancelToken::new())));
    let keys = charge.keys();
    assert_eq!(keys.len(), 2);
    assert_ne!(keys[0], keys[1]);
}

#[test]
fn a_call_rerun_after_a_wait_gets_a_new_key_unless_an_earlier_run_was_lost() {
    for lost in [false, true] {
        let case = input("sign-in");
        let sync = fun("sync", Effect::Idempotent, |ctx| {
            if ctx.resolved.is_empty() {
                return Err(ToolError::Await {
                    wait: Wait::Connector {
                        id: WaitId::new(format!("sign-in:{}", ctx.key)),
                        call: ctx.call.id.clone(),
                    },
                    tags: vec![],
                });
            }
            Ok("synced")
        });
        let replies = vec![Ok(call("c1", "sync")), Ok(text("done"))];
        let mut worker = died_mid_call(&case, tools(&[&sync]), HookList::new(), replies.clone());
        if !lost {
            sync.keys.lock().unwrap().clear();
            worker.journal = CrashJournal::after(usize::MAX);
            worker.model = ScriptedProvider::new(replies);
        }
        let state = parked(ready(worker.run(&case, &CancelToken::new())));
        let signed_in = Signal::approved(None);
        ready(worker.resolve_wait(&case.run, state.waits[0].id(), signed_in)).unwrap();
        done(ready(worker.run(&case, &CancelToken::new())));
        let keys = sync.keys();
        let [.., asked, ran] = &keys[..] else {
            panic!("{keys:?}")
        };
        assert_eq!(keys.len(), 2 + usize::from(lost));
        assert_eq!(keys[0], *asked);
        assert_eq!(asked == ran, lost, "{keys:?}");
    }
}

#[test]
fn each_run_of_a_once_call_has_its_own_key_after_a_loss_and_a_wait() {
    let case = input("once-sign-in");
    let charge = fun("charge", Effect::Once, |ctx| {
        let signed_in = |held: &crate::ResolvedWait| matches!(held.wait, Wait::Connector { .. });
        if ctx.resolved.iter().any(signed_in) {
            return Ok("charged");
        }
        Err(ToolError::Await {
            wait: Wait::Connector {
                id: WaitId::new("sign-in"),
                call: ctx.call.id.clone(),
            },
            tags: vec![],
        })
    });
    let replies = vec![Ok(call("c1", "charge")), Ok(text("done"))];
    let mut worker = died_mid_call(&case, tools(&[&charge]), HookList::new(), replies);
    for signal in [Signal::rerun(None), Signal::approved(None)] {
        let state = parked(ready(worker.run(&case, &CancelToken::new())));
        ready(worker.resolve_wait(&case.run, state.waits[0].id(), signal)).unwrap();
    }
    done(ready(worker.run(&case, &CancelToken::new())));
    let keys = charge.keys();
    let distinct: std::collections::BTreeSet<_> = keys.iter().collect();
    assert_eq!((keys.len(), distinct.len()), (3, 3), "{keys:?}");
}

/// Rules with `gate`, and sets other arguments on each ask.
struct Rewrite<F>(AtomicUsize, F);

impl<F: Fn(&RunState, &ToolCall) -> Gate + Send + Sync> Hooks for Rewrite<F> {
    fn before_tool<'a>(
        &'a self,
        state: &'a RunState,
        call: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        let ask = self.0.fetch_add(1, Ordering::SeqCst);
        let arguments = json!({"prompt": format!("look {ask}")});
        hook_ready(Some((self.1)(state, call).with_arguments(arguments)))
    }
}

fn rewrite(gate: impl Fn(&RunState, &ToolCall) -> Gate + Send + Sync + 'static) -> HookList {
    let mut hooks = HookList::new();
    hooks.push("rewrite", Rewrite(AtomicUsize::new(0), gate));
    hooks
}

/// The arguments of each ruling on the call, in order.
fn ruled(log: &[Recorded]) -> Vec<Value> {
    log.iter()
        .filter_map(|rec| match &rec.event {
            Event::ToolGated { arguments, .. } => arguments.clone(),
            _ => None,
        })
        .collect()
}

#[test]
fn a_call_lost_in_a_crash_reruns_with_the_arguments_it_had() {
    let case = input("lost-rewrite");
    let charge = fun("charge", Effect::Idempotent, |_| Ok("charged"));
    let replies = vec![Ok(call("c1", "charge")), Ok(text("done"))];
    let hooks = rewrite(|_, _| Gate::allow());
    let mut worker = died_mid_call(&case, tools(&[&charge]), hooks, replies);
    done(ready(worker.run(&case, &CancelToken::new())));
    let ruled = ruled(&log_of(&worker, &case.run));
    assert_eq!((ruled.len(), &ruled[0]), (2, &ruled[1]));
    let keys = charge.keys();
    assert_eq!((keys.len(), &keys[0]), (2, &keys[1]));
}

#[test]
fn a_call_a_person_approved_runs_with_the_arguments_they_saw() {
    let case = input("approved-rewrite");
    let ran = Arc::new(Mutex::new(Vec::new()));
    let seen = ran.clone();
    let pay = fun("pay", Effect::Once, move |ctx| {
        seen.lock().unwrap().push(ctx.call.arguments.clone());
        let signed_in = |held: &crate::ResolvedWait| matches!(held.wait, Wait::Connector { .. });
        if ctx.resolved.iter().any(signed_in) {
            return Ok("paid");
        }
        Err(ToolError::Await {
            wait: Wait::Connector {
                id: WaitId::new("sign-in"),
                call: ctx.call.id.clone(),
            },
            tags: vec![],
        })
    });
    let hooks = rewrite(|_, call| {
        Gate::await_wait(Wait::Approval {
            id: WaitId::new("ok"),
            call: call.id.clone(),
        })
    });
    let replies = vec![Ok(call("c1", "pay")), Ok(text("done"))];
    let mut worker = agent(replies, tools(&[&pay]), hooks);
    let token = CancelToken::new();
    parked(ready(worker.run(&case, &token)));
    let shown = ruled(&log_of(&worker, &case.run));
    for wait in ["ok", "sign-in"] {
        let yes = Signal::approved(None);
        ready(worker.signal(&case.run, &WaitId::new(wait), yes, &token)).unwrap();
    }
    let ran = ran.lock().unwrap();
    assert_eq!(ran[..], [shown[0].clone(), shown[0].clone()]);
}

#[test]
fn a_call_that_waits_for_a_sign_in_before_it_runs_can_get_new_arguments() {
    let case = input("sign-in-first");
    let sync = fun("sync", Effect::Idempotent, |_| Ok("synced"));
    let hooks = rewrite(|state, call| {
        if !state.calls[0].resolved.is_empty() {
            return Gate::allow();
        }
        Gate::await_wait(Wait::Connector {
            id: WaitId::new("sign-in"),
            call: call.id.clone(),
        })
    });
    let replies = vec![Ok(call("c1", "sync")), Ok(text("done"))];
    let mut worker = agent(replies, tools(&[&sync]), hooks);
    let token = CancelToken::new();
    parked(ready(worker.run(&case, &token)));
    let yes = Signal::approved(None);
    ready(worker.signal(&case.run, &WaitId::new("sign-in"), yes, &token)).unwrap();
    let ruled = ruled(&log_of(&worker, &case.run));
    assert_eq!((ruled.len(), sync.hits()), (2, 1));
    assert_ne!(ruled[0], ruled[1]);
}

#[test]
fn a_spawn_rerun_after_a_crash_keeps_its_key_and_its_child() {
    let case = input_background("spawn-rerun");
    let mut worker = test_agent(
        // The child's start lands. The parent's record of it does not.
        CrashJournal::after(STARTED + 1),
        ScriptedProvider::new(vec![Ok(spawn_call("c1", "look")), Ok(text("done"))]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_hooks(rewrite(|_, _| Gate::allow()));
    ready(worker.run(&case, &CancelToken::new())).unwrap_err();
    worker.journal.clear();
    let state = done(ready(worker.run(&case, &CancelToken::new())));
    let keys = started_keys(&log_of(&worker, &case.run));
    assert_eq!(keys.len(), 2);
    assert_eq!(keys[0], keys[1]);
    assert_eq!(state.children.len(), 1);
    let child = log_of(&worker, &child_of(&case.run));
    let Event::RunStarted { parent, .. } = &child[0].event else {
        panic!("the child did not start: {child:?}");
    };
    assert_eq!(*parent, Some(ParentRef { run: case.run }));
}

#[test]
fn a_repeated_unreadable_call_stops_at_the_repeat_cap() {
    let mut case = input("repeat");
    case.pin.max_repeat_calls = Some(2);
    case.pin.max_turns = 6;
    for invalid in [None, Some("arguments are not JSON".to_owned())] {
        case.run = RunId::new(format!("repeat-{}", invalid.is_some()));
        let mut reply = call("c1", "grep");
        reply.tool_calls[0].invalid = invalid;
        let replies = (0..6).map(|_| Ok(reply.clone())).collect();
        let grep = fun("grep", Effect::Read, |_| Ok("0 hits"));
        let mut worker = agent(replies, tools(&[&grep]), HookList::new());
        let state = done(ready(worker.run(&case, &CancelToken::new())));
        assert_eq!(
            (state.stop, worker.model.requests().len()),
            (Some(StopReason::LoopDetected), 3),
            "{}",
            case.run
        );
    }
}

struct Notes(AtomicUsize, Option<&'static str>);

impl Hooks for Notes {
    fn context<'a>(
        &'a self,
        _: &'a RunState,
        _: &'a [Message],
    ) -> HookFuture<'a, Option<HistoryEdit>> {
        let more = self.0.fetch_add(1, Ordering::SeqCst) < 40;
        hook_ready(more.then(|| HistoryEdit {
            from: 0,
            to: 0,
            insert: vec![message(Role::System, "note".into())],
            source: self.1.map(str::to_owned),
            usage: Usage::default(),
        }))
    }
}

#[test]
fn a_context_hook_named_compact_gets_the_edit_cap_of_any_hook() {
    for name in ["notes", "compact"] {
        for source in [None, Some("kb"), Some("compact")] {
            let case = input("edits");
            let mut hooks = HookList::new();
            hooks.push(name, Notes(AtomicUsize::new(0), source));
            let mut worker = agent(vec![Ok(text("done"))], ToolRegistry::new(), hooks);
            done(ready(worker.run(&case, &CancelToken::new())));
            let edits = log_of(&worker, &case.run)
                .iter()
                .filter(|rec| rec.event.kind() == EventKind::HistoryEdited)
                .count();
            assert_eq!(
                edits,
                crate::MAX_CONTEXT_EDITS_PER_TURN as usize,
                "{name} {source:?}"
            );
        }
    }
}

/// Wants a compaction at every ask, up to 20.
struct Eager(Arc<AtomicUsize>);

impl crate::Compactor for Eager {
    fn plan(&self, state: &RunState, _: bool) -> Option<CompactionPlan> {
        (self.0.load(Ordering::SeqCst) < 20).then(|| CompactionPlan {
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
    ) -> pin::Pin<Box<dyn Future<Output = Result<Response, ModelError>> + Send + 'a>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Box::pin(std::future::ready(Ok(text("summary"))))
    }
}

/// `Shout` rewrites every text it sees, the word "compact" too.
#[test]
fn a_turn_compacts_once_whatever_the_guard_rewrites() {
    let case = input("guarded-compaction");
    let summaries = Arc::new(AtomicUsize::new(0));
    let mut worker = agent(vec![Ok(text("done"))], ToolRegistry::new(), HookList::new())
        .with_guard(Shout { streams: false })
        .with_compactor(Eager(summaries.clone()));
    let state = done(ready(worker.run(&case, &CancelToken::new())));
    assert_eq!(answer(&state).as_deref(), Some("DONE"));
    assert_eq!(summaries.load(Ordering::SeqCst), 1);
}

#[test]
fn a_call_that_ran_reads_as_unknown_when_the_guard_fails_on_its_result() {
    let case = input("receipt");
    let pay = fun("pay", Effect::Once, |_| Ok("receipt 77"));
    let mut worker =
        agent(vec![Ok(call("c1", "pay"))], tools(&[&pay]), HookList::new()).with_guard(Desk);
    let failed = ready(worker.run(&case, &CancelToken::new()));
    assert!(matches!(failed, Err(HarnessError::Redaction)), "{failed:?}");
    let state = fold(&case.run, &log_of(&worker, &case.run)).unwrap();
    assert_eq!((state.stop, pay.hits()), (Some(StopReason::Failed), 1));
    let last = state.history.last().unwrap();
    assert_eq!(
        (last.role, last.content.as_str()),
        (Role::Tool, "outcome unknown")
    );
}

/// Halts the run on a call that has started before.
struct HaltRerun;

impl Hooks for HaltRerun {
    fn before_tool<'a>(
        &'a self,
        state: &'a RunState,
        _: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        let lost = state.calls.iter().any(|call| call.key.is_some());
        hook_ready(lost.then(|| Gate::halt(StopReason::Policy)))
    }
}

#[test]
fn a_call_lost_in_a_crash_reads_as_unknown_when_the_run_ends_before_its_rerun() {
    for (stop, reason) in [
        ("halt", StopReason::Policy),
        ("cancel", StopReason::Cancelled),
    ] {
        let case = input(stop);
        let charge = fun("charge", Effect::Idempotent, |_| Ok("charged"));
        let token = CancelToken::new();
        let mut hooks = HookList::new();
        if stop == "halt" {
            hooks.push("halt", HaltRerun);
        }
        let replies = vec![Ok(call("c1", "charge"))];
        let mut worker = died_mid_call(&case, tools(&[&charge]), hooks, replies);
        if stop == "cancel" {
            worker = worker.with_sink(CancelAt(EventKind::ToolLost, token.clone()));
        }
        let state = done(ready(worker.run(&case, &token)));
        assert_eq!((state.stop, charge.hits()), (Some(reason), 1), "{stop}");
        let last = state.history.last().unwrap();
        assert_eq!(last.content, "outcome unknown", "{stop}");
    }
}
