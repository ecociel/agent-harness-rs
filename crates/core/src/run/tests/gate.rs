//! Gate rulings a host needs: a proposal that never runs, arguments the
//! gate rewrites, a rejection that ends the run, and the texts the model
//! reads for calls that returned nothing.

use std::collections::BTreeMap;

use serde_json::{Value, json};

use super::stop::Crash;
use super::*;
use crate::ToolTexts;

/// A tool that records the arguments and the call it ran with.
struct Ran {
    spec: ToolSpec,
    reply: &'static str,
    seen: Mutex<Vec<(Value, ToolCall)>>,
}

impl Ran {
    fn hits(&self) -> usize {
        self.seen.lock().unwrap().len()
    }
}

impl Tool for Arc<Ran> {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(&'a self, ctx: ToolCtx<'a>, args: &'a Value) -> ToolFuture<'a> {
        self.seen
            .lock()
            .unwrap()
            .push((args.clone(), ctx.call.clone()));
        Box::pin(std::future::ready(Ok(self.reply.into())))
    }
}

fn ran(name: &str, effect: Effect, reply: &'static str) -> Arc<Ran> {
    Arc::new(Ran {
        spec: ToolSpec {
            name: name.into(),
            description: format!("{name} tool"),
            parameters: None,
            risk: Risk::Write,
            effect,
            reveal: crate::RevealPaths::default(),
            untrusted: false,
        },
        reply,
        seen: Mutex::default(),
    })
}

/// The tools of a desk: `mail` and `pay` need a person, `send` names a
/// plugin the gate resolves, `lookup` reads.
struct Desk {
    mail: Arc<Ran>,
    send: Arc<Ran>,
    pay: Arc<Ran>,
    lookup: Arc<Ran>,
    gate: Arc<Clerk>,
}

impl Desk {
    fn new() -> Self {
        Self {
            mail: ran("mail", Effect::Once, "mailed"),
            send: ran("send", Effect::Once, "sent"),
            pay: ran("pay", Effect::Once, "paid"),
            lookup: ran("lookup", Effect::Read, "found"),
            gate: Arc::default(),
        }
    }

    fn tools(&self) -> ToolRegistry {
        let mut tools = ToolRegistry::new();
        for tool in [&self.mail, &self.send, &self.pay, &self.lookup] {
            tools.add(Box::new(tool.clone())).unwrap();
        }
        tools
    }

    fn agent<J>(&self, journal: J, replies: Vec<Result<Response, ModelError>>) -> TestAgent<J> {
        let mut hooks = HookList::new();
        hooks.push("clerk", self.gate.clone());
        Agent::new(
            journal,
            ScriptedProvider::new(replies),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(self.tools())
        .with_hooks(hooks)
    }
}

/// Box-host's gate in small. It proposes `mail`, asks a person before
/// `pay`, resolves the plugin `send` names, and allows the rest. It creates
/// each approval once per `(run, turn, call)`, as `before_tool` asks.
#[derive(Default)]
struct Clerk {
    approvals: Mutex<BTreeMap<(RunId, u32, CallId), String>>,
    asked: Mutex<Vec<(CallId, Value)>>,
}

impl Clerk {
    fn approval(&self, state: &RunState, call: &ToolCall) -> String {
        let mut approvals = self.approvals.lock().unwrap();
        let next = format!("ap-{}", approvals.len() + 1);
        let key = (state.id.clone(), state.turn, call.id.clone());
        approvals.entry(key).or_insert(next).clone()
    }

    /// The arguments the gate saw each time it ruled on `id`.
    fn asked(&self, id: &str) -> Vec<Value> {
        let asked = self.asked.lock().unwrap();
        let of = asked.iter().filter(|(call, _)| call.as_str() == id);
        of.map(|(_, args)| args.clone()).collect()
    }

    fn rulings(&self) -> usize {
        self.asked.lock().unwrap().len()
    }
}

impl Hooks for Arc<Clerk> {
    fn before_tool<'a>(
        &'a self,
        state: &'a RunState,
        call: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        let asked = (call.id.clone(), call.arguments.clone());
        self.asked.lock().unwrap().push(asked);
        hook_ready(Some(match call.name.as_str() {
            "mail" => Gate::propose(self.approval(state, call)),
            "pay" => Gate::await_wait(Wait::Approval {
                id: WaitId::new(self.approval(state, call)),
                call: call.id.clone(),
            })
            .with_arguments(json!({"amount": 10, "currency": "CHF"})),
            "send" => Gate::allow().with_arguments(json!({"plugin": "crm@2", "to": "ada@b.ch"})),
            _ => Gate::allow(),
        }))
    }
}

fn tool_call(id: &str, name: &str, arguments: Value) -> ToolCall {
    ToolCall {
        id: CallId::new(id),
        name: name.into(),
        arguments,
        invalid: None,
    }
}

fn batch(calls: Vec<ToolCall>) -> Response {
    let mut reply = call("unused", "unused");
    reply.tool_calls = calls;
    reply
}

fn mail(id: &str) -> ToolCall {
    tool_call(id, "mail", json!({"to": "board"}))
}

fn send(id: &str) -> ToolCall {
    tool_call(id, "send", json!({"plugin": "crm"}))
}

fn pay(id: &str) -> ToolCall {
    tool_call(id, "pay", json!({"amount": 10}))
}

fn lookup(id: &str) -> ToolCall {
    tool_call(id, "lookup", json!({"q": "invoice"}))
}

fn log_of<J: Journal, G>(
    worker: &Agent<J, ScriptedProvider, Manual, NoopWaker, G>,
    run: &RunId,
) -> Vec<Recorded> {
    ready(worker.journal.read(run, Seq::new(0))).unwrap()
}

fn gated(log: &[Recorded], id: &str) -> Vec<(Decision, Option<Value>)> {
    log.iter()
        .filter_map(|rec| match &rec.event {
            Event::ToolGated {
                call,
                decision,
                arguments,
                ..
            } if call.as_str() == id => Some((decision.clone(), arguments.clone())),
            _ => None,
        })
        .collect()
}

fn touched(log: &[Recorded], id: &str) -> Vec<EventKind> {
    log.iter()
        .filter(|rec| match &rec.event {
            Event::ToolStarted { call, .. }
            | Event::ToolDone { call, .. }
            | Event::ToolLost { call, .. } => call.as_str() == id,
            _ => false,
        })
        .map(|rec| rec.event.kind())
        .collect()
}

fn ended_with(log: &[Recorded]) -> Option<(StopReason, Option<String>)> {
    log.iter().find_map(|rec| match &rec.event {
        Event::RunEnded { reason, detail, .. } => Some((*reason, detail.clone())),
        _ => None,
    })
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
    let owned = pairs
        .iter()
        .map(|(id, text)| (id.to_string(), text.to_string()));
    owned.collect()
}

#[test]
fn a_proposed_write_never_runs_and_the_run_ends_with_the_models_answer() {
    let case = input("propose");
    let desk = Desk::new();
    let replies = vec![Ok(batch(vec![mail("c1")])), Ok(text("proposed it"))];
    let mut worker = desk.agent(MemJournal::new(), replies);
    let Outcome::Done(state) = ready(worker.run(&case, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    let log = log_of(&worker, &case.run);
    let proposed = Decision::Propose {
        approval: "ap-1".into(),
    };
    assert_eq!(gated(&log, "c1"), [(proposed, None)]);
    assert_eq!(touched(&log, "c1"), []);
    assert_eq!(desk.mail.hits(), 0);
    assert_eq!(desk.gate.asked("c1").len(), 1);
    let sent = worker.model.requests();
    assert_eq!(
        replies_of(&sent[1].messages),
        read(&[("c1", "proposed for approval: ap-1")])
    );
    assert_eq!(
        (state.state, state.stop, answer(&state).as_deref()),
        (
            State::Done,
            Some(StopReason::Completed),
            Some("proposed it")
        )
    );

    let rulings = desk.gate.rulings();
    assert_eq!(fold(&case.run, &log).unwrap(), state);
    assert_eq!(sent_requests(&log, &case.run), sent);
    let Outcome::Done(again) = ready(worker.run(&case, &CancelToken::new())).unwrap() else {
        panic!("rerun did not end");
    };
    assert_eq!(again, state);
    assert_eq!(log_of(&worker, &case.run), log);
    assert_eq!(desk.gate.rulings(), rulings);
}

#[test]
fn a_gate_runs_its_arguments_and_the_model_keeps_its_own() {
    let case = input("rewrite");
    let desk = Desk::new();
    let replies = vec![Ok(batch(vec![send("c1")])), Ok(text("done"))];
    let mut worker = desk.agent(MemJournal::new(), replies).with_guard(Masked);
    let Outcome::Done(state) = ready(worker.run(&case, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    let journaled = json!({"plugin": "crm@2", "to": "[masked]"});
    let log = log_of(&worker, &case.run);
    assert_eq!(
        gated(&log, "c1"),
        [(Decision::Allow, Some(journaled.clone()))]
    );
    let ran_as = ToolCall {
        arguments: journaled.clone(),
        ..send("c1")
    };
    assert_eq!(*desk.send.seen.lock().unwrap(), [(journaled, ran_as)]);
    assert_eq!(desk.gate.asked("c1"), vec![json!({"plugin": "crm"}); 2]);

    let sent = worker.model.requests();
    let asked = sent[1]
        .messages
        .iter()
        .find(|m| m.role == Role::Assistant)
        .map(|m| m.tool_calls.clone());
    assert_eq!(asked, Some(vec![send("c1")]));
    assert_eq!(sent_requests(&log, &case.run), sent);
    assert_eq!(answer(&state).as_deref(), Some("done"));
}

#[test]
fn an_approved_call_runs_with_the_arguments_its_gate_set() {
    let case = input("approved-rewrite");
    let desk = Desk::new();
    let replies = vec![Ok(batch(vec![pay("c1")])), Ok(text("paid"))];
    let mut worker = desk.agent(MemJournal::new(), replies);
    let Outcome::Parked(_) = ready(worker.run(&case, &CancelToken::new())).unwrap() else {
        panic!("run did not park on the approval");
    };
    let approved = ready(worker.signal(
        &case.run,
        &WaitId::new("ap-1"),
        Signal::approved(Some("ada".into())),
        &CancelToken::new(),
    ))
    .unwrap();
    let set = json!({"amount": 10, "currency": "CHF"});
    let seen = desk.pay.seen.lock().unwrap();
    assert_eq!(seen.len(), 1);
    assert_eq!((&seen[0].0, &seen[0].1.arguments), (&set, &set));
    assert_eq!(desk.gate.asked("c1"), vec![json!({"amount": 10}); 2]);
    assert_eq!(approved.state, State::Done);
}

/// Masks one address in texts and JSON values. Reveals nothing.
struct Masked;

fn mask(value: &mut Value) {
    match value {
        Value::String(text) => *text = text.replace("ada@b.ch", "[masked]"),
        Value::Array(items) => items.iter_mut().for_each(mask),
        Value::Object(map) => map.values_mut().for_each(mask),
        _ => {}
    }
}

impl crate::Engine for Masked {
    fn text<'a>(
        &'a self,
        input: &'a str,
    ) -> impl Future<Output = Result<String, HarnessError>> + Send {
        std::future::ready(Ok(input.replace("ada@b.ch", "[masked]")))
    }

    fn value<'a>(
        &'a self,
        value: &'a mut Value,
    ) -> impl Future<Output = Result<(), HarnessError>> + Send {
        mask(value);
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

fn stopping(case: &str) -> Input {
    let mut case = input(case);
    case.pin.stop_on_reject = true;
    case
}

fn pay_batch() -> Vec<Result<Response, ModelError>> {
    vec![
        Ok(batch(vec![lookup("c1"), pay("c2"), send("c3")])),
        Ok(text("after")),
    ]
}

#[test]
fn a_rejection_ends_a_run_pinned_to_stop_and_nothing_else_in_the_batch_runs() {
    let case = stopping("reject-stops");
    let desk = Desk::new();
    let mut worker = desk.agent(MemJournal::new(), pay_batch());
    let Outcome::Parked(_) = ready(worker.run(&case, &CancelToken::new())).unwrap() else {
        panic!("run did not park on the approval");
    };
    let state = ready(worker.signal(
        &case.run,
        &WaitId::new("ap-1"),
        Signal::rejected("not now", Some("ada".into())),
        &CancelToken::new(),
    ))
    .unwrap();
    assert_eq!(
        (state.state, state.stop),
        (State::Stopped, Some(StopReason::Denied))
    );
    let log = log_of(&worker, &case.run);
    let resolved = log
        .iter()
        .position(|rec| matches!(rec.event, Event::WaitResolved { .. }))
        .expect("resolved");
    let tail: Vec<_> = log[resolved..]
        .iter()
        .map(|rec| rec.event.clone())
        .filter(|event| !matches!(event, Event::RunClaimed { .. }))
        .collect();
    assert_eq!(
        tail,
        [
            Event::WaitResolved {
                wait: WaitId::new("ap-1"),
                signal: Signal::rejected("not now", Some("ada".into())),
            },
            Event::RunEnded {
                reason: StopReason::Denied,
                output: None,
                detail: Some("not now".into()),
            },
        ]
    );
    assert_eq!(worker.model.requests().len(), 1);
    assert_eq!(
        (desk.lookup.hits(), desk.pay.hits(), desk.send.hits()),
        (0, 0, 0)
    );
    assert_eq!(
        replies_of(&state.history),
        read(&[
            ("c1", "skipped"),
            ("c2", "denied: not now"),
            ("c3", "skipped")
        ])
    );
    assert_eq!(fold(&case.run, &log).unwrap(), state);

    let case = input("reject-goes-on");
    let desk = Desk::new();
    let mut worker = desk.agent(MemJournal::new(), pay_batch());
    ready(worker.run(&case, &CancelToken::new())).unwrap();
    let state = ready(worker.signal(
        &case.run,
        &WaitId::new("ap-1"),
        Signal::rejected("not now", None),
        &CancelToken::new(),
    ))
    .unwrap();
    assert_eq!(answer(&state).as_deref(), Some("after"));
    assert_eq!((desk.lookup.hits(), desk.send.hits()), (1, 1));
    let sent = worker.model.requests();
    assert_eq!(
        replies_of(&sent[1].messages),
        read(&[("c1", "found"), ("c2", "denied: not now"), ("c3", "sent")])
    );
}

#[test]
fn only_a_persons_rejection_of_an_approval_stops_the_run() {
    let quiet = stopping("reject-quiet");
    let desk = Desk::new();
    let mut worker = desk.agent(MemJournal::new(), pay_batch());
    ready(worker.run(&quiet, &CancelToken::new())).unwrap();
    let state = ready(worker.signal(
        &quiet.run,
        &WaitId::new("ap-1"),
        Signal::rejected("", None),
        &CancelToken::new(),
    ))
    .unwrap();
    assert_eq!(
        ended_with(&log_of(&worker, &quiet.run)),
        Some((StopReason::Denied, None))
    );
    assert_eq!(state.stop_detail, None);

    let expired = stopping("expired-goes-on");
    let desk = Desk::new();
    let mut worker = desk.agent(MemJournal::new(), pay_batch());
    ready(worker.run(&expired, &CancelToken::new())).unwrap();
    let state = ready(worker.signal(
        &expired.run,
        &WaitId::new("ap-1"),
        Signal::expired(),
        &CancelToken::new(),
    ))
    .unwrap();
    assert_eq!(answer(&state).as_deref(), Some("after"));

    let dismissed = stopping("dismissed-goes-on");
    let sign_in = Wait::Connector {
        id: WaitId::new("sign-in"),
        call: CallId::new("c1"),
    };
    let mut hooks = HookList::new();
    hooks.push("connect", AlwaysAwait(sign_in));
    let mut worker = agent(
        vec![Ok(call("c1", "grep")), Ok(text("after"))],
        grep(&Arc::new(AtomicUsize::new(0))),
        hooks,
    );
    ready(worker.run(&dismissed, &CancelToken::new())).unwrap();
    let state = ready(worker.signal(
        &dismissed.run,
        &WaitId::new("sign-in"),
        Signal::rejected("not today", None),
        &CancelToken::new(),
    ))
    .unwrap();
    assert_eq!(
        (state.state, answer(&state).as_deref()),
        (State::Done, Some("after"))
    );
}

#[test]
fn a_rejection_closes_the_other_approvals_of_its_batch() {
    let case = stopping("two-approvals");
    let desk = Desk::new();
    let replies = vec![Ok(batch(vec![pay("c1"), pay("c2")]))];
    let mut worker = desk.agent(MemJournal::new(), replies);
    let Outcome::Parked(parked) = ready(worker.run(&case, &CancelToken::new())).unwrap() else {
        panic!("run did not park");
    };
    assert_eq!(parked.waits.len(), 2);
    let state = ready(worker.signal(
        &case.run,
        &WaitId::new("ap-2"),
        Signal::rejected("no", None),
        &CancelToken::new(),
    ))
    .unwrap();
    assert_eq!(
        replies_of(&state.history),
        read(&[("c1", "skipped"), ("c2", "denied: no")])
    );
    assert_eq!((state.state, state.waits.len()), (State::Stopped, 0));
    assert!(matches!(
        ready(worker.signal(
            &case.run,
            &WaitId::new("ap-1"),
            Signal::approved(None),
            &CancelToken::new(),
        )),
        Err(ResolveError::NoSuchWait)
    ));
    assert_eq!(desk.pay.hits(), 0);
}

fn host_texts() -> ToolTexts {
    ToolTexts {
        denied: Some("{reason}".into()),
        rejected: Some("user denied approval".into()),
        dismissed: Some("the person dismissed the connector".into()),
        proposed: Some("Proposed as {approval}. It has not run.".into()),
        cancelled: Some("stopped while running".into()),
        unknown: Some("outcome unknown: check first".into()),
        skipped: Some("not run: the turn ended first".into()),
        lost: Some("it may have run before".into()),
    }
}

type Sweeper = TestAgent<Crash>;

fn sweep_case() -> Input {
    let mut case = stopping("gate-sweep");
    case.pin.texts = Box::new(host_texts());
    case
}

fn sweep_replies() -> Vec<Result<Response, ModelError>> {
    vec![
        Ok(batch(vec![mail("c1"), send("c2")])),
        Ok(batch(vec![pay("c3"), lookup("c4")])),
        Ok(text("never")),
    ]
}

/// Drives the run to its end. A person rejects every approval, and the
/// host answers a lost `send` with what it would have returned.
fn to_the_end(worker: &mut Sweeper, case: &Input) -> Result<RunState, HarnessError> {
    let mut state = match ready(worker.run(case, &CancelToken::new()))? {
        Outcome::Done(state) | Outcome::Parked(state) => state,
        Outcome::Budget(state) => panic!("step budget at {:?}", state.state),
    };
    while state.state == State::Suspended {
        let wait = state.waits[0].clone();
        let signal = match &wait {
            Wait::Approval { .. } => Signal::rejected("not now", Some("ada".into())),
            Wait::UnknownOutcome { .. } => Signal::value("sent", None),
            other => panic!("unexpected wait {other:?}"),
        };
        state = ready(worker.signal(&case.run, wait.id(), signal, &CancelToken::new()))
            .map_err(harness)?;
    }
    Ok(state)
}

#[test]
fn a_crash_at_any_write_of_a_proposal_a_rewrite_or_a_rejection_ends_the_same() {
    let case = sweep_case();
    let desk = Desk::new();
    let mut clean = desk.agent(Crash::new(), sweep_replies());
    let want = to_the_end(&mut clean, &case).unwrap();
    let want_log = log_of(&clean, &case.run);
    let writes = clean.journal.appends.load(Ordering::SeqCst);
    assert_eq!(writes, want_log.len(), "one record per write");
    assert_eq!(sent_requests(&want_log, &case.run), clean.model.requests());
    assert_eq!(
        replies_of(&want.history),
        read(&[
            ("c1", "Proposed as ap-1. It has not run."),
            ("c2", "sent"),
            ("c3", "user denied approval"),
            ("c4", "not run: the turn ended first"),
        ])
    );
    assert_eq!(
        ended_with(&want_log),
        Some((StopReason::Denied, Some("not now".into())))
    );
    let gate_cut = want_log
        .iter()
        .position(
            |rec| matches!(&rec.event, Event::ToolGated { call, .. } if call.as_str() == "c1"),
        )
        .expect("c1 gated");
    let proposal = gated(&want_log, "c1");
    let approval = gated(&want_log, "c3");
    let ran_with = json!({"plugin": "crm@2", "to": "ada@b.ch"});
    let mut lost = 0;

    for k in 0..writes {
        for lands in [false, true] {
            let at = format!("k={k} lands={lands}");
            let desk = Desk::new();
            let mut worker = desk.agent(Crash::new(), sweep_replies());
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
            assert_eq!(
                (state.state, state.stop, &state.history),
                (want.state, want.stop, &want.history),
                "{at}"
            );
            assert_eq!(ended_with(&log), ended_with(&want_log), "{at}");
            assert_eq!(gated(&log, "c1"), proposal, "{at}");
            assert_eq!(gated(&log, "c3").last(), approval.last(), "{at}");
            assert_eq!(
                (desk.mail.hits(), desk.pay.hits(), desk.lookup.hits()),
                (0, 0, 0),
                "{at}"
            );
            assert!(desk.send.hits() <= 1, "{at}");
            for (args, call) in desk.send.seen.lock().unwrap().iter() {
                assert_eq!((args, &call.arguments), (&ran_with, &ran_with), "{at}");
            }
            lost += usize::from(touched(&log, "c2").contains(&EventKind::ToolLost));
            let again = usize::from(k == gate_cut && !lands);
            assert_eq!(desk.gate.asked("c1").len(), 1 + again, "{at}");

            let (rulings, records) = (desk.gate.rulings(), log.len());
            let Outcome::Done(end) = ready(worker.run(&case, &CancelToken::new())).unwrap() else {
                panic!("{at}: a rerun after the end did not end");
            };
            assert_eq!(end, state, "{at}");
            assert_eq!(
                (desk.gate.rulings(), log_of(&worker, &case.run).len()),
                (rulings, records),
                "{at}: a rerun after the end ruled or wrote"
            );
        }
    }
    assert_eq!(
        lost, 2,
        "the cuts after send started and before it was done"
    );
}
