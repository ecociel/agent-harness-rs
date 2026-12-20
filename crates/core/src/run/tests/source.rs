//! A tool source asked on each step: tools that appear and vanish mid-run,
//! what a tool sees of its call, host data the model never sees, and a
//! source that fails.

use std::sync::atomic::Ordering::SeqCst;

use serde_json::{Value, json};

use super::*;
use crate::{Engine, ResolvedWait, Tag, ToolFuture, ToolOutput, ToolSource};

/// Host state behind a source: the tools it advertises, the tools it runs
/// without advertising them, and how often the runner asked it anything.
#[derive(Default)]
struct Shelf {
    shown: Mutex<Vec<Arc<dyn Tool>>>,
    hidden: Mutex<Vec<Arc<dyn Tool>>>,
    fail: Mutex<Option<Fail>>,
    asked: AtomicUsize,
}

#[derive(Clone, Copy, PartialEq)]
enum Fail {
    Specs,
    Resolve,
}

impl Shelf {
    fn show(&self, tool: Arc<dyn Tool>) {
        let mut shown = self.shown.lock().unwrap();
        if !shown.iter().any(|t| t.spec().name == tool.spec().name) {
            shown.push(tool);
        }
    }

    fn take(&self, name: &str) {
        self.shown.lock().unwrap().retain(|t| t.spec().name != name);
    }

    fn failing(&self, fail: Fail) -> Option<ToolError> {
        (*self.fail.lock().unwrap() == Some(fail))
            .then(|| ToolError::Failed("catalog unreadable".into()))
    }
}

struct Source(Arc<Shelf>);

impl ToolSource for Source {
    fn specs<'a>(&'a self, _: &'a RunState) -> ToolFuture<'a, Result<Vec<ToolSpec>, ToolError>> {
        self.0.asked.fetch_add(1, SeqCst);
        let specs = match self.0.failing(Fail::Specs) {
            Some(err) => Err(err),
            None => Ok(self
                .0
                .shown
                .lock()
                .unwrap()
                .iter()
                .map(|t| t.spec().clone())
                .collect()),
        };
        Box::pin(std::future::ready(specs))
    }

    fn resolve<'a>(
        &'a self,
        _: &'a RunState,
        name: &'a str,
    ) -> ToolFuture<'a, Result<Option<Arc<dyn Tool>>, ToolError>> {
        self.0.asked.fetch_add(1, SeqCst);
        let tool = match self.0.failing(Fail::Resolve) {
            Some(err) => Err(err),
            None => {
                let shown = self.0.shown.lock().unwrap();
                let hidden = self.0.hidden.lock().unwrap();
                Ok(shown
                    .iter()
                    .chain(hidden.iter())
                    .find(|t| t.spec().name == name)
                    .cloned())
            }
        };
        Box::pin(std::future::ready(tool))
    }
}

/// What a probe saw of one call.
#[derive(Debug, PartialEq)]
struct Seen {
    run: RunId,
    call: ToolCall,
    key: IdemKey,
    tags: Vec<Tag>,
    resolved: Vec<ResolvedWait>,
    args: Value,
}

struct Probe {
    spec: ToolSpec,
    output: ToolOutput,
    seen: Mutex<Vec<Seen>>,
}

impl Probe {
    fn hits(&self) -> usize {
        self.seen.lock().unwrap().len()
    }
}

impl Tool for Probe {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(&'a self, ctx: ToolCtx<'a>, args: &'a Value) -> ToolFuture<'a> {
        self.seen.lock().unwrap().push(Seen {
            run: ctx.run.clone(),
            call: ctx.call.clone(),
            key: ctx.key.clone(),
            tags: ctx.tags.to_vec(),
            resolved: ctx.resolved.to_vec(),
            args: args.clone(),
        });
        Box::pin(std::future::ready(Ok(self.output.clone())))
    }
}

/// Changes the shelf when it runs, as connecting a connector does.
struct Switch {
    spec: ToolSpec,
    flip: Box<dyn Fn() + Send + Sync>,
}

impl Tool for Switch {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(&'a self, _: ToolCtx<'a>, _: &'a Value) -> ToolFuture<'a> {
        (self.flip)();
        Box::pin(std::future::ready(Ok("switched".into())))
    }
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

fn probe(name: &str, effect: Effect) -> Arc<Probe> {
    Arc::new(Probe {
        spec: spec(name, effect),
        output: format!("{name} ok").as_str().into(),
        seen: Mutex::default(),
    })
}

fn switch(name: &str, flip: impl Fn() + Send + Sync + 'static) -> Arc<dyn Tool> {
    Arc::new(Switch {
        spec: spec(name, Effect::Idempotent),
        flip: Box::new(flip),
    })
}

/// A shelf that shows `connect`, which adds `late` when it runs.
fn connecting() -> (Arc<Shelf>, Arc<Probe>) {
    let shelf = Arc::new(Shelf::default());
    let late = probe("late", Effect::Once);
    let (on, adds) = (shelf.clone(), late.clone());
    shelf.show(switch("connect", move || on.show(adds.clone())));
    (shelf, late)
}

fn connect_replies() -> Vec<Result<Response, ModelError>> {
    vec![
        Ok(call("c1", "connect")),
        Ok(call("c2", "late")),
        Ok(text("done")),
    ]
}

fn source_agent(shelf: &Arc<Shelf>, replies: Vec<Result<Response, ModelError>>) -> TestAgent {
    test_agent(
        MemJournal::new(),
        ScriptedProvider::new(replies),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_tools(Source(shelf.clone()))
}

fn advertised(requests: &[Request]) -> Vec<Vec<String>> {
    requests
        .iter()
        .map(|r| r.tools.iter().map(|t| t.name.clone()).collect())
        .collect()
}

fn log_of<J: Journal>(worker: &TestAgent<J>, run: &RunId) -> Vec<Recorded> {
    ready(worker.journal.read(run, Seq::new(0))).unwrap()
}

fn gated(log: &[Recorded], id: &str) -> Vec<Decision> {
    log.iter()
        .filter_map(|rec| match &rec.event {
            Event::ToolGated { call, decision, .. } if call.as_str() == id => {
                Some(decision.clone())
            }
            _ => None,
        })
        .collect()
}

fn started(log: &[Recorded], id: &str) -> Option<IdemKey> {
    log.iter().find_map(|rec| match &rec.event {
        Event::ToolStarted { call, key, .. } if call.as_str() == id => Some(key.clone()),
        _ => None,
    })
}

fn unknown(name: &str) -> Decision {
    Decision::Deny {
        reason: format!("unknown tool: {name}"),
    }
}

fn read_as(request: &Request, id: &str) -> Option<String> {
    request
        .messages
        .iter()
        .find(|m| m.role == Role::Tool && m.tool_call_id == Some(CallId::new(id)))
        .map(|m| m.content.clone())
}

#[test]
fn a_tool_the_source_adds_mid_run_is_advertised_next_and_runs() {
    let input = input("added");
    let (shelf, late) = connecting();
    let mut worker = source_agent(&shelf, connect_replies());
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    let sent = worker.model.requests();
    assert_eq!(
        advertised(&sent),
        [
            vec!["connect"],
            vec!["connect", "late"],
            vec!["connect", "late"]
        ]
    );
    assert_eq!(late.hits(), 1);
    assert_eq!(read_as(&sent[2], "c2").as_deref(), Some("late ok"));
    assert_eq!(answer(&state).as_deref(), Some("done"));

    let log = log_of(&worker, &input.run);
    assert_eq!(sent_requests(&log, &input.run), sent);
    let recorded: Vec<Option<Vec<String>>> = records(&log)
        .iter()
        .map(|r| {
            r.tools
                .as_ref()
                .map(|tools| tools.iter().map(|t| t.name.clone()).collect())
        })
        .collect();
    let named = |names: &[&str]| Some(names.iter().map(|n| n.to_string()).collect());
    assert_eq!(
        recorded,
        [named(&["connect"]), named(&["connect", "late"]), None]
    );
}

#[test]
fn a_tool_the_source_drops_is_denied_and_never_runs() {
    let input = input("dropped");
    let shelf = Arc::new(Shelf::default());
    let mail = probe("mail", Effect::Once);
    shelf.show(mail.clone());
    let off = shelf.clone();
    shelf.show(switch("disconnect", move || off.take("mail")));
    let replies = vec![
        Ok(call("c1", "disconnect")),
        Ok(call("c2", "mail")),
        Ok(text("after")),
    ];
    let mut worker = source_agent(&shelf, replies);
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    let sent = worker.model.requests();
    assert_eq!(
        advertised(&sent),
        [
            vec!["mail", "disconnect"],
            vec!["disconnect"],
            vec!["disconnect"]
        ]
    );
    let log = log_of(&worker, &input.run);
    assert_eq!(gated(&log, "c2"), [unknown("mail")]);
    assert_eq!(started(&log, "c2"), None);
    assert_eq!(mail.hits(), 0);
    assert_eq!(
        read_as(&sent[2], "c2").as_deref(),
        Some("denied: unknown tool: mail")
    );
    assert_eq!(answer(&state).as_deref(), Some("after"));
}

#[test]
fn a_tool_dropped_while_its_approval_waits_is_denied_when_it_would_run() {
    let input = input("dropped-waiting");
    let shelf = Arc::new(Shelf::default());
    let mail = probe("mail", Effect::Once);
    shelf.show(mail.clone());
    let approval = Wait::Approval {
        id: WaitId::new("ap"),
        call: CallId::new("c1"),
    };
    let mut worker = source_agent(&shelf, vec![Ok(call("c1", "mail")), Ok(text("after"))])
        .with_hooks(await_hooks(approval.clone()));
    let Outcome::Parked(_) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not park on the approval");
    };
    shelf.take("mail");
    let state = ready(worker.signal(
        &input.run,
        approval.id(),
        Signal::approved(None),
        &CancelToken::new(),
    ))
    .unwrap();
    let log = log_of(&worker, &input.run);
    assert_eq!(
        gated(&log, "c1"),
        [Decision::Await { wait: approval }, unknown("mail")]
    );
    assert_eq!(started(&log, "c1"), None);
    assert_eq!(mail.hits(), 0);
    assert_eq!(
        read_as(&worker.model.requests()[1], "c1").as_deref(),
        Some("denied: unknown tool: mail")
    );
    assert_eq!(answer(&state).as_deref(), Some("after"));
}

#[test]
fn the_source_runs_a_name_it_does_not_advertise() {
    let input = input("faded");
    let shelf = Arc::new(Shelf::default());
    let faded = probe("faded", Effect::Once);
    shelf.hidden.lock().unwrap().push(faded.clone());
    let mut worker = source_agent(&shelf, vec![Ok(call("c1", "faded")), Ok(text("done"))]);
    let Outcome::Done(_) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    let sent = worker.model.requests();
    assert_eq!(advertised(&sent), [Vec::<String>::new(), Vec::new()]);
    assert_eq!(faded.hits(), 1);
    assert_eq!(read_as(&sent[1], "c1").as_deref(), Some("faded ok"));
}

/// Asks a person before `mail` with the approval id as a tag, and allows
/// anything else with a grant tag.
struct Card;

impl Hooks for Card {
    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        call: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        hook_ready(Some(if call.name == "mail" {
            Gate::await_wait(Wait::Approval {
                id: WaitId::new("ap-7"),
                call: call.id.clone(),
            })
            .with_tag("approval", "ap-7")
        } else {
            Gate::allow().with_tag("grant", "open")
        }))
    }
}

fn tag(key: &str, value: &str) -> Tag {
    Tag {
        key: key.into(),
        value: value.into(),
    }
}

#[test]
fn a_tool_sees_its_run_call_key_gate_tags_and_the_approval() {
    let input = input("ctx");
    let shelf = Arc::new(Shelf::default());
    let (mail, lookup) = (probe("mail", Effect::Once), probe("lookup", Effect::Read));
    shelf.show(mail.clone());
    shelf.show(lookup.clone());
    let tool_call = |id: &str, name: &str, args: Value| ToolCall {
        id: CallId::new(id),
        name: name.into(),
        arguments: args,
        invalid: None,
    };
    let (to_ada, query) = (
        tool_call("c1", "mail", json!({"to": "ada"})),
        tool_call("c2", "lookup", json!({"q": "tea"})),
    );
    let mut batch = call("c1", "mail");
    batch.tool_calls = vec![to_ada.clone(), query.clone()];
    let mut hooks = HookList::new();
    hooks.push("card", Card);
    let mut worker = source_agent(&shelf, vec![Ok(batch), Ok(text("done"))]).with_hooks(hooks);
    let Outcome::Parked(_) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not park on the approval");
    };
    let approved = Signal::approved(Some("ada".into()));
    ready(worker.signal(
        &input.run,
        &WaitId::new("ap-7"),
        approved.clone(),
        &CancelToken::new(),
    ))
    .unwrap();
    let log = log_of(&worker, &input.run);
    let mailed = Seen {
        run: input.run.clone(),
        call: to_ada,
        key: started(&log, "c1").expect("mail started"),
        tags: vec![tag("approval", "ap-7")],
        resolved: vec![ResolvedWait {
            wait: Wait::Approval {
                id: WaitId::new("ap-7"),
                call: CallId::new("c1"),
            },
            signal: approved,
        }],
        args: json!({"to": "ada"}),
    };
    let looked = Seen {
        run: input.run.clone(),
        call: query,
        key: started(&log, "c2").expect("lookup started"),
        tags: vec![tag("grant", "open")],
        resolved: Vec::new(),
        args: json!({"q": "tea"}),
    };
    assert_eq!(*mail.seen.lock().unwrap(), [mailed]);
    assert_eq!(*lookup.seen.lock().unwrap(), [looked]);
}

/// Masks one address in texts and in JSON values, as a guard redacts.
struct MaskAll;

fn mask(value: &mut Value) {
    match value {
        Value::String(text) => *text = text.replace("ada@b.ch", "[masked]"),
        Value::Array(items) => items.iter_mut().for_each(mask),
        Value::Object(map) => map.values_mut().for_each(mask),
        _ => {}
    }
}

impl Engine for MaskAll {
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

#[test]
fn host_meta_is_journaled_through_the_guard_and_never_reaches_the_model() {
    let input = input("meta");
    let shelf = Arc::new(Shelf::default());
    shelf.show(Arc::new(Probe {
        spec: spec("fetch", Effect::Read),
        output: ToolOutput {
            content: "the first 2 KB".into(),
            meta: Some(json!({"path": "/spill/ada@b.ch/1", "size": 90_000})),
        },
        seen: Mutex::default(),
    }));
    let mut worker = test_agent(
        MemJournal::new(),
        ScriptedProvider::new(vec![Ok(call("c1", "fetch")), Ok(text("done"))]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_tools(Source(shelf.clone()))
    .with_guard(MaskAll);
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    let log = ready(worker.journal.read(&input.run, Seq::new(0))).unwrap();
    let done = log.iter().find_map(|rec| match &rec.event {
        Event::ToolDone { outcome, .. } => Some(outcome.clone()),
        _ => None,
    });
    assert_eq!(
        done,
        Some(ToolOutcome::Ok {
            content: "the first 2 KB".into(),
            meta: Some(json!({"path": "/spill/[masked]/1", "size": 90_000})),
        })
    );
    let sent = worker.model.requests();
    assert_eq!(sent_requests(&log, &input.run), sent);
    for request in &sent {
        let wire = serde_json::to_string(request).unwrap();
        assert!(!wire.contains("spill") && !wire.contains("90000"), "{wire}");
    }
    assert_eq!(read_as(&sent[1], "c1").as_deref(), Some("the first 2 KB"));
    assert_eq!(answer(&state).as_deref(), Some("done"));
}

fn ended_with(log: &[Recorded]) -> Option<(StopReason, Option<String>)> {
    log.iter().find_map(|rec| match &rec.event {
        Event::RunEnded { reason, detail, .. } => Some((*reason, detail.clone())),
        _ => None,
    })
}

#[test]
fn a_source_that_fails_stops_the_run_with_its_error() {
    let failed = Some((
        StopReason::Failed,
        Some("tool source failed: catalog unreadable".to_owned()),
    ));

    let input = input("specs-fail");
    let shelf = Arc::new(Shelf::default());
    *shelf.fail.lock().unwrap() = Some(Fail::Specs);
    let mut worker = source_agent(&shelf, vec![Ok(text("never"))]);
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not end");
    };
    assert_eq!(state.state, State::Failed);
    assert_eq!(ended_with(&log_of(&worker, &input.run)), failed);
    assert!(worker.model.requests().is_empty());

    let input = super::input("resolve-fail");
    let shelf = Arc::new(Shelf::default());
    let mail = probe("mail", Effect::Once);
    shelf.show(mail.clone());
    *shelf.fail.lock().unwrap() = Some(Fail::Resolve);
    let mut worker = source_agent(&shelf, vec![Ok(call("c1", "mail"))]);
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not end");
    };
    assert_eq!(state.state, State::Failed);
    let log = log_of(&worker, &input.run);
    assert_eq!(ended_with(&log), failed);
    assert_eq!(gated(&log, "c1"), []);
    assert_eq!(mail.hits(), 0);
    assert_eq!(worker.model.requests().len(), 1);
}

#[test]
fn driving_a_journaled_run_again_asks_the_source_nothing() {
    let input = input("replay");
    let (shelf, _late) = connecting();
    let mut worker = source_agent(&shelf, connect_replies());
    let Outcome::Done(done) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    assert!(shelf.asked.load(SeqCst) > 0);
    shelf.asked.store(0, SeqCst);
    let log = log_of(&worker, &input.run);
    assert_eq!(fold(&input.run, &log).unwrap(), done);
    assert_eq!(sent_requests(&log, &input.run), worker.model.requests());
    let Outcome::Done(again) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("rerun did not end");
    };
    assert_eq!(again, done);
    assert_eq!(shelf.asked.load(SeqCst), 0);

    let parked = super::input("replay-parked");
    let shelf = Arc::new(Shelf::default());
    shelf.show(probe("mail", Effect::Once));
    let approval = Wait::Approval {
        id: WaitId::new("ap"),
        call: CallId::new("c1"),
    };
    let mut worker =
        source_agent(&shelf, vec![Ok(call("c1", "mail"))]).with_hooks(await_hooks(approval));
    let Outcome::Parked(first) = ready(worker.run(&parked, &CancelToken::new())).unwrap() else {
        panic!("run did not park");
    };
    shelf.asked.store(0, SeqCst);
    let Outcome::Parked(again) = ready(worker.run(&parked, &CancelToken::new())).unwrap() else {
        panic!("rerun did not park");
    };
    assert_eq!(
        (again.waits, again.calls, again.history),
        (first.waits, first.calls, first.history)
    );
    assert_eq!(shelf.asked.load(SeqCst), 0);
}

#[test]
fn a_crash_after_every_append_with_a_changing_source_resumes_to_the_same_end() {
    let case = input("source-sweep");
    let (shelf, late) = connecting();
    let mut clean = source_agent(&shelf, connect_replies());
    let want = run_until_stop(&mut clean, &case).unwrap();
    let want_log = log_of(&clean, &case.run);
    assert_eq!(late.hits(), 1);
    assert_eq!(answer(&want).as_deref(), Some("done"));
    let late_cut = want_log
        .iter()
        .find_map(|rec| match &rec.event {
            Event::ToolStarted { call, .. } if call.as_str() == "c2" => {
                Some(rec.seq.as_u64() as usize)
            }
            _ => None,
        })
        .expect("late started");

    for k in 0..want_log.len() {
        let (shelf, late) = connecting();
        let mut worker = test_agent(
            CrashJournal::after(k),
            ScriptedProvider::new(connect_replies()),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(Source(shelf.clone()));
        let first = run_until_stop(&mut worker, &case);
        let mut sent = worker.model.requests();
        let state = match first {
            Ok(state) => state,
            Err(HarnessError::Unavailable(_)) => {
                let log = log_of(&worker, &case.run);
                worker.journal.clear();
                worker.model =
                    ScriptedProvider::new(connect_replies()[model_skip(&log)..].to_vec());
                let state = run_until_stop(&mut worker, &case).expect("resume");
                sent.extend(worker.model.requests());
                state
            }
            Err(err) => panic!("k={k}: {err}"),
        };
        let log = log_of(&worker, &case.run);
        assert_eq!(sent_requests(&log, &case.run), sent, "k={k}");
        assert_eq!(
            advertised(&sent).last().map(Vec::as_slice),
            Some(["connect".to_owned(), "late".to_owned()].as_slice()),
            "k={k}"
        );
        assert_eq!(late.hits(), 1, "k={k}");
        assert_eq!(
            (state.state, state.stop, answer(&state).as_deref()),
            (want.state, want.stop, answer(&want).as_deref()),
            "k={k}"
        );
        if k != late_cut {
            assert_eq!(state.history, want.history, "k={k}");
        }
    }
}

/// Asks a person before `grant`, and tags each ruling with its number.
struct Rulings(AtomicUsize);

impl Hooks for Rulings {
    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        call: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        let n = self.0.fetch_add(1, SeqCst);
        let ask = Gate::await_wait(Wait::Approval {
            id: WaitId::new("ap-7"),
            call: call.id.clone(),
        });
        hook_ready(Some(ask.with_tag("ruling", n.to_string())))
    }
}

fn last_tags(log: &[Recorded], id: &str) -> Vec<Tag> {
    log.iter()
        .rev()
        .find_map(|rec| match &rec.event {
            Event::ToolGated { call, tags, .. } if call.as_str() == id => Some(tags.clone()),
            _ => None,
        })
        .unwrap_or_default()
}

#[test]
fn a_call_rerun_after_a_crash_sees_its_new_ruling_and_keeps_its_approval() {
    let case = input("rerun-ctx");
    let replies = vec![Ok(call("c1", "grant")), Ok(text("done"))];
    let approved = Signal::approved(Some("ada".into()));
    let drive = |worker: &mut TestAgent<CrashJournal>| {
        let parked = ready(worker.run(&case, &CancelToken::new()));
        assert!(matches!(parked, Ok(Outcome::Parked(_))), "{parked:?}");
        ready(worker.signal(
            &case.run,
            &WaitId::new("ap-7"),
            approved.clone(),
            &CancelToken::new(),
        ))
    };
    let agent = |shelf: &Arc<Shelf>, journal| {
        let mut hooks = HookList::new();
        hooks.push("rulings", Rulings(AtomicUsize::new(0)));
        test_agent(
            journal,
            ScriptedProvider::new(replies.clone()),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(Source(shelf.clone()))
        .with_hooks(hooks)
    };

    let shelf = Arc::new(Shelf::default());
    shelf.show(probe("grant", Effect::Idempotent));
    let mut clean = agent(&shelf, CrashJournal::after(usize::MAX));
    drive(&mut clean).unwrap();
    let done_at = log_of(&clean, &case.run)
        .iter()
        .find(|rec| matches!(rec.event, Event::ToolDone { .. }))
        .map(|rec| rec.seq.as_u64() as usize)
        .expect("grant done");

    let shelf = Arc::new(Shelf::default());
    let grant = probe("grant", Effect::Idempotent);
    shelf.show(grant.clone());
    let mut worker = agent(&shelf, CrashJournal::after(done_at - 1));
    assert!(matches!(
        drive(&mut worker),
        Err(ResolveError::Harness(HarnessError::Unavailable(_)))
    ));
    let first_tags = last_tags(&log_of(&worker, &case.run), "c1");
    worker.journal.clear();
    let log = log_of(&worker, &case.run);
    worker.model = ScriptedProvider::new(replies[model_skip(&log)..].to_vec());
    let Outcome::Done(state) = ready(worker.run(&case, &CancelToken::new())).unwrap() else {
        panic!("resume did not finish");
    };
    assert_eq!(answer(&state).as_deref(), Some("done"));

    let log = log_of(&worker, &case.run);
    assert!(
        log.iter()
            .any(|rec| matches!(rec.event, Event::ToolLost { .. }))
    );
    let seen = grant.seen.lock().unwrap();
    assert_eq!(seen.len(), 2);
    let approval = vec![ResolvedWait {
        wait: Wait::Approval {
            id: WaitId::new("ap-7"),
            call: CallId::new("c1"),
        },
        signal: approved,
    }];
    assert_eq!(
        (seen[0].tags.clone(), seen[0].resolved.clone()),
        (first_tags, approval.clone())
    );
    assert_eq!(
        (seen[1].tags.clone(), seen[1].resolved.clone()),
        (last_tags(&log, "c1"), approval)
    );
    assert_ne!(seen[0].tags, seen[1].tags);
    let rerun_key = log.iter().rev().find_map(|rec| match &rec.event {
        Event::ToolStarted { key, .. } => Some(key.clone()),
        _ => None,
    });
    assert_eq!(Some(seen[1].key.clone()), rerun_key);
}
