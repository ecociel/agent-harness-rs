use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use ecociel_agent_core::testing::ScriptedProvider;
use ecociel_agent_core::tool::ToolSpec;
use ecociel_agent_core::{
    Agent, CallId, CancelToken, Clock, Delta, DeltaKind, Effect, Engine, Epoch, Event,
    FinishReason, Gate, HarnessError, HookFuture, HookList, Hooks, IdemKey, Input, Journal,
    MemJournal, Message, ModelContext, ModelError, ModelObserve, NoopWaker, Outcome, Part,
    PartKind, Pin, Recorded, Request, Response, RevealPaths, Risk, Role, RunId, RunInput, RunState,
    Seq, Signal, StopReason, Timestamp, Tool, ToolCall, ToolCallMeta, ToolError, ToolObserve,
    ToolRegistry, Usage, Wait, WaitId, WrapModel, WrapTool, hook_ready,
};
use ecociel_agent_redact::{MemVault, Pseudonymizer, Rules, TenantKey, Token, Vault, VaultError};

const SECRET: &str = "mail ada@b.ch iban CH93 0076 2011 6238 5295 7 key sk-1234567890abcdef";

fn leaked(text: &str) -> bool {
    text.contains("ada@b.ch") || text.contains("CH93") || text.contains("sk-1234567890abcdef")
}

fn dump(log: &[Recorded]) -> String {
    log.iter()
        .map(|rec| serde_json::to_string(&rec.event).unwrap())
        .collect()
}

fn key() -> TenantKey {
    TenantKey::new([7; 32])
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

fn await_hooks(wait: Wait) -> HookList {
    let mut hooks = HookList::new();
    hooks.push("await", AwaitApproval { wait });
    hooks
}

struct Once(Arc<AtomicUsize>);

impl Tool for Once {
    fn spec(&self) -> &ToolSpec {
        &SPEC
    }

    fn call<'a>(
        &'a self,
        call: &'a CallId,
        _key: &'a IdemKey,
        _: &'a serde_json::Value,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send + 'a>> {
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
    reveal: RevealPaths::default(),
    untrusted: false,
});

fn grep(hits: &Arc<AtomicUsize>) -> ToolRegistry {
    let mut tools = ToolRegistry::new();
    tools.add(Box::new(Once(hits.clone()))).unwrap();
    tools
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
        fallback_models: Vec::new(),
        compact_tokens: None,
        meta: Default::default(),
        response_format: None,
        tools: std::collections::BTreeMap::new(),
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

mod redact_proof {
    use super::*;

    struct Down;
    impl Vault for Down {
        fn put(&self, _: &Token, _: &str) -> impl Future<Output = Result<(), VaultError>> + Send {
            std::future::ready(Err(VaultError::Unavailable("down".into())))
        }
        fn get(
            &self,
            _: &Token,
        ) -> impl Future<Output = Result<Option<String>, VaultError>> + Send {
            std::future::ready(Err(VaultError::Unavailable("down".into())))
        }
    }

    fn secret_worker<G: Engine>(
        run: &str,
        guard: G,
    ) -> (
        Input,
        Agent<MemJournal, ScriptedProvider, Manual, NoopWaker, G>,
    ) {
        let mut input = input(run);
        input.input.messages[0].content = SECRET.into();
        (
            input,
            Agent::new(
                MemJournal::new(),
                ScriptedProvider::new(vec![Ok(text("done"))]),
                Manual(Mutex::new(Timestamp::new(0))),
            )
            .with_guard(guard),
        )
    }

    #[test]
    fn a_run_journals_tokens_and_a_replay_is_the_same_bytes() {
        let (input, mut worker) =
            secret_worker("redact-a", Pseudonymizer::new(MemVault::new(), key()));
        ready(worker.run(&input, &CancelToken::new())).unwrap();
        let log = ready(worker.journal().read(&input.run, Seq::new(0))).unwrap();
        let body = dump(&log);
        assert!(!leaked(&body) && body.contains("[redacted:api_key]") && body.contains("⟦email:"));
        assert!(
            worker.model().requests()[0]
                .messages
                .iter()
                .all(|m| !leaked(&m.content) && m.content.contains("⟦email:"))
        );
        let n = log.len();
        let first = log[0].event.clone();
        let idem = IdemKey::new(format!("{}:1:0:{}", input.run, first.kind().as_str()));
        ready(worker.journal().append(
            &input.run,
            Seq::new(0),
            Epoch::new(1),
            &idem,
            Timestamp::new(0),
            &[first],
        ))
        .unwrap();
        assert_eq!(
            ready(worker.journal().read(&input.run, Seq::new(0)))
                .unwrap()
                .len(),
            n
        );
        let (other, mut again) =
            secret_worker("redact-b", Pseudonymizer::new(MemVault::new(), key()));
        ready(again.run(&other, &CancelToken::new())).unwrap();
        let second = ready(again.journal().read(&other.run, Seq::new(0))).unwrap();
        let start = |log: &[Recorded]| match &log[0].event {
            Event::RunStarted { input, .. } => input.messages[0].content.clone(),
            _ => panic!("want run_started"),
        };
        assert_eq!(start(&log), start(&second));
    }

    #[test]
    fn a_failing_vault_ends_failed_with_nothing_raw() {
        let (input, mut worker) = secret_worker("redact-fail", Pseudonymizer::new(Down, key()));
        let err = ready(worker.run(&input, &CancelToken::new())).unwrap_err();
        assert_eq!(err.to_string(), "redaction failed");
        let log = ready(worker.journal().read(&input.run, Seq::new(0))).unwrap();
        let body = dump(&log);
        assert!(!leaked(&body));
        let ended = log.iter().find_map(|rec| match &rec.event {
            Event::RunEnded {
                reason,
                output,
                detail,
            } => Some((*reason, output.clone(), detail.clone())),
            _ => None,
        });
        assert_eq!(
            ended,
            Some((StopReason::Failed, None, Some("redaction failed".into())))
        );
        assert_eq!(worker.model().requests().len(), 0);
    }

    #[test]
    fn a_pii_signal_redelivers_as_a_noop() {
        let wait = Wait::Approval {
            id: WaitId::new("approve"),
            call: CallId::new("c1"),
        };
        let mut worker = Agent::new(
            MemJournal::new(),
            ScriptedProvider::new(vec![Ok(call("c1", "grep")), Ok(text("done"))]),
            Manual(Mutex::new(Timestamp::new(0))),
        )
        .with_tools(grep(&Arc::new(AtomicUsize::new(0))))
        .with_hooks(await_hooks(wait))
        .with_guard(Pseudonymizer::new(MemVault::new(), key()));
        let input = input("sig-pii");
        ready(worker.run(&input, &CancelToken::new())).unwrap();
        let signal = Signal::approved(Some("ada@b.ch".into()));
        ready(worker.signal(
            &input.run,
            &WaitId::new("approve"),
            signal.clone(),
            &CancelToken::new(),
        ))
        .unwrap();
        ready(worker.signal(
            &input.run,
            &WaitId::new("approve"),
            signal,
            &CancelToken::new(),
        ))
        .unwrap();
        let log = ready(worker.journal().read(&input.run, Seq::new(0))).unwrap();
        let body = dump(&log);
        let n = log
            .iter()
            .filter(|r| matches!(r.event, Event::WaitResolved { .. }))
            .count();
        assert_eq!(
            (n, leaked(&body), body.contains("⟦email:")),
            (1, false, true)
        );
    }
}

struct Mail(Arc<Mutex<serde_json::Value>>);

impl Tool for Mail {
    fn spec(&self) -> &ToolSpec {
        &MAIL
    }

    fn call<'a>(
        &'a self,
        _: &'a CallId,
        _: &'a IdemKey,
        args: &'a serde_json::Value,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send + 'a>> {
        *self.0.lock().unwrap() = args.clone();
        let to = args["to"].as_str().unwrap_or("").to_owned();
        Box::pin(std::future::ready(Ok(to)))
    }
}

static MAIL: std::sync::LazyLock<ToolSpec> = std::sync::LazyLock::new(|| ToolSpec {
    name: "mail".into(),
    description: "send".into(),
    parameters: None,
    risk: Risk::Read,
    effect: Effect::Idempotent,
    reveal: RevealPaths::new(["/to"]),
    untrusted: false,
});

#[test]
fn a_declared_path_is_revealed_and_the_journal_keeps_the_token() {
    let seen = Arc::new(Mutex::new(serde_json::Value::Null));
    let mut tools = ToolRegistry::new();
    tools.add(Box::new(Mail(seen.clone()))).unwrap();
    let mut input = input("reveal");
    input.input.messages[0].content = SECRET.into();
    let mut worker = Agent::new(
        MemJournal::new(),
        ScriptedProvider::new(vec![
            Ok(Response {
                text: String::new(),
                tool_calls: vec![ToolCall {
                    id: CallId::new("c1"),
                    name: "mail".into(),
                    arguments: serde_json::json!({"to": "ada@b.ch", "note": "ada@b.ch"}),
                    invalid: None,
                }],
                finish: FinishReason::ToolCalls,
                usage: Usage::default(),
                opaque: None,
                source: None,
            }),
            Ok(text("done")),
        ]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_tools(tools)
    .with_hooks(allow_hooks())
    .with_guard(Pseudonymizer::new(MemVault::new(), key()));
    let Outcome::Done(_) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    let got = seen.lock().unwrap().clone();
    assert_eq!(got["to"], "ada@b.ch");
    assert!(got["note"].as_str().unwrap().starts_with("⟦email:"));
    let body = dump(&ready(worker.journal().read(&input.run, Seq::new(0))).unwrap());
    assert!(!leaked(&body));
    assert!(worker.model().requests().iter().all(|request| {
        request
            .messages
            .iter()
            .all(|message| !leaked(&message.content))
    }));
}

struct Shared(Arc<Mutex<Timestamp>>);

impl Clock for Shared {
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

struct Trace {
    log: Arc<Mutex<Vec<String>>>,
    clock: Arc<Mutex<Timestamp>>,
}

impl Trace {
    fn tick(&self, label: &str, body: &str) {
        let mut now = self.clock.lock().unwrap();
        let before = now.as_millis();
        *now = Timestamp::new(before + 1);
        self.log
            .lock()
            .unwrap()
            .push(format!("{label}:{}:{body}", now.as_millis() - before));
    }
}

impl ModelObserve for Trace {
    fn before(&self, _ctx: &ModelContext, req: &Request) -> impl Future<Output = ()> + Send {
        let text = req
            .messages
            .iter()
            .map(|m| m.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        self.tick("model:before", &text);
        std::future::ready(())
    }

    fn after(
        &self,
        _ctx: &ModelContext,
        result: &Result<Response, ModelError>,
    ) -> impl Future<Output = ()> + Send {
        let body = match result {
            Ok(reply) => reply.text.as_str(),
            Err(err) => err.message.as_str(),
        };
        self.tick("model:after", body);
        std::future::ready(())
    }
}

impl ToolObserve for Trace {
    fn before(
        &self,
        _meta: ToolCallMeta<'_>,
        redacted: &serde_json::Value,
    ) -> impl Future<Output = ()> + Send {
        self.tick("tool:before", &redacted.to_string());
        std::future::ready(())
    }

    fn after(
        &self,
        _meta: ToolCallMeta<'_>,
        result: &Result<String, ToolError>,
    ) -> impl Future<Output = ()> + Send {
        let body = match result {
            Ok(text) => text.clone(),
            Err(err) => err.to_string(),
        };
        self.tick("tool:after", &body);
        std::future::ready(())
    }
}

struct Sent(Mail);

impl Tool for Sent {
    fn spec(&self) -> &ToolSpec {
        self.0.spec()
    }

    fn call<'a>(
        &'a self,
        call: &'a CallId,
        key: &'a IdemKey,
        args: &'a serde_json::Value,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send + 'a>> {
        *self.0.0.lock().unwrap() = args.clone();
        let to = args["to"].as_str().unwrap_or("").to_owned();
        let _ = (call, key);
        Box::pin(std::future::ready(Ok(format!("sent to {to}"))))
    }
}

#[test]
fn wrappers_observe_in_order_and_tool_after_sees_the_raw_result() {
    let clock = Arc::new(Mutex::new(Timestamp::new(0)));
    let log = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::new(Mutex::new(serde_json::Value::Null));
    let mut tools = ToolRegistry::new();
    tools
        .add(Box::new(WrapTool::new(
            Sent(Mail(seen.clone())),
            Trace {
                log: log.clone(),
                clock: clock.clone(),
            },
        )))
        .unwrap();
    let model = WrapModel::new(
        ScriptedProvider::new(vec![
            Ok(Response {
                text: String::new(),
                tool_calls: vec![ToolCall {
                    id: CallId::new("c1"),
                    name: "mail".into(),
                    arguments: serde_json::json!({"to": "ada@b.ch", "note": "ada@b.ch"}),
                    invalid: None,
                }],
                finish: FinishReason::ToolCalls,
                usage: Usage::default(),
                opaque: None,
                source: None,
            }),
            Ok(text("done")),
        ]),
        Trace {
            log: log.clone(),
            clock: clock.clone(),
        },
    );
    let mut input = input("wrap");
    input.input.messages[0].content = SECRET.into();
    let mut worker = Agent::new(MemJournal::new(), model, Shared(clock))
        .with_tools(tools)
        .with_hooks(allow_hooks())
        .with_guard(Pseudonymizer::new(MemVault::new(), key()));
    let Outcome::Done(_) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    let lines = log.lock().unwrap().clone();
    let steps: Vec<_> = lines
        .iter()
        .map(|line| {
            let mut parts = line.splitn(3, ':');
            format!("{}:{}", parts.next().unwrap(), parts.next().unwrap())
        })
        .collect();
    assert_eq!(
        steps,
        [
            "model:before",
            "model:after",
            "tool:before",
            "tool:after",
            "model:before",
            "model:after",
        ],
        "{lines:?}"
    );
    let (after, rest): (Vec<_>, Vec<_>) = lines
        .iter()
        .partition(|line| line.starts_with("tool:after:"));
    assert!(
        after.iter().any(|line| line.contains("ada@b.ch")),
        "{after:?}"
    );
    assert!(rest.iter().all(|line| !leaked(line)), "{rest:?}");
    assert!(
        lines
            .iter()
            .any(|line| line.starts_with("tool:before:") && !line.contains("ada@b.ch"))
    );
    assert_eq!(seen.lock().unwrap()["to"], "ada@b.ch");
    let body = dump(&ready(worker.journal().read(&input.run, Seq::new(0))).unwrap());
    assert!(!leaked(&body));
}

#[test]
fn a_missing_vault_entry_fails_the_call() {
    let seen = Arc::new(Mutex::new(serde_json::Value::Null));
    let mut tools = ToolRegistry::new();
    tools.add(Box::new(Mail(seen.clone()))).unwrap();
    let input = input("reveal-miss");
    let mut worker = Agent::new(
        MemJournal::new(),
        ScriptedProvider::new(vec![
            Ok(Response {
                text: String::new(),
                tool_calls: vec![ToolCall {
                    id: CallId::new("c1"),
                    name: "mail".into(),
                    arguments: serde_json::json!({"to": "⟦email:0123456789abcdef⟧"}),
                    invalid: None,
                }],
                finish: FinishReason::ToolCalls,
                usage: Usage::default(),
                opaque: None,
                source: None,
            }),
            Ok(text("done")),
        ]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_tools(tools)
    .with_hooks(allow_hooks())
    .with_guard(Pseudonymizer::new(MemVault::new(), key()));
    ready(worker.run(&input, &CancelToken::new())).unwrap();
    assert!(seen.lock().unwrap().is_null());
    let body = dump(&ready(worker.journal().read(&input.run, Seq::new(0))).unwrap());
    assert!(body.contains("reveal failed"));
    assert!(!leaked(&body));
}

#[test]
fn rules_scrubs_multimodal_message_and_rejects_unreferenced_part() {
    let mut referenced = input("rules-part-ok");
    referenced.input.messages[0].content = "mail ada@b.ch".into();
    referenced.input.messages[0].parts.push(Part {
        kind: PartKind::Image,
        media_type: "image/png".into(),
        name: None,
        reference: Some("blob:1".into()),
        text: Some("see ada@b.ch".into()),
        bytes: b"raw".to_vec(),
    });
    let mut worker = Agent::new(
        MemJournal::new(),
        ScriptedProvider::new(vec![Ok(text("done"))]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_guard(Rules::new());
    let Outcome::Done(state) = ready(worker.run(&referenced, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };
    assert!(state.history[0].parts[0].bytes.is_empty());
    assert_eq!(state.history[0].content, "mail [redacted:email]");
    assert_eq!(
        state.history[0].parts[0].text.as_deref(),
        Some("see [redacted:email]")
    );
    assert_eq!(
        state.history[0].parts[0].reference.as_deref(),
        Some("blob:1")
    );

    let mut unreferenced = input("rules-part-missing");
    unreferenced.input.messages[0].parts.push(Part {
        kind: PartKind::Image,
        media_type: "image/png".into(),
        name: None,
        reference: None,
        text: Some("see ada@b.ch".into()),
        bytes: b"raw".to_vec(),
    });
    let mut worker = Agent::new(
        MemJournal::new(),
        ScriptedProvider::new(vec![Ok(text("never"))]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_guard(Rules::new());
    assert!(matches!(
        ready(worker.run(&unreferenced, &CancelToken::new())),
        Err(HarnessError::Redaction)
    ));
    assert_eq!(worker.model().requests().len(), 0);
}

#[test]
fn a_secret_split_across_deltas_never_reaches_the_sink_in_clear_text() {
    let prefix = "note ".repeat(200);
    let reply = format!("{prefix}{SECRET} done");
    let mut chunks = vec![prefix.as_str()];
    chunks.extend(
        SECRET
            .as_bytes()
            .chunks(3)
            .map(|piece| std::str::from_utf8(piece).unwrap()),
    );
    chunks.push(" done");
    let seen = Arc::new(Mutex::new(Vec::new()));
    let sink = {
        let seen = seen.clone();
        move |delta: Delta| {
            let DeltaKind::Text(text) = delta.kind else {
                panic!("want text");
            };
            seen.lock().unwrap().push(text);
        }
    };
    let input = input("stream-rules");
    let mut worker = Agent::new(
        MemJournal::new(),
        ScriptedProvider::new(vec![Ok(text(&reply))]).with_deltas(vec![chunks]),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_guard(Rules::new())
    .with_delta_sink(sink);
    let Outcome::Done(state) = ready(worker.run(&input, &CancelToken::new())).unwrap() else {
        panic!("run did not finish");
    };

    let seen = seen.lock().unwrap();
    assert!(seen.len() > 1, "nothing was released before the call ended");
    let mut shown = String::new();
    for delta in seen.iter() {
        shown.push_str(delta);
        assert!(!leaked(&shown), "{shown}");
    }
    let journaled = &state.history.last().unwrap().content;
    assert_eq!(&shown, journaled);
    assert_eq!(shown, Rules::new().redact(&reply).unwrap().text);
}
