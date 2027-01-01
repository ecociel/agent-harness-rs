#![cfg(all(feature = "policies", feature = "redact"))]

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use ecociel_agent_harness::tool::ToolSpec;
use ecociel_agent_harness::{
    CallId, CancelToken, Clock, Effect, ErrorClass, Event, FinishReason, Gate, HookFuture, Hooks,
    Input, Journal, MemJournal, Message, ModelContext, ModelError, ModelProvider, Outcome, Pin,
    Request, Response, RevealPaths, Risk, Role, RunId, RunInput, RunState, Seq, State, Step,
    StopReason, Timestamp, Tool, ToolCall, ToolCtx, ToolFuture, ToolRegistry, Usage, default_agent,
    fold, hook_ready, next,
};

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

struct Queue {
    replies: Mutex<Vec<Result<Response, ModelError>>>,
    requests: Mutex<Vec<Request>>,
}

impl Queue {
    fn new(replies: Vec<Result<Response, ModelError>>) -> Self {
        Self {
            replies: Mutex::new(replies),
            requests: Mutex::new(Vec::new()),
        }
    }

    fn requests(&self) -> Vec<Request> {
        self.requests.lock().unwrap().clone()
    }
}

impl ModelProvider for Queue {
    fn complete(
        &self,
        _ctx: &ModelContext,
        req: Request,
    ) -> impl Future<Output = Result<Response, ModelError>> + Send {
        self.requests.lock().unwrap().push(req);
        let next = self.replies.lock().unwrap().remove(0);
        std::future::ready(next)
    }
}

struct Echo {
    spec: ToolSpec,
    hits: Arc<AtomicUsize>,
}

impl Echo {
    fn new(name: &str, hits: Arc<AtomicUsize>) -> Self {
        Self {
            spec: ToolSpec {
                name: name.into(),
                description: name.into(),
                parameters: None,
                risk: Risk::Read,
                effect: Effect::Read,
                reveal: RevealPaths::default(),
                untrusted: false,
            },
            hits,
        }
    }
}

impl Tool for Echo {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(&'a self, _: ToolCtx<'a>, _: &'a serde_json::Value) -> ToolFuture<'a> {
        self.hits.fetch_add(1, Ordering::Relaxed);
        Box::pin(std::future::ready(Ok("ok".into())))
    }
}

struct DenyBlocked;

impl Hooks for DenyBlocked {
    fn before_tool<'a>(
        &'a self,
        _: &'a RunState,
        call: &'a ToolCall,
        _: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        hook_ready((call.name == "blocked").then(|| Gate::deny("denied by user hook")))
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
        std::task::Poll::Pending => panic!("future stayed pending"),
    }
}

#[test]
fn default_agent_redacts_retries_and_allows_registered_behind_user_hooks() {
    let allowed_hits = Arc::new(AtomicUsize::new(0));
    let blocked_hits = Arc::new(AtomicUsize::new(0));
    let mut tools = ToolRegistry::new();
    tools
        .add(Box::new(Echo::new("lookup", allowed_hits.clone())))
        .unwrap();
    tools
        .add(Box::new(Echo::new("blocked", blocked_hits.clone())))
        .unwrap();

    let replies = vec![
        Err(ModelError {
            class: ErrorClass::Transient,
            retry_after: None,
            usage: Usage::default(),
            message: "temporary".into(),
        }),
        Ok(Response {
            text: String::new(),
            tool_calls: vec![
                ToolCall {
                    id: CallId::new("c1"),
                    name: "lookup".into(),
                    arguments: serde_json::json!({}),
                    invalid: None,
                },
                ToolCall {
                    id: CallId::new("c2"),
                    name: "blocked".into(),
                    arguments: serde_json::json!({}),
                    invalid: None,
                },
            ],
            finish: FinishReason::ToolCalls,
            usage: Usage::default(),
            opaque: None,
            source: None,
        }),
        Ok(Response {
            text: "handled ada@b.ch".into(),
            tool_calls: Vec::new(),
            finish: FinishReason::Stop,
            usage: Usage::default(),
            opaque: None,
            source: None,
        }),
    ];

    let mut agent = default_agent(
        MemJournal::new(),
        Queue::new(replies),
        Manual(Mutex::new(Timestamp::new(0))),
    )
    .with_tools(tools)
    .with_hook("deny_blocked", DenyBlocked);

    let input = Input {
        run: RunId::new("facade-defaults"),
        input: RunInput {
            messages: vec![Message {
                role: Role::User,
                content: "mail ada@b.ch".into(),
                parts: Vec::new(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                name: None,
                source: None,
                opaque: None,
                failed: false,
            }],
        },
        pin: Pin {
            schema: 1,
            instructions: String::new(),
            model: "demo".into(),
            max_turns: 4,
            max_repairs: 1,
            max_tokens: None,
            budget_tokens: None,
            temperature: None,
            tools: BTreeMap::new(),
            max_child_depth: None,
            max_children: None,
            max_repeat_calls: None,
            max_model_attempts: Some(2),
            max_model_losses: None,
            fallback_models: Vec::new(),
            compact_tokens: None,
            meta: Default::default(),
            response_format: None,
            texts: Default::default(),
            stop_on_reject: false,
        },
    };

    let Outcome::Done(done) = ready(agent.run(&input, &CancelToken::new())).unwrap() else {
        panic!("default_agent run did not finish");
    };
    let log = ready(agent.journal().read(&input.run, Seq::new(0))).unwrap();
    let serialized: String = log
        .iter()
        .map(|rec| serde_json::to_string(&rec.event).unwrap())
        .collect();

    assert_eq!(done.state, State::Done);
    assert_eq!(done.stop, Some(StopReason::Completed));
    assert_eq!(allowed_hits.load(Ordering::Relaxed), 1);
    assert_eq!(blocked_hits.load(Ordering::Relaxed), 0);
    assert!(!serialized.contains("ada@b.ch"));
    assert!(serialized.contains("[redacted:email]"));
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ModelFailed { hook: Some(h), .. } if h == "default_recover"
    )));
    assert!(agent.model().requests().iter().all(|req| {
        req.messages
            .iter()
            .all(|msg| !msg.content.contains("ada@b.ch"))
    }));
    let replayed = fold(&input.run, &log).unwrap();
    assert_eq!(replayed, done);
    assert!(matches!(next(&replayed, Timestamp::new(0)), Step::End));
}
