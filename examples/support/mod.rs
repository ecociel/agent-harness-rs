//! Shared clocks, poll helper, and scripted models for the examples.

#![allow(dead_code)]

use std::collections::{BTreeMap, VecDeque};
use std::future::Future;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};
use std::time::Duration;

use ecociel_agent_harness::{
    Agent, CallId, Clock, ErrorClass, FinishReason, HookList, Input, MemJournal, Message,
    ModelContext, ModelError, ModelProvider, NoopEngine, NoopWaker, Pin, Request, Response, Role,
    RunId, RunInput, Timestamp, ToolCall, ToolRegistry, Usage,
};

pub struct Fixed;

impl Clock for Fixed {
    fn now(&self) -> Timestamp {
        Timestamp::new(0)
    }

    fn sleep_until(&self, _until: Timestamp) -> impl Future<Output = ()> + Send {
        std::future::ready(())
    }
}

pub struct Manual(Mutex<Timestamp>);

impl Manual {
    pub fn new(ms: u64) -> Self {
        Self(Mutex::new(Timestamp::new(ms)))
    }

    pub fn advance(&self, delta_ms: u64) {
        let mut now = self.0.lock().unwrap();
        *now = Timestamp::new(now.as_millis().saturating_add(delta_ms));
    }
}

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

pub fn poll<F: Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    match fut.as_mut().poll(&mut cx) {
        Poll::Ready(value) => value,
        Poll::Pending => panic!("future stayed pending"),
    }
}

struct Unpark(Thread);

impl Wake for Unpark {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

pub fn block_on<F: Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let waker = Waker::from(Arc::new(Unpark(thread::current())));
    let mut cx = Context::from_waker(&waker);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(value) => return value,
            Poll::Pending => thread::park(),
        }
    }
}

pub fn pin() -> Pin {
    Pin {
        schema: 1,
        instructions: String::new(),
        model: "demo".into(),
        max_turns: 8,
        max_repairs: 1,
        max_tokens: None,
        budget_tokens: None,
        temperature: None,
        tools: BTreeMap::new(),
        max_child_depth: None,
        max_children: None,
        max_repeat_calls: None,
        max_model_attempts: None,
        max_model_losses: None,
        fallback_models: Vec::new(),
        compact_tokens: None,
        meta: Default::default(),
        response_format: None,
        texts: Default::default(),
        stop_on_reject: false,
    }
}

pub fn message(role: Role, text: &str) -> Message {
    Message {
        role,
        content: text.into(),
        parts: Vec::new(),
        tool_calls: Vec::new(),
        tool_call_id: None,
        name: None,
        source: None,
        opaque: None,
        failed: false,
    }
}

pub fn input(run: &str, text: &str) -> Input {
    Input {
        run: RunId::new(run),
        input: RunInput {
            messages: vec![message(Role::User, text)],
        },
        pin: pin(),
    }
}

pub fn tokens(input: u64, output: u64) -> Usage {
    Usage {
        input,
        output,
        cached: 0,
        reasoning: 0,
    }
}

pub fn reply(text: &str) -> Response {
    Response {
        text: text.into(),
        tool_calls: Vec::new(),
        finish: FinishReason::Stop,
        usage: Usage::default(),
        opaque: None,
        source: None,
    }
}

pub fn tool_call(id: &str, name: &str, arguments: serde_json::Value) -> Response {
    Response {
        text: String::new(),
        tool_calls: vec![ToolCall {
            id: CallId::new(id),
            name: name.into(),
            arguments,
            invalid: None,
        }],
        finish: FinishReason::ToolCalls,
        usage: Usage::default(),
        opaque: None,
        source: None,
    }
}

pub fn model_error(class: ErrorClass, retry_after: Option<Duration>, message: &str) -> ModelError {
    ModelError {
        class,
        retry_after,
        usage: Usage::default(),
        message: message.into(),
    }
}

/// Returns scripted replies in order and ignores the request.
pub struct Queue {
    replies: Mutex<VecDeque<Response>>,
}

impl Queue {
    pub fn new(replies: Vec<Response>) -> Self {
        Self {
            replies: Mutex::new(replies.into()),
        }
    }
}

impl ModelProvider for Queue {
    async fn complete(&self, _ctx: &ModelContext, _req: Request) -> Result<Response, ModelError> {
        let mut replies = self.replies.lock().unwrap();
        Ok(replies
            .pop_front()
            .expect("scripted model has no replies left"))
    }
}

/// Returns scripted outcomes in order and records each request.
pub struct Script {
    outcomes: Mutex<VecDeque<Result<Response, ModelError>>>,
    requests: Mutex<Vec<Request>>,
}

impl Script {
    pub fn new(outcomes: Vec<Result<Response, ModelError>>) -> Self {
        Self {
            outcomes: Mutex::new(outcomes.into()),
            requests: Mutex::new(Vec::new()),
        }
    }

    pub fn requests(&self) -> Vec<Request> {
        self.requests.lock().unwrap().clone()
    }

    pub fn remaining(&self) -> usize {
        self.outcomes.lock().unwrap().len()
    }
}

impl ModelProvider for Script {
    async fn complete(&self, _ctx: &ModelContext, req: Request) -> Result<Response, ModelError> {
        self.requests.lock().unwrap().push(req);
        let mut outcomes = self.outcomes.lock().unwrap();
        outcomes
            .pop_front()
            .expect("scripted model has no outcomes left")
    }
}

/// Streams `chunks` through `ModelContext::deltas`, then replies with all of them.
pub struct Streamed(pub Vec<&'static str>);

impl ModelProvider for Streamed {
    async fn complete(&self, ctx: &ModelContext, _req: Request) -> Result<Response, ModelError> {
        for chunk in &self.0 {
            ctx.deltas.text(chunk);
        }
        Ok(reply(&self.0.concat()))
    }
}

pub fn bare_agent<M>(
    model: M,
    tools: ToolRegistry,
    hooks: HookList,
) -> Agent<MemJournal, M, Fixed, NoopWaker, NoopEngine> {
    Agent::new(MemJournal::new(), model, Fixed)
        .with_tools(tools)
        .with_hooks(hooks)
}

pub async fn yield_once() {
    let mut yielded = false;
    std::future::poll_fn(|cx| {
        if yielded {
            return std::task::Poll::Ready(());
        }
        yielded = true;
        cx.waker().wake_by_ref();
        std::task::Poll::Pending
    })
    .await;
}
