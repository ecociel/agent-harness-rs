//! Clock, poll helper, and a scripted model shared by the examples.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Mutex;

use ecociel_agent_harness::{
    Agent, Clock, FinishReason, HookList, Input, MemJournal, Message, ModelError, ModelProvider,
    NoopEngine, NoopWaker, Pin, Request, Response, Role, RunId, RunInput, Timestamp, ToolCall,
    ToolRegistry, Usage,
};
#[cfg(all(feature = "policies", feature = "redact"))]
use ecociel_agent_harness::{AllowRegistered, DefaultRecover, Rules};

pub struct Fixed;

impl Clock for Fixed {
    fn now(&self) -> Timestamp {
        Timestamp::new(0)
    }

    fn sleep_until(&self, _until: Timestamp) -> impl Future<Output = ()> + Send {
        std::future::ready(())
    }
}

pub fn poll<F: Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);
    match fut.as_mut().poll(&mut cx) {
        std::task::Poll::Ready(value) => value,
        std::task::Poll::Pending => panic!("future stayed pending"),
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
        fallback_models: Vec::new(),
        compact_tokens: None,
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
            id: ecociel_agent_harness::CallId::new(id),
            name: name.into(),
            arguments,
        }],
        finish: FinishReason::ToolCalls,
        usage: Usage::default(),
        opaque: None,
        source: None,
    }
}

/// Returns scripted replies in order and ignores the request.
pub struct Queue {
    replies: Mutex<Vec<Response>>,
}

impl Queue {
    pub fn new(replies: Vec<Response>) -> Self {
        Self {
            replies: Mutex::new(replies),
        }
    }
}

impl ModelProvider for Queue {
    async fn complete(&self, _req: Request) -> Result<Response, ModelError> {
        let mut replies = self.replies.lock().unwrap();
        assert!(!replies.is_empty(), "scripted model has no replies left");
        Ok(replies.remove(0))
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

#[cfg(all(feature = "policies", feature = "redact"))]
pub fn agent<M>(
    model: M,
    tools: ToolRegistry,
    mut hooks: HookList,
) -> Agent<MemJournal, M, Fixed, NoopWaker, Rules> {
    hooks.push_fallback("default_recover", DefaultRecover::new());
    hooks.push_fallback("allow_registered", AllowRegistered);
    Agent::new(MemJournal::new(), model, Fixed)
        .with_tools(tools)
        .with_hooks(hooks)
        .with_guard(Rules::new())
}
