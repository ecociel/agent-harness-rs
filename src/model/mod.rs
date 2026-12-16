//! The provider-neutral vocabulary the harness speaks to a language model:
//! messages, tool calls, requests, replies and token usage.

use std::fmt;
use std::future::Future;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::CallId;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

/// One entry of the conversation sent to the model.
///
/// `source` is provenance for history the caller and the model did not write
/// ("memory:kb-12", "compact"). `opaque` is provider state that must go back
/// verbatim on the next call, and only the provider that produced it reads it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    #[serde(default)]
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parts: Vec<Part>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<CallId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opaque: Option<Value>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PartKind {
    Image,
    Audio,
    Document,
}

/// Non-text input attached to a user message.
///
/// `reference` names the content and is what the history and the journal keep.
/// `bytes` is the content itself and never reaches JSON, so a resolver fills it
/// on the request a provider receives.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Part {
    pub kind: PartKind,
    pub media_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(rename = "ref", default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip)]
    pub bytes: Vec<u8>,
}

/// A model's request to invoke one tool. `arguments` is the JSON the model
/// produced and is not validated here.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: CallId,
    pub name: String,
    pub arguments: Value,
}

/// Advertises one tool to the model. `parameters` is a JSON Schema object.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Value>,
}

/// Everything a provider needs for one model call.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Request {
    pub model: String,
    pub messages: Vec<Message>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
}

/// Token counts for one or more model calls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Usage {
    pub input: u64,
    pub output: u64,
    #[serde(skip_serializing_if = "is_zero")]
    pub cached: u64,
    #[serde(skip_serializing_if = "is_zero")]
    pub reasoning: u64,
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

impl Usage {
    /// Input plus output. Cached and reasoning tokens are subsets reported for
    /// pricing and are not added again.
    pub fn total(&self) -> u64 {
        self.input + self.output
    }

    pub fn add(&self, o: &Usage) -> Usage {
        Usage {
            input: self.input + o.input,
            output: self.output + o.output,
            cached: self.cached + o.cached,
            reasoning: self.reasoning + o.reasoning,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
    ContentFilter,
    Refusal,
}

/// The vocabulary a recovery policy reasons over. Provider adapters classify,
/// the harness records the class, and a recover hook decides.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ErrorClass {
    Unknown,
    Transient,
    RateLimit,
    ContextLength,
    Invalid,
    Content,
    Auth,
    Internal,
}

impl fmt::Display for ErrorClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ErrorClass::Unknown => "unknown",
            ErrorClass::Transient => "transient",
            ErrorClass::RateLimit => "rate_limit",
            ErrorClass::ContextLength => "context_length",
            ErrorClass::Invalid => "invalid",
            ErrorClass::Content => "content",
            ErrorClass::Auth => "auth",
            ErrorClass::Internal => "internal",
        })
    }
}

/// A fully accumulated model reply.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Response {
    #[serde(default)]
    pub text: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    pub finish: FinishReason,
    #[serde(default)]
    pub usage: Usage,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opaque: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

impl Response {
    /// The assistant message that records this reply in the history.
    pub fn message(&self) -> Message {
        Message {
            role: Role::Assistant,
            content: self.text.clone(),
            parts: Vec::new(),
            tool_calls: self.tool_calls.clone(),
            tool_call_id: None,
            name: None,
            source: self.source.clone(),
            opaque: self.opaque.clone(),
        }
    }
}

/// A classified provider failure. `usage` is what the provider billed before
/// failing, when it says.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
#[error("{class}: {message}")]
pub struct ModelError {
    pub class: ErrorClass,
    pub retry_after: Option<Duration>,
    pub usage: Usage,
    pub message: String,
}

/// A language-model backend. Implementors may write `async fn complete`.
pub trait ModelProvider: Send + Sync {
    fn complete(&self, req: Request) -> impl Future<Output = Result<Response, ModelError>> + Send;
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::de::DeserializeOwned;
    use serde_json::json;

    fn round_trip<T: Serialize + DeserializeOwned + PartialEq + fmt::Debug>(v: &T, wire: Value) {
        assert_eq!(serde_json::to_value(v).unwrap(), wire);
        assert_eq!(&serde_json::from_value::<T>(wire).unwrap(), v);
    }

    fn call() -> ToolCall {
        ToolCall {
            id: CallId::new("call-1"),
            name: "search".into(),
            arguments: json!({"q": "rust"}),
        }
    }

    #[test]
    fn part_bytes_never_reach_json() {
        let msg = Message {
            role: Role::User,
            content: "look".into(),
            parts: vec![Part {
                kind: PartKind::Image,
                media_type: "image/png".into(),
                name: Some("cat.png".into()),
                reference: Some("sha256:ab".into()),
                text: None,
                bytes: b"SECRETPAYLOAD".to_vec(),
            }],
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            source: Some("memory:kb-12".into()),
            opaque: None,
        };
        let wire = json!({
            "role": "user",
            "content": "look",
            "parts": [{"kind": "image", "media_type": "image/png", "name": "cat.png", "ref": "sha256:ab"}],
            "source": "memory:kb-12",
        });
        assert_eq!(serde_json::to_value(&msg).unwrap(), wire);

        let mut back: Message = serde_json::from_value(wire).unwrap();
        assert!(back.parts[0].bytes.is_empty());
        back.parts[0].bytes = msg.parts[0].bytes.clone();
        assert_eq!(back, msg);
    }

    #[test]
    fn tool_messages_round_trip() {
        let reply = Message {
            role: Role::Tool,
            content: "found".into(),
            parts: Vec::new(),
            tool_calls: vec![call()],
            tool_call_id: Some(CallId::new("call-1")),
            name: Some("search".into()),
            source: None,
            opaque: Some(json!({"sig": "x"})),
        };
        round_trip(
            &reply,
            json!({
                "role": "tool",
                "content": "found",
                "tool_calls": [{"id": "call-1", "name": "search", "arguments": {"q": "rust"}}],
                "tool_call_id": "call-1",
                "name": "search",
                "opaque": {"sig": "x"},
            }),
        );
    }

    #[test]
    fn request_round_trips_with_and_without_options() {
        let mut req = Request {
            model: "m".into(),
            messages: vec![Message {
                role: Role::System,
                content: "be brief".into(),
                parts: Vec::new(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                name: None,
                source: None,
                opaque: None,
            }],
            tools: vec![ToolSpec {
                name: "search".into(),
                description: "web search".into(),
                parameters: Some(json!({"type": "object"})),
            }],
            max_tokens: Some(256),
            temperature: Some(0.5),
        };
        round_trip(
            &req,
            json!({
                "model": "m",
                "messages": [{"role": "system", "content": "be brief"}],
                "tools": [{"name": "search", "description": "web search", "parameters": {"type": "object"}}],
                "max_tokens": 256,
                "temperature": 0.5,
            }),
        );

        req.tools.clear();
        req.max_tokens = None;
        req.temperature = None;
        round_trip(
            &req,
            json!({"model": "m", "messages": [{"role": "system", "content": "be brief"}]}),
        );
    }

    #[test]
    fn response_round_trips_and_becomes_an_assistant_message() {
        let resp = Response {
            text: "calling".into(),
            tool_calls: vec![call()],
            finish: FinishReason::ToolCalls,
            usage: Usage {
                input: 10,
                output: 5,
                cached: 3,
                reasoning: 0,
            },
            opaque: Some(json!("resp-9")),
            source: Some("verify".into()),
        };
        round_trip(
            &resp,
            json!({
                "text": "calling",
                "tool_calls": [{"id": "call-1", "name": "search", "arguments": {"q": "rust"}}],
                "finish": "tool_calls",
                "usage": {"input": 10, "output": 5, "cached": 3},
                "opaque": "resp-9",
                "source": "verify",
            }),
        );

        let msg = resp.message();
        assert_eq!(msg.role, Role::Assistant);
        assert_eq!(msg.content, "calling");
        assert_eq!(msg.tool_calls, vec![call()]);
        assert_eq!(msg.opaque, Some(json!("resp-9")));
        assert_eq!(msg.source.as_deref(), Some("verify"));
    }

    #[test]
    fn usage_totals_and_adds() {
        let a = Usage {
            input: 10,
            output: 5,
            cached: 2,
            reasoning: 1,
        };
        let b = Usage {
            input: 1,
            output: 2,
            cached: 3,
            reasoning: 4,
        };
        assert_eq!(a.total(), 15);
        assert_eq!(
            a.add(&b),
            Usage {
                input: 11,
                output: 7,
                cached: 5,
                reasoning: 5
            }
        );
        round_trip(&Usage::default(), json!({"input": 0, "output": 0}));
    }

    #[test]
    fn enums_use_go_wire_values() {
        for (role, wire) in [
            (Role::System, "system"),
            (Role::User, "user"),
            (Role::Assistant, "assistant"),
            (Role::Tool, "tool"),
        ] {
            round_trip(&role, json!(wire));
        }
        for (kind, wire) in [
            (PartKind::Image, "image"),
            (PartKind::Audio, "audio"),
            (PartKind::Document, "document"),
        ] {
            round_trip(&kind, json!(wire));
        }
        for (finish, wire) in [
            (FinishReason::Stop, "stop"),
            (FinishReason::Length, "length"),
            (FinishReason::ToolCalls, "tool_calls"),
            (FinishReason::ContentFilter, "content_filter"),
            (FinishReason::Refusal, "refusal"),
        ] {
            round_trip(&finish, json!(wire));
        }
        for (class, wire) in [
            (ErrorClass::Unknown, "unknown"),
            (ErrorClass::Transient, "transient"),
            (ErrorClass::RateLimit, "rate_limit"),
            (ErrorClass::ContextLength, "context_length"),
            (ErrorClass::Invalid, "invalid"),
            (ErrorClass::Content, "content"),
            (ErrorClass::Auth, "auth"),
            (ErrorClass::Internal, "internal"),
        ] {
            round_trip(&class, json!(wire));
            assert_eq!(class.to_string(), wire);
        }
    }

    #[test]
    fn model_error_reads_go_style() {
        let err = ModelError {
            class: ErrorClass::RateLimit,
            retry_after: Some(Duration::from_secs(2)),
            usage: Usage::default(),
            message: "slow down".into(),
        };
        assert_eq!(err.to_string(), "rate_limit: slow down");
    }

    #[test]
    fn async_fn_satisfies_model_provider() {
        struct Echo;
        impl ModelProvider for Echo {
            async fn complete(&self, req: Request) -> Result<Response, ModelError> {
                Ok(Response {
                    text: req.model,
                    tool_calls: Vec::new(),
                    finish: FinishReason::Stop,
                    usage: Usage::default(),
                    opaque: None,
                    source: None,
                })
            }
        }

        let req = Request {
            model: "echo".into(),
            messages: Vec::new(),
            tools: Vec::new(),
            max_tokens: None,
            temperature: None,
        };
        let fut = std::pin::pin!(Echo.complete(req));
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        match fut.poll(&mut cx) {
            std::task::Poll::Ready(Ok(resp)) => assert_eq!(resp.text, "echo"),
            other => panic!("unexpected {other:?}"),
        }
    }
}
