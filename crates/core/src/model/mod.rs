//! The provider-neutral vocabulary the harness speaks to a language model:
//! messages, tool calls, requests, replies and token usage.

use std::fmt;
use std::future::Future;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{CallId, Deltas, RunId, RunMeta};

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
/// `failed` marks the answer to a tool call that settled as
/// [`ToolOutcome::Failed`](crate::ToolOutcome), for a provider that tells the
/// model which results are errors.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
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
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub failed: bool,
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
/// The journal keeps a `reference` (host id or URL), never inline bytes.
/// `bytes` is live-only: `#[serde(skip)]`, cleared on the pre-journal scrub, and
/// filled by a host resolver from `reference` just before a provider call. Scrub
/// fails closed when a part has no reference, because binary payloads cannot be
/// redacted.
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
///
/// `invalid` is set by a provider that could not read the model's arguments,
/// which `arguments` then holds as a raw JSON string. The run never gates or
/// runs such a call: it settles as `Failed` with `invalid` as the message the
/// model reads.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: CallId,
    pub name: String,
    pub arguments: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invalid: Option<String>,
}

/// Advertises one tool to the model. `parameters` is a JSON Schema object.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Value>,
}

/// Structured JSON output schema requested from the model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResponseFormat {
    pub name: String,
    pub schema: Value,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormat>,
}

/// Token counts for one or more model calls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Usage {
    pub input: u64,
    pub output: u64,
    /// The part of `input` read from the provider's prompt cache.
    #[serde(skip_serializing_if = "is_zero")]
    pub cached: u64,
    /// The part of `input` written to the provider's prompt cache. 0 for a
    /// provider that does not report it.
    #[serde(skip_serializing_if = "is_zero")]
    pub cache_written: u64,
    #[serde(skip_serializing_if = "is_zero")]
    pub reasoning: u64,
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

impl Usage {
    /// Input plus output. Cached, cache-written and reasoning tokens are subsets
    /// reported for pricing and are not added again.
    pub fn total(&self) -> u64 {
        self.input.saturating_add(self.output)
    }

    pub fn add(&self, o: &Usage) -> Usage {
        Usage {
            input: self.input.saturating_add(o.input),
            output: self.output.saturating_add(o.output),
            cached: self.cached.saturating_add(o.cached),
            cache_written: self.cache_written.saturating_add(o.cache_written),
            reasoning: self.reasoning.saturating_add(o.reasoning),
        }
    }

    pub fn saturating_sub(&self, o: &Usage) -> Usage {
        Usage {
            input: self.input.saturating_sub(o.input),
            output: self.output.saturating_sub(o.output),
            cached: self.cached.saturating_sub(o.cached),
            cache_written: self.cache_written.saturating_sub(o.cache_written),
            reasoning: self.reasoning.saturating_sub(o.reasoning),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    #[default]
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
        self.serialize(f)
    }
}

/// A fully accumulated model reply.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Response {
    pub text: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    pub finish: FinishReason,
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
            failed: false,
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

/// Per-call context passed alongside a model [`Request`]: attribution, and
/// the [`Deltas`] handle a streaming provider pushes reply text into.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModelContext {
    pub run: Option<RunId>,
    pub turn: u32,
    pub attempt: u32,
    pub meta: RunMeta,
    pub deltas: Deltas,
}

/// A language-model backend. Implementors may write `async fn complete`.
///
/// A provider that streams calls `ctx.deltas.text` with each piece of reply
/// text as it arrives, and still returns the whole reply. One that does not
/// stream ignores `ctx.deltas`.
pub trait ModelProvider: Send + Sync {
    fn complete(
        &self,
        ctx: &ModelContext,
        req: Request,
    ) -> impl Future<Output = Result<Response, ModelError>> + Send;

    /// What [`complete`](Self::complete) sends beyond `req` when it gets the
    /// same arguments, such as thinking or cache settings, for
    /// [`RequestRecord::settings`](crate::RequestRecord). The runner asks
    /// before each call, when `ctx.deltas` has no listener yet. The journal
    /// stores the value as given, without passing the guard, so it must hold
    /// no secret. A provider that wraps another one returns the inner one's.
    fn settings(&self, _ctx: &ModelContext, _req: &Request) -> Option<Value> {
        None
    }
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

    fn message(role: Role, content: &str) -> Message {
        Message {
            role,
            content: content.into(),
            parts: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            source: None,
            opaque: None,
            failed: false,
        }
    }

    fn usage([input, output, cached, cache_written, reasoning]: [u64; 5]) -> Usage {
        Usage {
            input,
            output,
            cached,
            cache_written,
            reasoning,
        }
    }

    fn call() -> ToolCall {
        ToolCall {
            id: CallId::new("call-1"),
            name: "search".into(),
            arguments: json!({"q": "rust"}),
            invalid: None,
        }
    }

    #[test]
    fn an_old_message_without_parts_folds() {
        let wire = json!({"role": "user", "content": "hi"});
        let msg: Message = serde_json::from_value(wire.clone()).unwrap();
        assert!(msg.parts.is_empty());
        assert_eq!(serde_json::to_value(&msg).unwrap(), wire);
    }

    #[test]
    fn part_kinds_round_trip() {
        for (kind, name) in [
            (PartKind::Image, "image"),
            (PartKind::Audio, "audio"),
            (PartKind::Document, "document"),
        ] {
            let part = Part {
                kind,
                media_type: "application/octet-stream".into(),
                name: None,
                reference: Some("blob:1".into()),
                text: Some("caption ada@b.ch".into()),
                bytes: Vec::new(),
            };
            round_trip(
                &part,
                json!({
                    "kind": name,
                    "media_type": "application/octet-stream",
                    "ref": "blob:1",
                    "text": "caption ada@b.ch",
                }),
            );
        }
    }

    #[test]
    fn part_bytes_never_reach_json() {
        let msg = Message {
            parts: vec![Part {
                kind: PartKind::Image,
                media_type: "image/png".into(),
                name: Some("cat.png".into()),
                reference: Some("sha256:ab".into()),
                text: None,
                bytes: b"SECRETPAYLOAD".to_vec(),
            }],
            source: Some("memory:kb-12".into()),
            ..message(Role::User, "look")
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
    fn request_round_trips_with_and_without_options() {
        let tool_reply = Message {
            tool_call_id: Some(CallId::new("call-1")),
            name: Some("search".into()),
            ..message(Role::Tool, "found")
        };
        let mut req = Request {
            model: "m".into(),
            messages: vec![message(Role::System, "be brief"), tool_reply],
            tools: vec![ToolSpec {
                name: "search".into(),
                description: "web search".into(),
                parameters: Some(json!({"type": "object"})),
            }],
            max_tokens: Some(256),
            temperature: Some(0.5),
            response_format: Some(ResponseFormat {
                name: "answer".into(),
                schema: json!({"type": "object", "properties": {"ok": {"type": "boolean"}}}),
            }),
        };
        round_trip(
            &req,
            json!({
                "model": "m",
                "messages": [
                    {"role": "system", "content": "be brief"},
                    {"role": "tool", "content": "found", "tool_call_id": "call-1", "name": "search"},
                ],
                "tools": [{"name": "search", "description": "web search", "parameters": {"type": "object"}}],
                "max_tokens": 256,
                "temperature": 0.5,
                "response_format": {
                    "name": "answer",
                    "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
                },
            }),
        );

        req.messages.truncate(1);
        req.tools.clear();
        req.max_tokens = None;
        req.temperature = None;
        req.response_format = None;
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
            usage: usage([10, 5, 3, 0, 0]),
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

        let want = Message {
            tool_calls: vec![call()],
            source: Some("verify".into()),
            opaque: Some(json!("resp-9")),
            ..message(Role::Assistant, "calling")
        };
        assert_eq!(resp.message(), want);
    }

    #[test]
    fn an_unreadable_call_keeps_its_raw_arguments_and_error_on_the_wire() {
        let unreadable = ToolCall {
            arguments: json!("{\"q\": "),
            invalid: Some("invalid JSON in tool arguments: EOF".into()),
            ..call()
        };
        round_trip(
            &unreadable,
            json!({
                "id": "call-1",
                "name": "search",
                "arguments": "{\"q\": ",
                "invalid": "invalid JSON in tool arguments: EOF",
            }),
        );
    }

    #[test]
    fn usage_totals_and_adds() {
        let a = usage([10, 5, 2, 3, 1]);
        let b = usage([1, 2, 3, 4, 5]);
        assert_eq!(a.total(), 15);
        assert_eq!(a.add(&b), usage([11, 7, 5, 7, 6]));
        assert_eq!(a.add(&b).saturating_sub(&a), b);
        round_trip(
            &a,
            json!({"input": 10, "output": 5, "cached": 2, "cache_written": 3, "reasoning": 1}),
        );
        round_trip(&Usage::default(), json!({"input": 0, "output": 0}));
    }

    #[test]
    fn usage_saturates_instead_of_overflowing() {
        let max = u64::MAX;
        assert_eq!(usage([max; 5]).add(&usage([1; 5])), usage([max; 5]));
        assert_eq!(usage([max, 1, 0, 0, 0]).total(), max);
        assert_eq!(
            usage([1; 5]).saturating_sub(&usage([2; 5])),
            Usage::default()
        );
    }

    #[test]
    fn enums_use_go_wire_values() {
        use ErrorClass::*;
        use FinishReason::*;
        use PartKind::*;
        use Role::*;
        round_trip(
            &[System, User, Assistant, Tool],
            json!(["system", "user", "assistant", "tool"]),
        );
        round_trip(
            &[Image, Audio, Document],
            json!(["image", "audio", "document"]),
        );
        round_trip(
            &[Stop, Length, ToolCalls, ContentFilter, Refusal],
            json!(["stop", "length", "tool_calls", "content_filter", "refusal"]),
        );
        round_trip(
            &[Unknown, Transient, RateLimit, ContextLength],
            json!(["unknown", "transient", "rate_limit", "context_length"]),
        );
        round_trip(
            &[Invalid, Content, Auth, Internal],
            json!(["invalid", "content", "auth", "internal"]),
        );
        assert_eq!(ContextLength.to_string(), "context_length");
    }

    #[test]
    fn async_fn_provider_reports_a_go_style_error() {
        struct RateLimited;
        impl ModelProvider for RateLimited {
            async fn complete(
                &self,
                _ctx: &ModelContext,
                req: Request,
            ) -> Result<Response, ModelError> {
                Err(ModelError {
                    class: ErrorClass::RateLimit,
                    retry_after: Some(Duration::from_secs(2)),
                    usage: Usage::default(),
                    message: format!("slow down on {}", req.model),
                })
            }
        }

        let req = serde_json::from_value(json!({"model": "m", "messages": []})).unwrap();
        let ctx = ModelContext::default();
        let fut = std::pin::pin!(RateLimited.complete(&ctx, req));
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        let std::task::Poll::Ready(Err(err)) = fut.poll(&mut cx) else {
            panic!("want a ready error");
        };
        assert_eq!(err.to_string(), "rate_limit: slow down on m");
    }

    #[test]
    fn a_provider_streams_into_a_handle_from_fn() {
        struct Streams;
        impl ModelProvider for Streams {
            async fn complete(
                &self,
                ctx: &ModelContext,
                _req: Request,
            ) -> Result<Response, ModelError> {
                for piece in ["Hel", "lo"] {
                    ctx.deltas.text(piece);
                }
                Err(ModelError {
                    class: ErrorClass::Transient,
                    retry_after: None,
                    usage: Usage::default(),
                    message: "cut".into(),
                })
            }
        }

        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let ctx = ModelContext {
            deltas: Deltas::from_fn({
                let seen = seen.clone();
                move |text| seen.lock().unwrap().push(text.to_owned())
            }),
            ..ModelContext::default()
        };
        assert!(ctx.deltas.is_active());
        assert!(!ModelContext::default().deltas.is_active());
        let req = serde_json::from_value(json!({"model": "m", "messages": []})).unwrap();
        let fut = std::pin::pin!(Streams.complete(&ctx, req));
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(fut.poll(&mut cx).is_ready());
        assert_eq!(*seen.lock().unwrap(), ["Hel", "lo"]);
    }
}
