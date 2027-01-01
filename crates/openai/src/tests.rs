use std::collections::VecDeque;
use std::future::Future;
use std::io;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};
use std::time::Duration;

use serde_json::{Value, json};

use super::*;
use ecociel_agent_core::{
    CallId, Deltas, ErrorClass, FinishReason, HarnessError, Message, ModelContext, ModelError,
    ModelProvider, Part, PartKind, Request, Response, ResponseFormat, Role, TextStream, ToolCall,
    ToolSpec, Usage,
};

fn ready<T>(fut: impl Future<Output = T>) -> T {
    let fut = std::pin::pin!(fut);
    let Poll::Ready(v) = fut.poll(&mut Context::from_waker(Waker::noop())) else {
        panic!("want a ready future");
    };
    v
}

/// One canned reply, cut into `size`-byte chunks. `then_fail` breaks the
/// connection after the last chunk instead of ending the body.
struct Canned {
    status: u16,
    retry_after: Option<Duration>,
    bytes: Vec<u8>,
    size: usize,
    then_fail: bool,
    posted: Arc<Mutex<Vec<(u32, Value)>>>,
}

fn canned(status: u16, bytes: impl Into<Vec<u8>>) -> Canned {
    Canned {
        status,
        retry_after: None,
        bytes: bytes.into(),
        size: usize::MAX,
        then_fail: false,
        posted: Arc::default(),
    }
}

fn fixture(name: &str) -> Vec<u8> {
    let path = format!("{}/src/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(path).unwrap()
}

struct Chunks {
    parts: VecDeque<Vec<u8>>,
    then_fail: bool,
}

impl Body for Chunks {
    fn chunk(&mut self) -> impl Future<Output = io::Result<Option<Vec<u8>>>> + Send {
        std::future::ready(match self.parts.pop_front() {
            Some(part) => Ok(Some(part)),
            None if self.then_fail => Err(io::Error::from(io::ErrorKind::ConnectionReset)),
            None => Ok(None),
        })
    }
}

impl Transport for Canned {
    type Body = Chunks;

    fn post(
        &self,
        ctx: &ModelContext,
        body: Value,
    ) -> impl Future<Output = Result<RawReply<Chunks>, ModelError>> + Send {
        self.posted.lock().unwrap().push((ctx.turn, body));
        std::future::ready(Ok(RawReply {
            status: self.status,
            retry_after: self.retry_after,
            body: Chunks {
                parts: self.bytes.chunks(self.size).map(<[u8]>::to_vec).collect(),
                then_fail: self.then_fail,
            },
        }))
    }
}

fn msg(role: Role, content: &str) -> Message {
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

fn request() -> Request {
    Request {
        model: "gpt-4o-mini".into(),
        messages: vec![msg(Role::User, "hi")],
        tools: Vec::new(),
        max_tokens: None,
        temperature: None,
        response_format: None,
    }
}

fn listening(seen: &Arc<Mutex<Vec<String>>>) -> Deltas {
    let seen = seen.clone();
    Deltas::from_fn(move |text| seen.lock().unwrap().push(text.to_owned()))
}

/// Runs one call at turn 3. Streams when `listen` is set and returns the
/// text pushed to the deltas.
fn complete(transport: Canned, listen: bool) -> (Result<Response, ModelError>, Vec<String>) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let ctx = ModelContext {
        turn: 3,
        deltas: if listen {
            listening(&seen)
        } else {
            Deltas::default()
        },
        ..ModelContext::default()
    };
    let reply = ready(OpenAi::new(transport).complete(&ctx, request()));
    let seen = seen.lock().unwrap().clone();
    (reply, seen)
}

fn call(id: &str, name: &str, arguments: Value) -> ToolCall {
    ToolCall {
        id: CallId::new(id),
        name: name.into(),
        arguments,
        invalid: None,
    }
}

#[test]
fn streamed_text_reaches_the_deltas_whole_however_the_bytes_are_cut() {
    for size in [1, 7, usize::MAX] {
        let transport = Canned {
            size,
            ..canned(200, fixture("text.sse"))
        };
        let posted = transport.posted.clone();
        let (reply, deltas) = complete(transport, true);
        let reply = reply.unwrap();
        assert_eq!(deltas, ["Grüe", "zi ", "Zürich ☀"], "size {size}");
        assert_eq!(
            (reply.text.as_str(), reply.finish, reply.tool_calls.len()),
            ("Grüezi Zürich ☀", FinishReason::Stop, 0)
        );
        let (turn, body) = posted.lock().unwrap().pop().unwrap();
        assert_eq!(
            (turn, &body["stream"], &body["stream_options"]),
            (3, &json!(true), &json!({"include_usage": true}))
        );
    }
}

#[test]
fn usage_comes_from_the_last_chunk() {
    let (reply, _) = complete(canned(200, fixture("text.sse")), true);
    assert_eq!(
        reply.unwrap().usage,
        Usage {
            input: 1043,
            output: 12,
            cached: 1024,
            cache_written: 0,
            reasoning: 0
        }
    );
}

#[test]
fn parallel_tool_calls_are_put_together_by_index() {
    let transport = Canned {
        size: 5,
        ..canned(200, fixture("tools_parallel.sse"))
    };
    let (reply, deltas) = complete(transport, true);
    let reply = reply.unwrap();
    assert!(deltas.is_empty());
    assert_eq!(
        (reply.text.as_str(), reply.finish, reply.usage.total()),
        ("", FinishReason::ToolCalls, 263)
    );
    assert_eq!(
        reply.tool_calls,
        [
            call("call_Wz1", "weather", json!({"city": "Bern"})),
            call("call_Xa2", "time", json!({"zone": "Europe/Zurich"})),
        ]
    );
}

#[test]
fn a_malformed_argument_string_comes_back_as_an_invalid_call() {
    let (reply, _) = complete(canned(200, fixture("tools_malformed.sse")), true);
    let calls = reply.unwrap().tool_calls;
    assert_eq!(calls[0], call("call_Lk1", "lookup", json!({"q": "rust"})));
    assert_eq!(
        (&calls[1].id, &calls[1].arguments),
        (&CallId::new("call_Wt2"), &json!("{\"city\": \"Zur"))
    );
    let invalid = calls[1].invalid.as_deref().unwrap();
    assert!(
        invalid.starts_with("invalid JSON in tool arguments: EOF while parsing a string"),
        "{invalid}"
    );
    assert_eq!(calls[2], call("call_Nw3", "now", json!({})));
}

#[test]
fn a_call_without_an_id_or_with_a_repeated_one_gets_a_fresh_id_and_one_without_a_name_is_dropped() {
    let piece = |index: u64, id: &str, name: &str| json!({"index": index, "id": id, "function": {"name": name, "arguments": "{}"}});
    let calls = [
        piece(0, "", "a"),
        piece(1, "dup", "b"),
        piece(2, "dup", "c"),
        piece(3, "x", ""),
    ];
    let stream = format!(
        "data: {}\n\ndata: [DONE]\n\n",
        json!({"choices": [{"delta": {"tool_calls": calls}, "finish_reason": "tool_calls"}]})
    );
    let reply = complete(canned(200, stream), true).0.unwrap();
    let named: Vec<(&str, &str)> = reply
        .tool_calls
        .iter()
        .map(|c| (c.id.as_str(), c.name.as_str()))
        .collect();
    assert_eq!(named, [("call_0_0", "a"), ("dup", "b"), ("call_2_0", "c")]);
}

#[test]
fn a_whole_reply_is_asked_for_when_no_one_listens() {
    let transport = canned(200, fixture("whole_tools.json"));
    let posted = transport.posted.clone();
    let (reply, _) = complete(transport, false);
    let reply = reply.unwrap();
    let body = &posted.lock().unwrap()[0].1;
    assert!(body.get("stream").is_none() && body.get("stream_options").is_none());
    assert_eq!(
        (reply.text.as_str(), reply.finish, reply.usage),
        (
            "",
            FinishReason::ToolCalls,
            Usage {
                input: 2048,
                output: 300,
                cached: 1920,
                cache_written: 0,
                reasoning: 192
            }
        )
    );
    assert_eq!(
        reply.tool_calls[0],
        call("call_Rd1", "read_file", json!({"path": "a.txt"}))
    );
    assert!(reply.tool_calls[1].invalid.is_some());
}

#[test]
fn a_stream_that_breaks_mid_reply_is_transient() {
    let (reply, deltas) = complete(canned(200, fixture("broken.sse")), true);
    let err = reply.unwrap_err();
    assert_eq!(err.class, ErrorClass::Transient);
    assert_eq!(err.message, "the stream ended before the reply finished");
    assert_eq!(deltas, ["Hel", "lo, wor"]);

    let reset = Canned {
        then_fail: true,
        ..canned(200, fixture("broken.sse"))
    };
    let err = complete(reset, true).0.unwrap_err();
    assert_eq!(err.class, ErrorClass::Transient);
    assert!(err.message.starts_with("the connection broke"), "{err}");

    let garbled = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\ndata: {\"choi\n\n";
    let err = complete(canned(200, garbled), true).0.unwrap_err();
    assert_eq!(err.class, ErrorClass::Transient);
    assert!(err.message.starts_with("unreadable stream chunk"), "{err}");
}

#[test]
fn a_stream_that_said_why_it_stopped_may_end_without_done() {
    let stream =
        "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}";
    let (reply, _) = complete(canned(200, stream), true);
    assert_eq!(reply.unwrap().text, "ok");
}

#[test]
fn an_error_inside_a_stream_is_classified() {
    for (error, class) in [
        (
            json!({"message": "upstream overloaded", "code": 502}),
            ErrorClass::Transient,
        ),
        (
            json!({"message": "This model's maximum context length is 8192 tokens.", "code": 400}),
            ErrorClass::ContextLength,
        ),
    ] {
        let stream = format!(
            "data: {{\"choices\":[{{\"delta\":{{\"content\":\"a\"}}}}]}}\n\ndata: {}\n\n",
            json!({"error": error})
        );
        assert_eq!(
            complete(canned(200, stream), true).0.unwrap_err().class,
            class
        );
    }
}

#[test]
fn every_finish_reason_maps_to_a_finish() {
    let tool =
        json!([{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]);
    let none = Value::Null;
    for (finish, refusal, calls, want) in [
        (json!("stop"), &none, &none, FinishReason::Stop),
        (json!("length"), &none, &none, FinishReason::Length),
        (json!("length"), &none, &tool, FinishReason::Length),
        (json!("tool_calls"), &none, &tool, FinishReason::ToolCalls),
        (
            json!("function_call"),
            &none,
            &tool,
            FinishReason::ToolCalls,
        ),
        (
            json!("content_filter"),
            &none,
            &none,
            FinishReason::ContentFilter,
        ),
        (
            json!("stop"),
            &json!("I can't help."),
            &none,
            FinishReason::Refusal,
        ),
        (none.clone(), &none, &tool, FinishReason::ToolCalls),
        (none.clone(), &none, &none, FinishReason::Stop),
        (json!("eos"), &none, &none, FinishReason::Stop),
    ] {
        let body = json!({"choices": [{
            "message": {"role": "assistant", "content": null, "refusal": refusal, "tool_calls": calls},
            "finish_reason": finish,
        }]});
        let reply = complete(canned(200, body.to_string()), false).0.unwrap();
        assert_eq!(reply.finish, want, "{finish} {refusal}");
        if let Value::String(refusal) = refusal {
            assert_eq!(&reply.text, refusal);
        }
    }
}

#[test]
fn error_classes() {
    let openai = |message: &str, kind: &str, code: &str| {
        json!({"error": {"message": message, "type": kind, "param": null, "code": code}})
            .to_string()
    };
    #[rustfmt::skip]
    let table = [
        (401, openai("Incorrect API key provided: sk-ab***", "invalid_request_error", "invalid_api_key"), ErrorClass::Auth),
        (403, json!({"code": "The caller does not have permission to execute the specified operation",
            "error": "Your team has either used all available credits or reached its monthly spending limit."}).to_string(), ErrorClass::Auth),
        (402, json!({"error": {"message": "Insufficient credits", "code": 402}}).to_string(), ErrorClass::Auth),
        (429, openai("Rate limit reached for gpt-4o on tokens per min (TPM). Please try again in 2s.", "tokens", "rate_limit_exceeded"), ErrorClass::RateLimit),
        (429, openai("You exceeded your current quota, please check your plan and billing details.", "insufficient_quota", "insufficient_quota"), ErrorClass::Auth),
        (408, String::new(), ErrorClass::Transient),
        (409, json!({"error": {"message": "conflict"}}).to_string(), ErrorClass::Transient),
        (413, "Request Entity Too Large".into(), ErrorClass::ContextLength),
        (400, openai("This model's maximum context length is 128000 tokens. However, your messages resulted in 130000 tokens.", "invalid_request_error", "context_length_exceeded"), ErrorClass::ContextLength),
        (400, json!({"object": "error", "message": "This model's maximum context length is 32768 tokens. Please reduce the length of the messages or completion.",
            "type": "BadRequestError", "param": null, "code": 400}).to_string(), ErrorClass::ContextLength),
        (400, json!({"type": "error", "error": {"type": "invalid_request_error",
            "message": "input length and `max_tokens` exceed context limit: 190000 + 20000 > 200000"}}).to_string(), ErrorClass::ContextLength),
        (400, json!({"code": "Client specified an invalid argument",
            "error": "This model's maximum prompt length is 131072 but the request contains 140000 tokens."}).to_string(), ErrorClass::ContextLength),
        (400, json!({"error": {"code": 400, "message": "the request exceeds the available context size, try increasing it",
            "type": "exceed_context_size_error"}}).to_string(), ErrorClass::ContextLength),
        (400, json!({"error": {"message": "The response was filtered due to the prompt triggering Azure OpenAI's content management policy.",
            "type": null, "param": "prompt", "code": "content_filter", "status": 400}}).to_string(), ErrorClass::Content),
        (400, openai("Invalid 'tools[0].function.name': string does not match pattern.", "invalid_request_error", "invalid_value"), ErrorClass::Invalid),
        (404, openai("The model `gpt-9` does not exist or you do not have access to it.", "invalid_request_error", "model_not_found"), ErrorClass::Invalid),
        (422, "Unprocessable Entity".into(), ErrorClass::Invalid),
        (500, json!({"error": {"message": "The server had an error while processing your request.", "type": "server_error"}}).to_string(), ErrorClass::Transient),
        (502, "<html><body>Bad Gateway</body></html>".into(), ErrorClass::Transient),
        (503, "busy".into(), ErrorClass::Transient),
        (529, json!({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}).to_string(), ErrorClass::Transient),
        (302, String::new(), ErrorClass::Unknown),
    ];
    for (status, body, class) in table {
        assert_eq!(
            classify(status, None, &body).class,
            class,
            "{status} {body}"
        );
    }
}

#[test]
fn a_failed_status_keeps_its_wait_only_when_a_retry_helps() {
    let after = Some(Duration::from_secs(2));
    for (status, kept) in [(429, after), (503, after), (400, None)] {
        let transport = Canned {
            retry_after: after,
            ..canned(status, "{\"error\":{\"message\":\"no\"}}")
        };
        let err = complete(transport, true).0.unwrap_err();
        assert_eq!(
            (err.retry_after, err.message),
            (kept, format!("status {status}: no"))
        );
    }
    let long = classify(500, None, &"x".repeat(5000)).message;
    assert_eq!(long.len(), "status 500: ".len() + 1000);
}

#[test]
fn request_shape() {
    let mut user = msg(Role::User, "look");
    user.parts = vec![
        Part {
            kind: PartKind::Image,
            media_type: "image/png".into(),
            name: None,
            reference: Some("blob:1".into()),
            text: None,
            bytes: b"PNG".to_vec(),
        },
        Part {
            kind: PartKind::Document,
            media_type: "application/pdf".into(),
            name: Some("a.pdf".into()),
            reference: Some("https://ex/a.pdf".into()),
            text: None,
            bytes: Vec::new(),
        },
    ];
    let mut assistant = msg(Role::Assistant, "");
    assistant.tool_calls = vec![
        call("c1", "search", json!({"q": "rust"})),
        ToolCall {
            invalid: Some("invalid JSON in tool arguments: EOF".into()),
            ..call("c2", "search", json!("{\"q\":"))
        },
    ];
    let tool = |id: &str, content: &str| Message {
        tool_call_id: Some(CallId::new(id)),
        name: Some("search".into()),
        ..msg(Role::Tool, content)
    };
    let req = Request {
        model: "gpt-4o-mini".into(),
        messages: vec![
            msg(Role::System, "be brief"),
            msg(Role::System, "<mcp_status>ok</mcp_status>"),
            user,
            assistant,
            tool("c1", "found"),
            tool("c2", "invalid JSON in tool arguments: EOF"),
            msg(Role::User, "thanks"),
        ],
        tools: vec![
            ToolSpec {
                name: "search".into(),
                description: "web search".into(),
                parameters: Some(
                    json!({"type": "object", "properties": {"q": {"type": "string"}}}),
                ),
            },
            ToolSpec {
                name: "now".into(),
                description: "the time".into(),
                parameters: None,
            },
        ],
        max_tokens: Some(256),
        temperature: Some(0.2),
        response_format: Some(ResponseFormat {
            name: "answer".into(),
            schema: json!({"type": "object", "properties": {"ok": {"type": "boolean"}}}),
        }),
    };
    let want: Value = serde_json::from_slice(&fixture("request.json")).unwrap();
    assert_eq!(build_body(&req, true), want);
    assert_eq!(
        build_body(&request(), false),
        json!({"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]})
    );
}

/// Stands in for a host wrapper that reveals pseudonyms: it rewrites what
/// the inner provider streams and what it returns.
struct Shouting<M>(M);

struct Upper;

impl TextStream for Upper {
    fn push(&mut self, text: &str) -> Result<String, HarnessError> {
        Ok(text.to_uppercase())
    }

    fn finish(&mut self) -> Result<String, HarnessError> {
        Ok(String::new())
    }
}

impl<M: ModelProvider> ModelProvider for Shouting<M> {
    async fn complete(&self, ctx: &ModelContext, req: Request) -> Result<Response, ModelError> {
        let inner = ModelContext {
            deltas: ctx.deltas.wrap(Upper),
            ..ctx.clone()
        };
        let reply = self.0.complete(&inner, req).await;
        inner.deltas.close();
        reply.map(|reply| Response {
            text: reply.text.to_uppercase(),
            ..reply
        })
    }
}

#[test]
fn a_wrapping_provider_rewrites_what_it_streams_and_returns() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let ctx = ModelContext {
        deltas: listening(&seen),
        ..ModelContext::default()
    };
    let provider = Shouting(OpenAi::new(canned(200, fixture("text.sse"))));
    let reply = ready(provider.complete(&ctx, request())).unwrap();
    assert_eq!(reply.text, "GRÜEZI ZÜRICH ☀");
    assert_eq!(*seen.lock().unwrap(), ["GRÜE", "ZI ", "ZÜRICH ☀"]);
}
