use std::collections::VecDeque;
use std::future::Future;
use std::io;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};
use std::time::Duration;

use serde_json::{Value, json};

use super::*;
use ecociel_agent_core::{
    CallId, Deltas, ErrorClass, FinishReason, Message, ModelContext, ModelError, ModelProvider,
    Part, PartKind, Request, Response, ResponseFormat, Role, ToolCall, ToolSpec, Usage,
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
#[derive(Clone)]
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

fn result(id: &str, content: &str) -> Message {
    Message {
        tool_call_id: Some(CallId::new(id)),
        ..msg(Role::Tool, content)
    }
}

fn request(messages: Vec<Message>) -> Request {
    Request {
        model: "claude-test".into(),
        messages,
        tools: Vec::new(),
        max_tokens: None,
        temperature: None,
        response_format: None,
    }
}

fn body(messages: Vec<Message>) -> Value {
    build_body(&request(messages), &Settings::default(), false)
}

/// Sends `req` at turn 3. Streams when `listen` is set and returns the text
/// pushed to the deltas.
fn send(
    transport: Canned,
    req: Request,
    listen: bool,
) -> (Result<Response, ModelError>, Vec<String>) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let ctx = ModelContext {
        turn: 3,
        deltas: if listen {
            let seen = seen.clone();
            Deltas::from_fn(move |text| seen.lock().unwrap().push(text.to_owned()))
        } else {
            Deltas::default()
        },
        ..ModelContext::default()
    };
    let reply = ready(Anthropic::new(transport).complete(&ctx, req));
    let seen = seen.lock().unwrap().clone();
    (reply, seen)
}

fn complete(transport: Canned, listen: bool) -> (Result<Response, ModelError>, Vec<String>) {
    send(transport, request(vec![msg(Role::User, "hi")]), listen)
}

fn whole(body: Value) -> Result<Response, ModelError> {
    complete(canned(200, body.to_string()), false).0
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
fn a_streamed_reply_is_the_same_however_the_bytes_are_cut() {
    for name in ["text.sse", "tools_parallel.sse", "thinking.sse"] {
        let bytes = fixture(name);
        let want = complete(canned(200, bytes.clone()), true);
        assert!(want.0.is_ok());
        for size in 1..bytes.len() {
            let cut = Canned {
                size,
                ..canned(200, bytes.clone())
            };
            assert_eq!(complete(cut, true), want, "{name} in {size}-byte chunks");
        }
    }
}

#[test]
fn streamed_text_reaches_the_deltas() {
    let transport = canned(200, fixture("text.sse"));
    let posted = transport.posted.clone();
    let (reply, deltas) = complete(transport, true);
    let reply = reply.unwrap();
    assert_eq!(deltas, ["Grüe", "zi ", "Zürich ☀"]);
    assert_eq!(
        (reply.text.as_str(), reply.finish, reply.opaque),
        ("Grüezi Zürich ☀", FinishReason::Stop, None)
    );
    assert_eq!(
        reply.usage,
        Usage {
            input: 1125,
            output: 12,
            cached: 1000,
            cache_written: 100,
            reasoning: 0
        }
    );
    let (turn, body) = posted.lock().unwrap().pop().unwrap();
    assert_eq!((turn, &body["stream"]), (3, &json!(true)));
}

#[test]
fn a_whole_reply_is_asked_for_when_no_one_listens() {
    let transport = canned(
        200,
        json!({
            "id": "msg_1", "type": "message", "role": "assistant",
            "content": [
                {"type": "text", "text": "Looking."},
                {"type": "tool_use", "id": "toolu_1", "name": "search", "input": {"q": "rust"}},
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 3, "output_tokens": 2, "cache_read_input_tokens": null},
        })
        .to_string(),
    );
    let posted = transport.posted.clone();
    let reply = complete(transport, false).0.unwrap();
    assert!(posted.lock().unwrap()[0].1.get("stream").is_none());
    assert_eq!(
        (reply.text.as_str(), reply.finish, reply.usage.total()),
        ("Looking.", FinishReason::ToolCalls, 5)
    );
    assert_eq!(
        reply.tool_calls,
        [call("toolu_1", "search", json!({"q": "rust"}))]
    );
}

#[test]
fn parallel_tool_calls_are_put_together_by_index() {
    let (reply, deltas) = complete(canned(200, fixture("tools_parallel.sse")), true);
    let reply = reply.unwrap();
    assert_eq!(deltas, ["Checking."]);
    assert_eq!(
        (reply.finish, reply.usage.input, reply.usage.output),
        (FinishReason::ToolCalls, 200, 63)
    );
    assert_eq!(
        reply.tool_calls,
        [
            call("toolu_1", "weather", json!({"city": "Zürich"})),
            call("toolu_2", "now", json!({})),
        ]
    );
}

#[test]
fn a_tool_input_that_is_no_json_object_comes_back_as_an_invalid_call() {
    let (reply, _) = complete(canned(200, fixture("tools_malformed.sse")), true);
    let calls = reply.unwrap().tool_calls;
    assert_eq!(calls[0].arguments, json!("{\"city\": \"Zur"));
    let invalid = calls[0].invalid.as_deref().unwrap();
    assert!(
        invalid.starts_with("invalid JSON in tool arguments: EOF"),
        "{invalid}"
    );
    assert_eq!(calls[1].arguments, json!("[\"Bern\"]"));
    assert!(calls[1].invalid.is_some());
    assert_eq!(
        calls[2],
        call("toolu_3", "weather", json!({"city": "Bern"}))
    );
}

#[test]
fn a_stream_cut_anywhere_before_its_end_is_transient() {
    let bytes = fixture("tools_parallel.sse");
    let end = bytes.len() - "}\n\n".len();
    for len in 0..end {
        let err = complete(canned(200, &bytes[..len]), true).0.unwrap_err();
        assert_eq!(err.class, ErrorClass::Transient, "cut at {len}");
    }
    let reset = Canned {
        then_fail: true,
        ..canned(200, &bytes[..end])
    };
    let err = complete(reset, true).0.unwrap_err();
    assert_eq!(err.class, ErrorClass::Transient);
    assert!(err.message.starts_with("the connection broke"), "{err}");
}

#[test]
fn an_error_event_is_classified_by_its_type() {
    let (reply, deltas) = complete(canned(200, fixture("error.sse")), true);
    let err = reply.unwrap_err();
    assert_eq!(
        (err.class, err.message.as_str()),
        (ErrorClass::Transient, "status 529: Overloaded")
    );
    assert_eq!(deltas, ["Hel"]);
    assert_eq!(err.usage.total(), 6);
    for (kind, class) in [
        ("invalid_request_error", ErrorClass::Invalid),
        ("authentication_error", ErrorClass::Auth),
        ("billing_error", ErrorClass::Auth),
        ("permission_error", ErrorClass::Auth),
        ("not_found_error", ErrorClass::Invalid),
        ("conflict_error", ErrorClass::Transient),
        ("request_too_large", ErrorClass::ContextLength),
        ("rate_limit_error", ErrorClass::RateLimit),
        ("api_error", ErrorClass::Transient),
        ("timeout_error", ErrorClass::Transient),
        ("a_new_error", ErrorClass::Transient),
    ] {
        let event = json!({"type": "error", "error": {"type": kind, "message": "no"}});
        let err = complete(canned(200, format!("data: {event}\n\n")), true).0;
        assert_eq!(err.unwrap_err().class, class, "{kind}");
        assert_eq!(whole(event).unwrap_err().class, class, "{kind}");
    }
}

#[test]
fn a_body_that_is_no_message_is_transient() {
    for body in ["", "<html>", "[]", "\"x\"", "null", "{}"] {
        for listen in [false, true] {
            let err = complete(canned(200, body), listen).0.unwrap_err();
            assert_eq!(err.class, ErrorClass::Transient, "{body}");
        }
    }
}

#[test]
fn every_stop_reason_maps_to_a_finish_or_an_error() {
    use FinishReason::*;
    let call = json!({"type": "tool_use", "id": "toolu_1", "name": "grep", "input": {}});
    for (stop, calls, want) in [
        ("end_turn", false, Ok(Stop)),
        ("stop_sequence", false, Ok(Stop)),
        ("tool_use", true, Ok(ToolCalls)),
        ("max_tokens", false, Ok(Length)),
        ("max_tokens", true, Ok(Length)),
        ("model_context_window_exceeded", true, Ok(Length)),
        ("refusal", false, Ok(Refusal)),
        ("refusal", true, Ok(Refusal)),
        ("a_new_reason", false, Ok(Stop)),
        ("a_new_reason", true, Err(ErrorClass::Unknown)),
        ("end_turn", true, Err(ErrorClass::Unknown)),
        (
            "schema_enforcement_failed",
            false,
            Err(ErrorClass::Transient),
        ),
        (
            "schema_enforcement_failed",
            true,
            Err(ErrorClass::Transient),
        ),
    ] {
        let content = if calls {
            json!([call])
        } else {
            json!([{"type": "text", "text": "{"}])
        };
        let reply = whole(json!({
            "content": content, "stop_reason": stop,
            "usage": {"input_tokens": 7, "output_tokens": 5},
        }));
        let (got, usage) = match reply {
            Ok(reply) => (Ok(reply.finish), reply.usage),
            Err(err) => (Err(err.class), err.usage),
        };
        assert_eq!((got, usage.total()), (want, 12), "{stop} calls {calls}");
    }
}

#[test]
fn usage_counts_cache_reads_and_writes_as_input() {
    #[rustfmt::skip]
    let table = [
        (json!({"input_tokens": 10, "output_tokens": 4}), [10, 4, 0, 0, 0]),
        (json!({"input_tokens": 10, "output_tokens": 4, "cache_creation_input_tokens": 200}), [210, 4, 0, 200, 0]),
        (json!({"input_tokens": 10, "output_tokens": 4, "cache_read_input_tokens": 200}), [210, 4, 200, 0, 0]),
        (json!({"input_tokens": 10, "output_tokens": 40, "cache_read_input_tokens": 200, "cache_creation_input_tokens": 30,
            "output_tokens_details": {"thinking_tokens": 25}}), [240, 40, 200, 30, 25]),
    ];
    for (usage, [input, output, cached, cache_written, reasoning]) in table {
        let reply = whole(json!({"content": [], "stop_reason": "end_turn", "usage": usage}));
        let want = Usage {
            input,
            output,
            cached,
            cache_written,
            reasoning,
        };
        assert_eq!(reply.unwrap().usage, want, "{usage}");
    }
}

#[test]
fn error_classes() {
    let error = |kind: &str, message: &str| {
        json!({"type": "error", "error": {"type": kind, "message": message}}).to_string()
    };
    let spent = |code: &str| {
        json!({"type": "error", "error": {"type": "rate_limit_error",
            "message": "You have reached your API usage limits.", "details": {"error_code": code}}})
        .to_string()
    };
    #[rustfmt::skip]
    let table = [
        (400, error("invalid_request_error", "prompt is too long: 210000 tokens > 200000 maximum"), ErrorClass::ContextLength),
        (400, error("invalid_request_error", "input length and `max_tokens` exceed context limit: 190000 + 20000 > 200000"), ErrorClass::ContextLength),
        (400, error("invalid_request_error", "Output blocked by content filtering policy"), ErrorClass::Content),
        (400, error("invalid_request_error", "tools.0.name: String should match pattern"), ErrorClass::Invalid),
        (401, error("authentication_error", "invalid x-api-key"), ErrorClass::Auth),
        (402, error("billing_error", "check your payment details"), ErrorClass::Auth),
        (403, error("permission_error", "no"), ErrorClass::Auth),
        (404, error("not_found_error", "model: claude-9"), ErrorClass::Invalid),
        (405, String::new(), ErrorClass::Invalid),
        (408, String::new(), ErrorClass::Transient),
        (409, error("conflict_error", "try again"), ErrorClass::Transient),
        (413, "<html>Request Entity Too Large</html>".into(), ErrorClass::ContextLength),
        (422, "Unprocessable Entity".into(), ErrorClass::Invalid),
        (429, error("rate_limit_error", "slow down"), ErrorClass::RateLimit),
        (429, spent("enforced_spend_limit_reached"), ErrorClass::Auth),
        (429, spent("schema_compilation_rate_limit_exceeded"), ErrorClass::RateLimit),
        (500, error("api_error", "Internal server error"), ErrorClass::Transient),
        (502, "<html>Bad Gateway</html>".into(), ErrorClass::Transient),
        (504, error("timeout_error", "timed out"), ErrorClass::Transient),
        (529, error("overloaded_error", "Overloaded"), ErrorClass::Transient),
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
    for (status, kept) in [(429, after), (529, after), (400, None)] {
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
    let mut assistant = msg(Role::Assistant, "Looking.");
    assistant.tool_calls = vec![
        call("toolu_1", "search", json!({"q": "rust"})),
        ToolCall {
            invalid: Some("invalid JSON in tool arguments: EOF".into()),
            ..call("toolu_2", "search", json!("{\"q\":"))
        },
    ];
    let failed = |id: &str, content: &str| Message {
        failed: true,
        ..result(id, content)
    };
    let req = Request {
        tools: vec![ToolSpec {
            name: "now".into(),
            description: "the time".into(),
            parameters: None,
        }],
        max_tokens: Some(128),
        temperature: Some(1.0),
        response_format: Some(ResponseFormat {
            name: "answer".into(),
            schema: json!({"type": "object"}),
        }),
        ..request(vec![
            msg(Role::System, "be brief"),
            msg(Role::User, "q"),
            assistant,
            result("toolu_1", "found"),
            failed("toolu_2", "invalid JSON in tool arguments: EOF"),
            failed("toolu_3", ""),
            msg(Role::System, "and kind"),
            msg(Role::User, "go on"),
        ])
    };
    let settings = Settings {
        thinking: Some(Thinking::Adaptive(Display::Omitted)),
        effort: Some(Effort::High),
        cache: Some(Cache::OneHour),
    };
    assert_eq!(
        build_body(&req, &settings, true),
        json!({
            "model": "claude-test",
            "system": [
                {"type": "text", "text": "be brief", "cache_control": {"type": "ephemeral", "ttl": "1h"}},
                {"type": "text", "text": "\nand kind"},
            ],
            "tools": [{"name": "now", "description": "the time",
                "input_schema": {"type": "object", "properties": {}}}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "q"}]},
                {"role": "assistant", "content": [
                    {"type": "text", "text": "Looking."},
                    {"type": "tool_use", "id": "toolu_1", "name": "search", "input": {"q": "rust"}},
                    {"type": "tool_use", "id": "toolu_2", "name": "search", "input": {}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "found"},
                    {"type": "tool_result", "tool_use_id": "toolu_2", "is_error": true,
                        "content": "invalid JSON in tool arguments: EOF"},
                    {"type": "tool_result", "tool_use_id": "toolu_3", "is_error": true, "content": "failed"},
                ]},
                {"role": "user", "content": [{"type": "text", "text": "go on"}]},
            ],
            "max_tokens": 128,
            "temperature": 1.0,
            "stream": true,
            "thinking": {"type": "adaptive", "display": "omitted"},
            "output_config": {"effort": "high", "format": {"type": "json_schema", "schema": {"type": "object"}}},
            "cache_control": {"type": "ephemeral", "ttl": "1h"},
        })
    );
    assert_eq!(
        body(vec![msg(Role::User, "hi")]),
        json!({
            "model": "claude-test",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
            "max_tokens": 16000,
        })
    );
}

/// The blocks of `body` in the order the API renders them, up to and including
/// the first that carries a cache marker. The top-level marker is on the last.
fn cached_prefix(body: &Value) -> Vec<Value> {
    let list = |value: &Value| match value {
        Value::Array(items) => items.clone(),
        Value::String(text) => vec![json!({"type": "text", "text": text})],
        _ => Vec::new(),
    };
    let mut blocks = list(&body["tools"]);
    blocks.extend(list(&body["system"]));
    for message in list(&body["messages"]) {
        blocks.extend(list(&message["content"]));
    }
    let marked = blocks
        .iter()
        .position(|block| block.get("cache_control").is_some());
    blocks.truncate(marked.map_or(blocks.len(), |at| at + 1));
    blocks
}

#[test]
fn a_new_run_shares_the_cached_instructions_and_tools() {
    let run = |memory: &str, question: &str| {
        let req = Request {
            tools: vec![ToolSpec {
                name: "now".into(),
                description: "the time".into(),
                parameters: None,
            }],
            ..request(vec![
                msg(Role::System, "be brief"),
                msg(Role::System, memory),
                msg(Role::User, question),
            ])
        };
        let settings = Settings {
            cache: Some(Cache::OneHour),
            ..Settings::default()
        };
        cached_prefix(&build_body(&req, &settings, false))
    };
    let first = run("likes tea", "hi");
    assert_eq!(first, run("likes coffee", "what now?"));
    let kept = json!(first).to_string();
    assert!(
        kept.contains("the time") && kept.contains("be brief") && !kept.contains("likes"),
        "{kept}"
    );
}

#[test]
fn cache_markers_sit_after_the_first_system_message_and_on_the_last_block() {
    let (short, long) = (
        json!({"type": "ephemeral"}),
        json!({"type": "ephemeral", "ttl": "1h"}),
    );
    let send = |cache, system: &[&str]| {
        let mut messages: Vec<_> = system.iter().map(|text| msg(Role::System, text)).collect();
        messages.push(msg(Role::User, "hi"));
        let settings = Settings {
            cache,
            ..Settings::default()
        };
        build_body(&request(messages), &settings, false)
    };
    for (cache, first, last) in [
        (Cache::FiveMinutes, &short, &short),
        (Cache::OneHour, &long, &long),
        (Cache::OneHourPrefix, &long, &short),
    ] {
        let marked = |text: &str| json!({"type": "text", "text": text, "cache_control": first});
        for (system, want) in [
            (&["a"][..], json!([marked("a")])),
            (
                &["a", "b", "c"],
                json!([marked("a"), {"type": "text", "text": "\nb\nc"}]),
            ),
            (&["", "b"], json!([marked("\nb")])),
            (&["a", " "], json!([marked("a")])),
            (&[" ", ""], Value::Null),
            (&[], Value::Null),
        ] {
            let body = send(Some(cache), system);
            assert_eq!(body["system"], want, "{cache:?} {system:?}");
            assert_eq!(&body["cache_control"], last, "{cache:?} {system:?}");
        }
    }
    let plain = send(None, &["a", "b"]);
    assert_eq!(plain["system"], "a\nb");
    assert!(!plain.to_string().contains("cache_control"), "{plain}");
}

#[test]
fn the_journal_gets_the_settings_that_are_set() {
    let new = || Anthropic::new(canned(200, ""));
    let recorded = |provider: Anthropic<Canned>| {
        provider.settings(&ModelContext::default(), &request(Vec::new()))
    };
    assert_eq!(recorded(new()), None);
    assert_eq!(
        recorded(
            new()
                .with_cache(Cache::OneHourPrefix)
                .with_thinking(Thinking::Adaptive(Display::Omitted))
        ),
        Some(json!({"thinking": {"adaptive": "omitted"}, "cache": "one_hour_prefix"}))
    );
    let settings = Settings {
        thinking: Some(Thinking::Budget {
            tokens: 2000,
            display: Display::Summarized,
        }),
        effort: Some(Effort::Xhigh),
        cache: None,
    };
    let sent = json!({
        "thinking": {"budget": {"tokens": 2000, "display": "summarized"}},
        "effort": "xhigh",
    });
    assert_eq!(json!(settings), sent);
    assert_eq!(recorded(new().with_settings(settings)), Some(sent));
    assert_eq!(
        recorded(new().with_thinking(Thinking::Disabled)),
        Some(json!({"thinking": "disabled"}))
    );
}

#[test]
fn a_thinking_budget_leaves_room_for_the_reply() {
    let settings = Settings {
        thinking: Some(Thinking::Budget {
            tokens: 20_000,
            display: Display::Summarized,
        }),
        ..Settings::default()
    };
    let body = build_body(&request(vec![msg(Role::User, "hi")]), &settings, false);
    assert_eq!(body["max_tokens"], 36_000);
    assert_eq!(
        body["thinking"],
        json!({"type": "enabled", "budget_tokens": 20_000, "display": "summarized"})
    );
}

#[test]
fn an_empty_message_is_left_out() {
    let body = body(vec![
        msg(Role::User, "hi"),
        msg(Role::Assistant, " \n"),
        msg(Role::User, ""),
        msg(Role::User, "still there?"),
    ]);
    assert_eq!(
        body["messages"],
        json!([
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "user", "content": [{"type": "text", "text": "still there?"}]},
        ])
    );
}

#[test]
fn media_blocks() {
    let part = |kind, reference: &str| Part {
        kind,
        media_type: "application/pdf".into(),
        name: None,
        reference: Some(reference.into()),
        text: None,
        bytes: Vec::new(),
    };
    let mut user = msg(Role::User, "look");
    user.parts = vec![
        part(PartKind::Image, "https://ex/a.png"),
        Part {
            name: Some("doc.pdf".into()),
            bytes: b"PDF".to_vec(),
            ..part(PartKind::Document, "blob:1")
        },
        part(PartKind::Audio, "blob:2"),
        Part {
            text: Some("call me back".into()),
            name: Some("memo.m4a".into()),
            ..part(PartKind::Audio, "blob:3")
        },
    ];
    assert_eq!(
        body(vec![user])["messages"][0]["content"],
        json!([
            {"type": "text", "text": "look"},
            {"type": "image", "source": {"type": "url", "url": "https://ex/a.png"}},
            {"type": "document", "title": "doc.pdf",
                "source": {"type": "base64", "media_type": "application/pdf", "data": "UERG"}},
            {"type": "text", "text": "[audio blob:2]"},
            {"type": "text", "text": "[transcript of audio memo.m4a]\ncall me back"},
        ])
    );
}

/// The conversation up to a reply read from `thinking.sse`, and that reply.
fn thought() -> (Vec<Message>, Response) {
    let sent = vec![msg(Role::System, "be brief"), msg(Role::User, "hi")];
    let transport = canned(200, fixture("thinking.sse"));
    let (reply, deltas) = send(transport, request(sent.clone()), true);
    assert_eq!(deltas, ["One moment."]);
    (sent, reply.unwrap())
}

/// The kinds of the blocks in the first assistant message.
fn kinds(messages: Vec<Message>, tools: Vec<ToolSpec>, settings: &Settings) -> Vec<String> {
    let req = Request {
        tools,
        ..request(messages)
    };
    let body = build_body(&req, settings, false);
    let messages = body["messages"].as_array().unwrap();
    let assistant = messages.iter().find(|m| m["role"] == "assistant").unwrap();
    let blocks = assistant["content"].as_array().unwrap();
    blocks
        .iter()
        .map(|block| block["type"].as_str().unwrap().to_owned())
        .collect()
}

#[test]
fn thinking_goes_back_unchanged_and_in_place() {
    let (mut messages, reply) = thought();
    assert_eq!((reply.usage.output, reply.usage.reasoning), (90, 70));
    messages.extend([reply.message(), result("toolu_1", "sunny")]);
    let journaled: Vec<Message> =
        serde_json::from_str(&serde_json::to_string(&messages).unwrap()).unwrap();
    assert_eq!(
        body(journaled)["messages"][1]["content"],
        json!([
            {"type": "thinking", "thinking": "", "signature": "sig-a"},
            {"type": "redacted_thinking", "data": "enc-b"},
            {"type": "text", "text": "One moment."},
            {"type": "thinking", "thinking": "", "signature": "sig-c"},
            {"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {"city": "Bern"}},
        ])
    );
}

#[test]
fn thinking_text_never_reaches_the_reply() {
    let (_, reply) = thought();
    let reply = serde_json::to_string(&reply).unwrap();
    assert!(reply.contains("sig-a") && !reply.contains("SECRET"));
}

#[test]
fn thinking_is_left_out_once_anything_before_it_changed() {
    let (sent, reply) = thought();
    let settings = Settings::default();
    let with = |edit: &dyn Fn(&mut Vec<Message>)| {
        let mut messages = sent.clone();
        messages.extend([reply.message(), result("toolu_1", "sunny")]);
        edit(&mut messages);
        messages
    };
    let all = [
        "thinking",
        "redacted_thinking",
        "text",
        "thinking",
        "tool_use",
    ];
    let leading = ["thinking", "redacted_thinking", "text", "tool_use"];
    let none = ["text", "tool_use"];
    let kinds_after =
        |edit: &dyn Fn(&mut Vec<Message>)| kinds(with(edit), Vec::new(), &Settings::default());

    assert_eq!(kinds_after(&|_| ()), all);
    assert_eq!(kinds_after(&|m| m.push(msg(Role::User, "thanks"))), all);
    assert_eq!(
        kinds_after(&|m| m[0].content = "be kind".into()),
        none,
        "system"
    );
    assert_eq!(
        kinds_after(&|m| m[1].content = "summary".into()),
        none,
        "compaction"
    );
    assert_eq!(
        kinds_after(&|m| m.insert(1, msg(Role::User, "memory"))),
        none,
        "insert"
    );
    let tool = ToolSpec {
        name: "now".into(),
        description: "the time".into(),
        parameters: None,
    };
    assert_eq!(
        kinds(with(&|_| ()), vec![tool.clone()], &settings),
        none,
        "tools"
    );
    // A guard that rewrites the reply spares the thinking before its text.
    for text in ["One second.", "Masked"] {
        assert_eq!(
            kinds_after(&|m| m[2].content = text.into()),
            leading,
            "{text}"
        );
    }
    assert_eq!(
        kinds_after(&|m| m[2].tool_calls[0].arguments = json!({"city": "x"})),
        all
    );

    let budget = Settings {
        thinking: Some(Thinking::Budget {
            tokens: 2000,
            display: Display::Omitted,
        }),
        ..settings
    };
    assert_eq!(kinds(with(&|_| ()), vec![tool], &budget), all, "budget");
}

/// The API ignores cache markers and takes a string for one block, but text
/// split into two blocks is a change that makes it reject the thinking.
#[test]
fn thinking_goes_back_while_the_system_text_has_the_same_blocks() {
    let plain = Settings::default();
    let cached = |cache| Settings {
        cache: Some(cache),
        ..plain
    };
    let after = |made: Settings, system: &[&str], sent: Settings| {
        let mut messages: Vec<_> = system.iter().map(|text| msg(Role::System, text)).collect();
        messages.push(msg(Role::User, "hi"));
        let mut provider = Anthropic::new(canned(200, fixture("thinking.sse")));
        if let Some(cache) = made.cache {
            provider = provider.with_cache(cache);
        }
        let ctx = ModelContext {
            deltas: Deltas::from_fn(|_| ()),
            ..ModelContext::default()
        };
        let reply = ready(provider.complete(&ctx, request(messages.clone()))).unwrap();
        messages.extend([reply.message(), result("toolu_1", "sunny")]);
        let kinds = kinds(messages, Vec::new(), &sent);
        kinds
            .iter()
            .filter(|kind| kind.contains("thinking"))
            .count()
    };
    let (short, long) = (cached(Cache::FiveMinutes), cached(Cache::OneHourPrefix));
    let two = ["be brief", "likes tea"];
    for (made, system, sent, kept) in [
        (short, &two[..], short, 3),
        (short, &two, long, 3),
        (short, &two, plain, 0),
        (plain, &two, short, 0),
        (plain, &two[..1], short, 3),
        (plain, &[], short, 3),
    ] {
        assert_eq!(
            after(made, system, sent),
            kept,
            "{made:?} {system:?} {sent:?}"
        );
    }
}

/// Another fingerprint for the same request would drop it without an error.
#[test]
fn thinking_stored_by_0_7_0_goes_back() {
    let (mut messages, reply) = thought();
    let stored = json!({"anthropic": [
        {"thinking": {"prefix": "71d02674c0a67375",
            "block": {"type": "thinking", "thinking": "", "signature": "sig-a"}}},
        {"thinking": {"prefix": "9ad3086d58da5c57",
            "block": {"type": "redacted_thinking", "data": "enc-b"}}},
        {"text": 11},
        {"thinking": {"prefix": "db4685b6d094b89c",
            "block": {"type": "thinking", "thinking": "", "signature": "sig-c"}}},
        "call",
    ]});
    messages.extend([
        Message {
            opaque: Some(stored),
            ..reply.message()
        },
        result("toolu_1", "sunny"),
    ]);
    for cache in [None, Some(Cache::FiveMinutes)] {
        let settings = Settings {
            cache,
            ..Settings::default()
        };
        assert_eq!(
            kinds(messages.clone(), Vec::new(), &settings),
            [
                "thinking",
                "redacted_thinking",
                "text",
                "thinking",
                "tool_use"
            ],
            "{cache:?}"
        );
    }
}

#[test]
fn opaque_values_of_another_shape_are_ignored() {
    for opaque in [
        json!("msg_1"),
        json!({"anthropic": "x"}),
        json!({"openai": []}),
        json!(3),
    ] {
        let assistant = Message {
            opaque: Some(opaque),
            ..msg(Role::Assistant, "hello")
        };
        assert_eq!(
            body(vec![msg(Role::User, "hi"), assistant])["messages"][1]["content"],
            json!([{"type": "text", "text": "hello"}])
        );
    }
}

#[test]
fn thinking_cut_off_before_its_signature_is_not_kept() {
    let reply = whole(json!({
        "content": [{"type": "thinking", "thinking": "", "signature": ""}],
        "stop_reason": "max_tokens",
    }));
    assert_eq!(reply.unwrap().opaque, None);
}

/// The call goes back with an empty input, so what follows it in the reply was
/// not made after what is sent.
#[test]
fn thinking_after_an_unreadable_call_is_left_out() {
    let sent = vec![msg(Role::User, "hi")];
    for input in ["{\"city\":", "[1]"] {
        let block = |index: u32, block: Value, delta: Value| {
            [
                json!({"type": "content_block_start", "index": index, "content_block": block}),
                json!({"type": "content_block_delta", "index": index, "delta": delta}),
            ]
        };
        let thinking = json!({"type": "thinking", "thinking": "", "signature": ""});
        let signed = json!({"type": "signature_delta", "signature": "sig"});
        let tool = json!({"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {}});
        let events = [
            block(0, thinking.clone(), signed.clone()),
            block(
                1,
                tool,
                json!({"type": "input_json_delta", "partial_json": input}),
            ),
            block(2, thinking, signed),
            [
                json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"}}),
                json!({"type": "message_stop"}),
            ],
        ];
        let stream: String = events
            .iter()
            .flatten()
            .map(|event| format!("data: {event}\n\n"))
            .collect();
        let reply = send(canned(200, stream), request(sent.clone()), true).0;
        let mut messages = sent.clone();
        messages.extend([reply.unwrap().message(), result("toolu_1", "no")]);
        assert_eq!(
            kinds(messages, Vec::new(), &Settings::default()),
            ["thinking", "tool_use"],
            "{input}"
        );
    }
}
