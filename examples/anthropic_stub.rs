//! The `ecociel-agent-anthropic` provider against a local Messages API stub.
//!
//! A thread on 127.0.0.1 answers `POST /v1/messages` with server-sent events.
//! The host's `Transport` here is a plain `TcpStream`. A real host adds its key and TLS.
//! The model thinks, then asks for two calls at once. One has an input that is not JSON: the
//! run fails that call without running it, and the model reads the error in the next request.
//! That request carries the thinking block back in its place. The journal holds the block's
//! signature and never its text. Reply text reaches the delta sink while it streams.
//!
//! Run `cargo run --no-default-features --features anthropic --example anthropic_stub`.

#[path = "support/mod.rs"]
mod support;

use std::future::Future;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Mutex};

use ecociel_agent_harness::anthropic::{
    Anthropic, Body, Cache, Display, RawReply, Thinking, Transport, classify,
};
use ecociel_agent_harness::{
    CancelToken, Delta, DeltaKind, Effect, ErrorClass, Event, Gate, HookFuture, HookList, Hooks,
    Journal, ModelContext, ModelError, Outcome, RevealPaths, Risk, RunState, Seq, Tool, ToolCall,
    ToolCtx, ToolFuture, ToolRegistry, Usage, hook_ready, tool::ToolSpec,
};
use serde_json::{Value, json};

fn main() {
    let denied = classify(
        401,
        None,
        r#"{"type":"error","error":{"type":"authentication_error","message":"invalid x-api-key"}}"#,
    );
    println!("status 401 {}", denied.class);
    assert_eq!(denied.class, ErrorClass::Auth);

    let (addr, received) = serve(vec![tool_calls(), answer()]);
    let provider = Anthropic::new(Local { addr })
        .with_thinking(Thinking::Adaptive(Display::Summarized))
        .with_cache(Cache::FiveMinutes);
    let mut tools = ToolRegistry::new();
    tools.add(Box::new(Add)).unwrap();
    let mut hooks = HookList::new();
    hooks.push_fallback("allow", AllowAll);
    let streamed = Arc::new(Mutex::new(String::new()));
    let shown = streamed.clone();
    let mut agent = support::bare_agent(provider, tools, hooks).with_delta_sink(move |d: Delta| {
        let DeltaKind::Text(text) = d.kind else {
            return;
        };
        shown.lock().unwrap().push_str(&text);
    });

    let mut input = support::input("anthropic", "what is 2 + 3?");
    input.pin.model = "claude-stub".into();
    let Outcome::Done(done) = support::block_on(agent.run(&input, &CancelToken::new())).unwrap()
    else {
        panic!("run did not finish");
    };
    let reply = done.history.last().unwrap();
    println!("reply {}", reply.content);
    println!("streamed {}", streamed.lock().unwrap());
    println!("usage {} cached {}", done.usage.total(), done.usage.cached);
    assert_eq!(reply.content, "2 + 3 = 5");
    assert_eq!(*streamed.lock().unwrap(), "2 + 3 = 5");
    assert_eq!((done.usage.total(), done.usage.cached), (166, 50));

    let log = support::block_on(agent.journal().read(&input.run, Seq::new(0))).unwrap();
    let ran: Vec<&str> = log
        .iter()
        .filter_map(|rec| match &rec.event {
            Event::ToolStarted { call, .. } => Some(call.as_str()),
            _ => None,
        })
        .collect();
    println!("ran {ran:?}");
    assert_eq!(ran, ["toolu_1"]);
    let journal = serde_json::to_string(&log).unwrap();
    assert!(journal.contains("c2lnbmVk") && !journal.contains("add them"));

    let received = received.lock().unwrap();
    let second = received[1]["messages"].as_array().unwrap();
    for block in second[1]["content"].as_array().unwrap() {
        println!("sent back {block}");
    }
    assert_eq!(
        second[1]["content"][0],
        json!({"type": "thinking", "thinking": "", "signature": "c2lnbmVk"})
    );
    let answers = second[2]["content"].as_array().unwrap();
    for answer in answers {
        println!("answered {answer}");
    }
    assert_eq!(
        answers[0],
        json!({"type": "tool_result", "tool_use_id": "toolu_1", "content": "5"})
    );
    assert_eq!(answers[1]["is_error"], true);
}

/// The host's HTTP client: one connection per call.
struct Local {
    addr: SocketAddr,
}

impl Transport for Local {
    type Body = Socket;

    fn post(
        &self,
        _: &ModelContext,
        body: Value,
    ) -> impl Future<Output = Result<RawReply<Socket>, ModelError>> + Send {
        std::future::ready(post(self.addr, &body).map_err(|err| ModelError {
            class: ErrorClass::Transient,
            retry_after: None,
            usage: Usage::default(),
            message: err.to_string(),
        }))
    }
}

fn post(addr: SocketAddr, body: &Value) -> io::Result<RawReply<Socket>> {
    let mut stream = TcpStream::connect(addr)?;
    let body = body.to_string();
    write!(
        stream,
        "POST /v1/messages HTTP/1.1\r\nHost: {addr}\r\n\
         anthropic-version: 2026-10-21\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader.read_line(&mut line)?;
    let status = line
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse().ok())
        .ok_or_else(|| io::Error::other("no status line"))?;
    while line != "\r\n" {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
    }
    Ok(RawReply {
        status,
        retry_after: None,
        body: Socket(reader),
    })
}

struct Socket(BufReader<TcpStream>);

impl Body for Socket {
    fn chunk(&mut self) -> impl Future<Output = io::Result<Option<Vec<u8>>>> + Send {
        let mut buf = vec![0; 64];
        std::future::ready(self.0.read(&mut buf).map(|n| {
            buf.truncate(n);
            (n > 0).then_some(buf)
        }))
    }
}

/// Answers each connection with the next script entry, as server-sent events.
fn serve(script: Vec<Vec<Value>>) -> (SocketAddr, Arc<Mutex<Vec<Value>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let received = Arc::new(Mutex::new(Vec::new()));
    let kept = received.clone();
    std::thread::spawn(move || {
        for (stream, events) in listener.incoming().zip(script) {
            let mut reader = BufReader::new(stream.unwrap());
            let mut length = 0;
            let mut line = String::new();
            while reader.read_line(&mut line).unwrap() > 0 && line != "\r\n" {
                if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    length = value.trim().parse().unwrap();
                }
                line.clear();
            }
            let mut body = vec![0; length];
            reader.read_exact(&mut body).unwrap();
            kept.lock()
                .unwrap()
                .push(serde_json::from_slice(&body).unwrap());
            let mut out = reader.into_inner();
            out.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
            )
            .unwrap();
            for event in events {
                write!(
                    out,
                    "event: {}\ndata: {event}\n\n",
                    event["type"].as_str().unwrap()
                )
                .unwrap();
                out.flush().unwrap();
            }
        }
    });
    (addr, received)
}

fn start(input: u64, cached: u64) -> Value {
    json!({"type": "message_start", "message": {"role": "assistant", "content": [], "usage": {
        "input_tokens": input, "cache_read_input_tokens": cached, "output_tokens": 1}}})
}

/// One content block, streamed as `deltas`.
fn block(index: u64, block: Value, deltas: Vec<Value>) -> Vec<Value> {
    let mut events =
        vec![json!({"type": "content_block_start", "index": index, "content_block": block})];
    events.extend(
        deltas
            .into_iter()
            .map(|delta| json!({"type": "content_block_delta", "index": index, "delta": delta})),
    );
    events.push(json!({"type": "content_block_stop", "index": index}));
    events
}

fn end(stop: &str, output: u64) -> Vec<Value> {
    vec![
        json!({"type": "message_delta", "delta": {"stop_reason": stop},
            "usage": {"output_tokens": output}}),
        json!({"type": "message_stop"}),
    ]
}

fn add_call(index: u64, id: &str, input: &[&str]) -> Vec<Value> {
    block(
        index,
        json!({"type": "tool_use", "id": id, "name": "add", "input": {}}),
        input
            .iter()
            .map(|part| json!({"type": "input_json_delta", "partial_json": part}))
            .collect(),
    )
}

fn tool_calls() -> Vec<Value> {
    let mut events = vec![start(50, 0)];
    events.extend(block(
        0,
        json!({"type": "thinking", "thinking": "", "signature": ""}),
        vec![
            json!({"type": "thinking_delta", "thinking": "add them"}),
            json!({"type": "signature_delta", "signature": "c2lnbmVk"}),
        ],
    ));
    events.extend(add_call(1, "toolu_1", &["{\"a\": 2, ", "\"b\": 3}"]));
    events.extend(add_call(2, "toolu_2", &["{\"a\": 2, \"b\":"]));
    events.extend(end("tool_use", 20));
    events
}

fn answer() -> Vec<Value> {
    let mut events = vec![start(40, 50)];
    events.extend(block(
        0,
        json!({"type": "text", "text": ""}),
        vec![
            json!({"type": "text_delta", "text": "2 + 3 "}),
            json!({"type": "text_delta", "text": "= 5"}),
        ],
    ));
    events.extend(end("end_turn", 6));
    events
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

static ADD: std::sync::LazyLock<ToolSpec> = std::sync::LazyLock::new(|| ToolSpec {
    name: "add".into(),
    description: "adds two numbers".into(),
    parameters: Some(json!({"type": "object", "properties": {
        "a": {"type": "number"}, "b": {"type": "number"}}})),
    risk: Risk::Read,
    effect: Effect::Read,
    reveal: RevealPaths::default(),
    untrusted: false,
});

struct Add;

impl Tool for Add {
    fn spec(&self) -> &ToolSpec {
        &ADD
    }

    fn call<'a>(&'a self, _: ToolCtx<'a>, args: &'a Value) -> ToolFuture<'a> {
        let sum = args["a"].as_f64().unwrap_or(0.0) + args["b"].as_f64().unwrap_or(0.0);
        Box::pin(std::future::ready(Ok(sum.to_string().into())))
    }
}
