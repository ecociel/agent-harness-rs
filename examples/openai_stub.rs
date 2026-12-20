//! The `ecociel-agent-openai` provider against a local OpenAI-compatible stub.
//!
//! A thread on 127.0.0.1 answers `POST /v1/chat/completions` with server-sent events.
//! The host's `Transport` here is a plain `TcpStream`: it sees each request as JSON, with
//! the run, turn and attempt, and hands the reply bytes back as they arrive.
//! `WrapModel` sees each parsed reply or classified error. Together they are a wire log.
//! The model asks for two calls at once. One has arguments that are not JSON: the run
//! fails that call without running it, and the model reads why in the next request.
//! Reply text reaches the delta sink while it streams.
//!
//! Run `cargo run --no-default-features --features openai --example openai_stub`.

#[path = "support/mod.rs"]
mod support;

use std::future::Future;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Mutex};

use ecociel_agent_harness::openai::{Body, OpenAi, RawReply, Transport, classify};
use ecociel_agent_harness::{
    CallId, CancelToken, Delta, DeltaKind, Effect, ErrorClass, Event, Gate, HookFuture, HookList,
    Hooks, IdemKey, Journal, ModelContext, ModelError, ModelObserve, Outcome, Response,
    RevealPaths, Risk, RunState, Seq, Tool, ToolCall, ToolError, ToolRegistry, Usage, WrapModel,
    hook_ready, tool::ToolSpec,
};
use serde_json::{Value, json};

fn main() {
    let limited = classify(
        429,
        None,
        r#"{"error":{"message":"slow down","code":"rate_limit_exceeded"}}"#,
    );
    println!("status 429 {}", limited.class);
    assert_eq!(limited.class, ErrorClass::RateLimit);

    let (addr, received) = serve(vec![tool_calls(), answer()]);
    let wire = Arc::new(Mutex::new(Vec::new()));
    let provider = WrapModel::new(
        OpenAi::new(Local {
            addr,
            wire: wire.clone(),
        }),
        Log(wire.clone()),
    );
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

    let mut input = support::input("openai", "what is 2 + 3?");
    input.pin.model = "gpt-4o-mini".into();
    let Outcome::Done(done) = support::block_on(agent.run(&input, &CancelToken::new())).unwrap()
    else {
        panic!("run did not finish");
    };
    let reply = done.history.last().unwrap();
    println!("reply {}", reply.content);
    println!("streamed {}", streamed.lock().unwrap());
    println!("usage {}", done.usage.total());
    assert_eq!(reply.content, "2 + 3 = 5");
    assert_eq!(*streamed.lock().unwrap(), "2 + 3 = 5");
    assert_eq!(done.usage.total(), 166);

    let log = support::block_on(agent.journal().read(&input.run, Seq::new(0))).unwrap();
    let ran: Vec<&str> = log
        .iter()
        .filter_map(|rec| match &rec.event {
            Event::ToolStarted { call, .. } => Some(call.as_str()),
            _ => None,
        })
        .collect();
    println!("ran {ran:?}");
    assert_eq!(ran, ["call_1"]);

    let second = &received.lock().unwrap()[1];
    let answers: Vec<(&str, &str)> = second["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| m["role"] == "tool")
        .map(|m| {
            (
                m["tool_call_id"].as_str().unwrap(),
                m["content"].as_str().unwrap(),
            )
        })
        .collect();
    for (call, content) in &answers {
        println!("tool {call} {content}");
    }
    assert_eq!(answers[0], ("call_1", "5"));
    assert!(answers[1].1.starts_with("invalid JSON in tool arguments"));

    let wire = wire.lock().unwrap();
    for line in wire.iter() {
        println!("wire {line}");
    }
    assert_eq!(
        *wire,
        [
            "request turn 1 stream true",
            "reply turn 1 ok",
            "request turn 2 stream true",
            "reply turn 2 ok",
        ]
    );
}

/// The host's HTTP client: one connection per call.
struct Local {
    addr: SocketAddr,
    wire: Arc<Mutex<Vec<String>>>,
}

impl Transport for Local {
    type Body = Socket;

    fn post(
        &self,
        ctx: &ModelContext,
        body: Value,
    ) -> impl Future<Output = Result<RawReply<Socket>, ModelError>> + Send {
        self.wire.lock().unwrap().push(format!(
            "request turn {} stream {}",
            ctx.turn, body["stream"]
        ));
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
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\n\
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

/// Sees what each call returned, after the provider parsed or classified it.
struct Log(Arc<Mutex<Vec<String>>>);

impl ModelObserve for Log {
    fn after(
        &self,
        ctx: &ModelContext,
        result: &Result<Response, ModelError>,
    ) -> impl Future<Output = ()> + Send {
        let outcome = match result {
            Ok(_) => "ok".to_owned(),
            Err(err) => err.to_string(),
        };
        self.0
            .lock()
            .unwrap()
            .push(format!("reply turn {} {outcome}", ctx.turn));
        std::future::ready(())
    }
}

/// Answers each connection with the next script entry, as server-sent events.
fn serve(script: Vec<Vec<Value>>) -> (SocketAddr, Arc<Mutex<Vec<Value>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let received = Arc::new(Mutex::new(Vec::new()));
    let kept = received.clone();
    std::thread::spawn(move || {
        for (stream, chunks) in listener.incoming().zip(script) {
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
            for chunk in chunks {
                write!(out, "data: {chunk}\n\n").unwrap();
                out.flush().unwrap();
            }
            out.write_all(b"data: [DONE]\n\n").unwrap();
        }
    });
    (addr, received)
}

fn delta(delta: Value, finish: Option<&str>) -> Value {
    json!({"object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
}

fn usage(prompt: u64, completion: u64) -> Value {
    json!({"object": "chat.completion.chunk", "choices": [],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion}})
}

fn add_call(index: u64, id: Option<&str>, arguments: &str) -> Value {
    let mut call = json!({"index": index, "function": {"arguments": arguments}});
    if let Some(id) = id {
        call["id"] = json!(id);
        call["type"] = json!("function");
        call["function"]["name"] = json!("add");
    }
    json!({"tool_calls": [call]})
}

fn tool_calls() -> Vec<Value> {
    vec![
        delta(add_call(0, Some("call_1"), "{\"a\": 2, "), None),
        delta(add_call(0, None, "\"b\": 3}"), None),
        delta(add_call(1, Some("call_2"), "{\"a\": 2, \"b\":"), None),
        delta(json!({}), Some("tool_calls")),
        usage(50, 20),
    ]
}

fn answer() -> Vec<Value> {
    vec![
        delta(json!({"role": "assistant", "content": "2 + 3 "}), None),
        delta(json!({"content": "= 5"}), None),
        delta(json!({}), Some("stop")),
        usage(90, 6),
    ]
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

    fn call<'a>(
        &'a self,
        _: &'a CallId,
        _: &'a IdemKey,
        args: &'a Value,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send + 'a>> {
        let sum = args["a"].as_f64().unwrap_or(0.0) + args["b"].as_f64().unwrap_or(0.0);
        Box::pin(std::future::ready(Ok(sum.to_string())))
    }
}
