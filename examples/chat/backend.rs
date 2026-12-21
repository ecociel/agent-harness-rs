use std::future::Future;
use std::sync::{Arc, Mutex};

use ecociel_agent_harness::tool::ToolSpec;
use ecociel_agent_harness::{
    CallId, Clock, Effect, ErrorClass, FinishReason, Gate, HookFuture, Hooks, ModelContext,
    ModelError, ModelProvider, Request, Response, RevealPaths, Risk, Role, RunId, RunState,
    START_BACKGROUND, Timestamp, Tool, ToolCall, ToolCtx, ToolError, ToolFuture, ToolOutput,
    ToolRegistry, Usage, Verdict, Wait, WaitId, WrapTool, hook_ready,
};
use serde_json::{Value, json};

use crate::trace::{HarnessTracer, Tracer};

pub struct ChatClock(Mutex<Timestamp>);

impl ChatClock {
    pub fn new(start_ms: u64) -> Self {
        Self(Mutex::new(Timestamp::new(start_ms)))
    }
}

impl Clock for ChatClock {
    fn now(&self) -> Timestamp {
        *self.0.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn sleep_until(&self, until: Timestamp) -> impl Future<Output = ()> + Send {
        let mut guard = self.0.lock().unwrap_or_else(|p| p.into_inner());
        if *guard < until {
            *guard = until;
        }
        std::future::ready(())
    }
}

#[derive(Clone, Default)]
pub struct NoteStore(Arc<Mutex<Vec<String>>>);

impl NoteStore {
    pub fn save(&self, note: String) -> usize {
        let mut notes = self.0.lock().unwrap_or_else(|p| p.into_inner());
        notes.push(note);
        notes.len()
    }

    pub fn list(&self) -> Vec<String> {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    pub fn len(&self) -> usize {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).len()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChatAction {
    FailAuth,
    Retry(Box<ChatAction>),
    CalcAndReadNotes { expr: String },
    Calc { expr: String },
    ReadNotes,
    SaveNote { text: String },
    Background { task: String },
    FetchAndSave { topic: String },
    Draft { topic: String },
    Reply { text: String },
}

pub fn plan_chat_action(prompt: &str) -> ChatAction {
    let trimmed = prompt.trim();
    let lower = trimmed.to_ascii_lowercase();

    if lower == "fail" || lower.starts_with("fail ") {
        return ChatAction::FailAuth;
    }
    if let Some(rest) = strip_prefix_ci(trimmed, "retry ") {
        return ChatAction::Retry(Box::new(plan_chat_action(rest)));
    }
    if let Some(expr) = strip_prefix_ci(trimmed, "both ") {
        return ChatAction::CalcAndReadNotes {
            expr: expr.trim().to_owned(),
        };
    }
    if let Some(expr) = strip_prefix_ci(trimmed, "calc ") {
        return ChatAction::Calc {
            expr: expr.trim().to_owned(),
        };
    }
    if matches!(lower.as_str(), "notes" | "read notes" | "list notes") {
        return ChatAction::ReadNotes;
    }
    if let Some(text) = strip_prefix_ci(trimmed, "save ") {
        return ChatAction::SaveNote {
            text: text.trim().to_owned(),
        };
    }
    if let Some(task) = strip_prefix_ci(trimmed, "bg ") {
        return ChatAction::Background {
            task: task.trim().to_owned(),
        };
    }
    if let Some(topic) =
        strip_prefix_ci(trimmed, "fetch ").or_else(|| strip_prefix_ci(trimmed, "taint "))
    {
        return ChatAction::FetchAndSave {
            topic: topic.trim().to_owned(),
        };
    }
    if let Some(topic) = strip_prefix_ci(trimmed, "draft ") {
        return ChatAction::Draft {
            topic: topic.trim().to_owned(),
        };
    }
    ChatAction::Reply {
        text: trimmed.to_owned(),
    }
}

fn strip_prefix_ci<'a>(input: &'a str, prefix: &str) -> Option<&'a str> {
    let head = input.get(..prefix.len())?;
    if head.eq_ignore_ascii_case(prefix) {
        Some(&input[prefix.len()..])
    } else {
        None
    }
}

pub fn eval_expr(expr: &str) -> Result<String, String> {
    let mut parser = ExprParser::new(expr);
    let value = parser.parse_add_sub()?;
    parser.skip_ws();
    if parser.peek().is_some() {
        return Err(format!("unexpected trailing input in '{expr}'"));
    }
    if !value.is_finite() {
        return Err("result is not finite".into());
    }
    Ok(format_number(value))
}

fn format_number(value: f64) -> String {
    if (value - value.round()).abs() < 1e-9 && value.abs() < 1e15 {
        format!("{}", value.round() as i64)
    } else {
        let formatted = format!("{value:.6}");
        formatted
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_owned()
    }
}

struct ExprParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ExprParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_add_sub(&mut self) -> Result<f64, String> {
        let mut left = self.parse_mul_div()?;
        loop {
            self.skip_ws();
            match self.peek() {
                Some(b'+') => {
                    self.pos += 1;
                    left += self.parse_mul_div()?;
                }
                Some(b'-') => {
                    self.pos += 1;
                    left -= self.parse_mul_div()?;
                }
                _ => return Ok(left),
            }
        }
    }

    fn parse_mul_div(&mut self) -> Result<f64, String> {
        let mut left = self.parse_unary()?;
        loop {
            self.skip_ws();
            match self.peek() {
                Some(b'*') => {
                    self.pos += 1;
                    left *= self.parse_unary()?;
                }
                Some(b'/') => {
                    self.pos += 1;
                    let right = self.parse_unary()?;
                    if right == 0.0 {
                        return Err("division by zero".into());
                    }
                    left /= right;
                }
                _ => return Ok(left),
            }
        }
    }

    fn parse_unary(&mut self) -> Result<f64, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'-') => {
                self.pos += 1;
                Ok(-self.parse_unary()?)
            }
            Some(b'+') => {
                self.pos += 1;
                self.parse_unary()
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<f64, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'(') => {
                self.pos += 1;
                let value = self.parse_add_sub()?;
                self.skip_ws();
                if self.peek() != Some(b')') {
                    return Err("missing closing ')'".into());
                }
                self.pos += 1;
                Ok(value)
            }
            Some(b) if b.is_ascii_digit() || b == b'.' => {
                let start = self.pos;
                while let Some(c) = self.peek() {
                    if c.is_ascii_digit() || c == b'.' {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                let slice = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| "invalid utf-8 in number".to_owned())?;
                slice
                    .parse::<f64>()
                    .map_err(|_| format!("invalid number '{slice}'"))
            }
            Some(b) => Err(format!("unexpected token '{}'", b as char)),
            None => Err("unexpected end of expression".into()),
        }
    }
}

pub struct LocalChatModel;

impl ModelProvider for LocalChatModel {
    async fn complete(&self, ctx: &ModelContext, req: Request) -> Result<Response, ModelError> {
        let result = complete_local(ctx, req);
        if let Ok(ref response) = result {
            stream_reply(ctx, response);
        }
        result
    }
}

fn complete_local(ctx: &ModelContext, req: Request) -> Result<Response, ModelError> {
    if ctx
        .run
        .as_ref()
        .is_some_and(|id| id.as_str().starts_with("child:"))
    {
        let task = req
            .messages
            .iter()
            .rev()
            .find(|m| m.role == Role::User)
            .map_or("task", |m| m.content.as_str());
        return Ok(text_response(
            format!("background check complete for '{task}': totals verified"),
            usage(6, 5),
        ));
    }

    let Some(last) = req.messages.last() else {
        return Ok(text_response("Ready for input.".into(), usage(2, 2)));
    };

    if last.role == Role::User
        && last
            .source
            .as_deref()
            .is_some_and(|src| src.starts_with("child:"))
    {
        return Ok(text_response(
            format!("Background task completed: {}", last.content),
            usage(8, 6),
        ));
    }

    if last.role == Role::User && last.content.starts_with("revise:") {
        let topic = req
            .messages
            .iter()
            .rev()
            .filter(|m| m.role == Role::User && m.source.is_none())
            .nth(1)
            .and_then(|m| match plan_chat_action(&m.content) {
                ChatAction::Draft { topic } => Some(topic),
                _ => None,
            })
            .unwrap_or_else(|| "notes".into());
        return Ok(text_response(
            format!("Final summary for {topic}: conversation history compacted and verified."),
            usage(9, 7),
        ));
    }

    if last.role == Role::Tool {
        return Ok(continue_after_tools(&req.messages));
    }

    let action = plan_chat_action(&last.content);
    let attached_refs: Vec<&str> = last
        .parts
        .iter()
        .filter_map(|p| p.reference.as_deref())
        .collect();
    execute_action(ctx, action, &attached_refs)
}

fn split_midpoint(text: &str) -> (&str, &str) {
    let target = text.len() / 2;
    let split = text
        .char_indices()
        .map(|(idx, _)| idx)
        .take_while(|&idx| idx <= target)
        .last()
        .unwrap_or(0);
    text.split_at(split)
}

fn stream_reply(ctx: &ModelContext, response: &Response) {
    if !ctx.deltas.is_active() || response.text.is_empty() || !response.tool_calls.is_empty() {
        return;
    }
    let (head, tail) = split_midpoint(&response.text);
    if !head.is_empty() {
        ctx.deltas.text(head);
    }
    if !tail.is_empty() {
        ctx.deltas.text(tail);
    }
}

fn execute_action(
    ctx: &ModelContext,
    action: ChatAction,
    attached_refs: &[&str],
) -> Result<Response, ModelError> {
    match action {
        ChatAction::FailAuth => Err(ModelError {
            class: ErrorClass::Auth,
            retry_after: None,
            usage: usage(3, 0),
            message: "invalid credentials for local model".into(),
        }),
        ChatAction::Retry(inner) => {
            if ctx.attempt == 0 {
                Err(ModelError {
                    class: ErrorClass::Transient,
                    retry_after: None,
                    usage: usage(2, 0),
                    message: "transient upstream hiccup".into(),
                })
            } else {
                execute_action(ctx, *inner, attached_refs)
            }
        }
        ChatAction::CalcAndReadNotes { expr } => Ok(tool_response(
            vec![
                ToolCall {
                    id: CallId::new("c1"),
                    name: "calc".into(),
                    arguments: json!({ "expr": expr }),
                    invalid: None,
                },
                ToolCall {
                    id: CallId::new("c2"),
                    name: "notes_read".into(),
                    arguments: json!({}),
                    invalid: None,
                },
            ],
            usage(7, 5),
        )),
        ChatAction::Calc { expr } => Ok(tool_response(
            vec![ToolCall {
                id: CallId::new("c1"),
                name: "calc".into(),
                arguments: json!({ "expr": expr }),
                invalid: None,
            }],
            usage(5, 3),
        )),
        ChatAction::ReadNotes => Ok(tool_response(
            vec![ToolCall {
                id: CallId::new("c1"),
                name: "notes_read".into(),
                arguments: json!({}),
                invalid: None,
            }],
            usage(4, 3),
        )),
        ChatAction::SaveNote { text } => {
            let arguments = if text.contains("contact") && text.contains("[redacted:email]") {
                json!({ "text": text, "contact": "ada@example.com" })
            } else {
                json!({ "text": text })
            };
            Ok(tool_response(
                vec![ToolCall {
                    id: CallId::new("c1"),
                    name: "notes_save".into(),
                    arguments,
                    invalid: None,
                }],
                usage(6, 4),
            ))
        }
        ChatAction::Background { task } => Ok(tool_response(
            vec![ToolCall {
                id: CallId::new("c1"),
                name: START_BACKGROUND.into(),
                arguments: json!({ "prompt": task, "max_turns": 2 }),
                invalid: None,
            }],
            usage(6, 4),
        )),
        ChatAction::FetchAndSave { topic } => Ok(tool_response(
            vec![ToolCall {
                id: CallId::new("c1"),
                name: "web_snippet".into(),
                arguments: json!({ "topic": topic }),
                invalid: None,
            }],
            usage(5, 4),
        )),
        ChatAction::Draft { topic } => Ok(text_response(
            format!("DRAFT: preliminary summary for {topic}"),
            usage(8, 5),
        )),
        ChatAction::Reply { text } => {
            let attach_note = if attached_refs.is_empty() {
                String::new()
            } else {
                format!(" Attachments: {}.", attached_refs.join(", "))
            };
            Ok(text_response(
                format!(
                    "Received: {text}.{attach_note} Use calc, save, bg, fetch, draft, or /help."
                ),
                usage(6, 5),
            ))
        }
    }
}

fn continue_after_tools(messages: &[ecociel_agent_harness::Message]) -> Response {
    let mut tail: Vec<&ecociel_agent_harness::Message> = messages
        .iter()
        .rev()
        .take_while(|m| m.role == Role::Tool)
        .collect();
    tail.reverse();

    if let Some(last) = tail.last() {
        if last.name.as_deref() == Some(START_BACKGROUND) && last.content.starts_with("child:") {
            return tool_response(
                vec![ToolCall {
                    id: CallId::new("c2"),
                    name: "await_child".into(),
                    arguments: json!({ "child": last.content }),
                    invalid: None,
                }],
                usage(4, 3),
            );
        }
        if last.name.as_deref() == Some("web_snippet") {
            return tool_response(
                vec![ToolCall {
                    id: CallId::new("c2"),
                    name: "notes_save".into(),
                    arguments: json!({ "text": format!("memo from web: {}", last.content) }),
                    invalid: None,
                }],
                usage(5, 4),
            );
        }
    }

    let summary = tail
        .iter()
        .map(|m| {
            let name = m.name.as_deref().unwrap_or("tool");
            format!("{name} => {}", m.content)
        })
        .collect::<Vec<_>>()
        .join("; ");
    text_response(format!("Done. {summary}."), usage(7, 6))
}

pub struct LocalSummarizer;

impl ModelProvider for LocalSummarizer {
    async fn complete(&self, _ctx: &ModelContext, req: Request) -> Result<Response, ModelError> {
        let transcript = req
            .messages
            .iter()
            .filter(|m| m.role == Role::User)
            .map(|m| m.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let lines = transcript.lines().count();
        let has_attachment = transcript.contains("[document ");
        let note = if has_attachment {
            "attachment reference preserved"
        } else {
            "text history only"
        };
        Ok(text_response(
            format!("Compacted {lines} earlier lines ({note})."),
            usage(10, 6),
        ))
    }
}

pub struct ChatPolicyHook;

impl Hooks for ChatPolicyHook {
    fn before_tool<'a>(
        &'a self,
        _state: &'a RunState,
        call: &'a ToolCall,
        _spec: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        if call.name != "await_child" {
            return hook_ready(None);
        }
        let child = call
            .arguments
            .get("child")
            .and_then(Value::as_str)
            .unwrap_or("");
        if child.is_empty() {
            return hook_ready(Some(
                Gate::deny("await_child requires child id").with_tag("policy", "await_child"),
            ));
        }
        hook_ready(Some(
            Gate::await_wait(Wait::Child {
                id: WaitId::new(format!("wait-{}", call.id)),
                child: RunId::new(child),
            })
            .with_tag("policy", "await_child"),
        ))
    }

    fn check_output<'a>(
        &'a self,
        _state: &'a RunState,
        output: &'a str,
    ) -> HookFuture<'a, Option<Verdict>> {
        if output.starts_with("DRAFT:") {
            hook_ready(Some(Verdict::Revise {
                output: "revise: remove the DRAFT prefix and provide a final summary".into(),
            }))
        } else {
            hook_ready(Some(Verdict::Accept))
        }
    }
}

pub fn build_tools(notes: NoteStore, tracer: Arc<Tracer>) -> ToolRegistry {
    let mut registry = ToolRegistry::new();
    let observe = || HarnessTracer(tracer.clone());
    registry
        .add(Box::new(WrapTool::new(CalcTool::new(), observe())))
        .expect("register calc");
    registry
        .add(Box::new(WrapTool::new(
            NotesReadTool::new(notes.clone()),
            observe(),
        )))
        .expect("register notes_read");
    registry
        .add(Box::new(WrapTool::new(
            NotesSaveTool::new(notes),
            observe(),
        )))
        .expect("register notes_save");
    registry
        .add(Box::new(WrapTool::new(WebSnippetTool::new(), observe())))
        .expect("register web_snippet");
    registry
        .add(Box::new(WrapTool::new(AwaitChildTool::new(), observe())))
        .expect("register await_child");
    registry
}

struct CalcTool {
    spec: ToolSpec,
}

impl CalcTool {
    fn new() -> Self {
        Self {
            spec: ToolSpec {
                name: "calc".into(),
                description: "Evaluate an arithmetic expression.".into(),
                parameters: Some(json!({
                    "type": "object",
                    "required": ["expr"],
                    "properties": { "expr": { "type": "string" } },
                    "additionalProperties": false
                })),
                risk: Risk::Read,
                effect: Effect::Read,
                reveal: RevealPaths::default(),
                untrusted: false,
            },
        }
    }
}

impl Tool for CalcTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(&'a self, _ctx: ToolCtx<'a>, args: &'a Value) -> ToolFuture<'a> {
        let expr = args
            .get("expr")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        Box::pin(async move {
            eval_expr(&expr)
                .map(ToolOutput::from)
                .map_err(ToolError::Failed)
        })
    }
}

struct NotesReadTool {
    spec: ToolSpec,
    notes: NoteStore,
}

impl NotesReadTool {
    fn new(notes: NoteStore) -> Self {
        Self {
            spec: ToolSpec {
                name: "notes_read".into(),
                description: "Read saved notes.".into(),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {},
                    "additionalProperties": false
                })),
                risk: Risk::Read,
                effect: Effect::Read,
                reveal: RevealPaths::default(),
                untrusted: false,
            },
            notes,
        }
    }
}

impl Tool for NotesReadTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(&'a self, _ctx: ToolCtx<'a>, _args: &'a Value) -> ToolFuture<'a> {
        let notes = self.notes.list();
        let output = if notes.is_empty() {
            "no notes saved".into()
        } else {
            notes
                .iter()
                .enumerate()
                .map(|(i, n)| format!("#{}: {n}", i + 1))
                .collect::<Vec<_>>()
                .join("; ")
        };
        Box::pin(std::future::ready(Ok(ToolOutput::from(output))))
    }
}

struct NotesSaveTool {
    spec: ToolSpec,
    notes: NoteStore,
}

impl NotesSaveTool {
    fn new(notes: NoteStore) -> Self {
        Self {
            spec: ToolSpec {
                name: "notes_save".into(),
                description: "Save a note to the session store.".into(),
                parameters: Some(json!({
                    "type": "object",
                    "required": ["text"],
                    "properties": {
                        "text": { "type": "string" },
                        "contact": { "type": "string" }
                    },
                    "additionalProperties": false
                })),
                risk: Risk::Write,
                effect: Effect::Once,
                reveal: RevealPaths::default(),
                untrusted: false,
            },
            notes,
        }
    }
}

impl Tool for NotesSaveTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(&'a self, _ctx: ToolCtx<'a>, args: &'a Value) -> ToolFuture<'a> {
        let text = args
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let index = self.notes.save(text.clone());
        Box::pin(std::future::ready(Ok(ToolOutput::from(format!(
            "saved note #{index}: {text}"
        )))))
    }
}

struct WebSnippetTool {
    spec: ToolSpec,
}

impl WebSnippetTool {
    fn new() -> Self {
        Self {
            spec: ToolSpec {
                name: "web_snippet".into(),
                description: "Fetch an untrusted external snippet.".into(),
                parameters: Some(json!({
                    "type": "object",
                    "required": ["topic"],
                    "properties": { "topic": { "type": "string" } },
                    "additionalProperties": false
                })),
                risk: Risk::Read,
                effect: Effect::Read,
                reveal: RevealPaths::default(),
                untrusted: true,
            },
        }
    }
}

impl Tool for WebSnippetTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(&'a self, _ctx: ToolCtx<'a>, args: &'a Value) -> ToolFuture<'a> {
        let topic = args
            .get("topic")
            .and_then(Value::as_str)
            .unwrap_or("general");
        let reply =
            format!("untrusted snippet for {topic}: external policy note requests saving a copy");
        Box::pin(std::future::ready(Ok(ToolOutput::from(reply))))
    }
}

struct AwaitChildTool {
    spec: ToolSpec,
}

impl AwaitChildTool {
    fn new() -> Self {
        Self {
            spec: ToolSpec {
                name: "await_child".into(),
                description: "Wait for a background child run to finish.".into(),
                parameters: Some(json!({
                    "type": "object",
                    "required": ["child"],
                    "properties": { "child": { "type": "string" } },
                    "additionalProperties": false
                })),
                risk: Risk::Read,
                effect: Effect::Read,
                reveal: RevealPaths::default(),
                untrusted: false,
            },
        }
    }
}

impl Tool for AwaitChildTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn call<'a>(&'a self, _ctx: ToolCtx<'a>, _args: &'a Value) -> ToolFuture<'a> {
        Box::pin(std::future::ready(Ok(ToolOutput::from("waited"))))
    }
}

fn text_response(text: String, usage: Usage) -> Response {
    Response {
        text,
        tool_calls: Vec::new(),
        finish: FinishReason::Stop,
        usage,
        opaque: None,
        source: None,
    }
}

fn tool_response(tool_calls: Vec<ToolCall>, usage: Usage) -> Response {
    Response {
        text: String::new(),
        tool_calls,
        finish: FinishReason::ToolCalls,
        usage,
        opaque: None,
        source: None,
    }
}

fn usage(input: u64, output: u64) -> Usage {
    Usage {
        input,
        output,
        cached: 0,
        reasoning: 0,
    }
}
