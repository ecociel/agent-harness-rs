//! Sliding-window compaction policy built on [`Compactor`].

use std::future::Future;

use ecociel_agent_core::{
    CompactionPlan, Compactor, Message, ModelContext, ModelError, ModelProvider, Part, PartKind,
    Request, Response, Role, RunState, ToolCall,
};

/// Rough token cost counted for each non-text attachment in [`estimate`].
pub const PART_TOKENS: u64 = 256;

/// Recent messages left verbatim. A tool result pulls the cut back so a call
/// stays with its results.
pub const KEEP: usize = 6;

const DEFAULT_SYSTEM_PROMPT: &str =
    "Summarise the earlier conversation. Keep facts, decisions and open questions.";
const DEFAULT_SUMMARY_PREFIX: &str = "[Summary of the earlier conversation]\n";

/// Summarises the older prefix of history when its token estimate reaches the threshold.
pub struct SlidingCompactor<M> {
    model: M,
    pub threshold: Option<u64>,
    pub keep: usize,
    pub part_tokens: u64,
    pub system_prompt: String,
    pub summary_prefix: String,
}

impl<M> SlidingCompactor<M> {
    pub fn new(model: M) -> Self {
        Self {
            model,
            threshold: None,
            keep: KEEP,
            part_tokens: PART_TOKENS,
            system_prompt: DEFAULT_SYSTEM_PROMPT.into(),
            summary_prefix: DEFAULT_SUMMARY_PREFIX.into(),
        }
    }

    pub fn with_threshold(mut self, threshold: u64) -> Self {
        self.threshold = Some(threshold);
        self
    }

    pub fn with_keep(mut self, keep: usize) -> Self {
        self.keep = keep;
        self
    }

    pub fn with_part_tokens(mut self, part_tokens: u64) -> Self {
        self.part_tokens = part_tokens;
        self
    }

    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = prompt.into();
        self
    }

    pub fn with_summary_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.summary_prefix = prefix.into();
        self
    }
}

impl<M: ModelProvider> Compactor for SlidingCompactor<M> {
    fn plan(&self, state: &RunState, force: bool) -> Option<CompactionPlan> {
        let threshold = self
            .threshold
            .or_else(|| state.pin.as_ref().and_then(|pin| pin.compact_tokens));
        if !force
            && threshold.is_none_or(|limit| estimate_with(&state.history, self.part_tokens) < limit)
        {
            return None;
        }
        let (from, to) = cut_with(&state.history, self.keep)?;
        let from_u32 = u32::try_from(from).ok()?;
        let to_u32 = u32::try_from(to).ok()?;
        let request = Request {
            model: state
                .model_override
                .clone()
                .or_else(|| state.pin.as_ref().map(|p| p.model.clone()))
                .unwrap_or_default(),
            messages: vec![
                Message {
                    role: Role::System,
                    content: self.system_prompt.clone(),
                    parts: Vec::new(),
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    name: None,
                    source: None,
                    opaque: None,
                    failed: false,
                },
                Message {
                    role: Role::User,
                    content: transcript(&state.history[from..to]),
                    parts: Vec::new(),
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    name: None,
                    source: None,
                    opaque: None,
                    failed: false,
                },
            ],
            tools: Vec::new(),
            max_tokens: None,
            temperature: None,
            response_format: None,
        };
        Some(CompactionPlan {
            from: from_u32,
            to: to_u32,
            request,
        })
    }

    fn summarize<'a>(
        &'a self,
        ctx: &'a ModelContext,
        req: Request,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<Response, ModelError>> + Send + 'a>> {
        Box::pin(self.model.complete(ctx, req))
    }

    fn finish(&self, response: &Response) -> Vec<Message> {
        vec![Message {
            role: Role::User,
            content: format!("{}{}", self.summary_prefix, response.text),
            parts: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            source: Some("compact".into()),
            opaque: None,
            failed: false,
        }]
    }
}

/// Rough token count: four bytes per token, plus one per message, plus a
/// fixed cost and metadata for each attachment part and tool call.
pub fn estimate(history: &[Message]) -> u64 {
    estimate_with(history, PART_TOKENS)
}

pub fn estimate_with(history: &[Message], part_tokens: u64) -> u64 {
    history.iter().fold(0u64, |n, message| {
        let text = u64::try_from(message.content.len()).unwrap_or(u64::MAX) / 4;
        let parts = message.parts.iter().fold(0u64, |n, part| {
            n.saturating_add(part_tokens)
                .saturating_add(part_meta_tokens(part))
        });
        let tools = message
            .tool_calls
            .iter()
            .fold(0u64, |n, call| n.saturating_add(tool_call_tokens(call)));
        n.saturating_add(text)
            .saturating_add(parts)
            .saturating_add(tools)
            .saturating_add(1)
    })
}

fn tool_call_tokens(call: &ToolCall) -> u64 {
    let args = call.arguments.to_string();
    let len = call.id.as_str().len() + call.name.len() + args.len();
    u64::try_from(len).unwrap_or(u64::MAX) / 4
}

fn part_meta_tokens(part: &Part) -> u64 {
    let len = part.media_type.len()
        + part.name.as_ref().map_or(0, String::len)
        + part.reference.as_ref().map_or(0, String::len)
        + part.text.as_ref().map_or(0, String::len);
    u64::try_from(len).unwrap_or(u64::MAX) / 4
}

/// Range to replace. Leading system messages stay. `None` when fewer than two
/// messages would be summarised.
pub fn cut(history: &[Message]) -> Option<(usize, usize)> {
    cut_with(history, KEEP)
}

pub fn cut_with(history: &[Message], keep: usize) -> Option<(usize, usize)> {
    let from = history
        .iter()
        .take_while(|message| message.role == Role::System)
        .count();
    let mut to = history.len().saturating_sub(keep);
    while to > from
        && history
            .get(to)
            .is_some_and(|message| message.role == Role::Tool)
    {
        to -= 1;
    }
    (to.saturating_sub(from) >= 2).then_some((from, to))
}

pub fn transcript(history: &[Message]) -> String {
    history
        .iter()
        .map(|message| {
            let role = match message.role {
                Role::System => "system",
                Role::User => "user",
                Role::Assistant => "assistant",
                Role::Tool => "tool",
            };
            let mut line = format!("{role}: {}", message.content);
            for part in &message.parts {
                line.push(' ');
                line.push_str(&part_mark(part));
            }
            for call in &message.tool_calls {
                line.push(' ');
                line.push_str(&tool_call_mark(call));
            }
            line.push('\n');
            line
        })
        .collect()
}

fn tool_call_mark(call: &ToolCall) -> String {
    format!(
        "[tool_call {} {} {}]",
        call.name,
        call.id.as_str(),
        call.arguments
    )
}

fn part_mark(part: &Part) -> String {
    let kind = match part.kind {
        PartKind::Image => "image",
        PartKind::Audio => "audio",
        PartKind::Document => "document",
    };
    let reference = part.reference.as_deref().unwrap_or("-");
    format!("[{kind} {} {reference}]", part.media_type)
}

#[cfg(test)]
mod tests {
    use ecociel_agent_core::{CallId, FinishReason, PartKind, Pin, RunId, ToolCall, Usage};
    use serde_json::json;

    use super::*;

    struct FixedModel;

    impl ModelProvider for FixedModel {
        async fn complete(&self, _: &ModelContext, _: Request) -> Result<Response, ModelError> {
            Ok(Response {
                text: "summary text".into(),
                tool_calls: Vec::new(),
                finish: FinishReason::Stop,
                usage: Usage::default(),
                opaque: None,
                source: None,
            })
        }
    }

    fn msg(role: Role, content: &str, parts: Vec<Part>) -> Message {
        Message {
            role,
            content: content.into(),
            parts,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            source: None,
            opaque: None,
            failed: false,
        }
    }

    fn with_tools(mut message: Message, calls: Vec<ToolCall>) -> Message {
        message.tool_calls = calls;
        message
    }

    fn image(reference: &str) -> Part {
        Part {
            kind: PartKind::Image,
            media_type: "image/png".into(),
            name: Some("cat.png".into()),
            reference: Some(reference.into()),
            text: None,
            bytes: b"png".to_vec(),
        }
    }

    fn state_with(count: usize, compact_tokens: Option<u64>) -> RunState {
        let mut s = RunState::new(RunId::new("r1"));
        s.pin = Some(Pin {
            schema: 1,
            instructions: String::new(),
            model: "demo".into(),
            max_turns: 4,
            max_repairs: 1,
            max_tokens: None,
            budget_tokens: None,
            temperature: None,
            tools: Default::default(),
            max_child_depth: None,
            max_children: None,
            max_repeat_calls: None,
            max_model_attempts: None,
            max_model_losses: None,
            fallback_models: Vec::new(),
            compact_tokens,
            meta: Default::default(),
            response_format: None,
            texts: Default::default(),
            stop_on_reject: false,
        });
        s.history = (0..count)
            .map(|i| msg(Role::User, &format!("msg {i} {}", "x".repeat(20)), vec![]))
            .collect();
        s
    }

    #[test]
    fn estimate_and_transcript_handle_an_image_part() {
        let history = vec![
            msg(Role::System, "sys", Vec::new()),
            msg(Role::User, "look", vec![image("blob:cat")]),
            msg(Role::Assistant, "ok", Vec::new()),
        ];
        let text_only = estimate(&[msg(Role::User, "look", Vec::new())]);
        assert!(estimate(&history) > text_only + PART_TOKENS);
        assert_eq!(estimate_with(&history, 0) + PART_TOKENS, estimate(&history));
        let out = transcript(&history);
        assert!(out.contains("[image image/png blob:cat]"));
        assert!(out.contains("user: look"));
        assert!(!out.contains("png-bytes"));
    }

    #[test]
    fn estimate_and_transcript_count_tool_calls() {
        let call = ToolCall {
            id: CallId::new("c1"),
            name: "search".into(),
            arguments: json!({"q": "rust"}),
            invalid: None,
        };
        let plain = msg(Role::Assistant, "go", Vec::new());
        let with = with_tools(msg(Role::Assistant, "go", Vec::new()), vec![call]);
        assert!(estimate(std::slice::from_ref(&with)) > estimate(&[plain]));
        let out = transcript(&[with]);
        assert!(out.contains("[tool_call search c1"));
        assert!(out.contains("rust"));
    }

    #[test]
    fn sliding_compactor_respects_custom_settings_and_force() {
        let state = state_with(6, None);
        let default = SlidingCompactor::new(FixedModel);
        assert!(default.plan(&state, false).is_none());
        assert!(default.plan(&state, true).is_none());

        let custom = SlidingCompactor::new(FixedModel)
            .with_threshold(1)
            .with_keep(2)
            .with_part_tokens(10)
            .with_system_prompt("custom prompt")
            .with_summary_prefix("PREFIX: ");
        let plan = custom.plan(&state, false).expect("plan");
        assert_eq!((plan.from, plan.to), (0, 4));
        assert_eq!(plan.request.model, "demo");
        assert_eq!(plan.request.messages[0].content, "custom prompt");
        assert!(plan.request.messages[1].content.contains("msg 0"));
        assert!(!plan.request.messages[1].content.contains("msg 4"));

        let forced = SlidingCompactor::new(FixedModel).with_keep(2);
        assert!(forced.plan(&state, false).is_none());
        let plan = forced.plan(&state, true).expect("forced plan");
        assert_eq!((plan.from, plan.to), (0, 4));

        let response = Response {
            text: "facts".into(),
            tool_calls: Vec::new(),
            finish: FinishReason::Stop,
            usage: Usage::default(),
            opaque: None,
            source: None,
        };
        let finished = custom.finish(&response);
        assert_eq!(finished.len(), 1);
        assert_eq!(finished[0].content, "PREFIX: facts");
        assert_eq!(finished[0].source.as_deref(), Some("compact"));
    }

    #[test]
    fn plan_prefers_model_override_over_pin() {
        let mut state = state_with(6, Some(1));
        state.model_override = Some("override-model".into());
        let plan = SlidingCompactor::new(FixedModel)
            .with_keep(2)
            .plan(&state, false)
            .expect("plan");
        assert_eq!(plan.request.model, "override-model");
    }
}
