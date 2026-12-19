//! Payload redaction. Ids, seqs, keys and kinds stay as they are.

use std::future::Future;

use serde_json::Value;

use crate::redact::{Finders, Pseudonymizer, RedactError, Redacted, RuleSet, Vault};
use crate::reveal;
use crate::{
    Decision, Event, HarnessError, Message, Request, RevealError, RevealPaths, Signal, ToolOutcome,
    Verdict,
};

pub trait Engine: Send + Sync {
    fn text<'a>(
        &'a self,
        input: &'a str,
    ) -> impl Future<Output = Result<String, HarnessError>> + Send;

    fn value<'a>(
        &'a self,
        value: &'a mut Value,
    ) -> impl Future<Output = Result<(), HarnessError>> + Send;

    fn reveal<'a>(
        &'a self,
        paths: &'a RevealPaths,
        args: &'a Value,
    ) -> impl Future<Output = Result<Value, RevealError>> + Send;

    fn check_part(&self, part: &crate::Part) -> Result<(), HarnessError> {
        if part
            .reference
            .as_ref()
            .is_none_or(|reference| reference.is_empty())
        {
            return Err(HarnessError::Redaction);
        }
        Ok(())
    }
}

/// Pass-through guard that performs no redaction and accepts unreferenced parts.
///
/// Raw attachment `bytes` are still cleared before journaling, and declared
/// reveal paths still fail closed because no vault is present.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopEngine;

impl Engine for NoopEngine {
    fn text<'a>(
        &'a self,
        input: &'a str,
    ) -> impl Future<Output = Result<String, HarnessError>> + Send {
        std::future::ready(Ok(input.to_owned()))
    }

    fn value<'a>(
        &'a self,
        _value: &'a mut Value,
    ) -> impl Future<Output = Result<(), HarnessError>> + Send {
        std::future::ready(Ok(()))
    }

    fn reveal<'a>(
        &'a self,
        paths: &'a RevealPaths,
        args: &'a Value,
    ) -> impl Future<Output = Result<Value, RevealError>> + Send {
        std::future::ready(if paths.iter().next().is_none() {
            Ok(args.clone())
        } else {
            Err(RevealError)
        })
    }

    fn check_part(&self, _part: &crate::Part) -> Result<(), HarnessError> {
        Ok(())
    }
}

#[derive(Clone, Default)]
pub struct Rules {
    rules: RuleSet,
    finders: Option<Finders>,
}

impl Rules {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_finders(finders: Finders) -> Self {
        Self {
            rules: RuleSet::universal(),
            finders: Some(finders),
        }
    }

    pub fn with_rules(mut self, rules: RuleSet) -> Self {
        self.rules = rules;
        self
    }

    pub fn with_swiss(mut self) -> Self {
        self.rules = self.rules.with_swiss();
        self
    }

    pub fn redact(&self, text: &str) -> Result<Redacted, RedactError> {
        crate::redact::apply_text(text, self.rules, self.finders.as_ref())
    }

    pub fn redact_json(&self, value: &mut Value) -> Result<(), RedactError> {
        crate::redact::apply_json(value, self.rules, self.finders.as_ref())
    }

    fn apply_text(&self, input: &str) -> Result<String, HarnessError> {
        self.redact(input)
            .map(|redacted| redacted.text)
            .map_err(|_| HarnessError::Redaction)
    }

    fn apply_value(&self, value: &mut Value) -> Result<(), HarnessError> {
        self.redact_json(value).map_err(|_| HarnessError::Redaction)
    }
}

impl Engine for Rules {
    fn text<'a>(
        &'a self,
        input: &'a str,
    ) -> impl Future<Output = Result<String, HarnessError>> + Send {
        std::future::ready(self.apply_text(input))
    }

    fn value<'a>(
        &'a self,
        value: &'a mut Value,
    ) -> impl Future<Output = Result<(), HarnessError>> + Send {
        std::future::ready(self.apply_value(value))
    }

    async fn reveal(&self, paths: &RevealPaths, args: &Value) -> Result<Value, RevealError> {
        reveal::reveal_rules(paths, args).await
    }
}

impl<V: Vault> Engine for Pseudonymizer<V> {
    async fn text(&self, input: &str) -> Result<String, HarnessError> {
        self.pseudonymize(input)
            .await
            .map(|redacted| redacted.text)
            .map_err(|_| HarnessError::Redaction)
    }

    async fn value(&self, value: &mut Value) -> Result<(), HarnessError> {
        self.pseudonymize_json(value)
            .await
            .map_err(|_| HarnessError::Redaction)
    }

    async fn reveal(&self, paths: &RevealPaths, args: &Value) -> Result<Value, RevealError> {
        reveal::reveal_paths(self.vault(), paths, args).await
    }
}

pub(crate) async fn scrub_events<G: Engine>(
    guard: &G,
    events: &[Event],
) -> Result<Vec<Event>, HarnessError> {
    let mut clean = Vec::with_capacity(events.len());
    for event in events {
        clean.push(scrub_event(guard, event).await?);
    }
    Ok(clean)
}

async fn slot<G: Engine>(guard: &G, text: &mut String) -> Result<(), HarnessError> {
    let next = guard.text(text).await?;
    *text = next;
    Ok(())
}

async fn slot_opt<G: Engine>(guard: &G, text: &mut Option<String>) -> Result<(), HarnessError> {
    if let Some(text) = text {
        slot(guard, text).await?;
    }
    Ok(())
}

pub(crate) async fn scrub_event<G: Engine>(
    guard: &G,
    event: &Event,
) -> Result<Event, HarnessError> {
    let mut event = event.clone();
    match &mut event {
        Event::RunStarted { input, pin, .. } => {
            messages(guard, &mut input.messages).await?;
            slot(guard, &mut pin.instructions).await?;
        }
        Event::HistoryEdited { edit, .. } => {
            messages(guard, &mut edit.insert).await?;
            slot_opt(guard, &mut edit.source).await?;
        }
        Event::ModelStarted { request, .. } => scrub_request(guard, request).await?,
        Event::ModelDone { reply, .. } => one_message(guard, reply).await?,
        Event::ToolGated { decision, tags, .. } => {
            if let Decision::Deny { reason } = decision {
                slot(guard, reason).await?;
            }
            for tag in tags {
                slot(guard, &mut tag.value).await?;
            }
        }
        Event::ToolDone { outcome, .. } => outcome_text(guard, outcome).await?,
        Event::WaitResolved { signal, .. } => {
            *signal = scrub_signal(guard, std::mem::take(signal)).await?;
        }
        Event::OutputChecked { verdict, .. } => match verdict {
            Verdict::Revise { output } => slot(guard, output).await?,
            Verdict::Block { reason } => slot(guard, reason).await?,
            Verdict::Accept => {}
        },
        Event::RunEnded { output, .. } => slot_opt(guard, output).await?,
        Event::ChildSpawned { task, .. } => slot(guard, &mut task.prompt).await?,
        Event::ChildSteered { message, .. } => slot(guard, message).await?,
        Event::ChildCompleted { completion, .. } => {
            slot_opt(guard, &mut completion.output).await?;
        }
        Event::RunClaimed { .. }
        | Event::ModelFailed { .. }
        | Event::ModelLost { .. }
        | Event::ToolStarted { .. }
        | Event::ToolLost { .. }
        | Event::RunStopping { .. }
        | Event::ChildCancelRequested { .. }
        | Event::CompletionDelivered { .. } => {}
    }
    Ok(event)
}

pub(crate) async fn scrub_signal<G: Engine>(
    guard: &G,
    mut signal: Signal,
) -> Result<Signal, HarnessError> {
    slot_opt(guard, &mut signal.value).await?;
    slot_opt(guard, &mut signal.by).await?;
    Ok(signal)
}

pub(crate) async fn scrub_request<G: Engine>(
    guard: &G,
    request: &mut Request,
) -> Result<(), HarnessError> {
    messages(guard, &mut request.messages).await?;
    for tool in &mut request.tools {
        slot(guard, &mut tool.description).await?;
        if let Some(parameters) = &mut tool.parameters {
            guard.value(parameters).await?;
        }
    }
    Ok(())
}

async fn messages<G: Engine>(guard: &G, messages: &mut [Message]) -> Result<(), HarnessError> {
    for message in messages {
        one_message(guard, message).await?;
    }
    Ok(())
}

async fn one_message<G: Engine>(guard: &G, message: &mut Message) -> Result<(), HarnessError> {
    slot(guard, &mut message.content).await?;
    slot_opt(guard, &mut message.source).await?;
    for part in &mut message.parts {
        // Bytes never enter the journal.
        part.bytes.clear();
        guard.check_part(part)?;
        slot_opt(guard, &mut part.text).await?;
        slot_opt(guard, &mut part.name).await?;
        slot_opt(guard, &mut part.reference).await?;
    }
    for call in &mut message.tool_calls {
        guard.value(&mut call.arguments).await?;
    }
    Ok(())
}

async fn outcome_text<G: Engine>(guard: &G, outcome: &mut ToolOutcome) -> Result<(), HarnessError> {
    match outcome {
        ToolOutcome::Ok { content } => slot(guard, content).await?,
        ToolOutcome::Denied { reason } => slot(guard, reason).await?,
        ToolOutcome::Proposed { approval } => slot(guard, approval).await?,
        ToolOutcome::Failed { message } => slot(guard, message).await?,
        ToolOutcome::Cancelled | ToolOutcome::Unknown => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::task::{Context, Poll, Waker};

    use super::*;
    use crate::{Part, PartKind, Role};

    fn ready<T>(fut: impl Future<Output = T>) -> T {
        let fut = std::pin::pin!(fut);
        let Poll::Ready(v) = fut.poll(&mut Context::from_waker(Waker::noop())) else {
            panic!("want a ready future");
        };
        v
    }

    fn part(reference: Option<&str>, bytes: &[u8]) -> Part {
        Part {
            kind: PartKind::Image,
            media_type: "image/png".into(),
            name: None,
            reference: reference.map(str::to_owned),
            text: Some("see ada@b.ch".into()),
            bytes: bytes.to_vec(),
        }
    }

    #[test]
    fn text_inside_a_multimodal_message_is_scrubbed() {
        let mut message = Message {
            role: Role::User,
            content: "mail ada@b.ch".into(),
            parts: vec![part(Some("blob:1"), b"raw")],
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            source: None,
            opaque: None,
        };
        ready(one_message(&Rules::new(), &mut message)).unwrap();
        assert!(message.parts[0].bytes.is_empty());
        assert!(!message.content.contains("ada@"));
        assert!(
            !message.parts[0]
                .text
                .as_deref()
                .unwrap_or("")
                .contains("ada@")
        );
        assert_eq!(message.parts[0].reference.as_deref(), Some("blob:1"));
    }

    #[test]
    fn a_part_without_a_reference_fails_scrub() {
        let mut message = Message {
            role: Role::User,
            content: "look".into(),
            parts: vec![part(None, b"raw")],
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            source: None,
            opaque: None,
        };
        assert!(matches!(
            ready(one_message(&Rules::new(), &mut message)),
            Err(HarnessError::Redaction)
        ));
        assert!(message.parts[0].bytes.is_empty());
    }

    #[test]
    fn noop_engine_passes_text_and_unreferenced_parts_but_clears_bytes_and_denies_reveal() {
        let mut message = Message {
            role: Role::User,
            content: "mail ada@b.ch".into(),
            parts: vec![part(None, b"raw")],
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            source: None,
            opaque: None,
        };
        ready(one_message(&NoopEngine, &mut message)).unwrap();
        assert_eq!(message.content, "mail ada@b.ch");
        assert!(message.parts[0].bytes.is_empty());
        assert_eq!(message.parts[0].text.as_deref(), Some("see ada@b.ch"));

        let mut value = serde_json::json!({"email": "ada@b.ch"});
        ready(NoopEngine.value(&mut value)).unwrap();
        assert_eq!(value["email"], "ada@b.ch");

        assert_eq!(
            ready(NoopEngine.reveal(&RevealPaths::default(), &value)).unwrap(),
            value
        );
        assert_eq!(
            ready(NoopEngine.reveal(&RevealPaths::new(["/email"]), &value)).unwrap_err(),
            RevealError
        );
    }

    #[test]
    fn rules_with_swiss_enables_swiss_pack() {
        let universal = Rules::new();
        let swiss = Rules::new().with_swiss();
        assert_eq!(
            universal.redact("ahv 756.1234.5678.97").unwrap().text,
            "ahv 756.1234.5678.97"
        );
        assert_eq!(
            swiss.redact("ahv 756.1234.5678.97").unwrap().text,
            "ahv [redacted:ahv]"
        );
    }
}
