//! Payload redaction seam. Ids, seqs, keys and kinds stay as they are.

use std::future::Future;

use serde_json::Value;

use crate::compact::COMPACT;
use crate::request::{self, RequestRecord};
use crate::{
    Decision, Event, HarnessError, Message, Request, Resolution, ResponseFormat, RevealError,
    RevealPaths, RunMeta, RunState, Signal, ToolCall, ToolOutcome, ToolSpec, Verdict,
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

    /// A redactor for one streamed reply, used for [`crate::Delta`]s.
    ///
    /// `None`, the default, withholds deltas. The host still sees the redacted
    /// reply in `ModelDone`.
    fn stream(&self) -> Option<Box<dyn TextStream>> {
        None
    }
}

/// Rewrites one text that arrives in pieces: a guard's redaction, or a
/// wrapping provider's rewrite through [`crate::Deltas::wrap`].
///
/// `push` returns the text that is ready now and may hold back a tail that
/// could still become part of a match. `finish` returns the held tail. For a
/// guard, all output joined must equal [`Engine::text`] on the whole input.
pub trait TextStream: Send {
    fn push(&mut self, text: &str) -> Result<String, HarnessError>;
    fn finish(&mut self) -> Result<String, HarnessError>;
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

    fn stream(&self) -> Option<Box<dyn TextStream>> {
        Some(Box::new(PassThrough))
    }
}

pub(crate) struct PassThrough;

impl TextStream for PassThrough {
    fn push(&mut self, text: &str) -> Result<String, HarnessError> {
        Ok(text.to_owned())
    }

    fn finish(&mut self) -> Result<String, HarnessError> {
        Ok(String::new())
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
        Event::RunStarted {
            input, pin, stored, ..
        } => {
            messages(guard, &mut input.messages).await?;
            if let Some(stored) = stored {
                tool_call(guard, &mut stored.call).await?;
                for tag in &mut stored.tags {
                    slot(guard, &mut tag.value).await?;
                }
            }
            slot(guard, &mut pin.instructions).await?;
            for text in pin.texts.iter_mut() {
                slot(guard, text).await?;
            }
            scrub_meta(guard, &mut pin.meta).await?;
            if let Some(format) = &mut pin.response_format {
                scrub_response_format(guard, format).await?;
            }
        }
        Event::HistoryEdited { edit, .. } => {
            messages(guard, &mut edit.insert).await?;
            // Fold recognizes a compaction by this value, so no guard rewrites it.
            if edit.source.as_deref() != Some(COMPACT) {
                slot_opt(guard, &mut edit.source).await?;
            }
        }
        Event::ModelDone { reply, .. } => one_message(guard, reply).await?,
        Event::ToolGated {
            decision,
            tags,
            arguments,
            ..
        } => {
            match decision {
                Decision::Deny { reason } => slot(guard, reason).await?,
                Decision::Propose { approval } => slot(guard, approval).await?,
                Decision::Allow | Decision::Await { .. } | Decision::Halt { .. } => {}
            }
            for tag in tags {
                slot(guard, &mut tag.value).await?;
            }
            if let Some(arguments) = arguments {
                guard.value(arguments).await?;
            }
        }
        Event::ToolDone { outcome, .. } => outcome_text(guard, outcome).await?,
        Event::ToolAwaited { tags, .. } => {
            for tag in tags {
                slot(guard, &mut tag.value).await?;
            }
        }
        Event::WaitResolved { signal, .. } => {
            scrub_signal_mut(guard, signal).await?;
        }
        Event::OutputChecked { verdict, .. } => match verdict {
            Verdict::Revise { output } => slot(guard, output).await?,
            Verdict::Block { reason } => slot(guard, reason).await?,
            Verdict::Accept => {}
        },
        Event::ModelFailed { message, .. } => {
            slot(guard, message).await?;
            cap(message);
        }
        Event::RunStopping { detail, .. } => capped(guard, detail).await?,
        Event::ToolLost { cancelled, .. } => {
            if let Some(cancelled) = cancelled {
                capped(guard, &mut cancelled.detail).await?;
            }
        }
        Event::RunEnded { output, detail, .. } => {
            slot_opt(guard, output).await?;
            capped(guard, detail).await?;
        }
        Event::ChildSpawned { task, .. } => slot(guard, &mut task.prompt).await?,
        Event::ChildSteered { message, .. } => slot(guard, message).await?,
        Event::ChildCompleted { completion, .. } => {
            slot_opt(guard, &mut completion.output).await?;
        }
        // `record` scrubs a request record before it hashes the request.
        Event::ModelStarted { .. }
        | Event::RunClaimed { .. }
        | Event::BeforeRunPassed
        | Event::ModelLost { .. }
        | Event::ToolStarted { .. }
        | Event::ChildCancelRequested { .. }
        | Event::CompletionDelivered { .. } => {}
    }
    Ok(event)
}

/// Longest error message or stop detail the journal keeps, in characters.
const MAX_TEXT: usize = 1000;

async fn capped<G: Engine>(guard: &G, text: &mut Option<String>) -> Result<(), HarnessError> {
    slot_opt(guard, text).await?;
    if let Some(text) = text {
        cap(text);
    }
    Ok(())
}

/// Cuts text that came from outside the run, after the guard, so a cut never
/// splits a secret the guard would have caught. Capping twice changes nothing.
fn cap(text: &mut String) {
    if text.chars().count() > MAX_TEXT {
        *text = text.chars().take(MAX_TEXT - 1).chain(['…']).collect();
    }
}

pub(crate) async fn scrub_signal<G: Engine>(
    guard: &G,
    mut signal: Signal,
) -> Result<Signal, HarnessError> {
    scrub_signal_mut(guard, &mut signal).await?;
    Ok(signal)
}

async fn scrub_signal_mut<G: Engine>(guard: &G, signal: &mut Signal) -> Result<(), HarnessError> {
    match &mut signal.resolution {
        Resolution::Rejected { reason } => slot(guard, reason).await?,
        Resolution::Value { content } => slot(guard, content).await?,
        Resolution::Approved | Resolution::Expired | Resolution::Rerun => {}
    }
    slot_opt(guard, &mut signal.by).await?;
    Ok(())
}

async fn scrub_meta<G: Engine>(guard: &G, meta: &mut RunMeta) -> Result<(), HarnessError> {
    slot_opt(guard, &mut meta.owner).await?;
    slot_opt(guard, &mut meta.tenant).await?;
    for value in meta.tags.values_mut() {
        slot(guard, value).await?;
    }
    Ok(())
}

async fn scrub_response_format<G: Engine>(
    guard: &G,
    format: &mut ResponseFormat,
) -> Result<(), HarnessError> {
    slot(guard, &mut format.name).await?;
    guard.value(&mut format.schema).await?;
    Ok(())
}

pub(crate) async fn scrub_request<G: Engine>(
    guard: &G,
    request: &mut Request,
) -> Result<(), HarnessError> {
    messages(guard, &mut request.messages).await?;
    tools(guard, &mut request.tools).await?;
    if let Some(format) = &mut request.response_format {
        scrub_response_format(guard, format).await?;
    }
    Ok(())
}

/// Scrubs `request`, sent from `state`, and returns its record. The base
/// messages came from the journal and passed the guard already, so only
/// the messages that differ from them pass it again.
pub(crate) async fn record<G: Engine>(
    guard: &G,
    state: &RunState,
    request: &mut Request,
) -> Result<RequestRecord, HarnessError> {
    let changes = request::diff(state, &request.messages);
    for (_, sent) in &changes {
        messages(guard, &mut request.messages[sent.clone()]).await?;
    }
    tools(guard, &mut request.tools).await?;
    if let Some(format) = &mut request.response_format {
        scrub_response_format(guard, format).await?;
    }
    Ok(RequestRecord::of(state, request, &changes))
}

async fn tools<G: Engine>(guard: &G, tools: &mut [ToolSpec]) -> Result<(), HarnessError> {
    for tool in tools {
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
    slot_opt(guard, &mut message.name).await?;
    for part in &mut message.parts {
        part.bytes.clear();
        guard.check_part(part)?;
        slot_opt(guard, &mut part.text).await?;
        slot_opt(guard, &mut part.name).await?;
        slot_opt(guard, &mut part.reference).await?;
    }
    for call in &mut message.tool_calls {
        tool_call(guard, call).await?;
    }
    Ok(())
}

async fn tool_call<G: Engine>(guard: &G, call: &mut ToolCall) -> Result<(), HarnessError> {
    guard.value(&mut call.arguments).await?;
    slot_opt(guard, &mut call.invalid).await
}

async fn outcome_text<G: Engine>(guard: &G, outcome: &mut ToolOutcome) -> Result<(), HarnessError> {
    match outcome {
        ToolOutcome::Ok { content, meta } => {
            slot(guard, content).await?;
            if let Some(meta) = meta {
                guard.value(meta).await?;
            }
        }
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

    struct MaskEngine;

    impl Engine for MaskEngine {
        fn text<'a>(
            &'a self,
            input: &'a str,
        ) -> impl Future<Output = Result<String, HarnessError>> + Send {
            std::future::ready(Ok(input.replace("ada@b.ch", "[masked]")))
        }

        fn value<'a>(
            &'a self,
            value: &'a mut Value,
        ) -> impl Future<Output = Result<(), HarnessError>> + Send {
            fn mask_value(value: &mut Value) {
                match value {
                    Value::String(text) => *text = text.replace("ada@b.ch", "[masked]"),
                    Value::Array(items) => items.iter_mut().for_each(mask_value),
                    Value::Object(map) => map.values_mut().for_each(mask_value),
                    _ => {}
                }
            }
            mask_value(value);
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
    }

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
    fn a_message_name_passes_the_guard() {
        let mut message = Message {
            role: Role::Assistant,
            content: String::new(),
            parts: Vec::new(),
            tool_calls: vec![ToolCall {
                id: crate::CallId::new("c1"),
                name: "send_to_ada@b.ch".into(),
                arguments: serde_json::json!({}),
                invalid: None,
            }],
            tool_call_id: None,
            name: Some("ada@b.ch".into()),
            source: None,
            opaque: None,
            failed: false,
        };
        ready(one_message(&MaskEngine, &mut message)).unwrap();
        assert_eq!(message.name.as_deref(), Some("[masked]"));
        // A call name is a dispatch key, so the guard leaves it alone.
        assert_eq!(message.tool_calls[0].name, "send_to_ada@b.ch");
    }

    #[test]
    fn the_card_of_a_wait_a_tool_asked_for_passes_the_guard() {
        let tag = |value: &str| crate::Tag {
            key: "context".into(),
            value: value.into(),
        };
        let awaited = |value: &str| Event::ToolAwaited {
            call: crate::CallId::new("c1"),
            wait: crate::Wait::Connector {
                id: crate::WaitId::new("sign-in"),
                call: crate::CallId::new("c1"),
            },
            tags: vec![tag(value)],
        };
        assert_eq!(
            ready(scrub_event(&MaskEngine, &awaited("sign in as ada@b.ch"))).unwrap(),
            awaited("sign in as [masked]")
        );
    }

    #[test]
    fn a_gate_ruling_journals_its_reason_approval_and_arguments_through_the_guard() {
        let arguments = Some(serde_json::json!({"to": ["ada@b.ch"], "n": 2}));
        let masked = Some(serde_json::json!({"to": ["[masked]"], "n": 2}));
        let cases = [
            (
                Decision::Deny {
                    reason: "no ada@b.ch".into(),
                },
                Decision::Deny {
                    reason: "no [masked]".into(),
                },
            ),
            (
                Decision::Propose {
                    approval: "ap-ada@b.ch".into(),
                },
                Decision::Propose {
                    approval: "ap-[masked]".into(),
                },
            ),
            (Decision::Allow, Decision::Allow),
        ];
        for (decision, want) in cases {
            let gated = Event::ToolGated {
                call: crate::CallId::new("c1"),
                decision,
                by: None,
                tags: Vec::new(),
                arguments: arguments.clone(),
            };
            let Event::ToolGated {
                decision,
                arguments,
                ..
            } = ready(scrub_event(&MaskEngine, &gated)).unwrap()
            else {
                panic!("expected ToolGated");
            };
            assert_eq!((decision, arguments), (want, masked.clone()));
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
            failed: false,
        };
        ready(one_message(&MaskEngine, &mut message)).unwrap();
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
    fn unreadable_tool_arguments_and_their_error_are_scrubbed() {
        let mut message = Message {
            role: Role::Assistant,
            content: String::new(),
            parts: Vec::new(),
            tool_calls: vec![crate::ToolCall {
                id: crate::CallId::new("c1"),
                name: "mail".into(),
                arguments: Value::String("{\"to\": \"ada@b.ch".into()),
                invalid: Some("bad JSON near ada@b.ch".into()),
            }],
            tool_call_id: None,
            name: None,
            source: None,
            opaque: None,
            failed: false,
        };
        ready(one_message(&MaskEngine, &mut message)).unwrap();
        let call = &message.tool_calls[0];
        assert_eq!(call.arguments, Value::String("{\"to\": \"[masked]".into()));
        assert_eq!(call.invalid.as_deref(), Some("bad JSON near [masked]"));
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
            failed: false,
        };
        assert!(matches!(
            ready(one_message(&MaskEngine, &mut message)),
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
            failed: false,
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
    fn signal_meta_and_response_format_are_scrubbed() {
        let rejected = ready(scrub_signal(
            &MaskEngine,
            Signal::rejected("denied for ada@b.ch", Some("ada@b.ch".into())),
        ))
        .unwrap();
        assert_eq!(
            rejected,
            Signal::rejected("denied for [masked]", Some("[masked]".into()))
        );

        let value = ready(scrub_signal(
            &MaskEngine,
            Signal::value("reply ada@b.ch", Some("ada@b.ch".into())),
        ))
        .unwrap();
        assert_eq!(
            value,
            Signal::value("reply [masked]", Some("[masked]".into()))
        );

        let format = ResponseFormat {
            name: "schema_for_ada@b.ch".into(),
            schema: serde_json::json!({"description": "contact ada@b.ch"}),
        };
        let mut req = Request {
            model: "m".into(),
            messages: Vec::new(),
            tools: Vec::new(),
            max_tokens: None,
            temperature: None,
            response_format: Some(format.clone()),
        };
        ready(scrub_request(&MaskEngine, &mut req)).unwrap();
        assert_eq!(
            req.response_format,
            Some(ResponseFormat {
                name: "schema_for_[masked]".into(),
                schema: serde_json::json!({"description": "contact [masked]"}),
            })
        );

        let started = Event::RunStarted {
            input: crate::RunInput::default(),
            pin: crate::Pin {
                schema: 1,
                instructions: String::new(),
                model: "m".into(),
                max_turns: 1,
                max_repairs: 0,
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
                compact_tokens: None,
                meta: RunMeta {
                    owner: Some("ada@b.ch".into()),
                    tenant: Some("tenant-ada@b.ch".into()),
                    tags: std::collections::BTreeMap::from([("contact".into(), "ada@b.ch".into())]),
                },
                response_format: Some(format),
                texts: Box::new(crate::ToolTexts {
                    rejected: Some("ask ada@b.ch".into()),
                    ..Default::default()
                }),
                stop_on_reject: false,
            },
            parent: None,
            tainted: false,
            stored: Some(Box::new(crate::StoredCall {
                call: ToolCall {
                    id: crate::CallId::new("c1"),
                    name: "send".into(),
                    arguments: serde_json::json!({"to": "ada@b.ch"}),
                    invalid: Some("bad ada@b.ch".into()),
                },
                tags: vec![crate::Tag {
                    key: "action_summary".into(),
                    value: "Mail ada@b.ch".into(),
                }],
            })),
        };
        let Event::RunStarted { pin, stored, .. } =
            ready(scrub_event(&MaskEngine, &started)).unwrap()
        else {
            panic!("expected RunStarted");
        };
        let stored = stored.expect("the stored call");
        assert_eq!(
            (
                &stored.call.arguments,
                stored.call.invalid.as_deref(),
                stored.tags[0].value.as_str()
            ),
            (
                &serde_json::json!({"to": "[masked]"}),
                Some("bad [masked]"),
                "Mail [masked]"
            )
        );
        assert_eq!(pin.meta.owner.as_deref(), Some("[masked]"));
        assert_eq!(pin.meta.tenant.as_deref(), Some("tenant-[masked]"));
        assert_eq!(
            pin.meta.tags.get("contact").map(String::as_str),
            Some("[masked]")
        );
        assert_eq!(pin.response_format, req.response_format);
        assert_eq!(pin.texts.rejected.as_deref(), Some("ask [masked]"));
    }
}
