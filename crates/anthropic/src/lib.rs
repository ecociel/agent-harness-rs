//! Anthropic Messages API: pure JSON mapping and a thin [`ecociel_agent_core::ModelProvider`]
//! over [`Transport`].

#![forbid(unsafe_code)]

mod client;
mod request;
mod response;

pub use client::{Anthropic, RawReply, Transport};
pub use request::build_body;
pub use response::{classify, parse_response};

#[cfg(test)]
mod tests {
    use super::*;
    use ecociel_agent_core::{
        CallId, ErrorClass, FinishReason, Message, ModelContext, ModelProvider, Part, PartKind,
        Request, ResponseFormat, Role, ToolCall, ToolSpec, Usage,
    };
    use serde_json::{Value, json};
    use std::task::{Context, Poll, Waker};
    use std::time::Duration;

    fn ready<T>(fut: impl std::future::Future<Output = T>) -> T {
        let fut = std::pin::pin!(fut);
        let Poll::Ready(v) = fut.poll(&mut Context::from_waker(Waker::noop())) else {
            panic!("want a ready future");
        };
        v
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
        }
    }

    fn req(messages: Vec<Message>, max_tokens: u32) -> Request {
        Request {
            model: "claude-sonnet-4-5".into(),
            messages,
            tools: Vec::new(),
            max_tokens: Some(max_tokens),
            temperature: None,
            response_format: None,
        }
    }

    #[test]
    fn messages_request_shape() {
        let mut body = req(
            vec![msg(Role::System, "be brief"), msg(Role::User, "hi")],
            128,
        );
        body.tools = vec![ToolSpec {
            name: "search".into(),
            description: "web".into(),
            parameters: Some(json!({"type": "object"})),
        }];
        body.temperature = Some(0.2);
        assert_eq!(
            build_body(&body),
            serde_json::from_str::<Value>(include_str!("fixtures/request_basic.json")).unwrap()
        );
    }

    #[test]
    fn tool_use_and_tool_result_round_trip_through_wire() {
        let mut assistant = msg(Role::Assistant, "");
        assistant.tool_calls = vec![ToolCall {
            id: CallId::new("toolu_1"),
            name: "search".into(),
            arguments: json!({"q": "rust"}),
            invalid: None,
        }];
        let mut tool = msg(Role::Tool, "found");
        tool.tool_call_id = Some(CallId::new("toolu_1"));
        tool.name = Some("search".into());
        assert_eq!(
            build_body(&req(vec![msg(Role::User, "q"), assistant, tool], 64)),
            serde_json::from_str::<Value>(include_str!("fixtures/request_tools.json")).unwrap()
        );
        let reply = parse_response(
            &serde_json::from_str(include_str!("fixtures/response_tool_use.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            (
                reply.finish,
                reply.tool_calls[0].id.as_str(),
                &reply.tool_calls[0].arguments
            ),
            (FinishReason::ToolCalls, "toolu_1", &json!({"q": "rust"}))
        );
    }

    #[test]
    fn image_and_document_blocks() {
        let mut user = msg(Role::User, "look");
        user.parts = vec![
            Part {
                kind: PartKind::Image,
                media_type: "image/png".into(),
                name: None,
                reference: Some("https://ex/a.png".into()),
                text: None,
                bytes: Vec::new(),
            },
            Part {
                kind: PartKind::Document,
                media_type: "application/pdf".into(),
                name: Some("doc.pdf".into()),
                reference: Some("https://ex/a.pdf".into()),
                text: None,
                bytes: Vec::new(),
            },
        ];
        assert_eq!(
            build_body(&req(vec![user], 32)),
            serde_json::from_str::<Value>(include_str!("fixtures/request_media.json")).unwrap()
        );
    }

    #[test]
    fn stop_reason_and_usage_with_cache_tokens() {
        let reply = parse_response(
            &serde_json::from_str(include_str!("fixtures/response_text.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            (reply.finish, reply.text.as_str(), reply.usage),
            (
                FinishReason::Stop,
                "hello",
                Usage {
                    input: 10,
                    output: 4,
                    cached: 7,
                    reasoning: 0
                }
            )
        );
        assert_eq!(
            parse_response(
                &serde_json::from_str(include_str!("fixtures/response_length.json")).unwrap()
            )
            .unwrap()
            .finish,
            FinishReason::Length
        );
    }

    #[test]
    fn every_stop_reason_maps_to_a_finish() {
        let call = json!({"type": "tool_use", "id": "toolu_1", "name": "grep", "input": {}});
        for (stop, content, finish) in [
            ("end_turn", json!([]), FinishReason::Stop),
            ("stop_sequence", json!([]), FinishReason::Stop),
            ("tool_use", json!([call]), FinishReason::ToolCalls),
            ("max_tokens", json!([]), FinishReason::Length),
            ("max_tokens", json!([call]), FinishReason::Length),
            (
                "model_context_window_exceeded",
                json!([]),
                FinishReason::Length,
            ),
            ("refusal", json!([]), FinishReason::Refusal),
        ] {
            let body = json!({"stop_reason": stop, "content": content});
            assert_eq!(parse_response(&body).unwrap().finish, finish, "{stop}");
        }
    }

    #[test]
    fn error_classes() {
        let long = json!({"error":{"message":"prompt is too long: 200000 tokens"}});
        for (status, body, class) in [
            (429, json!({}), ErrorClass::RateLimit),
            (
                529,
                json!({"error":{"message":"overload"}}),
                ErrorClass::Transient,
            ),
            (500, json!({}), ErrorClass::Transient),
            (400, long, ErrorClass::ContextLength),
            (401, json!({}), ErrorClass::Auth),
            (403, json!({}), ErrorClass::Auth),
            (
                400,
                json!({"error":{"message":"invalid tool"}}),
                ErrorClass::Invalid,
            ),
        ] {
            assert_eq!(classify(status, None, &body).class, class);
        }
        assert_eq!(
            classify(429, Some(Duration::from_secs(2)), &json!({})).retry_after,
            Some(Duration::from_secs(2))
        );
    }

    struct Fixed(Value);
    impl Transport for Fixed {
        fn post_messages(
            &self,
            key: &str,
            _: Value,
        ) -> impl std::future::Future<Output = Result<RawReply, ecociel_agent_core::ModelError>> + Send
        {
            assert_eq!(key, "sk-test");
            std::future::ready(Ok(RawReply {
                status: 200,
                retry_after: None,
                body: self.0.clone(),
            }))
        }
    }

    #[test]
    fn provider_uses_transport_without_logging_the_key() {
        let body = serde_json::from_str(include_str!("fixtures/response_text.json")).unwrap();
        let reply = ready(Anthropic::new("sk-test", Fixed(body)).complete(
            &ModelContext::default(),
            req(vec![msg(Role::User, "hi")], 16),
        ))
        .unwrap();
        assert_eq!(reply.text, "hello");
    }

    #[test]
    fn response_format_serializes_output_config() {
        let mut request = req(vec![msg(Role::User, "hi")], 64);
        assert!(build_body(&request).get("output_config").is_none());

        let schema = json!({
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": false
        });
        request.response_format = Some(ResponseFormat {
            name: "result".into(),
            schema: schema.clone(),
        });
        let body = build_body(&request);
        assert_eq!(
            body["output_config"],
            json!({
                "format": {
                    "type": "json_schema",
                    "schema": schema,
                }
            })
        );
    }
}
