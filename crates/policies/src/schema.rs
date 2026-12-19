//! Structural JSON Schema validation for tool arguments and model outputs.

use ecociel_agent_core::tool::ToolSpec;
use ecociel_agent_core::{Gate, HookFuture, Hooks, RunState, ToolCall, Verdict, hook_ready};
use serde_json::Value;

/// Validates `value` against a structural JSON Schema `schema`.
///
/// Supports `type` (single string or array of type strings), `enum`,
/// `required`, `properties`, `additionalProperties` (`false` or subschema),
/// and `items`.
pub fn validate_json(schema: &Value, value: &Value) -> Result<(), String> {
    validate_at(schema, value, "$")
}

fn validate_at(schema: &Value, value: &Value, path: &str) -> Result<(), String> {
    let obj = match schema {
        Value::Bool(true) => return Ok(()),
        Value::Bool(false) => return Err(format!("value disallowed at {path}")),
        Value::Object(obj) => obj,
        _ => return Ok(()),
    };

    if let Some(expected) = obj.get("type") {
        check_type(expected, value, path)?;
    }

    if let Some(Value::Array(allowed)) = obj.get("enum")
        && !allowed.contains(value)
    {
        return Err(format!("value not in enum at {path}"));
    }

    if let Value::Object(map) = value {
        if let Some(Value::Array(required)) = obj.get("required") {
            for key in required.iter().filter_map(Value::as_str) {
                if !map.contains_key(key) {
                    return Err(format!("missing required field '{key}' at {path}"));
                }
            }
        }

        let properties = obj.get("properties").and_then(Value::as_object);
        if let Some(properties) = properties {
            for (key, prop_schema) in properties {
                if let Some(prop_value) = map.get(key) {
                    validate_at(prop_schema, prop_value, &format!("{path}.{key}"))?;
                }
            }
        }

        if let Some(additional) = obj.get("additionalProperties") {
            match additional {
                Value::Bool(false) => {
                    for key in map.keys() {
                        if properties.is_none_or(|props| !props.contains_key(key)) {
                            return Err(format!("unexpected field '{key}' at {path}"));
                        }
                    }
                }
                Value::Object(_) => {
                    for (key, prop_value) in map {
                        if properties.is_none_or(|props| !props.contains_key(key)) {
                            validate_at(additional, prop_value, &format!("{path}.{key}"))?;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    if let Value::Array(elements) = value
        && let Some(item_schema) = obj.get("items")
        && (item_schema.is_object() || item_schema.is_boolean())
    {
        for (index, element) in elements.iter().enumerate() {
            validate_at(item_schema, element, &format!("{path}[{index}]"))?;
        }
    }

    Ok(())
}

fn check_type(expected: &Value, value: &Value, path: &str) -> Result<(), String> {
    match expected {
        Value::String(ty) => {
            if matches_type(ty, value) {
                Ok(())
            } else {
                Err(format!(
                    "expected {ty} at {path}, got {}",
                    value_type(value)
                ))
            }
        }
        Value::Array(types) => {
            let names: Vec<&str> = types.iter().filter_map(Value::as_str).collect();
            if names.iter().any(|ty| matches_type(ty, value)) {
                Ok(())
            } else {
                let want = if names.is_empty() {
                    "none".to_owned()
                } else {
                    names.join("|")
                };
                Err(format!(
                    "expected {want} at {path}, got {}",
                    value_type(value)
                ))
            }
        }
        _ => Ok(()),
    }
}

fn matches_type(ty: &str, value: &Value) -> bool {
    match ty {
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "integer" => matches!(value, Value::Number(n) if n.is_i64() || n.is_u64()),
        "number" => value.is_number(),
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        _ => false,
    }
}

fn value_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// Validates tool call arguments against the tool's JSON Schema parameters.
#[derive(Clone, Copy, Debug, Default)]
pub struct ValidateToolArgs;

impl Hooks for ValidateToolArgs {
    fn before_tool<'a>(
        &'a self,
        _state: &'a RunState,
        call: &'a ToolCall,
        spec: Option<&'a ToolSpec>,
    ) -> HookFuture<'a, Option<Gate>> {
        let Some(schema) = spec.and_then(|s| s.parameters.as_ref()) else {
            return hook_ready(None);
        };
        match validate_json(schema, &call.arguments) {
            Ok(()) => hook_ready(None),
            Err(err) => hook_ready(Some(
                Gate::deny(format!("invalid arguments for {}: {err}", call.name))
                    .with_tag("policy", "tool_schema"),
            )),
        }
    }
}

/// Validates final model output against `Pin.response_format`.
#[derive(Clone, Copy, Debug, Default)]
pub struct ValidateOutputSchema;

impl Hooks for ValidateOutputSchema {
    fn check_output<'a>(
        &'a self,
        state: &'a RunState,
        output: &'a str,
    ) -> HookFuture<'a, Option<Verdict>> {
        let Some(fmt) = state
            .pin
            .as_ref()
            .and_then(|pin| pin.response_format.as_ref())
        else {
            return hook_ready(None);
        };
        let value = match serde_json::from_str::<Value>(output) {
            Ok(value) => value,
            Err(err) => {
                return hook_ready(Some(Verdict::Revise {
                    output: format!("output must match schema '{}': {err}", fmt.name),
                }));
            }
        };
        match validate_json(&fmt.schema, &value) {
            Ok(()) => hook_ready(None),
            Err(err) => hook_ready(Some(Verdict::Revise {
                output: format!("output must match schema '{}': {err}", fmt.name),
            })),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::future::Future;
    use std::task::{Context, Poll, Waker};

    use ecociel_agent_core::{CallId, Effect, Pin, ResponseFormat, RevealPaths, Risk, RunId};
    use serde_json::json;

    use super::*;

    fn ready<F: Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let mut cx = Context::from_waker(Waker::noop());
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(value) => value,
            Poll::Pending => panic!("hook future stayed pending"),
        }
    }

    fn spec_with(parameters: Option<Value>) -> ToolSpec {
        ToolSpec {
            name: "transfer".into(),
            description: "move funds".into(),
            parameters,
            risk: Risk::Write,
            effect: Effect::Once,
            reveal: RevealPaths::default(),
            untrusted: false,
        }
    }

    fn state_with_format(format: Option<ResponseFormat>) -> RunState {
        let mut state = RunState::new(RunId::new("r1"));
        state.pin = Some(Pin {
            schema: 1,
            instructions: String::new(),
            model: "demo".into(),
            max_turns: 4,
            max_repairs: 2,
            max_tokens: None,
            budget_tokens: None,
            temperature: None,
            tools: BTreeMap::new(),
            max_child_depth: None,
            max_children: None,
            max_repeat_calls: None,
            max_model_attempts: None,
            fallback_models: Vec::new(),
            compact_tokens: None,
            meta: Default::default(),
            response_format: format,
        });
        state
    }

    #[test]
    fn type_keyword_validates_all_primitives_and_unions() {
        assert_eq!(
            validate_json(&json!({"type": "object"}), &json!({})),
            Ok(())
        );
        assert_eq!(validate_json(&json!({"type": "array"}), &json!([])), Ok(()));
        assert_eq!(
            validate_json(&json!({"type": "string"}), &json!("ok")),
            Ok(())
        );
        assert_eq!(
            validate_json(&json!({"type": "boolean"}), &json!(true)),
            Ok(())
        );
        assert_eq!(
            validate_json(&json!({"type": "null"}), &json!(null)),
            Ok(())
        );
        assert_eq!(
            validate_json(&json!({"type": ["string", "null"]}), &json!("hi")),
            Ok(())
        );
        assert_eq!(
            validate_json(&json!({"type": ["string", "null"]}), &json!(null)),
            Ok(())
        );
        assert_eq!(
            validate_json(&json!({"type": ["string", "null"]}), &json!(42)),
            Err("expected string|null at $, got integer".into())
        );
        assert_eq!(
            validate_json(&json!({"type": "string"}), &json!(false)),
            Err("expected string at $, got boolean".into())
        );
    }

    #[test]
    fn integer_and_number_distinguish_floats_from_integers() {
        assert_eq!(
            validate_json(&json!({"type": "integer"}), &json!(0)),
            Ok(())
        );
        assert_eq!(
            validate_json(&json!({"type": "integer"}), &json!(-7)),
            Ok(())
        );
        assert_eq!(
            validate_json(&json!({"type": "integer"}), &json!(1.5)),
            Err("expected integer at $, got number".into())
        );
        assert_eq!(
            validate_json(&json!({"type": "integer"}), &json!("5")),
            Err("expected integer at $, got string".into())
        );
        assert_eq!(validate_json(&json!({"type": "number"}), &json!(5)), Ok(()));
        assert_eq!(
            validate_json(&json!({"type": "number"}), &json!(1.5)),
            Ok(())
        );
        assert_eq!(
            validate_json(&json!({"type": "number"}), &json!("1.5")),
            Err("expected number at $, got string".into())
        );
    }

    #[test]
    fn enum_accepts_listed_values_and_rejects_others() {
        let schema = json!({"enum": ["read", "write", 1, null]});
        assert_eq!(validate_json(&schema, &json!("read")), Ok(()));
        assert_eq!(validate_json(&schema, &json!(1)), Ok(()));
        assert_eq!(validate_json(&schema, &json!(null)), Ok(()));
        assert_eq!(
            validate_json(&schema, &json!("delete")),
            Err("value not in enum at $".into())
        );
    }

    #[test]
    fn required_and_nested_properties_report_paths() {
        let schema = json!({
            "type": "object",
            "required": ["amount", "meta"],
            "properties": {
                "amount": {"type": "integer"},
                "meta": {
                    "type": "object",
                    "required": ["count"],
                    "properties": {
                        "count": {"type": "integer"}
                    }
                }
            }
        });
        assert_eq!(
            validate_json(&schema, &json!({"meta": {"count": 1}})),
            Err("missing required field 'amount' at $".into())
        );
        assert_eq!(
            validate_json(&schema, &json!({"amount": 10, "meta": {}})),
            Err("missing required field 'count' at $.meta".into())
        );
        assert_eq!(
            validate_json(&schema, &json!({"amount": 10, "meta": {"count": "two"}})),
            Err("expected integer at $.meta.count, got string".into())
        );
        assert_eq!(
            validate_json(&schema, &json!({"amount": 10, "meta": {"count": 2}})),
            Ok(())
        );
    }

    #[test]
    fn additional_properties_handles_false_and_subschema() {
        let closed = json!({
            "type": "object",
            "properties": {"id": {"type": "string"}},
            "additionalProperties": false
        });
        assert_eq!(validate_json(&closed, &json!({"id": "a"})), Ok(()));
        assert_eq!(
            validate_json(&closed, &json!({"id": "a", "extra": 1})),
            Err("unexpected field 'extra' at $".into())
        );

        let typed_extra = json!({
            "type": "object",
            "properties": {"id": {"type": "integer"}},
            "additionalProperties": {"type": "string"}
        });
        assert_eq!(
            validate_json(&typed_extra, &json!({"id": 1, "note": "ok"})),
            Ok(())
        );
        assert_eq!(
            validate_json(&typed_extra, &json!({"id": 1, "note": 99})),
            Err("expected string at $.note, got integer".into())
        );
    }

    #[test]
    fn items_validates_every_array_element_with_index_path() {
        let schema = json!({
            "type": "object",
            "properties": {
                "tags": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["key"],
                        "properties": {"key": {"type": "string"}}
                    }
                }
            }
        });
        assert_eq!(
            validate_json(&schema, &json!({"tags": [{"key": "a"}, {"key": "b"}]})),
            Ok(())
        );
        assert_eq!(
            validate_json(&schema, &json!({"tags": [{"key": "a"}, {}]})),
            Err("missing required field 'key' at $.tags[1]".into())
        );
        assert_eq!(
            validate_json(&schema, &json!({"tags": [{"key": 7}]})),
            Err("expected string at $.tags[0].key, got integer".into())
        );
    }

    #[test]
    fn validate_tool_args_denies_invalid_arguments_with_policy_tag() {
        let state = RunState::new(RunId::new("r1"));
        let schema = json!({
            "type": "object",
            "required": ["amount"],
            "properties": {"amount": {"type": "integer"}}
        });
        let spec = spec_with(Some(schema));

        let bad = ToolCall {
            id: CallId::new("c1"),
            name: "transfer".into(),
            arguments: json!({"amount": "ten"}),
        };
        assert_eq!(
            ready(ValidateToolArgs.before_tool(&state, &bad, Some(&spec))),
            Some(
                Gate::deny(
                    "invalid arguments for transfer: expected integer at $.amount, got string"
                )
                .with_tag("policy", "tool_schema")
            )
        );

        let good = ToolCall {
            id: CallId::new("c2"),
            name: "transfer".into(),
            arguments: json!({"amount": 10}),
        };
        assert_eq!(
            ready(ValidateToolArgs.before_tool(&state, &good, Some(&spec))),
            None
        );

        let unschemed = spec_with(None);
        assert_eq!(
            ready(ValidateToolArgs.before_tool(&state, &bad, Some(&unschemed))),
            None
        );
        assert_eq!(
            ready(ValidateToolArgs.before_tool(&state, &bad, None)),
            None
        );
    }

    #[test]
    fn validate_output_schema_revises_invalid_json_and_schema_mismatches() {
        let format = ResponseFormat {
            name: "receipt".into(),
            schema: json!({
                "type": "object",
                "required": ["ok"],
                "properties": {"ok": {"type": "boolean"}},
                "additionalProperties": false
            }),
        };
        let state = state_with_format(Some(format));

        let non_json = ready(ValidateOutputSchema.check_output(&state, "not json"));
        assert!(matches!(
            non_json,
            Some(Verdict::Revise { ref output }) if output.starts_with("output must match schema 'receipt': ")
        ));

        let wrong_shape = ready(ValidateOutputSchema.check_output(&state, r#"{"ok":"yes"}"#));
        assert_eq!(
            wrong_shape,
            Some(Verdict::Revise {
                output: "output must match schema 'receipt': expected boolean at $.ok, got string"
                    .into(),
            })
        );

        assert_eq!(
            ready(ValidateOutputSchema.check_output(&state, r#"{"ok":true}"#)),
            None
        );

        let no_format = state_with_format(None);
        assert_eq!(
            ready(ValidateOutputSchema.check_output(&no_format, "plain text")),
            None
        );
    }
}
