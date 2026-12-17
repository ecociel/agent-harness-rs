//! Tools the harness can run: their execution spec, the trait a tool
//! implements, a registry keyed by name, and the recorded outcome of a call.

use std::fmt;
use std::future::Future;
use std::pin::Pin;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{CallId, IdemKey};

/// How much harm a call can do. Ordered so a policy can compare against a
/// threshold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Risk {
    Read,
    Write,
    Dangerous,
}

impl fmt::Display for Risk {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.serialize(f)
    }
}

/// What running a call twice does. Decides whether a call with an unknown
/// outcome may run again under the same idempotency key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Effect {
    Read,
    Idempotent,
    Once,
    Atomic,
}

impl fmt::Display for Effect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.serialize(f)
    }
}

/// The recorded result of one tool call.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ToolOutcome {
    Ok {
        content: String,
    },
    Denied {
        reason: String,
    },
    Cancelled,
    /// Recorded as a proposal for approval and not run.
    Proposed {
        approval: String,
    },
    Failed {
        message: String,
    },
    /// The call started and no result was recorded before a crash.
    Unknown,
}

/// JSON pointers restored from the vault immediately before [`Tool::call`].
///
/// Other argument paths stay as they were journaled.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RevealPaths(Vec<String>);

impl RevealPaths {
    pub fn new(paths: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self(paths.into_iter().map(Into::into).collect())
    }

    pub fn iter(&self) -> impl Iterator<Item = &str> {
        self.0.iter().map(String::as_str)
    }

    fn is_empty(paths: &Self) -> bool {
        paths.0.is_empty()
    }
}

/// How the harness runs a tool. `parameters` is a JSON Schema object.
/// `reveal` is not sent to the model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Value>,
    pub risk: Risk,
    pub effect: Effect,
    #[serde(default, skip_serializing_if = "RevealPaths::is_empty")]
    pub reveal: RevealPaths,
    /// Output from this tool taints the run. Old specs stay clean.
    #[serde(default, skip_serializing_if = "is_false")]
    pub untrusted: bool,
}

fn is_false(value: &bool) -> bool {
    !*value
}

impl ToolSpec {
    /// What the model sees. Providers reject a tool without a schema, so a
    /// missing one becomes an empty object schema.
    pub fn model_spec(&self) -> crate::model::ToolSpec {
        crate::model::ToolSpec {
            name: self.name.clone(),
            description: self.description.clone(),
            parameters: Some(
                self.parameters
                    .clone()
                    .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
            ),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ToolError {
    #[error("empty tool name")]
    EmptyName,
    #[error("duplicate tool name: {0}")]
    Duplicate(String),
    #[error("unknown tool: {0}")]
    Unknown(String),
    #[error("{0}")]
    Failed(String),
}

/// A runnable tool. The future is boxed so the registry can hold tools of
/// different types.
pub trait Tool: Send + Sync {
    fn spec(&self) -> &ToolSpec;
    /// `call` is the model's id. `key` is the idempotency key on `ToolStarted`.
    /// `args` are the revealed arguments.
    fn call<'a>(
        &'a self,
        call: &'a CallId,
        key: &'a IdemKey,
        args: &'a Value,
    ) -> Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send + 'a>>;

    /// `redacted` is the journaled arguments. `revealed` is what [`Tool::call`] runs.
    /// A wrapper reads `redacted` and forwards both. The leaf ignores `redacted`.
    fn execute<'a>(
        &'a self,
        call: &'a CallId,
        key: &'a IdemKey,
        redacted: &'a Value,
        revealed: &'a Value,
    ) -> Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send + 'a>> {
        let _ = redacted;
        self.call(call, key, revealed)
    }
}

/// Tools by name, in registration order.
#[derive(Default)]
pub struct ToolRegistry {
    tools: Vec<Box<dyn Tool>>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, tool: Box<dyn Tool>) -> Result<(), ToolError> {
        let name = &tool.spec().name;
        if name.is_empty() {
            return Err(ToolError::EmptyName);
        }
        if self.get(name).is_some() {
            return Err(ToolError::Duplicate(name.clone()));
        }
        self.tools.push(tool);
        Ok(())
    }

    pub fn get(&self, name: &str) -> Option<&dyn Tool> {
        self.tools
            .iter()
            .find(|t| t.spec().name == name)
            .map(|t| t.as_ref())
    }

    pub fn specs(&self) -> impl Iterator<Item = &ToolSpec> {
        self.tools.iter().map(|t| t.spec())
    }

    pub async fn call(
        &self,
        name: &str,
        call: &CallId,
        key: &IdemKey,
        args: &Value,
    ) -> Result<String, ToolError> {
        self.execute(name, call, key, args, args).await
    }

    /// `redacted` stays as journaled. `revealed` is passed through to the leaf.
    pub async fn execute(
        &self,
        name: &str,
        call: &CallId,
        key: &IdemKey,
        redacted: &Value,
        revealed: &Value,
    ) -> Result<String, ToolError> {
        let tool = self
            .get(name)
            .ok_or_else(|| ToolError::Unknown(name.into()))?;
        tool.execute(call, key, redacted, revealed).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::task::{Context, Poll, Waker};

    use crate::{CallId, IdemKey};

    struct Echo(ToolSpec);

    impl Tool for Echo {
        fn spec(&self) -> &ToolSpec {
            &self.0
        }

        fn call<'a>(
            &'a self,
            _call: &'a CallId,
            _key: &'a IdemKey,
            args: &'a Value,
        ) -> Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send + 'a>> {
            Box::pin(async move {
                match args["fail"].as_str() {
                    Some(msg) => Err(ToolError::Failed(msg.into())),
                    None => Ok(format!("{}: {args}", self.0.name)),
                }
            })
        }
    }

    fn spec(name: &str) -> ToolSpec {
        ToolSpec {
            name: name.into(),
            description: format!("{name} tool"),
            parameters: None,
            risk: Risk::Read,
            effect: Effect::Read,
            reveal: RevealPaths::default(),
            untrusted: false,
        }
    }

    fn echo(name: &str) -> Box<dyn Tool> {
        Box::new(Echo(spec(name)))
    }

    fn ready<T>(fut: impl Future<Output = T>) -> T {
        let fut = std::pin::pin!(fut);
        let Poll::Ready(v) = fut.poll(&mut Context::from_waker(Waker::noop())) else {
            panic!("want a ready future");
        };
        v
    }

    #[test]
    fn registry_rejects_empty_and_duplicate_names() {
        let mut reg = ToolRegistry::new();
        reg.add(echo("search")).unwrap();

        let empty = reg.add(echo("")).unwrap_err();
        assert_eq!(empty, ToolError::EmptyName);
        assert_eq!(empty.to_string(), "empty tool name");

        let dup = reg.add(echo("search")).unwrap_err();
        assert_eq!(dup, ToolError::Duplicate("search".into()));
        assert_eq!(dup.to_string(), "duplicate tool name: search");

        let names: Vec<_> = reg.specs().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["search"]);
    }

    #[test]
    fn registry_dispatches_by_name_in_registration_order() {
        let mut reg = ToolRegistry::new();
        for name in ["write", "read", "list"] {
            reg.add(echo(name)).unwrap();
        }

        let names: Vec<_> = reg.specs().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["write", "read", "list"]);
        assert_eq!(reg.get("read").unwrap().spec().description, "read tool");
        assert!(reg.get("delete").is_none());

        let args = json!({"path": "a.txt"});
        let (call, key) = (CallId::new("c"), IdemKey::new("k"));
        assert_eq!(
            ready(reg.call("read", &call, &key, &args)).unwrap(),
            r#"read: {"path":"a.txt"}"#
        );
        let err =
            ready(reg.call("read", &call, &key, &json!({"fail": "no such file"}))).unwrap_err();
        assert_eq!(err, ToolError::Failed("no such file".into()));
        assert_eq!(err.to_string(), "no such file");
    }

    #[test]
    fn unknown_tool_is_an_error() {
        let err = ready(ToolRegistry::new().call(
            "delete",
            &CallId::new("c"),
            &IdemKey::new("k"),
            &json!({}),
        ))
        .unwrap_err();
        assert_eq!(err, ToolError::Unknown("delete".into()));
        assert_eq!(err.to_string(), "unknown tool: delete");
    }

    #[test]
    fn an_old_tool_spec_is_trusted() {
        let spec: ToolSpec = serde_json::from_value(json!({
            "name": "grep",
            "description": "find",
            "risk": "read",
            "effect": "once"
        }))
        .unwrap();
        assert!(!spec.untrusted);
    }

    #[test]
    fn model_spec_defaults_missing_parameters() {
        let bare = spec("list");
        assert_eq!(
            bare.model_spec(),
            crate::model::ToolSpec {
                name: "list".into(),
                description: "list tool".into(),
                parameters: Some(json!({"type": "object", "properties": {}})),
            }
        );

        let schema = json!({"type": "object", "properties": {"q": {"type": "string"}}});
        let given = ToolSpec {
            parameters: Some(schema.clone()),
            ..spec("search")
        };
        assert_eq!(given.model_spec().parameters, Some(schema));
    }

    #[test]
    fn outcome_round_trips_every_variant() {
        let cases = [
            (
                ToolOutcome::Ok {
                    content: "done".into(),
                },
                json!({"kind": "ok", "content": "done"}),
            ),
            (
                ToolOutcome::Denied {
                    reason: "policy".into(),
                },
                json!({"kind": "denied", "reason": "policy"}),
            ),
            (ToolOutcome::Cancelled, json!({"kind": "cancelled"})),
            (
                ToolOutcome::Proposed {
                    approval: "ap-1".into(),
                },
                json!({"kind": "proposed", "approval": "ap-1"}),
            ),
            (
                ToolOutcome::Failed {
                    message: "boom".into(),
                },
                json!({"kind": "failed", "message": "boom"}),
            ),
            (ToolOutcome::Unknown, json!({"kind": "unknown"})),
        ];
        for (outcome, wire) in cases {
            assert_eq!(serde_json::to_value(&outcome).unwrap(), wire);
            assert_eq!(
                serde_json::from_value::<ToolOutcome>(wire).unwrap(),
                outcome
            );
        }
    }

    #[test]
    fn risk_orders_by_harm_and_uses_wire_names() {
        use Risk::*;
        assert!(Read < Write && Write < Dangerous);
        let all = [Read, Write, Dangerous];
        assert_eq!(
            serde_json::to_value(all).unwrap(),
            json!(["read", "write", "dangerous"])
        );
        assert_eq!(
            serde_json::from_value::<[Risk; 3]>(json!(["read", "write", "dangerous"])).unwrap(),
            all
        );
        assert_eq!(Dangerous.to_string(), "dangerous");
    }

    #[test]
    fn effect_uses_wire_names() {
        use Effect::*;
        let all = [Read, Idempotent, Once, Atomic];
        let wire = json!(["read", "idempotent", "once", "atomic"]);
        assert_eq!(serde_json::to_value(all).unwrap(), wire);
        assert_eq!(serde_json::from_value::<[Effect; 4]>(wire).unwrap(), all);
        assert_eq!(Idempotent.to_string(), "idempotent");
    }
}
