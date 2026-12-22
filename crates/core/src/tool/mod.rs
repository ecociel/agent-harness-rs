//! Tools the harness can run: their execution spec, the trait a tool
//! implements, the source a run asks for tools on each step, a fixed
//! registry that is one such source, and the recorded outcome of a call.

use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{IdemKey, ResolvedWait, RunId, RunState, Tag, ToolCall, Wait};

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
    /// `meta` is host data, such as where a large result was stored. It is
    /// journaled and never reaches the model.
    Ok {
        content: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        meta: Option<Value>,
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
    /// The call started and no result was recorded, because its worker died
    /// or the run stopped first.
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
    /// Text from this tool, its content or its error, taints the run. Old specs
    /// stay clean.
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
    #[error("{0}")]
    Failed(String),
    /// [`Tool::call`] returns this when the call needs `wait` before it can
    /// finish, such as a sign-in on
    /// `Wait::Connector { id, call: ctx.call.id }`. The run journals
    /// `ToolAwaited` with `tags` and parks, and the wait resolves as a gate's
    /// wait would. A connector resolved `Approved` or `Rerun` gates the call
    /// again and runs it under the key [`ToolCtx::key`] describes, and the
    /// tool finds the wait in [`ToolCtx::resolved`]. `Rejected` or `Expired`
    /// settles the call as denied, and the run goes on. A wait for a child
    /// that has already completed settles the call and does not park. Use a
    /// new id each time, such as one made from the key and the number of
    /// resolved waits, so a late signal meant for an earlier wait cannot
    /// resolve this one.
    #[error("waiting on {}", .wait.id().as_str())]
    Await { wait: Wait, tags: Vec<Tag> },
}

/// Boxed future a [`Tool`] or a [`ToolSource`] returns.
pub type ToolFuture<'a, T = Result<ToolOutput, ToolError>> =
    Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// What a tool returns. The model reads `content`. `meta` is journaled on
/// [`ToolOutcome::Ok`] and never reaches the model.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolOutput {
    pub content: String,
    pub meta: Option<Value>,
}

impl From<String> for ToolOutput {
    fn from(content: String) -> Self {
        Self {
            content,
            meta: None,
        }
    }
}

impl From<&str> for ToolOutput {
    fn from(content: &str) -> Self {
        content.to_owned().into()
    }
}

impl From<ToolOutput> for ToolOutcome {
    fn from(output: ToolOutput) -> Self {
        ToolOutcome::Ok {
            content: output.content,
            meta: output.meta,
        }
    }
}

/// What a tool sees of the call it runs. Every field comes from the journal,
/// so a rerun after a crash sees the same.
#[derive(Clone, Copy, Debug)]
pub struct ToolCtx<'a> {
    pub run: &'a RunId,
    /// The call it runs: the model's, with the arguments of the gate ruling
    /// it runs under, redacted as journaled.
    pub call: &'a ToolCall,
    /// The idempotency key on `ToolStarted`. A call that a crash cut off keeps
    /// it for every rerun, unless a new gate ruling changes the arguments. Any
    /// other rerun after a wait the tool asked for, and a rerun of an
    /// [`Effect::Once`] call whose outcome was unknown, gets a new one.
    pub key: &'a IdemKey,
    /// The tags of the gate ruling the call runs under, or of the approval
    /// its tool asked for.
    pub tags: &'a [Tag],
    /// The waits that held this call, in the order they resolved, each with
    /// its signal, such as the approval that let it run or the sign-in it
    /// asked for on an earlier run. Empty when no wait held it.
    pub resolved: &'a [ResolvedWait],
}

/// A runnable tool. The future is boxed so a source can hand out tools of
/// different types.
pub trait Tool: Send + Sync {
    fn spec(&self) -> &ToolSpec;
    /// `args` are the revealed arguments. `ctx.call.arguments` are the
    /// journaled ones, which a wrapper may log.
    fn call<'a>(&'a self, ctx: ToolCtx<'a>, args: &'a Value) -> ToolFuture<'a>;
}

/// Where a run gets its tools. The runner asks for the specs to advertise
/// before every model call and resolves each call by name before it gates
/// and before it runs, so the tools may change while the run goes on.
/// Replay and the request rebuild read the journal and ask the source
/// nothing.
pub trait ToolSource: Send + Sync {
    /// The tools the next model call advertises. An error stops the run
    /// `Failed`, with the error as its detail.
    fn specs<'a>(&'a self, state: &'a RunState)
    -> ToolFuture<'a, Result<Vec<ToolSpec>, ToolError>>;

    /// The tool that runs a call named `name`, whether or not this step
    /// advertised it. `None` denies the call. An error stops the run
    /// `Failed`, with the error as its detail.
    fn resolve<'a>(
        &'a self,
        state: &'a RunState,
        name: &'a str,
    ) -> ToolFuture<'a, Result<Option<Arc<dyn Tool>>, ToolError>>;
}

/// A fixed set of tools by name, advertised in registration order.
#[derive(Default)]
pub struct ToolRegistry {
    tools: Vec<Arc<dyn Tool>>,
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
        self.tools.push(tool.into());
        Ok(())
    }

    pub fn get(&self, name: &str) -> Option<&Arc<dyn Tool>> {
        self.tools.iter().find(|t| t.spec().name == name)
    }
}

impl ToolSource for ToolRegistry {
    fn specs<'a>(&'a self, _: &'a RunState) -> ToolFuture<'a, Result<Vec<ToolSpec>, ToolError>> {
        Box::pin(std::future::ready(Ok(self
            .tools
            .iter()
            .map(|t| t.spec().clone())
            .collect())))
    }

    fn resolve<'a>(
        &'a self,
        _: &'a RunState,
        name: &'a str,
    ) -> ToolFuture<'a, Result<Option<Arc<dyn Tool>>, ToolError>> {
        Box::pin(std::future::ready(Ok(self.get(name).cloned())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::task::{Context, Poll, Waker};

    use crate::CallId;

    struct Echo(ToolSpec);

    impl Tool for Echo {
        fn spec(&self) -> &ToolSpec {
            &self.0
        }

        fn call<'a>(&'a self, ctx: ToolCtx<'a>, args: &'a Value) -> ToolFuture<'a> {
            Box::pin(async move {
                match args["fail"].as_str() {
                    Some(msg) => Err(ToolError::Failed(msg.into())),
                    None => Ok(format!("{} {}: {args}", self.0.name, ctx.call.id).into()),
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

    fn names(reg: &ToolRegistry) -> Vec<String> {
        let state = RunState::new(RunId::new("r"));
        let specs = ready(ToolSource::specs(reg, &state)).unwrap();
        specs.into_iter().map(|s| s.name).collect()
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

        assert_eq!(names(&reg), ["search"]);
    }

    #[test]
    fn registry_resolves_by_name_and_advertises_in_registration_order() {
        let mut reg = ToolRegistry::new();
        for name in ["write", "read", "list"] {
            reg.add(echo(name)).unwrap();
        }
        assert_eq!(names(&reg), ["write", "read", "list"]);

        let state = RunState::new(RunId::new("r"));
        assert!(ready(reg.resolve(&state, "delete")).unwrap().is_none());
        let read = ready(reg.resolve(&state, "read")).unwrap().unwrap();
        assert_eq!(read.spec().description, "read tool");

        let call = ToolCall {
            id: CallId::new("c"),
            name: "read".into(),
            arguments: json!({}),
            invalid: None,
        };
        let key = IdemKey::new("k");
        let ctx = ToolCtx {
            run: &state.id,
            call: &call,
            key: &key,
            tags: &[],
            resolved: &[],
        };
        assert_eq!(
            ready(read.call(ctx, &json!({"path": "a.txt"}))).unwrap(),
            ToolOutput::from(r#"read c: {"path":"a.txt"}"#)
        );
        let err = ready(read.call(ctx, &json!({"fail": "no such file"}))).unwrap_err();
        assert_eq!(err, ToolError::Failed("no such file".into()));
        assert_eq!(err.to_string(), "no such file");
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
                    meta: None,
                },
                json!({"kind": "ok", "content": "done"}),
            ),
            (
                ToolOutcome::Ok {
                    content: "big".into(),
                    meta: Some(json!({"path": "/spill/1", "size": 90000})),
                },
                json!({"kind": "ok", "content": "big", "meta": {"path": "/spill/1", "size": 90000}}),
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
