//! Middleware around a model or a tool. `before` sees redacted input.
//! [`ToolObserve::after`] sees the leaf's raw result. Wrappers never append.

use std::future::Future;
use std::pin::Pin;

use serde_json::Value;

use crate::model::{ModelError, ModelProvider, Request, Response};
use crate::tool::{Tool, ToolError, ToolSpec};
use crate::{CallId, IdemKey};

/// Observes a model call. Defaults do nothing.
pub trait ModelObserve: Send + Sync {
    fn before(&self, _req: &mut Request) {}
    fn after(&self, _result: &Result<Response, ModelError>) {}
}

/// Observes a tool call. Defaults do nothing.
///
/// `before` receives the journaled, redacted arguments. `after` receives the
/// leaf's raw result, before the runner redacts it for the journal. The
/// observer is trusted host code, with the same trust as the tool. It must
/// not log or export that content. Metrics use the outcome's kind and length.
pub trait ToolObserve: Send + Sync {
    fn before(&self, _redacted: &Value) {}
    fn after(&self, _result: &Result<String, ToolError>) {}
}

/// Runs an observer around an inner model provider.
pub struct WrapModel<M, O> {
    inner: M,
    observe: O,
}

impl<M, O> WrapModel<M, O> {
    pub fn new(inner: M, observe: O) -> Self {
        Self { inner, observe }
    }

    pub fn inner(&self) -> &M {
        &self.inner
    }
}

impl<M, O> ModelProvider for WrapModel<M, O>
where
    M: ModelProvider,
    O: ModelObserve,
{
    fn complete(
        &self,
        mut req: Request,
    ) -> impl Future<Output = Result<Response, ModelError>> + Send {
        self.observe.before(&mut req);
        async {
            let result = self.inner.complete(req).await;
            self.observe.after(&result);
            result
        }
    }
}

/// Runs an observer around an inner tool.
pub struct WrapTool<T, O> {
    inner: T,
    observe: O,
}

impl<T, O> WrapTool<T, O> {
    pub fn new(inner: T, observe: O) -> Self {
        Self { inner, observe }
    }
}

impl<T, O> Tool for WrapTool<T, O>
where
    T: Tool,
    O: ToolObserve,
{
    fn spec(&self) -> &ToolSpec {
        self.inner.spec()
    }

    fn call<'a>(
        &'a self,
        call: &'a CallId,
        key: &'a IdemKey,
        args: &'a Value,
    ) -> Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send + 'a>> {
        self.inner.call(call, key, args)
    }

    fn execute<'a>(
        &'a self,
        call: &'a CallId,
        key: &'a IdemKey,
        redacted: &'a Value,
        revealed: &'a Value,
    ) -> Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send + 'a>> {
        self.observe.before(redacted);
        Box::pin(async move {
            let result = self.inner.execute(call, key, redacted, revealed).await;
            self.observe.after(&result);
            result
        })
    }
}
