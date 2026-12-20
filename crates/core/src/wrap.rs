//! Middleware around a model or a tool. `before` sees redacted input.
//! [`ToolObserve::after`] sees the leaf's raw result. Wrappers never append.

use std::future::Future;
use std::pin::Pin;

use serde_json::Value;

use crate::model::{ModelContext, ModelError, ModelProvider, Request, Response};
use crate::tool::{Tool, ToolError, ToolSpec};
use crate::{CallId, IdemKey};

/// Observes a model call. Defaults do nothing.
///
/// Both methods are async, so an observer can export without blocking the
/// executor. The wrapped call waits for each one.
pub trait ModelObserve: Send + Sync {
    fn before(&self, _ctx: &ModelContext, _req: &Request) -> impl Future<Output = ()> + Send {
        std::future::ready(())
    }
    fn after(
        &self,
        _ctx: &ModelContext,
        _result: &Result<Response, ModelError>,
    ) -> impl Future<Output = ()> + Send {
        std::future::ready(())
    }
}

/// Identifying metadata for one observed tool invocation.
#[derive(Clone, Copy, Debug)]
pub struct ToolCallMeta<'a> {
    pub name: &'a str,
    pub call: &'a CallId,
    pub key: &'a IdemKey,
}

/// Observes a tool call. Defaults do nothing.
///
/// `before` receives the journaled, redacted arguments. `after` receives the
/// leaf's raw result, before the runner redacts it for the journal. The
/// observer is trusted host code, with the same trust as the tool. It must
/// not log or export that content. Metrics use the outcome's kind and length.
///
/// Both methods are async, like [`ModelObserve`].
pub trait ToolObserve: Send + Sync {
    fn before(
        &self,
        _meta: ToolCallMeta<'_>,
        _redacted: &Value,
    ) -> impl Future<Output = ()> + Send {
        std::future::ready(())
    }
    fn after(
        &self,
        _meta: ToolCallMeta<'_>,
        _result: &Result<String, ToolError>,
    ) -> impl Future<Output = ()> + Send {
        std::future::ready(())
    }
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
    async fn complete(&self, ctx: &ModelContext, req: Request) -> Result<Response, ModelError> {
        self.observe.before(ctx, &req).await;
        let result = self.inner.complete(ctx, req).await;
        self.observe.after(ctx, &result).await;
        result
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
        Box::pin(async move {
            let meta = ToolCallMeta {
                name: &self.inner.spec().name,
                call,
                key,
            };
            self.observe.before(meta, args).await;
            let result = self.inner.call(call, key, args).await;
            self.observe.after(meta, &result).await;
            result
        })
    }

    fn execute<'a>(
        &'a self,
        call: &'a CallId,
        key: &'a IdemKey,
        redacted: &'a Value,
        revealed: &'a Value,
    ) -> Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send + 'a>> {
        Box::pin(async move {
            let meta = ToolCallMeta {
                name: &self.inner.spec().name,
                call,
                key,
            };
            self.observe.before(meta, redacted).await;
            let result = self.inner.execute(call, key, redacted, revealed).await;
            self.observe.after(meta, &result).await;
            result
        })
    }
}

#[cfg(test)]
mod tests {
    use std::future::poll_fn;
    use std::sync::Mutex;
    use std::task::Poll;

    use super::*;
    use crate::model::{FinishReason, Usage};
    use crate::{RunId, RunMeta};

    /// Polls with a no-op waker until ready. Test futures wake themselves.
    fn block<F: Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        for _ in 0..100 {
            if let Poll::Ready(value) = fut.as_mut().poll(&mut cx) {
                return value;
            }
        }
        panic!("wrapped future stayed pending");
    }

    async fn yield_once() {
        let mut yielded = false;
        poll_fn(|cx| {
            if yielded {
                Poll::Ready(())
            } else {
                yielded = true;
                cx.waker().wake_by_ref();
                Poll::Pending
            }
        })
        .await;
    }

    struct Log(Mutex<Vec<String>>);

    impl Log {
        fn push(&self, entry: impl Into<String>) {
            self.0.lock().unwrap().push(entry.into());
        }
    }

    struct Model<'a>(&'a Log);

    impl ModelProvider for Model<'_> {
        fn complete(
            &self,
            ctx: &ModelContext,
            req: Request,
        ) -> impl Future<Output = Result<Response, ModelError>> + Send {
            self.0.push(format!("complete:turn={}", ctx.turn));
            std::future::ready(Ok(Response {
                text: req.model,
                tool_calls: Vec::new(),
                finish: FinishReason::Stop,
                usage: Usage::default(),
                opaque: None,
                source: None,
            }))
        }
    }

    /// Awaits in both methods, as an exporting observer would.
    struct Export<'a>(&'a Log);

    impl ModelObserve for Export<'_> {
        async fn before(&self, ctx: &ModelContext, req: &Request) {
            yield_once().await;
            self.0.push(format!(
                "before:{}:{}",
                ctx.run.as_ref().map(RunId::as_str).unwrap_or("-"),
                req.model
            ));
        }

        async fn after(&self, ctx: &ModelContext, _: &Result<Response, ModelError>) {
            yield_once().await;
            self.0.push(format!("after:attempt={}", ctx.attempt));
        }
    }

    #[test]
    fn an_observer_may_await_around_the_model() {
        let log = Log(Mutex::new(Vec::new()));
        let wrapped = WrapModel::new(Model(&log), Export(&log));
        let req = Request {
            model: "m".into(),
            messages: Vec::new(),
            tools: Vec::new(),
            max_tokens: None,
            temperature: None,
            response_format: None,
        };
        let ctx = ModelContext {
            run: Some(RunId::new("r1")),
            turn: 2,
            attempt: 1,
            meta: RunMeta::default(),
            deltas: Default::default(),
        };
        let reply = block(wrapped.complete(&ctx, req)).unwrap();
        assert_eq!(reply.text, "m");
        assert_eq!(
            *log.0.lock().unwrap(),
            ["before:r1:m", "complete:turn=2", "after:attempt=1"]
        );
    }

    struct Leaf<'a> {
        spec: crate::tool::ToolSpec,
        log: &'a Log,
    }

    impl Tool for Leaf<'_> {
        fn spec(&self) -> &crate::tool::ToolSpec {
            &self.spec
        }

        fn call<'a>(
            &'a self,
            _: &'a CallId,
            _: &'a IdemKey,
            _: &'a Value,
        ) -> Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send + 'a>> {
            self.log.push("leaf");
            Box::pin(std::future::ready(Ok("ok".into())))
        }
    }

    struct ToolLog<'a>(&'a Log);

    impl ToolObserve for ToolLog<'_> {
        async fn before(&self, meta: ToolCallMeta<'_>, _: &Value) {
            self.0.push(format!("before:{}", meta.name));
        }

        async fn after(&self, _: ToolCallMeta<'_>, result: &Result<String, ToolError>) {
            self.0.push(format!("after:{}", result.as_ref().unwrap()));
        }
    }

    #[test]
    fn wrap_tool_call_runs_the_observer() {
        let log = Log(Mutex::new(Vec::new()));
        let leaf = Leaf {
            spec: crate::tool::ToolSpec {
                name: "ping".into(),
                description: "p".into(),
                parameters: None,
                risk: crate::Risk::Read,
                effect: crate::Effect::Read,
                reveal: crate::RevealPaths::default(),
                untrusted: false,
            },
            log: &log,
        };
        let wrapped = WrapTool::new(leaf, ToolLog(&log));
        let call = CallId::new("c1");
        let key = IdemKey::new("k1");
        let args = serde_json::json!({});
        assert_eq!(block(wrapped.call(&call, &key, &args)).unwrap(), "ok");
        assert_eq!(*log.0.lock().unwrap(), ["before:ping", "leaf", "after:ok"]);
    }
}
