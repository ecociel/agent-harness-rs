//! Middleware around a model or a tool. `before` sees redacted input.
//! [`ToolObserve::after`] sees the leaf's raw result. Wrappers never append.

use std::future::Future;
use std::pin::Pin;

use serde_json::Value;

use crate::model::{ModelError, ModelProvider, Request, Response};
use crate::tool::{Tool, ToolError, ToolSpec};
use crate::{CallId, IdemKey};

/// Observes a model call. Defaults do nothing.
///
/// Both methods are async, so an observer can export without blocking the
/// executor. The wrapped call waits for each one.
pub trait ModelObserve: Send + Sync {
    fn before(&self, _req: &mut Request) -> impl Future<Output = ()> + Send {
        std::future::ready(())
    }
    fn after(&self, _result: &Result<Response, ModelError>) -> impl Future<Output = ()> + Send {
        std::future::ready(())
    }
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
    fn before(&self, _redacted: &Value) -> impl Future<Output = ()> + Send {
        std::future::ready(())
    }
    fn after(&self, _result: &Result<String, ToolError>) -> impl Future<Output = ()> + Send {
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
    async fn complete(&self, mut req: Request) -> Result<Response, ModelError> {
        self.observe.before(&mut req).await;
        let result = self.inner.complete(req).await;
        self.observe.after(&result).await;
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
        self.inner.call(call, key, args)
    }

    fn execute<'a>(
        &'a self,
        call: &'a CallId,
        key: &'a IdemKey,
        redacted: &'a Value,
        revealed: &'a Value,
    ) -> Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send + 'a>> {
        Box::pin(async move {
            self.observe.before(redacted).await;
            let result = self.inner.execute(call, key, redacted, revealed).await;
            self.observe.after(&result).await;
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

    struct Log(Mutex<Vec<&'static str>>);

    impl Log {
        fn push(&self, entry: &'static str) {
            self.0.lock().unwrap().push(entry);
        }
    }

    struct Model<'a>(&'a Log);

    impl ModelProvider for Model<'_> {
        fn complete(
            &self,
            req: Request,
        ) -> impl Future<Output = Result<Response, ModelError>> + Send {
            self.0.push("complete");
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
        async fn before(&self, req: &mut Request) {
            yield_once().await;
            req.model = "seen".into();
            self.0.push("before");
        }

        async fn after(&self, _: &Result<Response, ModelError>) {
            yield_once().await;
            self.0.push("after");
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
        let reply = block(wrapped.complete(req)).unwrap();
        assert_eq!(reply.text, "seen");
        assert_eq!(*log.0.lock().unwrap(), ["before", "complete", "after"]);
    }
}
