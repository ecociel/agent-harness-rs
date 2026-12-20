//! The provider over a host-supplied HTTP transport.

use std::future::Future;
use std::io;
use std::time::Duration;

use serde_json::Value;

use super::request::build_body;
use super::response::classify;
use super::stream::{read_all, read_stream, read_whole};
use ecociel_agent_core::{ModelContext, ModelError, ModelProvider, Request, Response};

/// The host's HTTP client. It owns the base URL and the credentials, and
/// posts `body` as JSON to `{base}/chat/completions`.
///
/// `ctx` names the run, turn and attempt, so a host can log the request and
/// the bytes its [`Body`] hands back next to the journal. A connection that
/// fails before a status arrives is the host's to classify. Retries belong to
/// the run's recover hook, which journals each attempt.
pub trait Transport: Send + Sync {
    type Body: Body;

    fn post(
        &self,
        ctx: &ModelContext,
        body: Value,
    ) -> impl Future<Output = Result<RawReply<Self::Body>, ModelError>> + Send;
}

/// Status, `Retry-After` and the body still to be read.
pub struct RawReply<B> {
    pub status: u16,
    pub retry_after: Option<Duration>,
    pub body: B,
}

/// A response body, read as its bytes arrive.
pub trait Body: Send {
    /// The next bytes, or `None` at the end. An error means the connection
    /// broke, and the call fails `Transient`.
    fn chunk(&mut self) -> impl Future<Output = io::Result<Option<Vec<u8>>>> + Send;
}

/// Chat completions provider. It streams when `ctx.deltas` has a listener and
/// asks for one JSON reply otherwise.
pub struct OpenAi<T> {
    transport: T,
}

impl<T> OpenAi<T> {
    pub fn new(transport: T) -> Self {
        Self { transport }
    }
}

impl<T: Transport> ModelProvider for OpenAi<T> {
    async fn complete(&self, ctx: &ModelContext, req: Request) -> Result<Response, ModelError> {
        let stream = ctx.deltas.is_active();
        let reply = self.transport.post(ctx, build_body(&req, stream)).await?;
        if !(200..300).contains(&reply.status) {
            let body = read_all(reply.body).await.unwrap_or_default();
            let body = String::from_utf8_lossy(&body);
            return Err(classify(reply.status, reply.retry_after, &body));
        }
        if stream {
            read_stream(reply.body, &ctx.deltas).await
        } else {
            read_whole(reply.body).await
        }
    }
}
