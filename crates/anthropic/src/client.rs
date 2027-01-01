//! The provider over a host-supplied HTTP transport.

use std::future::Future;
use std::io;
use std::time::Duration;

use serde_json::{Value, json};

use super::request::build;
use super::response::classify;
use super::settings::{Cache, Effort, Settings, Thinking};
use super::stream::{read_all, read_stream, read_whole};
use ecociel_agent_core::{ModelContext, ModelError, ModelProvider, Request, Response};

/// The host's HTTP client. It owns the URL, the key, and the
/// `anthropic-version` and `anthropic-beta` headers, and posts `body` as JSON
/// to `{base}/v1/messages`.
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

/// Messages API provider. It streams when `ctx.deltas` has a listener and
/// asks for one JSON reply otherwise.
pub struct Anthropic<T> {
    transport: T,
    settings: Settings,
}

impl<T> Anthropic<T> {
    pub fn new(transport: T) -> Self {
        Self {
            transport,
            settings: Settings::default(),
        }
    }

    /// Replaces all settings. A host that makes a provider for each call can
    /// keep them in one constant and return the same one from its own
    /// [`ModelProvider::settings`].
    pub fn with_settings(mut self, settings: Settings) -> Self {
        self.settings = settings;
        self
    }

    pub fn with_thinking(mut self, thinking: Thinking) -> Self {
        self.settings.thinking = Some(thinking);
        self
    }

    pub fn with_effort(mut self, effort: Effort) -> Self {
        self.settings.effort = Some(effort);
        self
    }

    /// Caches the tools and the first system message for every run that shares
    /// them, and the whole request for the next one of its run. See [`Cache`].
    pub fn with_cache(mut self, cache: Cache) -> Self {
        self.settings.cache = Some(cache);
        self
    }
}

impl<T: Transport> ModelProvider for Anthropic<T> {
    async fn complete(&self, ctx: &ModelContext, req: Request) -> Result<Response, ModelError> {
        let stream = ctx.deltas.is_active();
        let (body, prefix) = build(&req, &self.settings, stream);
        let reply = self.transport.post(ctx, body).await?;
        if !(200..300).contains(&reply.status) {
            let body = read_all(reply.body).await.unwrap_or_default();
            let body = String::from_utf8_lossy(&body);
            return Err(classify(reply.status, reply.retry_after, &body));
        }
        let draft = if stream {
            read_stream(reply.body, &ctx.deltas).await?
        } else {
            read_whole(reply.body).await?
        };
        draft.response(prefix)
    }

    fn settings(&self, _: &ModelContext, _: &Request) -> Option<Value> {
        (self.settings != Settings::default()).then(|| json!(self.settings))
    }
}
