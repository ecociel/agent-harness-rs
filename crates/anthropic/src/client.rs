//! Thin [`ModelProvider`] over an injectable HTTP transport.

use std::future::Future;
use std::time::Duration;

use serde_json::Value;

use super::request::build_body;
use super::response::{classify, parse_response};
use ecociel_agent_core::{ModelContext, ModelError, ModelProvider, Request, Response};

/// HTTP reply. The transport never logs the API key.
pub struct RawReply {
    pub status: u16,
    pub retry_after: Option<Duration>,
    pub body: Value,
}

/// Host HTTP. Posts a Messages body with the given API key.
pub trait Transport: Send + Sync {
    fn post_messages(
        &self,
        api_key: &str,
        body: Value,
    ) -> impl Future<Output = Result<RawReply, ModelError>> + Send;
}

/// Messages provider. The key is not journaled.
pub struct Anthropic<T> {
    api_key: String,
    transport: T,
}

impl<T> Anthropic<T> {
    pub fn new(api_key: impl Into<String>, transport: T) -> Self {
        Self {
            api_key: api_key.into(),
            transport,
        }
    }
}

impl<T: Transport> ModelProvider for Anthropic<T> {
    fn complete(
        &self,
        _ctx: &ModelContext,
        req: Request,
    ) -> impl Future<Output = Result<Response, ModelError>> + Send {
        let body = build_body(&req);
        async move {
            let reply = self.transport.post_messages(&self.api_key, body).await?;
            if (200..300).contains(&reply.status) {
                parse_response(&reply.body)
            } else {
                Err(classify(reply.status, reply.retry_after, &reply.body))
            }
        }
    }
}
