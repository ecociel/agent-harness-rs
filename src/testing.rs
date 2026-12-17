//! Test doubles for the harness. Enable the `testing` feature to use them
//! from outside this crate. They are also available to this crate's tests.

use std::future::Future;
use std::sync::Mutex;

use crate::{ModelError, ModelProvider, Request, Response};

/// A [`ModelProvider`] that replays a fixed list of replies and records every
/// request it receives. Longshift Phase 4 integration tests use this type.
pub struct ScriptedProvider {
    replies: Mutex<Vec<Result<Response, ModelError>>>,
    requests: Mutex<Vec<Request>>,
}

impl ScriptedProvider {
    /// Builds a provider that returns `replies` in order.
    pub fn new(replies: Vec<Result<Response, ModelError>>) -> Self {
        Self {
            replies: Mutex::new(replies),
            requests: Mutex::new(Vec::new()),
        }
    }

    /// Every request passed to [`ModelProvider::complete`], in order.
    pub fn requests(&self) -> Vec<Request> {
        self.requests.lock().unwrap().clone()
    }

    /// How many scripted replies have not been returned yet.
    pub fn remaining(&self) -> usize {
        self.replies.lock().unwrap().len()
    }
}

impl ModelProvider for ScriptedProvider {
    fn complete(&self, req: Request) -> impl Future<Output = Result<Response, ModelError>> + Send {
        self.requests.lock().unwrap().push(req);
        let mut replies = self.replies.lock().unwrap();
        assert!(!replies.is_empty(), "scripted provider has no replies left");
        let next = replies.remove(0);
        std::future::ready(next)
    }
}
