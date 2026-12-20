//! Reply text streamed to the host while a model call runs.
//!
//! A provider pushes text through [`ModelContext::deltas`](crate::ModelContext)
//! during [`ModelProvider::complete`](crate::ModelProvider::complete). The
//! runner passes it through the guard's [`TextStream`] and hands the result to
//! the host's [`DeltaSink`], stamped with run, turn and attempt. Deltas are
//! never journaled: `ModelDone` still carries the whole reply.

use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, PoisonError};

use crate::scrub::PassThrough;
use crate::{CancelToken, HarnessError, RunId, TextStream};

/// Reply text from one attempt of one model call.
///
/// A retried call streams again under a higher `attempt`. A host drops the
/// text it holds for an earlier attempt of the same turn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Delta {
    pub run: RunId,
    pub turn: u32,
    pub attempt: u32,
    pub kind: DeltaKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DeltaKind {
    Text(String),
}

/// Receives deltas in order, before the call's `ModelDone` or `ModelFailed`
/// is journaled.
///
/// `delta` runs inline while the provider streams, so it must not block: hand
/// the delta to a channel and return. A panic is caught and ends delivery for
/// the rest of that call. Neither stalls the journal nor fails the run.
pub trait DeltaSink: Send + Sync {
    fn delta(&self, delta: Delta);
}

impl<F: Fn(Delta) + Send + Sync> DeltaSink for F {
    fn delta(&self, delta: Delta) {
        self(delta)
    }
}

/// Where a provider pushes reply text while `complete` runs.
///
/// The default handle is inert. The runner hands out a live one when the host
/// set a delta sink and the guard can stream, and closes it when `complete`
/// returns, so later text is dropped.
#[derive(Clone, Default)]
pub struct Deltas(Option<Arc<Tap>>);

impl Deltas {
    /// Pushes the next piece of reply text. It never blocks and never fails.
    pub fn text(&self, text: &str) {
        if let Some(tap) = &self.0 {
            tap.push(text);
        }
    }

    /// Whether pushed text can reach a host. A provider may use it to choose
    /// between a streaming and a plain request.
    pub fn is_active(&self) -> bool {
        self.0.is_some()
    }

    /// A handle for a wrapped provider: text pushed to it passes through
    /// `stream` and goes on to `self`. The wrapping provider calls
    /// [`Deltas::close`] on it when the inner call returns. Inert when `self` is.
    pub fn wrap(&self, stream: impl TextStream + 'static) -> Deltas {
        if !self.is_active() {
            return Deltas::default();
        }
        let outer = self.clone();
        Self::piped(Box::new(stream), move |text| outer.text(text))
    }

    /// A live handle that calls `f` with each pushed text, unredacted. For
    /// calling a provider outside a run, such as in the provider's own tests.
    pub fn from_fn(f: impl Fn(&str) + Send + Sync + 'static) -> Self {
        Self::piped(Box::new(PassThrough), f)
    }

    /// Sends the stream's held tail and drops any later text.
    pub fn close(&self) {
        if let Some(tap) = &self.0 {
            tap.close();
        }
    }

    /// Drops later text and the held tail once the guard goes, so a call
    /// that is cancelled or dropped streams nothing more. After `close` the
    /// guard does nothing.
    pub(crate) fn shut_on_drop(&self) -> ShutOnDrop {
        ShutOnDrop(self.clone())
    }

    fn piped(stream: Box<dyn TextStream>, f: impl Fn(&str) + Send + Sync + 'static) -> Self {
        let sink = move |delta: Delta| {
            let DeltaKind::Text(text) = delta.kind;
            f(&text);
        };
        Self::open(Arc::new(sink), stream, RunId::new(""), 0, 0, None)
    }

    /// A live handle. Once `cancel` fires, text and the held tail are dropped.
    pub(crate) fn open(
        sink: Arc<dyn DeltaSink>,
        stream: Box<dyn TextStream>,
        run: RunId,
        turn: u32,
        attempt: u32,
        cancel: Option<CancelToken>,
    ) -> Self {
        Self(Some(Arc::new(Tap {
            sink,
            cancel,
            run,
            turn,
            attempt,
            stream: Mutex::new(Some(stream)),
        })))
    }
}

impl fmt::Debug for Deltas {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Deltas")
            .field("active", &self.is_active())
            .finish()
    }
}

impl PartialEq for Deltas {
    fn eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

impl Eq for Deltas {}

pub(crate) struct ShutOnDrop(Deltas);

impl Drop for ShutOnDrop {
    fn drop(&mut self) {
        if let Some(tap) = &self.0.0 {
            *tap.stream.lock().unwrap_or_else(PoisonError::into_inner) = None;
        }
    }
}

struct Tap {
    sink: Arc<dyn DeltaSink>,
    cancel: Option<CancelToken>,
    run: RunId,
    turn: u32,
    attempt: u32,
    /// `None` once the call ended, the stream failed, or anything panicked.
    stream: Mutex<Option<Box<dyn TextStream>>>,
}

impl Tap {
    fn push(&self, text: &str) {
        let mut slot = self.stream.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(stream) = slot.as_mut() else {
            return;
        };
        if !self.forward(|| stream.push(text)) {
            *slot = None;
        }
    }

    fn close(&self) {
        let mut slot = self.stream.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(mut stream) = slot.take() {
            self.forward(|| stream.finish());
        }
    }

    /// Hands what the stream released to the sink, unless the token fired.
    /// False when it fired, the stream failed or a panic was caught, which
    /// closes the tap.
    fn forward(&self, release: impl FnOnce() -> Result<String, HarnessError>) -> bool {
        match &self.cancel {
            Some(token) => token
                .unless_fired(|| self.deliver(release))
                .unwrap_or(false),
            None => self.deliver(release),
        }
    }

    fn deliver(&self, release: impl FnOnce() -> Result<String, HarnessError>) -> bool {
        catch_unwind(AssertUnwindSafe(|| {
            let Ok(text) = release() else {
                return false;
            };
            if !text.is_empty() {
                self.sink.delta(Delta {
                    run: self.run.clone(),
                    turn: self.turn,
                    attempt: self.attempt,
                    kind: DeltaKind::Text(text),
                });
            }
            true
        }))
        .unwrap_or(false)
    }
}
