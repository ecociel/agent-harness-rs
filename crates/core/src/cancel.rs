//! A token a host fires to stop a run while [`crate::Agent::run`] drives it.

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::task::{Context, Poll, Waker};
use std::thread::{self, ThreadId};

/// Stops a driven run from outside it, from any thread.
///
/// Pass the token to `run`, `signal`, `steer` or `run_child` and keep a
/// clone. When it fires, the runner drops the model or tool call in flight,
/// appends nothing more of the run's work, and journals the stop at the
/// run's epoch: `ToolDone` `Cancelled` for each running tool, then
/// `RunStopping` and `RunEnded` with reason `Cancelled` and the token's
/// detail. A running `Effect::Once` tool gets `ToolLost`, as after a crash,
/// and the run parks on that unknown outcome. `ToolLost` keeps the cancel, so
/// once the host answers, the next drive ends the run `Cancelled`, with any
/// token, and runs nothing more.
///
/// Fired on a run already parked on an unknown outcome, a token writes
/// nothing. [`crate::Agent::stop`] ends such a run.
///
/// A `start_background` call that sees the token before it starts its child
/// starts none. One that has started its child in this drive first records
/// `ChildSpawned` and the call's `ToolDone`, so the parent names the child.
/// The stop also records a child that an earlier worker started and died
/// before recording.
///
/// Once `cancel` returns, the call's text no longer reaches the delta sink,
/// whether or not the runner has seen the cancel yet.
///
/// A token stays fired. It is not journaled until the runner writes the stop
/// or that `ToolLost`. A worker that crashes before then leaves the run as
/// any crash does.
#[derive(Clone, Debug, Default)]
pub struct CancelToken(Arc<Inner>);

#[derive(Debug, Default)]
struct Inner {
    shared: Mutex<Shared>,
    /// Signalled when a delta delivery ends.
    delivered: Condvar,
}

#[derive(Debug, Default)]
struct Shared {
    phase: Phase,
    /// The threads handing a delta to the sink right now.
    delivering: Vec<ThreadId>,
}

#[derive(Debug)]
enum Phase {
    Live {
        wakers: Vec<(u64, Waker)>,
        next: u64,
    },
    Fired {
        detail: Option<String>,
    },
}

impl Default for Phase {
    fn default() -> Self {
        Phase::Live {
            wakers: Vec::new(),
            next: 0,
        }
    }
}

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }

    /// Fires the token. `detail` says why, such as "paused" or "lease lost",
    /// and lands on `RunStopping` and `RunEnded`. The first call wins.
    ///
    /// Returns once a delta another thread is handing to the sink has been
    /// delivered. Called from inside the sink, it does not wait.
    pub fn cancel(&self, detail: Option<&str>) {
        let wakers = {
            let mut shared = self.lock();
            match &mut shared.phase {
                Phase::Live { wakers, .. } => {
                    let wakers = std::mem::take(wakers);
                    shared.phase = Phase::Fired {
                        detail: detail.map(str::to_owned),
                    };
                    wakers
                }
                Phase::Fired { .. } => Vec::new(),
            }
        };
        for (_, waker) in wakers {
            waker.wake();
        }
        let me = thread::current().id();
        let mut shared = self.lock();
        while !shared.delivering.is_empty() && !shared.delivering.contains(&me) {
            shared = self
                .0
                .delivered
                .wait(shared)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    pub fn is_cancelled(&self) -> bool {
        matches!(self.lock().phase, Phase::Fired { .. })
    }

    /// The detail the token fired with.
    pub fn detail(&self) -> Option<String> {
        match &self.lock().phase {
            Phase::Fired { detail } => detail.clone(),
            Phase::Live { .. } => None,
        }
    }

    /// Runs `deliver` unless the token fired. `cancel` waits for it, so
    /// nothing `deliver` hands the sink arrives after `cancel` returns.
    pub(crate) fn unless_fired<R>(&self, deliver: impl FnOnce() -> R) -> Option<R> {
        let me = thread::current().id();
        {
            let mut shared = self.lock();
            if let Phase::Fired { .. } = shared.phase {
                return None;
            }
            shared.delivering.push(me);
        }
        let _done = Delivering(self, me);
        Some(deliver())
    }

    /// Ready once the token fires.
    pub fn cancelled(&self) -> impl Future<Output = ()> + Send + 'static {
        Cancelled {
            token: self.clone(),
            slot: None,
        }
    }

    fn lock(&self) -> MutexGuard<'_, Shared> {
        self.0.shared.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

struct Delivering<'a>(&'a CancelToken, ThreadId);

impl Drop for Delivering<'_> {
    fn drop(&mut self) {
        let mut shared = self.0.lock();
        if let Some(at) = shared.delivering.iter().position(|id| *id == self.1) {
            shared.delivering.swap_remove(at);
        }
        self.0.0.delivered.notify_all();
    }
}

struct Cancelled {
    token: CancelToken,
    slot: Option<u64>,
}

impl Future for Cancelled {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let this = &mut *self;
        let mut shared = this.token.lock();
        let Phase::Live { wakers, next } = &mut shared.phase else {
            return Poll::Ready(());
        };
        match this
            .slot
            .and_then(|id| wakers.iter_mut().find(|(at, _)| *at == id))
        {
            Some((_, waker)) => waker.clone_from(cx.waker()),
            None => {
                this.slot = Some(*next);
                wakers.push((*next, cx.waker().clone()));
                *next += 1;
            }
        }
        Poll::Pending
    }
}

impl Drop for Cancelled {
    fn drop(&mut self) {
        if let Some(id) = self.slot
            && let Phase::Live { wakers, .. } = &mut self.token.lock().phase
        {
            wakers.retain(|(at, _)| *at != id);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::Wake;

    use super::*;

    struct Count(AtomicUsize);

    impl Wake for Count {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn the_first_cancel_wins_and_wakes_every_waiter_once() {
        let token = CancelToken::new();
        let count = Arc::new(Count(AtomicUsize::new(0)));
        let waker = Waker::from(count.clone());
        let mut cx = Context::from_waker(&waker);
        let mut first = std::pin::pin!(token.cancelled());
        let mut second = std::pin::pin!(token.clone().cancelled());
        for _ in 0..3 {
            assert!(first.as_mut().poll(&mut cx).is_pending());
            assert!(second.as_mut().poll(&mut cx).is_pending());
        }
        let dropped = Box::pin(token.cancelled());
        drop(dropped);
        assert_eq!((token.is_cancelled(), token.detail()), (false, None));

        token.cancel(Some("paused"));
        token.cancel(Some("lease lost"));
        assert_eq!(count.0.load(Ordering::SeqCst), 2);
        assert_eq!(
            (token.is_cancelled(), token.detail().as_deref()),
            (true, Some("paused"))
        );
        assert!(first.as_mut().poll(&mut cx).is_ready());
        let mut late = std::pin::pin!(token.cancelled());
        assert!(late.as_mut().poll(&mut cx).is_ready());
    }
}
