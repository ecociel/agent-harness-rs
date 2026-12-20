//! A token a host fires to stop a run while [`crate::Agent::run`] drives it.

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::task::{Context, Poll, Waker};

/// Stops a driven run from outside it, from any thread.
///
/// Pass the token to `run`, `signal`, `steer` or `run_child` and keep a
/// clone. When it fires, the runner drops the model or tool call in flight,
/// appends nothing more of the run's work, and journals the stop at the
/// run's epoch: `ToolDone` `Cancelled` for each running tool, then
/// `RunStopping` and `RunEnded` with reason `Cancelled` and the token's
/// detail. A running `Effect::Once` tool gets `ToolLost`, as after a crash,
/// and the run parks on that unknown outcome until the host answers it.
///
/// A token stays fired. It is not journaled: a worker that crashes before the
/// stop is written leaves the run as a crash does.
#[derive(Clone, Debug, Default)]
pub struct CancelToken(Arc<Mutex<Shared>>);

#[derive(Debug)]
enum Shared {
    Live {
        wakers: Vec<(u64, Waker)>,
        next: u64,
    },
    Fired {
        detail: Option<String>,
    },
}

impl Default for Shared {
    fn default() -> Self {
        Shared::Live {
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
    pub fn cancel(&self, detail: Option<&str>) {
        let wakers = {
            let mut shared = self.lock();
            let Shared::Live { wakers, .. } = &mut *shared else {
                return;
            };
            let wakers = std::mem::take(wakers);
            *shared = Shared::Fired {
                detail: detail.map(str::to_owned),
            };
            wakers
        };
        for (_, waker) in wakers {
            waker.wake();
        }
    }

    pub fn is_cancelled(&self) -> bool {
        matches!(*self.lock(), Shared::Fired { .. })
    }

    /// The detail the token fired with.
    pub fn detail(&self) -> Option<String> {
        match &*self.lock() {
            Shared::Fired { detail } => detail.clone(),
            Shared::Live { .. } => None,
        }
    }

    /// Ready once the token fires.
    pub fn cancelled(&self) -> impl Future<Output = ()> + Send + 'static {
        Cancelled {
            token: self.clone(),
            slot: None,
        }
    }

    fn lock(&self) -> MutexGuard<'_, Shared> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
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
        let Shared::Live { wakers, next } = &mut *shared else {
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
            && let Shared::Live { wakers, .. } = &mut *self.token.lock()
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
        let mut first = Box::pin(token.cancelled());
        let mut second = Box::pin(token.clone().cancelled());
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
        let mut late = Box::pin(token.cancelled());
        assert!(late.as_mut().poll(&mut cx).is_ready());
    }
}
