//! Observe-only sinks. They see an event after it has been appended.
//!
//! A sink is async so it can export without blocking the executor. The runner
//! awaits each sink in order, inline, so a slow sink delays its own run. A
//! sink whose delivery may be slow hands events to a queue and returns.
//!
//! A sink error or panic is dropped. Later sinks still run, and the caller
//! does not see a failure. Delivery is at most once: dropping the run future
//! mid-delivery skips the rest. The journal is the record; replay it to rebuild.

use std::future::{Future, poll_fn};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::Pin;
use std::task::Poll;

use crate::Recorded;

/// The future [`EventSink::emit`] returns.
pub type SinkFuture<'a> = Pin<Box<dyn Future<Output = Result<(), String>> + Send + 'a>>;

/// A consumer of recorded events. It must not change the run.
pub trait EventSink: Send + Sync {
    fn emit<'a>(&'a mut self, recorded: &'a Recorded) -> SinkFuture<'a>;
}

/// Delivers one recorded event to each sink, in order.
///
/// An `Err` or a panic from one sink, while building or polling its future,
/// does not stop the rest and does not fail the run.
pub async fn observe(sinks: &mut [&mut dyn EventSink], recorded: &Recorded) {
    for sink in sinks {
        deliver(&mut **sink, recorded).await;
    }
}

async fn deliver(sink: &mut dyn EventSink, recorded: &Recorded) {
    let Ok(fut) = catch_unwind(AssertUnwindSafe(move || {
        let sink = sink;
        sink.emit(recorded)
    })) else {
        return;
    };
    let mut fut = Some(fut);
    poll_fn(|cx| {
        let Some(inner) = fut.as_mut() else {
            return Poll::Ready(());
        };
        match catch_unwind(AssertUnwindSafe(|| inner.as_mut().poll(cx))) {
            Ok(Poll::Pending) => Poll::Pending,
            Ok(Poll::Ready(_)) => Poll::Ready(()),
            Err(_) => {
                // A panicked future may panic again on drop; contain that too.
                let dead = fut.take();
                let _ = catch_unwind(AssertUnwindSafe(move || drop(dead)));
                Poll::Ready(())
            }
        }
    })
    .await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Event, SCHEMA_VERSION, Seq, Timestamp};

    /// Polls with a no-op waker until ready. Test futures wake themselves.
    fn block<F: Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        for _ in 0..100 {
            if let Poll::Ready(value) = fut.as_mut().poll(&mut cx) {
                return value;
            }
        }
        panic!("sink future stayed pending");
    }

    fn recorded() -> Recorded {
        Recorded {
            schema: SCHEMA_VERSION,
            seq: Seq::new(4),
            at: Timestamp::new(1),
            event: Event::ModelLost { turn: 1 },
        }
    }

    /// Returns `Pending` once, then `Ready`.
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

    struct Fail;
    impl EventSink for Fail {
        fn emit<'a>(&'a mut self, _: &'a Recorded) -> SinkFuture<'a> {
            Box::pin(async { Err("down".into()) })
        }
    }

    /// Awaits before it records, as an exporting sink would.
    struct Seen(Vec<u64>);
    impl EventSink for Seen {
        fn emit<'a>(&'a mut self, recorded: &'a Recorded) -> SinkFuture<'a> {
            Box::pin(async move {
                yield_once().await;
                self.0.push(recorded.seq.as_u64());
                Ok(())
            })
        }
    }

    #[test]
    fn a_sink_may_await() {
        let mut seen = Seen(Vec::new());
        block(observe(&mut [&mut seen], &recorded()));
        assert_eq!(seen.0, [4]);
    }

    #[test]
    fn a_failed_sink_does_not_stop_the_next() {
        let mut fail = Fail;
        let mut seen = Seen(Vec::new());
        block(observe(&mut [&mut fail, &mut seen], &recorded()));
        assert_eq!(seen.0, [4]);
    }

    /// Panics while building its future.
    struct PanicEarly;
    impl EventSink for PanicEarly {
        fn emit<'a>(&'a mut self, _: &'a Recorded) -> SinkFuture<'a> {
            panic!("sink down");
        }
    }

    /// Panics on a later poll, after it has awaited.
    struct PanicLate;
    impl EventSink for PanicLate {
        fn emit<'a>(&'a mut self, _: &'a Recorded) -> SinkFuture<'a> {
            Box::pin(async {
                yield_once().await;
                panic!("sink down");
            })
        }
    }

    #[test]
    fn a_sink_that_panics_building_its_future_does_not_stop_the_next() {
        let mut boom = PanicEarly;
        let mut seen = Seen(Vec::new());
        block(observe(&mut [&mut boom, &mut seen], &recorded()));
        assert_eq!(seen.0, [4]);
    }

    #[test]
    fn a_sink_that_panics_while_polled_does_not_stop_the_next() {
        let mut boom = PanicLate;
        let mut seen = Seen(Vec::new());
        block(observe(&mut [&mut boom, &mut seen], &recorded()));
        assert_eq!(seen.0, [4]);
    }
}
