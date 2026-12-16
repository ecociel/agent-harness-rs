//! Observe-only sinks. They see an event after it has been appended.
//!
//! A sink error or panic is dropped. Later sinks still run, and the caller
//! does not see a failure.

use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::Recorded;

/// A consumer of recorded events. It must not change the run.
pub trait EventSink: Send + Sync {
    fn emit(&mut self, recorded: &Recorded) -> Result<(), String>;
}

/// Delivers one recorded event to each sink, in order.
///
/// An `Err` or a panic from one sink does not stop the rest and does not fail
/// the run.
pub fn observe(sinks: &mut [&mut dyn EventSink], recorded: &Recorded) {
    for sink in sinks {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            let _ = sink.emit(recorded);
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Event, SCHEMA_VERSION, Seq, Timestamp};

    struct Fail;
    impl EventSink for Fail {
        fn emit(&mut self, _: &Recorded) -> Result<(), String> {
            Err("down".into())
        }
    }

    struct Seen(Vec<u64>);
    impl EventSink for Seen {
        fn emit(&mut self, recorded: &Recorded) -> Result<(), String> {
            self.0.push(recorded.seq.as_u64());
            Ok(())
        }
    }

    #[test]
    fn a_failed_sink_does_not_stop_the_next() {
        let mut fail = Fail;
        let mut seen = Seen(Vec::new());
        let recorded = Recorded {
            schema: SCHEMA_VERSION,
            seq: Seq::new(4),
            at: Timestamp::new(1),
            event: Event::ModelLost { turn: 1 },
        };
        observe(&mut [&mut fail, &mut seen], &recorded);
        assert_eq!(seen.0, [4]);
    }

    struct Panic;
    impl EventSink for Panic {
        fn emit(&mut self, _: &Recorded) -> Result<(), String> {
            panic!("sink down");
        }
    }

    #[test]
    fn a_panicking_sink_does_not_stop_the_next() {
        let mut boom = Panic;
        let mut seen = Seen(Vec::new());
        let recorded = Recorded {
            schema: SCHEMA_VERSION,
            seq: Seq::new(4),
            at: Timestamp::new(1),
            event: Event::ModelLost { turn: 1 },
        };
        observe(&mut [&mut boom, &mut seen], &recorded);
        assert_eq!(seen.0, [4]);
    }
}
