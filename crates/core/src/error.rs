//! Errors returned by the harness.
//!
//! A run outcome such as a stop reason or an open wait is data, not an error.

use crate::{Epoch, Seq, Signal, State};

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum HarnessError {
    #[error("journal conflict at seq {0}")]
    Conflict(Seq),
    #[error("idempotency conflict")]
    Idempotency,
    #[error("run fenced by epoch {0}")]
    Fenced(Epoch),
    #[error("no such run")]
    NoSuchRun,
    #[error("run is not a child of parent")]
    NotAChild,
    #[error("illegal transition from {from:?} on {event}")]
    IllegalTransition { from: State, event: &'static str },
    #[error("journal decode failed: {0}")]
    Decode(String),
    #[error("redaction failed")]
    Redaction,
    #[error("request at seq {0} does not match its record")]
    RequestMismatch(Seq),
    #[error("journal unavailable: {0}")]
    Unavailable(String),
}

/// Why a signal resolved no wait.
#[derive(Debug, thiserror::Error)]
pub enum ResolveError {
    /// The run has no open wait with this id, and none resolved under it.
    #[error("no such wait")]
    NoSuchWait,
    /// The wait resolved under another signal, `signal`, the latest one.
    #[error("wait already resolved")]
    AlreadyResolved { signal: Signal },
    #[error(transparent)]
    Harness(#[from] HarnessError),
}

/// A declared path could not be restored. The source text is not in this error.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
#[error("reveal failed")]
pub struct RevealError;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_are_go_style() {
        let cases = [
            (
                HarnessError::Conflict(Seq::new(7)),
                "journal conflict at seq 7",
            ),
            (HarnessError::Idempotency, "idempotency conflict"),
            (HarnessError::Fenced(Epoch::new(3)), "run fenced by epoch 3"),
            (HarnessError::NoSuchRun, "no such run"),
            (HarnessError::NotAChild, "run is not a child of parent"),
            (
                HarnessError::IllegalTransition {
                    from: State::Gate,
                    event: "model_done",
                },
                "illegal transition from Gate on model_done",
            ),
            (
                HarnessError::Decode("unknown kind".into()),
                "journal decode failed: unknown kind",
            ),
            (HarnessError::Redaction, "redaction failed"),
            (
                HarnessError::RequestMismatch(Seq::new(5)),
                "request at seq 5 does not match its record",
            ),
            (
                HarnessError::Unavailable("timeout".into()),
                "journal unavailable: timeout",
            ),
        ];
        for (err, want) in cases {
            assert_eq!(err.to_string(), want);
        }
        let resolve = [
            (ResolveError::NoSuchWait, "no such wait"),
            (
                ResolveError::AlreadyResolved {
                    signal: Signal::expired(),
                },
                "wait already resolved",
            ),
            (
                ResolveError::Harness(HarnessError::NoSuchRun),
                "no such run",
            ),
        ];
        for (err, want) in resolve {
            assert_eq!(err.to_string(), want);
        }
    }
}
