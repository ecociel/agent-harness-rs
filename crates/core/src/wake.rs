//! Completion hints. The parent journal is durable. A wake is not.
//!
//! [`undelivered_parents`] returns runs whose folded `undelivered` list is
//! not empty. The host supplies the run list. The scan does not discover runs.
//! It does not see a completion the parent never recorded.
//! [`crate::unfinished_children`] returns the child of such a completion.

use std::future::Future;

use crate::{Completion, HarnessError, Journal, RunId, Seq, fold};

/// A hint that a parent has a new completion. [`undelivered_parents`] recovers
/// a lost one.
pub trait Waker: Send + Sync {
    fn wake(&self, parent: &RunId, completion: &Completion) -> impl Future<Output = ()> + Send;
}

/// A waker that records nothing.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopWaker;

impl Waker for NoopWaker {
    fn wake(&self, _parent: &RunId, _completion: &Completion) -> impl Future<Output = ()> + Send {
        std::future::ready(())
    }
}

/// Parents in `runs` that still have an undelivered completion.
pub async fn undelivered_parents<J: Journal>(
    journal: &J,
    runs: &[RunId],
) -> Result<Vec<RunId>, HarnessError> {
    let mut found = Vec::new();
    for run in runs {
        let state = fold(run, &journal.read(run, Seq::new(0)).await?)?;
        if !state.undelivered.is_empty() {
            found.push(run.clone());
        }
    }
    Ok(found)
}
