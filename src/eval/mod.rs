//! Eval: grade the journal a run leaves against intents.
//!
//! Checks name what must hold, not how a runner gets there, so a host's own
//! mechanism passes when the intent holds. [`grade`] is pure, and a failed
//! check is data.

mod grade;

use serde::{Deserialize, Serialize};

pub use grade::{Check, grade};

use crate::{Recorded, RunId, RunState};

/// What a target left behind: the run's journal and the state its runner holds.
#[derive(Clone, Debug, PartialEq)]
pub struct Observation {
    pub run: RunId,
    pub log: Vec<Recorded>,
    pub state: RunState,
}

/// `check` is the check as JSON.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckResult {
    pub check: String,
    pub pass: bool,
    pub reason: String,
}
