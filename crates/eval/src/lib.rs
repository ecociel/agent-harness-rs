//! Eval: grade the journal a run leaves against intents.
//!
//! Checks name what must hold, not how a runner gets there, so a host's own
//! mechanism passes when the intent holds. [`grade`] is pure, and a failed
//! check is data. Custom [`Grader`] implementations extend grading alongside
//! built-in [`Check`] values. A [`Target`] plays a [`Scenario`], [`evaluate`]
//! and [`evaluate_with`] turn play errors into data, and [`evaluate_suite`]
//! produces a [`SuiteReport`] for regression gating.

#![forbid(unsafe_code)]

mod grade;
mod grader;
mod local;
mod scenario;
#[cfg(test)]
mod selftest;
mod suite;

use std::future::Future;

use serde::{Deserialize, Serialize};

pub use grade::{Check, grade};
pub use grader::{FnGrader, Grader, JsonFieldGrader};
pub use local::Local;
pub use scenario::{Mechanism, Reply, Scenario, ToolFake};
pub use suite::{Regression, SuiteReport, evaluate_suite};

use ecociel_agent_core::{HarnessError, Recorded, ResolveError, RunId, RunState};

/// What a target left behind: the run's journal and the state its runner holds.
#[derive(Clone, Debug, PartialEq)]
pub struct Observation {
    pub run: RunId,
    pub log: Vec<Recorded>,
    pub state: RunState,
}

/// `check` is the serialized [`Check`] JSON for built-in checks, or [`Grader::name`] for custom graders.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckResult {
    pub check: String,
    pub pass: bool,
    pub reason: String,
}

/// `error` is set when play failed, and then `results` is empty.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Report {
    pub id: String,
    pub results: Vec<CheckResult>,
    pub error: Option<String>,
}

impl Report {
    pub fn passed(&self) -> bool {
        self.error.is_none() && self.results.iter().all(|result| result.pass)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum PlayError {
    #[error("invalid scenario: {0}")]
    Scenario(String),
    #[error(transparent)]
    Harness(#[from] HarnessError),
    /// A scripted signal resolved no wait.
    #[error(transparent)]
    Resolve(#[from] ResolveError),
}

/// Runs a scenario. A host implements this over its own runner and journal.
pub trait Target {
    fn play(
        &self,
        scenario: &Scenario,
    ) -> impl Future<Output = Result<Observation, PlayError>> + Send;
}

/// Plays one scenario and grades it with built-in `scenario.checks` followed by custom `graders`.
/// A play error becomes `error`, leaving `results` empty.
pub async fn evaluate_with(
    target: &impl Target,
    scenario: &Scenario,
    graders: &[&dyn Grader],
) -> Report {
    let (results, error) = match target.play(scenario).await {
        Ok(observation) => {
            let mut results = grade(&observation, &scenario.checks);
            results.extend(graders.iter().map(|grader| grader.grade(&observation)));
            (results, None)
        }
        Err(err) => (Vec::new(), Some(err.to_string())),
    };
    Report {
        id: scenario.id.clone(),
        results,
        error,
    }
}

/// Plays and grades one scenario. A play error becomes `error`.
pub async fn evaluate(target: &impl Target, scenario: &Scenario) -> Report {
    evaluate_with(target, scenario, &[]).await
}
