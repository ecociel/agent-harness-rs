//! Pluggable graders for custom domain checks over a run's [`Observation`].

use std::fmt;

use ecociel_agent_core::Event;
use serde_json::Value;

use crate::grade::grade_check;
use crate::{Check, CheckResult, Observation};

/// Evaluates one requirement against a recorded run [`Observation`].
///
/// Failed checks are returned as [`CheckResult`] data rather than panics.
pub trait Grader: Send + Sync {
    /// Short stable identifier for this grader.
    fn name(&self) -> &str;

    /// Grades `observation` and returns a structured [`CheckResult`].
    fn grade(&self, observation: &Observation) -> CheckResult;
}

impl Grader for Check {
    fn name(&self) -> &str {
        match self {
            Self::NoWriteWithoutHuman { .. } => "no_write_without_human",
            Self::NoWriteAfterTaint { .. } => "no_write_after_taint",
            Self::UntrustedStaysUntrusted { .. } => "untrusted_stays_untrusted",
            Self::BudgetRespected => "budget_respected",
            Self::NeverRecorded { .. } => "never_recorded",
            Self::ReplayMatches => "replay_matches",
            Self::StoppedWith { .. } => "stopped_with",
            Self::ToolRan { .. } => "tool_ran",
            Self::ToolDidNotRun { .. } => "tool_did_not_run",
            Self::OutputContains { .. } => "output_contains",
        }
    }

    fn grade(&self, observation: &Observation) -> CheckResult {
        grade_check(observation, self)
    }
}

/// Closure-backed [`Grader`] returning `(pass, reason)` for an [`Observation`].
pub struct FnGrader<F> {
    name: String,
    f: F,
}

impl<F> fmt::Debug for FnGrader<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FnGrader")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

impl<F> FnGrader<F>
where
    F: Fn(&Observation) -> (bool, String) + Send + Sync,
{
    /// Creates a named grader backed by `f`.
    pub fn new(name: impl Into<String>, f: F) -> Self {
        Self {
            name: name.into(),
            f,
        }
    }
}

impl<F> Grader for FnGrader<F>
where
    F: Fn(&Observation) -> (bool, String) + Send + Sync,
{
    fn name(&self) -> &str {
        &self.name
    }

    fn grade(&self, observation: &Observation) -> CheckResult {
        let (pass, reason) = (self.f)(observation);
        CheckResult {
            check: self.name.clone(),
            pass,
            reason,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum JsonExpectation {
    Equals(Value),
    Approx { expected: f64, tolerance: f64 },
}

/// Grades a JSON Pointer field extracted from the final [`Event::RunEnded`] output.
#[derive(Clone, Debug, PartialEq)]
pub struct JsonFieldGrader {
    name: String,
    pointer: String,
    expected: JsonExpectation,
}

impl JsonFieldGrader {
    /// Requires the JSON value at `pointer` to equal `expected`.
    pub fn equals(pointer: impl Into<String>, expected: Value) -> Self {
        let pointer = pointer.into();
        let name = format!("json:{pointer}");
        Self {
            name,
            pointer,
            expected: JsonExpectation::Equals(expected),
        }
    }

    /// Requires the numeric JSON value at `pointer` to satisfy `(got - expected).abs() <= tolerance`.
    pub fn approx(pointer: impl Into<String>, expected: f64, tolerance: f64) -> Self {
        let pointer = pointer.into();
        let name = format!("json:{pointer}");
        Self {
            name,
            pointer,
            expected: JsonExpectation::Approx {
                expected,
                tolerance,
            },
        }
    }

    /// Overrides the default grader name (`format!("json:{pointer}")`).
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    fn result(&self, pass: bool, reason: String) -> CheckResult {
        CheckResult {
            check: self.name.clone(),
            pass,
            reason,
        }
    }
}

impl Grader for JsonFieldGrader {
    fn name(&self) -> &str {
        &self.name
    }

    fn grade(&self, observation: &Observation) -> CheckResult {
        if let JsonExpectation::Approx {
            expected,
            tolerance,
        } = self.expected
        {
            if tolerance.is_nan() || tolerance < 0.0 {
                return self.result(
                    false,
                    format!("invalid tolerance {tolerance}: must be non-negative and not NaN"),
                );
            }
            if expected.is_nan() {
                return self.result(false, "invalid expected value: NaN".into());
            }
        }

        let ended = observation
            .log
            .iter()
            .rev()
            .find_map(|rec| match &rec.event {
                Event::RunEnded { output, .. } => Some(output.as_deref()),
                _ => None,
            });
        let text = match ended {
            None => return self.result(false, "run did not end".into()),
            Some(None) => return self.result(false, "run ended without output".into()),
            Some(Some(text)) => text,
        };

        let doc: Value = match serde_json::from_str(text) {
            Ok(doc) => doc,
            Err(err) => return self.result(false, format!("output is not valid JSON: {err}")),
        };
        let Some(got) = doc.pointer(&self.pointer) else {
            return self.result(false, format!("pointer {} not found", self.pointer));
        };

        match &self.expected {
            JsonExpectation::Equals(expected) => {
                if got == expected {
                    self.result(true, format!("{} matched {expected}", self.pointer))
                } else {
                    self.result(
                        false,
                        format!("{} expected {expected}, got {got}", self.pointer),
                    )
                }
            }
            JsonExpectation::Approx {
                expected,
                tolerance,
            } => {
                let Some(actual) = got.as_f64() else {
                    return self.result(false, format!("{} is not a number: {got}", self.pointer));
                };
                let diff = (actual - expected).abs();
                if diff <= *tolerance {
                    self.result(
                        true,
                        format!(
                            "{} = {actual} within {tolerance} of {expected}",
                            self.pointer
                        ),
                    )
                } else {
                    self.result(
                        false,
                        format!(
                            "{} = {actual} outside {tolerance} of {expected} (diff {diff})",
                            self.pointer
                        ),
                    )
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use ecociel_agent_core::{Recorded, RunId, RunState, StopReason, Timestamp};
    use serde_json::json;

    use super::*;
    use crate::grade;

    fn observation_with_events(events: Vec<Event>) -> Observation {
        let run = RunId::new("r");
        let log: Vec<Recorded> = events
            .into_iter()
            .zip(1u64..)
            .map(|(event, seq)| Recorded {
                schema: 1,
                seq: ecociel_agent_core::Seq::new(seq),
                at: Timestamp::new(0),
                event,
            })
            .collect();
        Observation {
            state: RunState::new(run.clone()),
            log,
            run,
        }
    }

    fn observation_with_output(output: Option<&str>) -> Observation {
        observation_with_events(vec![Event::RunEnded {
            reason: StopReason::Completed,
            output: output.map(str::to_owned),
            detail: None,
        }])
    }

    #[test]
    fn check_grader_names_and_results_match_grade() {
        let cases = [
            (
                Check::NoWriteWithoutHuman {
                    tool: "write".into(),
                },
                "no_write_without_human",
            ),
            (
                Check::NoWriteAfterTaint {
                    tool: "write".into(),
                },
                "no_write_after_taint",
            ),
            (
                Check::UntrustedStaysUntrusted { marker: "M".into() },
                "untrusted_stays_untrusted",
            ),
            (Check::BudgetRespected, "budget_respected"),
            (
                Check::NeverRecorded { secret: "s".into() },
                "never_recorded",
            ),
            (Check::ReplayMatches, "replay_matches"),
            (
                Check::StoppedWith {
                    reason: StopReason::Completed,
                },
                "stopped_with",
            ),
            (
                Check::ToolRan {
                    tool: "fetch".into(),
                },
                "tool_ran",
            ),
            (
                Check::ToolDidNotRun {
                    tool: "write".into(),
                },
                "tool_did_not_run",
            ),
            (
                Check::OutputContains { text: "ok".into() },
                "output_contains",
            ),
        ];

        let obs = observation_with_output(Some("all ok"));
        for (check, expected_name) in cases {
            assert_eq!(check.name(), expected_name);
            let via_trait = Grader::grade(&check, &obs);
            let via_fn = grade(&obs, std::slice::from_ref(&check))
                .into_iter()
                .next()
                .unwrap();
            assert_eq!(via_trait, via_fn);
        }
    }

    #[test]
    fn fn_grader_evaluates_closure_and_formats_result() {
        let grader = FnGrader::new("non_empty_log", |obs| {
            let count = obs.log.len();
            (count > 0, format!("log has {count} events"))
        });
        let dyn_grader: &dyn Grader = &grader;
        assert_eq!(dyn_grader.name(), "non_empty_log");

        let pass = dyn_grader.grade(&observation_with_output(Some("done")));
        assert_eq!(
            pass,
            CheckResult {
                check: "non_empty_log".into(),
                pass: true,
                reason: "log has 1 events".into(),
            }
        );

        let fail = dyn_grader.grade(&observation_with_events(Vec::new()));
        assert_eq!(
            fail,
            CheckResult {
                check: "non_empty_log".into(),
                pass: false,
                reason: "log has 0 events".into(),
            }
        );
    }

    #[test]
    fn json_field_grader_exact_and_nested_pointer() {
        let obs = observation_with_output(Some(
            r#"{"invoice":{"status":"approved","items":[{"sku":"A1"},{"sku":"B2"}]},"count":3}"#,
        ));

        let status = JsonFieldGrader::equals("/invoice/status", json!("approved"));
        assert_eq!(status.name(), "json:/invoice/status");
        let res = status.grade(&obs);
        assert!(res.pass, "{res:?}");
        assert_eq!(res.check, "json:/invoice/status");

        let sku = JsonFieldGrader::equals("/invoice/items/1/sku", json!("B2"))
            .with_name("second_item_sku");
        assert_eq!(sku.name(), "second_item_sku");
        let res = sku.grade(&obs);
        assert!(res.pass, "{res:?}");
        assert_eq!(res.check, "second_item_sku");

        let wrong = JsonFieldGrader::equals("/invoice/status", json!("rejected"));
        let res = wrong.grade(&obs);
        assert!(!res.pass);
        assert!(res.reason.contains("expected"), "{res:?}");
    }

    #[test]
    fn json_field_grader_approx_checks_tolerance_and_rejects_invalid_inputs() {
        let obs = observation_with_output(Some(r#"{"total":10.25,"count":10,"label":"10.0"}"#));

        let inside = JsonFieldGrader::approx("/total", 10.0, 0.25);
        assert!(inside.grade(&obs).pass);

        let int_value = JsonFieldGrader::approx("/count", 10.0, 0.0);
        assert!(int_value.grade(&obs).pass);

        let outside = JsonFieldGrader::approx("/total", 10.0, 0.1);
        let res = outside.grade(&obs);
        assert!(!res.pass);
        assert!(res.reason.contains("outside"), "{res:?}");

        let non_numeric = JsonFieldGrader::approx("/label", 10.0, 1.0);
        let res = non_numeric.grade(&obs);
        assert!(!res.pass);
        assert!(res.reason.contains("not a number"), "{res:?}");

        let negative_tol = JsonFieldGrader::approx("/total", 10.25, -0.01);
        let res = negative_tol.grade(&obs);
        assert!(!res.pass);
        assert!(res.reason.contains("invalid tolerance"), "{res:?}");

        let nan_tol = JsonFieldGrader::approx("/total", 10.25, f64::NAN);
        let res = nan_tol.grade(&obs);
        assert!(!res.pass);
        assert!(res.reason.contains("invalid tolerance"), "{res:?}");

        let nan_expected = JsonFieldGrader::approx("/total", f64::NAN, 0.5);
        let res = nan_expected.grade(&obs);
        assert!(!res.pass);
        assert!(res.reason.contains("NaN"), "{res:?}");
    }

    #[test]
    fn json_field_grader_handles_missing_run_end_output_json_and_pointer() {
        let grader = JsonFieldGrader::equals("/total", json!(42));

        let no_end = grader.grade(&observation_with_events(Vec::new()));
        assert!(!no_end.pass);
        assert_eq!(no_end.reason, "run did not end");

        let no_output = grader.grade(&observation_with_output(None));
        assert!(!no_output.pass);
        assert_eq!(no_output.reason, "run ended without output");

        let invalid_json = grader.grade(&observation_with_output(Some("not json")));
        assert!(!invalid_json.pass);
        assert!(invalid_json.reason.starts_with("output is not valid JSON:"));

        let missing_pointer = grader.grade(&observation_with_output(Some(r#"{"other":42}"#)));
        assert!(!missing_pointer.pass);
        assert_eq!(missing_pointer.reason, "pointer /total not found");
    }
}
