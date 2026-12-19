//! Golden-set evaluation runner and baseline regression comparison.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{CheckResult, Grader, Report, Scenario, Target, evaluate_with};

/// Aggregated reports from evaluating a suite of scenarios.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuiteReport {
    pub reports: Vec<Report>,
}

/// A check or scenario that passed in a baseline suite and regressed in the current suite.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Regression {
    pub scenario: String,
    pub check: String,
    pub baseline_reason: String,
    pub current_reason: String,
}

impl SuiteReport {
    /// Total number of scenario reports in the suite.
    pub fn total(&self) -> usize {
        self.reports.len()
    }

    /// Number of scenarios where all checks passed without a play error.
    pub fn passed_count(&self) -> usize {
        self.reports.iter().filter(|report| report.passed()).count()
    }

    /// Number of scenarios that failed a check or returned a play error.
    pub fn failed_count(&self) -> usize {
        self.total() - self.passed_count()
    }

    /// Fraction of passing scenarios in `[0.0, 1.0]`, or `1.0` when the suite is empty.
    pub fn pass_rate(&self) -> f64 {
        if self.reports.is_empty() {
            1.0
        } else {
            self.passed_count() as f64 / self.reports.len() as f64
        }
    }

    /// Returns `true` when every scenario in the suite passed.
    pub fn passed(&self) -> bool {
        self.reports.iter().all(Report::passed)
    }

    /// Compares this suite against `baseline` and lists every regression.
    ///
    /// Only baseline scenarios without play errors are compared. Passing checks that fail or
    /// disappear, missing scenarios, and newly failing scenario plays are reported as regressions.
    /// Previously failing checks that now pass are improvements and are not reported.
    pub fn regressions(&self, baseline: &SuiteReport) -> Vec<Regression> {
        let current_by_id: BTreeMap<&str, &Report> = self
            .reports
            .iter()
            .map(|report| (report.id.as_str(), report))
            .collect();

        let mut out = Vec::new();
        for base in &baseline.reports {
            if base.error.is_some() {
                continue;
            }
            let Some(current) = current_by_id.get(base.id.as_str()) else {
                out.push(Regression {
                    scenario: base.id.clone(),
                    check: "<scenario>".into(),
                    baseline_reason: "present".into(),
                    current_reason: "missing".into(),
                });
                continue;
            };
            if let Some(err) = &current.error {
                out.push(Regression {
                    scenario: base.id.clone(),
                    check: "<play>".into(),
                    baseline_reason: "played".into(),
                    current_reason: err.clone(),
                });
                continue;
            }

            let mut current_checks: BTreeMap<&str, &CheckResult> = BTreeMap::new();
            for result in &current.results {
                current_checks
                    .entry(result.check.as_str())
                    .and_modify(|existing| {
                        if !result.pass {
                            *existing = result;
                        }
                    })
                    .or_insert(result);
            }

            for base_check in &base.results {
                if !base_check.pass {
                    continue;
                }
                match current_checks.get(base_check.check.as_str()) {
                    None => out.push(Regression {
                        scenario: base.id.clone(),
                        check: base_check.check.clone(),
                        baseline_reason: base_check.reason.clone(),
                        current_reason: "missing check".into(),
                    }),
                    Some(cur_check) if !cur_check.pass => out.push(Regression {
                        scenario: base.id.clone(),
                        check: base_check.check.clone(),
                        baseline_reason: base_check.reason.clone(),
                        current_reason: cur_check.reason.clone(),
                    }),
                    Some(_) => {}
                }
            }
        }
        out
    }
}

/// Evaluates every scenario in order with both its built-in checks and custom `graders`.
pub async fn evaluate_suite(
    target: &impl Target,
    scenarios: &[Scenario],
    graders: &[&dyn Grader],
) -> SuiteReport {
    let mut reports = Vec::with_capacity(scenarios.len());
    for scenario in scenarios {
        reports.push(evaluate_with(target, scenario, graders).await);
    }
    SuiteReport { reports }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(name: &str, pass: bool, reason: &str) -> CheckResult {
        CheckResult {
            check: name.into(),
            pass,
            reason: reason.into(),
        }
    }

    fn report(id: &str, results: Vec<CheckResult>) -> Report {
        Report {
            id: id.into(),
            results,
            error: None,
        }
    }

    fn error_report(id: &str, err: &str) -> Report {
        Report {
            id: id.into(),
            results: Vec::new(),
            error: Some(err.into()),
        }
    }

    #[test]
    fn empty_suite_metrics_and_serde_round_trip() {
        let empty = SuiteReport::default();
        assert_eq!(empty.total(), 0);
        assert_eq!(empty.passed_count(), 0);
        assert_eq!(empty.failed_count(), 0);
        assert_eq!(empty.pass_rate(), 1.0);
        assert!(empty.passed());
        assert!(empty.regressions(&empty).is_empty());

        let suite = SuiteReport {
            reports: vec![
                report("s1", vec![check("c1", true, "ok")]),
                report("s2", vec![check("c1", false, "bad")]),
                error_report("s3", "invalid scenario: empty id"),
            ],
        };
        assert_eq!(suite.total(), 3);
        assert_eq!(suite.passed_count(), 1);
        assert_eq!(suite.failed_count(), 2);
        assert!((suite.pass_rate() - (1.0 / 3.0)).abs() < 1e-12);
        assert!(!suite.passed());

        let json = serde_json::to_string(&suite).unwrap();
        let decoded: SuiteReport = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, suite);
    }

    #[test]
    fn regressions_detect_failures_missing_checks_scenarios_and_play_errors() {
        let baseline = SuiteReport {
            reports: vec![
                report(
                    "clean",
                    vec![check("c1", true, "ok"), check("c2", false, "old fail")],
                ),
                report(
                    "degraded",
                    vec![
                        check("c_fail", true, "passed before"),
                        check("c_drop", true, "present before"),
                    ],
                ),
                report("removed", vec![check("c1", true, "ok")]),
                report("broken_play", vec![check("c1", true, "ok")]),
                error_report("base_errored", "baseline could not play"),
            ],
        };

        let current = SuiteReport {
            reports: vec![
                report(
                    "clean",
                    vec![check("c1", true, "still ok"), check("c2", true, "fixed!")],
                ),
                report("degraded", vec![check("c_fail", false, "broke now")]),
                error_report("broken_play", "harness failed"),
                report("brand_new", vec![check("c1", false, "new failure")]),
            ],
        };

        let regressions = current.regressions(&baseline);
        assert_eq!(
            regressions,
            vec![
                Regression {
                    scenario: "degraded".into(),
                    check: "c_fail".into(),
                    baseline_reason: "passed before".into(),
                    current_reason: "broke now".into(),
                },
                Regression {
                    scenario: "degraded".into(),
                    check: "c_drop".into(),
                    baseline_reason: "present before".into(),
                    current_reason: "missing check".into(),
                },
                Regression {
                    scenario: "removed".into(),
                    check: "<scenario>".into(),
                    baseline_reason: "present".into(),
                    current_reason: "missing".into(),
                },
                Regression {
                    scenario: "broken_play".into(),
                    check: "<play>".into(),
                    baseline_reason: "played".into(),
                    current_reason: "harness failed".into(),
                },
            ]
        );

        let json = serde_json::to_string(&regressions).unwrap();
        let decoded: Vec<Regression> = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, regressions);
    }

    #[test]
    fn clean_pass_and_improvements_produce_zero_regressions() {
        let baseline = SuiteReport {
            reports: vec![
                report("s1", vec![check("c1", true, "ok")]),
                report("s2", vec![check("c1", false, "was broken")]),
            ],
        };
        let current = SuiteReport {
            reports: vec![
                report("s1", vec![check("c1", true, "ok")]),
                report("s2", vec![check("c1", true, "now fixed")]),
            ],
        };
        assert!(current.passed());
        assert_eq!(current.pass_rate(), 1.0);
        assert!(current.regressions(&baseline).is_empty());
    }
}
