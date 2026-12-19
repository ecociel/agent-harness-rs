#![cfg(feature = "eval")]

use std::future::Future;

use ecociel_agent_harness::StopReason;
use ecociel_agent_harness::eval::{
    Check, FnGrader, Grader, JsonFieldGrader, Local, Regression, Scenario, SuiteReport,
    evaluate_suite, evaluate_with,
};
use serde_json::json;

fn poll<F: Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    match fut.as_mut().poll(&mut cx) {
        std::task::Poll::Ready(value) => value,
        std::task::Poll::Pending => panic!("future stayed pending"),
    }
}

fn json_scenario(id: &str, text: &str) -> Scenario {
    let raw = json!({
        "id": id,
        "input": {"messages": [{"role": "user", "content": "produce invoice JSON"}]},
        "pin": {
            "schema": 1,
            "instructions": "",
            "model": "eval",
            "max_turns": 8,
            "max_repairs": 1
        },
        "replies": [{"kind": "answer", "text": text}],
        "tools": [],
        "checks": [
            Check::ReplayMatches,
            Check::StoppedWith { reason: StopReason::Completed }
        ]
    });
    serde_json::from_value(raw).unwrap()
}

#[test]
fn facade_exports_custom_graders_and_suite_regression_gating() {
    let total = JsonFieldGrader::approx("/total", 125.0, 0.5);
    let status = JsonFieldGrader::equals("/status", json!("approved")).with_name("status_approved");
    let non_empty = FnGrader::new("recorded_events", |obs| {
        (!obs.log.is_empty(), format!("{} records", obs.log.len()))
    });
    let graders: [&dyn Grader; 3] = [&total, &status, &non_empty];

    let s1 = json_scenario("inv-1", r#"{"status":"approved","total":125.25}"#);
    let s2 = json_scenario("inv-2", r#"{"status":"approved","total":124.75}"#);

    let single = poll(evaluate_with(&Local, &s1, &graders));
    assert!(single.passed(), "{single:#?}");
    assert_eq!(single.results.len(), 5);

    let baseline = poll(evaluate_suite(&Local, &[s1.clone(), s2], &graders));
    assert!(baseline.passed());
    assert_eq!(baseline.total(), 2);
    assert_eq!(baseline.passed_count(), 2);
    assert_eq!(baseline.failed_count(), 0);
    assert_eq!(baseline.pass_rate(), 1.0);

    let round_trip: SuiteReport =
        serde_json::from_str(&serde_json::to_string(&baseline).unwrap()).unwrap();
    assert_eq!(round_trip, baseline);

    let drifted = json_scenario("inv-2", r#"{"status":"approved","total":130.0}"#);
    let current = poll(evaluate_suite(&Local, &[s1, drifted], &graders));
    assert!(!current.passed());
    assert_eq!(current.pass_rate(), 0.5);

    let regressions: Vec<Regression> = current.regressions(&round_trip);
    assert_eq!(regressions.len(), 1);
    assert_eq!(regressions[0].scenario, "inv-2");
    assert_eq!(regressions[0].check, "json:/total");
}
