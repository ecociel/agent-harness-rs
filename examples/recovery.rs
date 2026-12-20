//! Model error recovery through `DefaultRecover` and primary hook overrides.
//!
//! `DefaultRecover` retries transient failures with deterministic backoff.
//! When `RateLimit` specifies a `retry_after` longer than `max_inline_sleep`, the runner parks instead of sleeping inline.
//! Exhausting `Pin.max_model_attempts` switches to `Pin.fallback_models`, and a primary `recover` hook can override one error class.
//!
//! Run `cargo run --no-default-features --features policies --example recovery`.

#[path = "support/mod.rs"]
mod support;

use std::time::Duration;

use ecociel_agent_harness::{
    Agent, CancelToken, Clock, ErrorClass, Event, HookFuture, Hooks, Journal, MemJournal,
    ModelError, Outcome, Recovery, Role, RunState, Seq, State, StopReason, default_hooks,
    hook_ready,
};

fn main() {
    transient_backoff_retry();
    rate_limit_parks_past_inline_cap();
    fallback_model_and_primary_override();
}

fn transient_backoff_retry() {
    let mut agent = Agent::new(
        MemJournal::new(),
        support::Script::new(vec![
            Err(support::model_error(
                ErrorClass::Transient,
                None,
                "upstream 503",
            )),
            Ok(support::reply("recovered")),
        ]),
        support::Manual::new(0),
    )
    .with_hooks(default_hooks());

    let input = support::input("recover-transient", "hi");
    let Outcome::Done(done) = support::poll(agent.run(&input, &CancelToken::new())).unwrap() else {
        panic!("transient run did not finish");
    };
    let log = support::poll(agent.journal().read(&input.run, Seq::new(0))).unwrap();
    let slept_ms = agent.clock().now().as_millis();

    println!(
        "scenario1 stop {:?} slept_ms {} answer {}",
        done.stop,
        slept_ms,
        answer(&done)
    );
    assert_eq!(done.stop, Some(StopReason::Completed));
    assert_eq!(answer(&done), "recovered");
    assert!(slept_ms >= 200);
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ModelFailed {
            class: ErrorClass::Transient,
            recovery: Recovery::Retry { .. },
            hook: Some(name),
            ..
        } if name == "default_recover"
    )));
}

fn rate_limit_parks_past_inline_cap() {
    let mut agent = Agent::new(
        MemJournal::new(),
        support::Script::new(vec![
            Err(support::model_error(
                ErrorClass::RateLimit,
                Some(Duration::from_secs(60)),
                "retry in 60s",
            )),
            Ok(support::reply("resumed after rate limit")),
        ]),
        support::Manual::new(0),
    )
    .with_hooks(default_hooks())
    .with_max_inline_sleep(Duration::from_secs(5));

    let input = support::input("recover-park", "hi");
    let Outcome::Parked(parked) = support::poll(agent.run(&input, &CancelToken::new())).unwrap()
    else {
        panic!("rate-limited run did not park");
    };
    let retry_secs = parked.retry.as_ref().unwrap().after.as_secs();
    println!(
        "scenario2 parked state={} retry_after={}s clock_ms={}",
        parked.state.as_str(),
        retry_secs,
        agent.clock().now().as_millis()
    );
    assert_eq!(parked.state, State::Compose);
    assert_eq!(retry_secs, 60);
    assert_eq!(agent.clock().now().as_millis(), 0);

    agent.clock().advance(60_000);
    let Outcome::Done(done) = support::poll(agent.run(&input, &CancelToken::new())).unwrap() else {
        panic!("parked run did not finish after clock advance");
    };
    println!("scenario2 resumed answer {}", answer(&done));
    assert_eq!(done.stop, Some(StopReason::Completed));
    assert_eq!(answer(&done), "resumed after rate limit");
}

fn fallback_model_and_primary_override() {
    let mut fallback_input = support::input("recover-fallback", "hi");
    fallback_input.pin.model = "primary".into();
    fallback_input.pin.max_model_attempts = Some(1);
    fallback_input.pin.fallback_models = vec!["backup".into()];

    let mut fallback_agent = Agent::new(
        MemJournal::new(),
        support::Script::new(vec![
            Err(support::model_error(
                ErrorClass::Transient,
                None,
                "primary down",
            )),
            Ok(support::reply("from backup")),
        ]),
        support::Manual::new(0),
    )
    .with_hooks(default_hooks());

    let Outcome::Done(done) =
        support::poll(fallback_agent.run(&fallback_input, &CancelToken::new())).unwrap()
    else {
        panic!("fallback run did not finish");
    };
    let requests = fallback_agent.model().requests();
    let models: Vec<&str> = requests.iter().map(|req| req.model.as_str()).collect();
    let log = support::poll(
        fallback_agent
            .journal()
            .read(&fallback_input.run, Seq::new(0)),
    )
    .unwrap();
    println!("scenario3a models {:?} answer {}", models, answer(&done));
    assert_eq!(models, ["primary", "backup"]);
    assert_eq!(answer(&done), "from backup");
    assert!(log.iter().any(|rec| matches!(
        &rec.event,
        Event::ModelFailed {
            recovery: Recovery::Fallback { model, .. },
            hook: Some(name),
            ..
        } if model == "backup" && name == "default_recover"
    )));

    let mut override_input = support::input("recover-override", "hi");
    override_input.pin.max_model_attempts = Some(4);
    let mut override_agent = Agent::new(
        MemJournal::new(),
        support::Script::new(vec![
            Err(support::model_error(
                ErrorClass::Transient,
                None,
                "brief blip",
            )),
            Err(support::model_error(
                ErrorClass::RateLimit,
                Some(Duration::from_secs(1)),
                "quota hit",
            )),
            Ok(support::reply("never reached")),
        ]),
        support::Manual::new(0),
    )
    .with_hooks(default_hooks())
    .with_hook("fail_fast", StopRateLimit);

    let Outcome::Done(stopped) =
        support::poll(override_agent.run(&override_input, &CancelToken::new())).unwrap()
    else {
        panic!("override run did not finish");
    };
    let override_log = support::poll(
        override_agent
            .journal()
            .read(&override_input.run, Seq::new(0)),
    )
    .unwrap();
    println!(
        "scenario3b state={} remaining={}",
        stopped.state.as_str(),
        override_agent.model().remaining()
    );
    assert_eq!(stopped.state, State::Failed);
    assert_eq!(stopped.stop, Some(StopReason::Failed));
    assert_eq!(override_agent.model().remaining(), 1);
    assert!(override_log.iter().any(|rec| matches!(
        &rec.event,
        Event::ModelFailed {
            class: ErrorClass::Transient,
            recovery: Recovery::Retry { .. },
            hook: Some(name),
            ..
        } if name == "default_recover"
    )));
    assert!(override_log.iter().any(|rec| matches!(
        &rec.event,
        Event::ModelFailed {
            class: ErrorClass::RateLimit,
            recovery: Recovery::GiveUp,
            hook: Some(name),
            ..
        } if name == "fail_fast"
    )));
}

fn answer(state: &RunState) -> &str {
    state
        .history
        .iter()
        .rev()
        .find(|message| message.role == Role::Assistant && message.tool_calls.is_empty())
        .unwrap()
        .content
        .as_str()
}

struct StopRateLimit;

impl Hooks for StopRateLimit {
    fn recover<'a>(
        &'a self,
        _: &'a RunState,
        err: &'a ModelError,
    ) -> HookFuture<'a, Option<Recovery>> {
        hook_ready((err.class == ErrorClass::RateLimit).then_some(Recovery::GiveUp))
    }
}
