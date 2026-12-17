//! Default recovery when no `Hooks::recover` answers.
//!
//! Decisions are journaled on `ModelFailed`. Fold only replays them; this
//! module is not called on resume.

use std::time::Duration;

use crate::{ErrorClass, ModelError, Recovery, RunId, RunState};

/// Attempts when `Pin.max_model_attempts` is unset.
pub const DEFAULT_ATTEMPTS: u32 = 3;

const BASE_MS: u64 = 200;
const MAX_MS: u64 = 20_000;

/// Chooses a recovery from the pin and the folded attempt count.
pub fn default_recover(state: &RunState, err: &ModelError) -> Recovery {
    if err.class == ErrorClass::ContextLength {
        return context_length(state);
    }
    if !retryable(err.class) {
        return Recovery::GiveUp;
    }
    let pin = state.pin.as_ref();
    let attempts = pin
        .and_then(|pin| pin.max_model_attempts)
        .unwrap_or(DEFAULT_ATTEMPTS);
    let fallbacks = pin.map(|pin| pin.fallback_models.as_slice()).unwrap_or(&[]);
    let n = state.model_attempts;

    if let Some(current) = state.model_override.as_deref() {
        return next_fallback(fallbacks, current);
    }

    if n < attempts {
        return Recovery::Retry {
            after: delay(state, err, n),
        };
    }
    match fallbacks.first() {
        Some(model) => Recovery::Fallback {
            model: model.clone(),
        },
        None => Recovery::GiveUp,
    }
}

/// One retry so the runner can compact, and only when the pin turned that on
/// and this turn has not already compacted. A second context-length gives up.
fn context_length(state: &RunState) -> Recovery {
    let on = state
        .pin
        .as_ref()
        .is_some_and(|pin| pin.compact_tokens.is_some());
    let blocked = state.block_through == Some(state.turn);
    if on && !blocked && crate::compact::cut(&state.history).is_some() {
        return Recovery::Retry {
            after: Duration::ZERO,
        };
    }
    Recovery::GiveUp
}

fn retryable(class: ErrorClass) -> bool {
    matches!(
        class,
        ErrorClass::Transient | ErrorClass::RateLimit | ErrorClass::Unknown
    )
}

fn delay(state: &RunState, err: &ModelError, attempt: u32) -> Duration {
    if err.class == ErrorClass::RateLimit
        && let Some(after) = err.retry_after
    {
        return after;
    }
    backoff(&state.id, attempt)
}

/// Exponential backoff capped at [`MAX_MS`], plus jitter derived from the run
/// id and attempt so a replay picks the same delay.
fn backoff(run: &RunId, attempt: u32) -> Duration {
    let exp = u32::min(attempt.saturating_sub(1), 20);
    let grown = BASE_MS.saturating_mul(1u64.checked_shl(exp).unwrap_or(u64::MAX));
    let d = u64::min(grown, MAX_MS);
    let span = d / 2 + 1;
    let jitter = jitter(run, attempt) % span;
    Duration::from_millis(d.saturating_add(jitter))
}

fn jitter(run: &RunId, attempt: u32) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in run.as_str().as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^= u64::from(attempt);
    h.wrapping_mul(0x100000001b3)
}

fn next_fallback(fallbacks: &[String], current: &str) -> Recovery {
    let Some(i) = fallbacks.iter().position(|model| model == current) else {
        return Recovery::GiveUp;
    };
    match fallbacks.get(i.saturating_add(1)) {
        Some(model) => Recovery::Fallback {
            model: model.clone(),
        },
        None => Recovery::GiveUp,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Pin, Usage};

    fn state(attempts: u32) -> RunState {
        let mut s = RunState::new(RunId::new("r1"));
        s.model_attempts = attempts;
        s.pin = Some(Pin {
            schema: 1,
            instructions: String::new(),
            model: "main".into(),
            max_turns: 8,
            max_repairs: 1,
            max_tokens: None,
            budget_tokens: None,
            temperature: None,
            tools: Default::default(),
            max_child_depth: None,
            max_children: None,
            max_repeat_calls: None,
            max_model_attempts: Some(2),
            fallback_models: vec!["backup".into()],
            compact_tokens: None,
        });
        s
    }

    fn err(class: ErrorClass, retry_after: Option<Duration>) -> ModelError {
        ModelError {
            class,
            retry_after,
            usage: Usage::default(),
            message: "down".into(),
        }
    }

    #[test]
    fn context_length_gives_up() {
        let s = state(1);
        assert_eq!(
            default_recover(&s, &err(ErrorClass::ContextLength, None)),
            Recovery::GiveUp
        );
    }

    #[test]
    fn rate_limit_prefers_retry_after() {
        let s = state(1);
        let after = Duration::from_secs(5);
        assert_eq!(
            default_recover(&s, &err(ErrorClass::RateLimit, Some(after))),
            Recovery::Retry { after }
        );
    }

    #[test]
    fn exhausted_attempts_fall_back() {
        let s = state(2);
        assert_eq!(
            default_recover(&s, &err(ErrorClass::Transient, None)),
            Recovery::Fallback {
                model: "backup".into()
            }
        );
    }

    #[test]
    fn a_failed_fallback_gives_up_when_the_list_ends() {
        let mut s = state(3);
        s.model_override = Some("backup".into());
        assert_eq!(
            default_recover(&s, &err(ErrorClass::Transient, None)),
            Recovery::GiveUp
        );
    }

    #[test]
    fn backoff_is_stable_for_the_same_run() {
        let a = backoff(&RunId::new("r1"), 2);
        let b = backoff(&RunId::new("r1"), 2);
        assert_eq!(a, b);
        assert!(a >= Duration::from_millis(200));
    }
}
