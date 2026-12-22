//! Default recovery policy hook.
//!
//! Decisions are journaled on `ModelFailed`. Fold only replays them; this
//! module is not called on resume.

use std::time::Duration;

use ecociel_agent_core::{
    ErrorClass, HookFuture, Hooks, ModelError, Recovery, RunId, RunState, hook_ready,
};

/// Attempts when `Pin.max_model_attempts` is unset.
pub const DEFAULT_ATTEMPTS: u32 = 3;

const BASE_MS: u64 = 200;
const MAX_MS: u64 = 20_000;

/// Exponential backoff, fallback-model progression, and one-shot context-length
/// compaction retry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DefaultRecover {
    pub default_attempts: u32,
    pub base_delay: Duration,
    pub max_delay: Duration,
    pub compact_on_context_length: bool,
}

impl DefaultRecover {
    pub fn new() -> Self {
        Self {
            default_attempts: DEFAULT_ATTEMPTS,
            base_delay: Duration::from_millis(BASE_MS),
            max_delay: Duration::from_millis(MAX_MS),
            compact_on_context_length: true,
        }
    }

    pub fn with_default_attempts(mut self, default_attempts: u32) -> Self {
        self.default_attempts = default_attempts;
        self
    }

    pub fn with_base_delay(mut self, base_delay: Duration) -> Self {
        self.base_delay = base_delay;
        self
    }

    pub fn with_max_delay(mut self, max_delay: Duration) -> Self {
        self.max_delay = max_delay;
        self
    }

    pub fn with_compact_on_context_length(mut self, compact_on_context_length: bool) -> Self {
        self.compact_on_context_length = compact_on_context_length;
        self
    }

    /// Chooses a recovery from the pin and the folded attempt count.
    pub fn decide(&self, state: &RunState, err: &ModelError) -> Recovery {
        if err.class == ErrorClass::ContextLength {
            return self.context_length(state);
        }
        if !retryable(err.class) {
            return Recovery::GiveUp;
        }
        let pin = state.pin.as_ref();
        let attempts = pin
            .and_then(|pin| pin.max_model_attempts)
            .unwrap_or(self.default_attempts);
        let fallbacks = pin.map(|pin| pin.fallback_models.as_slice()).unwrap_or(&[]);
        let n = state.model_attempts;

        if state.model_override.is_some() {
            return next_fallback(fallbacks, state.fallback_index);
        }

        if n < attempts {
            return Recovery::Retry {
                after: self.delay(state, err, n),
            };
        }
        match fallbacks.first() {
            Some(model) => Recovery::Fallback {
                model: model.clone(),
                at: Some(0),
            },
            None => Recovery::GiveUp,
        }
    }

    /// Asks for one compaction a turn. The compactor alone knows whether the
    /// history can shrink, and the runner ends the run when it has no plan.
    fn context_length(&self, state: &RunState) -> Recovery {
        if !self.compact_on_context_length {
            return Recovery::GiveUp;
        }
        let on = state
            .pin
            .as_ref()
            .is_some_and(|pin| pin.compact_tokens.is_some());
        let blocked = state.block_through.is_some_and(|b| b >= state.turn);
        if on && !blocked {
            return Recovery::Retry {
                after: Duration::ZERO,
            };
        }
        Recovery::GiveUp
    }

    fn delay(&self, state: &RunState, err: &ModelError, attempt: u32) -> Duration {
        if err.class == ErrorClass::RateLimit
            && let Some(after) = err.retry_after
        {
            return after;
        }
        self.backoff(&state.id, attempt)
    }

    fn backoff(&self, run: &RunId, attempt: u32) -> Duration {
        let base_ms = u64::try_from(self.base_delay.as_millis()).unwrap_or(u64::MAX);
        let max_ms = u64::try_from(self.max_delay.as_millis()).unwrap_or(u64::MAX);
        let exp = u32::min(attempt.saturating_sub(1), 20);
        let grown = base_ms.saturating_mul(1u64.checked_shl(exp).unwrap_or(u64::MAX));
        let d = u64::min(grown, max_ms);
        let span = d / 2 + 1;
        let jitter = jitter(run, attempt) % span;
        Duration::from_millis(d.saturating_add(jitter))
    }
}

impl Default for DefaultRecover {
    fn default() -> Self {
        Self::new()
    }
}

impl Hooks for DefaultRecover {
    fn recover<'a>(
        &'a self,
        state: &'a RunState,
        err: &'a ModelError,
    ) -> HookFuture<'a, Option<Recovery>> {
        hook_ready(Some(self.decide(state, err)))
    }
}

/// Chooses a recovery using [`DefaultRecover::new`].
pub fn default_recover(state: &RunState, err: &ModelError) -> Recovery {
    DefaultRecover::new().decide(state, err)
}

fn retryable(class: ErrorClass) -> bool {
    matches!(
        class,
        ErrorClass::Transient | ErrorClass::RateLimit | ErrorClass::Unknown
    )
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

fn next_fallback(fallbacks: &[String], at: Option<u32>) -> Recovery {
    let Some(i) = at else {
        return Recovery::GiveUp;
    };
    let next = i.saturating_add(1);
    match fallbacks.get(next as usize) {
        Some(model) => Recovery::Fallback {
            model: model.clone(),
            at: Some(next),
        },
        None => Recovery::GiveUp,
    }
}

#[cfg(test)]
mod tests {
    use ecociel_agent_core::{Message, Pin, Role, Usage};

    use super::*;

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
            meta: Default::default(),
            response_format: None,
            texts: Default::default(),
            stop_on_reject: false,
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
                model: "backup".into(),
                at: Some(0),
            }
        );
    }

    #[test]
    fn a_failed_fallback_gives_up_when_the_list_ends() {
        let mut s = state(3);
        s.model_override = Some("backup".into());
        s.fallback_index = Some(0);
        assert_eq!(
            default_recover(&s, &err(ErrorClass::Transient, None)),
            Recovery::GiveUp
        );
    }

    #[test]
    fn duplicate_fallbacks_advance_by_index() {
        let mut s = state(2);
        s.pin.as_mut().unwrap().fallback_models = vec!["same".into(), "same".into()];
        assert_eq!(
            default_recover(&s, &err(ErrorClass::Transient, None)),
            Recovery::Fallback {
                model: "same".into(),
                at: Some(0),
            }
        );
        s.model_override = Some("same".into());
        s.fallback_index = Some(0);
        assert_eq!(
            default_recover(&s, &err(ErrorClass::Transient, None)),
            Recovery::Fallback {
                model: "same".into(),
                at: Some(1),
            }
        );
        s.fallback_index = Some(1);
        assert_eq!(
            default_recover(&s, &err(ErrorClass::Transient, None)),
            Recovery::GiveUp
        );
    }

    #[test]
    fn backoff_is_stable_for_the_same_run() {
        let policy = DefaultRecover::new();
        let a = policy.backoff(&RunId::new("r1"), 2);
        let b = policy.backoff(&RunId::new("r1"), 2);
        assert_eq!(a, b);
        assert!(a >= Duration::from_millis(200));
    }

    #[test]
    fn default_recover_hook_honors_custom_parameters() {
        let ready = |fut: HookFuture<'_, Option<Recovery>>| {
            let mut fut = fut;
            let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
            match fut.as_mut().poll(&mut cx) {
                std::task::Poll::Ready(value) => value,
                std::task::Poll::Pending => panic!("hook future stayed pending"),
            }
        };
        let mut s = state(1);
        s.pin.as_mut().unwrap().max_model_attempts = None;
        s.pin.as_mut().unwrap().fallback_models.clear();
        let policy = DefaultRecover::new()
            .with_default_attempts(1)
            .with_base_delay(Duration::from_millis(50))
            .with_max_delay(Duration::from_millis(100))
            .with_compact_on_context_length(false);
        assert_eq!(
            ready(Hooks::recover(
                &policy,
                &s,
                &err(ErrorClass::Transient, None)
            )),
            Some(Recovery::GiveUp)
        );

        s.pin.as_mut().unwrap().compact_tokens = Some(1);
        s.turn = 1;
        s.history = (0..10)
            .map(|i| Message {
                role: Role::User,
                content: format!("m{i}"),
                parts: Vec::new(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                name: None,
                source: None,
                opaque: None,
            })
            .collect();
        assert_eq!(
            ready(Hooks::recover(
                &policy,
                &s,
                &err(ErrorClass::ContextLength, None)
            )),
            Some(Recovery::GiveUp)
        );
        assert_eq!(
            ready(Hooks::recover(
                &DefaultRecover::new(),
                &s,
                &err(ErrorClass::ContextLength, None)
            )),
            Some(Recovery::Retry {
                after: Duration::ZERO
            })
        );
    }
}
