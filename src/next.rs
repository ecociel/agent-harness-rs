//! The next step, decided from folded state and the current time. Deciding
//! does no IO and reads no clock, so the same state and time give the same step.

use std::time::Duration;

use crate::{CallId, CallState, Decision, EventKind, RunState, State, StopReason, Timestamp};

/// A retry longer than this parks the run instead of holding a worker.
const LONG_RETRY: Duration = Duration::from_secs(30);

#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    Start,
    Compose,
    LoseModel,
    Gate { calls: Vec<CallId> },
    Execute { calls: Vec<CallId> },
    LoseTools { calls: Vec<CallId> },
    Verify { output: String },
    Close,
    Park,
    End,
    Limit { reason: StopReason },
}

impl Step {
    /// The kind of event the runner records for this step. `Park` and `End` record nothing.
    pub fn records(&self) -> Option<EventKind> {
        Some(match self {
            Step::Start => EventKind::RunStarted,
            Step::Compose => EventKind::ModelStarted,
            Step::LoseModel => EventKind::ModelLost,
            Step::Gate { .. } => EventKind::ToolGated,
            Step::Execute { .. } => EventKind::ToolStarted,
            Step::LoseTools { .. } => EventKind::ToolLost,
            Step::Verify { .. } => EventKind::OutputChecked,
            Step::Close => EventKind::RunEnded,
            Step::Limit { .. } => EventKind::RunStopping,
            Step::Park | Step::End => return None,
        })
    }
}

/// Decides what the runner does next. Never panics, terminal states included.
pub fn next(s: &RunState, now: Timestamp) -> Step {
    let retrying = s.retry.as_ref().is_some_and(|r| {
        let after = u64::try_from(r.after.as_millis()).unwrap_or(u64::MAX);
        r.after > LONG_RETRY && now.as_millis() < r.at.as_millis().saturating_add(after)
    });
    let capped = s.pin.as_ref().is_some_and(|p| s.turn >= p.max_turns);
    match s.state {
        State::Start => Step::Start,
        State::Compose if retrying => Step::Park,
        State::Compose if capped => Step::Limit {
            reason: StopReason::MaxTurns,
        },
        State::Compose => Step::Compose,
        State::Model => Step::LoseModel,
        State::Gate => Step::Gate {
            calls: open(s, |c| c.decision.is_none()),
        },
        State::Tools => match open(s, |c| c.started.is_some()) {
            lost if lost.is_empty() => Step::Execute {
                calls: open(s, |c| {
                    c.decision == Some(Decision::Allow) && c.started.is_none()
                }),
            },
            calls => Step::LoseTools { calls },
        },
        State::Verify => Step::Verify {
            output: s
                .history
                .last()
                .map(|m| m.content.clone())
                .unwrap_or_default(),
        },
        State::Suspended => Step::Park,
        State::Closing => Step::Close,
        State::Done | State::Stopped | State::Failed => Step::End,
    }
}

/// Ids of the calls with no outcome that match `keep`, in batch order.
fn open(s: &RunState, keep: impl Fn(&CallState) -> bool) -> Vec<CallId> {
    let open = s.calls.iter().filter(|c| c.outcome.is_none() && keep(c));
    open.map(|c| c.call.id.clone()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fold::tests::journal;
    use crate::{EDGES, ErrorClass, Event, PendingRetry, Recovery, RunId, fold, fold_one};

    fn records_an_edge(from: State, step: &Step) -> bool {
        match step.records() {
            Some(kind) => EDGES.iter().any(|e| (e.0, e.1) == (from, kind)),
            None => matches!(step, Step::Park | Step::End),
        }
    }

    #[test]
    fn every_prefix_steps_along_an_edge() {
        let (run, (j, _)) = (RunId::new("r1"), journal());
        for n in 0..=j.len() {
            let s = fold(&run, &j[..n]).unwrap();
            for now in [0, u64::MAX].map(Timestamp::new) {
                let step = next(&s, now);
                assert!(
                    records_an_edge(s.state, &step),
                    "{n}: {:?} {step:?}",
                    s.state
                );
            }
        }
    }

    #[test]
    fn each_state_picks_its_step() {
        let (run, (j, _)) = (RunId::new("r1"), journal());
        let ids = |ids: &[&str]| ids.iter().map(|id| CallId::new(*id)).collect();
        #[rustfmt::skip]
        let want = [
            (0, Step::Start), (3, Step::LoseModel), (5, Step::Execute { calls: ids(&["c1"]) }),
            (11, Step::Verify { output: "ok".into() }), (17, Step::Gate { calls: ids(&["c3"]) }),
            (18, Step::Execute { calls: ids(&["c2", "c3"]) }), (21, Step::LoseTools { calls: ids(&["c3"]) }),
            (22, Step::Park), (25, Step::Compose), (35, Step::Close), (36, Step::End),
        ];
        for (n, step) in want {
            let s = fold(&run, &j[..n]).unwrap();
            assert_eq!(next(&s, Timestamp::new(0)), step, "prefix {n}");
        }
    }

    #[test]
    fn a_long_retry_parks_until_it_is_due() {
        let (run, (j, _)) = (RunId::new("r1"), journal());
        let s = fold(&run, &j[..14]).unwrap();
        let (at, after) = (Timestamp::new(1_000), Duration::from_secs(60));
        assert_eq!(s.retry, Some(PendingRetry { at, after }));
        assert_eq!((s.state, s.waits.len()), (State::Compose, 0));
        let step = |ms| next(&s, Timestamp::new(ms));
        assert_eq!((step(1_000), step(60_999)), (Step::Park, Step::Park));
        assert_eq!(step(61_000).records(), Some(EventKind::ModelStarted));

        for secs in [1, 30] {
            let recovery = Recovery::Retry {
                after: Duration::from_secs(secs),
            };
            let class = ErrorClass::Transient;
            let mut short = j[13].clone();
            short.event = Event::ModelFailed {
                turn: 1,
                class,
                recovery,
            };
            let s = fold(&run, &j[..13]).and_then(|s| fold_one(s, &short));
            assert_eq!(next(&s.unwrap(), at), Step::Compose, "{secs}s");
        }
    }

    #[test]
    fn terminal_states_end() {
        for state in [State::Done, State::Stopped, State::Failed] {
            let s = RunState {
                state,
                ..RunState::new(RunId::new("r1"))
            };
            assert_eq!(next(&s, Timestamp::new(0)), Step::End);
        }
    }

    #[test]
    fn the_turn_cap_stops_from_compose() {
        let (run, (j, _)) = (RunId::new("r1"), journal());
        let compose = fold(&run, &j[..2]).unwrap();
        let at = |turn| {
            next(
                &RunState {
                    turn,
                    ..compose.clone()
                },
                Timestamp::new(0),
            )
        };
        let limit = Step::Limit {
            reason: StopReason::MaxTurns,
        };
        assert_eq!((at(7), at(8)), (Step::Compose, limit.clone()));
        assert!(records_an_edge(State::Compose, &limit));
    }
}
