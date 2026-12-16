//! Run state folded from the journal. Folding does no IO, reads no clock and
//! uses no randomness, so a replay always rebuilds the same state.

use std::collections::BTreeMap;
use std::time::Duration;

use crate::{
    CallId, ChildKey, Completion, Decision, EDGES, Effect, Epoch, Event, HarnessError, Message,
    ParentRef, Pin, Recorded, Recovery, Role, RunId, Seq, State, StopReason, Timestamp, ToolCall,
    ToolOutcome, Usage, Verdict, Wait, WaitId,
};

pub type FoldError = HarnessError;

const LONG_RETRY: Duration = Duration::from_secs(30);

#[derive(Clone, Debug, PartialEq)]
pub struct PendingModel {
    pub turn: u32,
    pub attempt: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CallState {
    pub call: ToolCall,
    pub decision: Option<Decision>,
    pub started: Option<Effect>,
    pub outcome: Option<ToolOutcome>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChildState {
    pub key: ChildKey,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RunState {
    pub id: RunId,
    pub state: State,
    pub seq: Seq,
    pub epoch: Epoch,
    pub pin: Option<Pin>,
    pub parent: Option<ParentRef>,
    pub history: Vec<Message>,
    pub turn: u32,
    pub pending_model: Option<PendingModel>,
    pub calls: Vec<CallState>,
    pub waits: Vec<Wait>,
    pub children: BTreeMap<RunId, ChildState>,
    pub undelivered: Vec<Completion>,
    pub stop: Option<StopReason>,
    pub usage: Usage,
    /// Revisions requested by output checks, compared against `Pin::max_repairs`.
    pub repairs: u32,
}

impl RunState {
    pub fn new(id: RunId) -> Self {
        Self {
            id,
            state: State::Start,
            seq: Seq::new(0),
            epoch: Epoch::new(0),
            pin: None,
            parent: None,
            history: Vec::new(),
            turn: 0,
            pending_model: None,
            calls: Vec::new(),
            waits: Vec::new(),
            children: BTreeMap::new(),
            undelivered: Vec::new(),
            stop: None,
            usage: Usage::default(),
            repairs: 0,
        }
    }
}

/// Rebuilds state from a journal prefix. `fold(&[])` is `RunState::new(id)`.
pub fn fold(id: &RunId, events: &[Recorded]) -> Result<RunState, FoldError> {
    events.iter().try_fold(RunState::new(id.clone()), fold_one)
}

/// Applies one recorded event. Rejects an event whose edge is not in `EDGES`,
/// whose seq does not follow the state's, or whose destination is not in its row.
pub fn fold_one(mut s: RunState, rec: &Recorded) -> Result<RunState, FoldError> {
    let (from, kind) = (s.state, rec.event.kind());
    let event = kind.as_str();
    let illegal = move || HarnessError::IllegalTransition { from, event };
    let row = EDGES
        .iter()
        .find(|e| (e.0, e.1) == (from, kind))
        .ok_or_else(illegal)?
        .2;
    if s.seq.as_u64().checked_add(1) != Some(rec.seq.as_u64()) {
        return Err(illegal());
    }

    let to = match &rec.event {
        Event::RunStarted { input, pin, parent } => {
            s.pin = Some(pin.clone());
            s.parent = parent.clone();
            s.history = input.messages.clone();
            State::Compose
        }
        Event::RunClaimed { epoch } => {
            if *epoch <= s.epoch {
                return Err(HarnessError::Fenced(s.epoch));
            }
            s.epoch = *epoch;
            if matches!(from, State::Gate | State::Tools) {
                for c in s
                    .calls
                    .iter_mut()
                    .filter(|c| c.outcome.is_none() && c.started.is_none())
                {
                    c.decision = None;
                }
                settle(&mut s)
            } else {
                from
            }
        }
        Event::HistoryEdited { edit, .. } => {
            let range = edit.from as usize..edit.to as usize;
            if s.history.get(range.clone()).is_none() {
                return Err(illegal());
            }
            s.history.splice(range, edit.insert.iter().cloned());
            State::Compose
        }
        Event::ModelStarted { turn, attempt, .. } => {
            let (turn, attempt) = (*turn, *attempt);
            if attempt == 0 {
                s.turn = s.turn.saturating_add(1);
            }
            s.pending_model = Some(PendingModel { turn, attempt });
            State::Model
        }
        Event::ModelDone { reply, usage, .. } => {
            s.usage = s.usage.add(usage);
            s.pending_model = None;
            s.history.push(reply.clone());
            if reply.tool_calls.is_empty() {
                State::Verify
            } else {
                s.calls = reply
                    .tool_calls
                    .iter()
                    .map(|call| CallState {
                        call: call.clone(),
                        decision: None,
                        started: None,
                        outcome: None,
                    })
                    .collect();
                settle(&mut s)
            }
        }
        Event::ModelFailed { recovery, .. } => {
            s.pending_model = None;
            match recovery {
                Recovery::GiveUp => {
                    s.stop = Some(StopReason::Failed);
                    s.calls.clear();
                    s.waits.clear();
                    State::Closing
                }
                Recovery::Retry { after } if *after > LONG_RETRY => {
                    let after = u64::try_from(after.as_millis()).unwrap_or(u64::MAX);
                    s.waits.push(Wait::Timer {
                        id: WaitId::new(format!("timer-{}", rec.seq)),
                        until: Timestamp::new(rec.at.as_millis().saturating_add(after)),
                    });
                    State::Suspended
                }
                Recovery::Retry { .. } | Recovery::Fallback { .. } => State::Compose,
            }
        }
        Event::ModelLost { .. } => {
            s.pending_model = None;
            State::Compose
        }
        Event::ToolGated { call, decision, .. } => {
            let c = call_mut(&mut s.calls, call).ok_or_else(illegal)?;
            c.decision = Some(decision.clone());
            match decision {
                Decision::Deny { reason } => {
                    let reason = reason.clone();
                    c.outcome = Some(ToolOutcome::Denied { reason });
                }
                Decision::Await { wait } => s.waits.push(wait.clone()),
                Decision::Allow | Decision::Halt { .. } => {}
            }
            if let Decision::Halt { reason } = decision {
                s.stop = Some(*reason);
                s.waits.clear();
                close_batch(&mut s);
                State::Closing
            } else {
                settle(&mut s)
            }
        }
        Event::ToolStarted { call, effect, .. } => {
            call_mut(&mut s.calls, call).ok_or_else(illegal)?.started = Some(*effect);
            State::Tools
        }
        Event::ToolDone { call, outcome } => {
            call_mut(&mut s.calls, call).ok_or_else(illegal)?.outcome = Some(outcome.clone());
            settle(&mut s)
        }
        Event::ToolLost { call } => {
            let c = call_mut(&mut s.calls, call).ok_or_else(illegal)?;
            match c.started.take() {
                Some(Effect::Read | Effect::Idempotent | Effect::Atomic) => c.decision = None,
                Some(Effect::Once) | None => s.waits.push(Wait::UnknownOutcome {
                    id: WaitId::new(format!("lost-{}", rec.seq)),
                    call: call.clone(),
                }),
            }
            settle(&mut s)
        }
        Event::WaitResolved { wait, signal } => {
            let Some(at) = s.waits.iter().position(|w| w.id() == wait) else {
                return Err(HarnessError::StaleSignal);
            };
            match s.waits.remove(at) {
                Wait::UnknownOutcome { call, .. } if !signal.rerun => {
                    if let Some(c) = call_mut(&mut s.calls, &call) {
                        let content = signal.value.clone().unwrap_or_default();
                        c.outcome = Some(ToolOutcome::Ok { content });
                        c.started = None;
                    }
                }
                Wait::Approval { call, .. }
                | Wait::Connector { call, .. }
                | Wait::UnknownOutcome { call, .. } => {
                    if let Some(c) = call_mut(&mut s.calls, &call) {
                        c.decision = None;
                    }
                }
                Wait::User { .. } | Wait::Timer { .. } | Wait::Child { .. } => {}
            }
            settle(&mut s)
        }
        Event::OutputChecked { verdict } => {
            s.stop = match verdict {
                Verdict::Accept => Some(StopReason::Completed),
                Verdict::Block { .. } => Some(StopReason::Guardrail),
                Verdict::Revise { output } => {
                    s.repairs = s.repairs.saturating_add(1);
                    let over = s.repairs > s.pin.as_ref().map_or(0, |p| p.max_repairs);
                    if !over {
                        s.history.push(message(Role::User, output.clone()));
                    }
                    over.then_some(StopReason::MaxRepairs)
                }
            };
            s.stop.map_or(State::Compose, |_| State::Closing)
        }
        Event::RunStopping { reason } => {
            s.stop = Some(*reason);
            s.waits.clear();
            s.calls.clear();
            s.pending_model = None;
            State::Closing
        }
        Event::RunEnded { .. } => match s.stop {
            Some(StopReason::Completed) => State::Done,
            Some(StopReason::Failed) => State::Failed,
            _ => State::Stopped,
        },
        Event::ChildSpawned { .. }
        | Event::ChildSteered { .. }
        | Event::ChildCancelRequested { .. }
        | Event::ChildCompleted { .. }
        | Event::CompletionDelivered { .. } => return Err(illegal()),
    };

    if !row.contains(&to) {
        return Err(illegal());
    }
    s.state = to;
    s.seq = rec.seq;
    Ok(s)
}

fn call_mut<'a>(calls: &'a mut [CallState], id: &CallId) -> Option<&'a mut CallState> {
    calls.iter_mut().find(|c| c.call.id == *id)
}

/// The only place a tool batch picks its next state.
fn settle(s: &mut RunState) -> State {
    let open = || s.calls.iter().filter(|c| c.outcome.is_none());
    if open().any(|c| c.started.is_some()) {
        return State::Tools;
    }
    if open().any(|c| c.decision.is_none()) {
        return State::Gate;
    }
    if !s.waits.is_empty() {
        return State::Suspended;
    }
    if open().any(|c| c.decision == Some(Decision::Allow)) {
        return State::Tools;
    }
    close_batch(s);
    State::Compose
}

/// Answers every call in the history and empties the batch.
fn close_batch(s: &mut RunState) {
    for c in s.calls.drain(..) {
        let content = match c.outcome {
            Some(ToolOutcome::Ok { content }) => content,
            Some(ToolOutcome::Denied { .. }) => "denied".into(),
            _ => "skipped".into(),
        };
        s.history.push(Message {
            tool_call_id: Some(c.call.id),
            name: Some(c.call.name),
            ..message(Role::Tool, content)
        });
    }
}

fn message(role: Role, content: String) -> Message {
    Message {
        role,
        content,
        parts: Vec::new(),
        tool_calls: Vec::new(),
        tool_call_id: None,
        name: None,
        source: None,
        opaque: None,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::{ErrorClass, HistoryEdit, IdemKey, Request, RunInput, Signal};

    const AT: u64 = 1_000;

    #[rustfmt::skip]
    fn rec(seq: u64, event: Event) -> Recorded {
        Recorded { schema: crate::SCHEMA_VERSION, seq: Seq::new(seq), at: Timestamp::new(AT), event }
    }

    /// One run: each entry and the state it must land on. Seq is position + 1.
    #[rustfmt::skip]
    fn journal() -> Vec<(Recorded, State)> {
        use State as S;
        let msg = |role, text: &str| message(role, text.into());
        let model = |attempt| Event::ModelStarted { turn: 1, attempt, request: Request { model: "m".into(),
            messages: vec![], tools: vec![], max_tokens: None, temperature: None } };
        let reply = |calls: &[&str]| Event::ModelDone { turn: 1, usage: Usage { input: 2, output: 1, ..Usage::default() },
            reply: Message { tool_calls: calls.iter().map(|id| ToolCall { id: CallId::new(*id), name: "grep".into(),
                arguments: json!({}) }).collect(), ..msg(Role::Assistant, "ok") } };
        let allow = |call| Event::ToolGated { call: CallId::new(call), decision: Decision::Allow, by: None, tags: vec![] };
        let start = |call, effect| Event::ToolStarted { call: CallId::new(call), effect, key: IdemKey::new(call) };
        let resolved = |wait, value: Option<&str>| Event::WaitResolved { wait: WaitId::new(wait),
            signal: Signal { value: value.map(Into::into), ..Signal::default() } };
        let failed = |recovery| Event::ModelFailed { turn: 1, class: ErrorClass::Transient, recovery };
        let pin = Pin { schema: 1, instructions: String::new(), model: "m".into(), max_turns: 8,
            max_repairs: 1, max_tokens: None, temperature: None, tools: BTreeMap::new() };
        let kb = HistoryEdit { from: 0, to: 0, insert: vec![msg(Role::System, "kb")], source: None };
        let script = vec![
            (Event::RunStarted { input: RunInput { messages: vec![msg(Role::User, "hi")] }, pin, parent: None }, S::Compose),
            (Event::HistoryEdited { hook: "memory".into(), edit: kb }, S::Compose),
            (model(0), S::Model),
            (reply(&["c1"]), S::Gate),
            (allow("c1"), S::Tools),
            (start("c1", Effect::Read), S::Tools),
            (Event::ToolDone { call: CallId::new("c1"), outcome: ToolOutcome::Ok { content: "42".into() } }, S::Compose),
            (model(0), S::Model),
            (Event::ModelLost { turn: 2 }, S::Compose),
            (model(1), S::Model),
            (reply(&[]), S::Verify),
            (Event::OutputChecked { verdict: Verdict::Revise { output: "shorter".into() } }, S::Compose),
            (model(0), S::Model),
            (failed(Recovery::Retry { after: Duration::from_secs(60) }), S::Suspended),
            (resolved("timer-14", None), S::Compose),
            (model(1), S::Model),
            (reply(&["c2"]), S::Gate),
            (allow("c2"), S::Tools),
            (start("c2", Effect::Once), S::Tools),
            (Event::ToolLost { call: CallId::new("c2") }, S::Suspended),
            (Event::RunClaimed { epoch: Epoch::new(1) }, S::Suspended),
            (resolved("lost-20", Some("sent")), S::Compose),
            (model(0), S::Model),
            (failed(Recovery::GiveUp), S::Closing),
            (Event::RunEnded { reason: StopReason::Failed, output: None }, S::Failed),
        ];
        script.into_iter().zip(1..).map(|((event, state), seq)| (rec(seq, event), state)).collect()
    }

    fn recs() -> Vec<Recorded> {
        journal().into_iter().map(|(r, _)| r).collect()
    }

    #[test]
    fn every_step_lands_on_an_edge_destination() {
        let run = RunId::new("r1");
        let mut s = RunState::new(run.clone());
        for (rec, want) in journal() {
            let (from, kind) = (s.state, rec.event.kind());
            s = fold_one(s, &rec).unwrap();
            let row = EDGES.iter().find(|e| (e.0, e.1) == (from, kind)).unwrap();
            assert!(row.2.contains(&s.state), "{from:?} on {kind:?}");
            assert_eq!((s.state, s.seq), (want, rec.seq));
        }
        assert_eq!((s.turn, s.repairs, s.epoch.as_u64()), (4, 1, 1));
        assert_eq!(s.stop, Some(StopReason::Failed));
        assert_eq!((s.usage.input, s.usage.output), (6, 3));
        let texts: Vec<_> = s.history.iter().map(|m| m.content.as_str()).collect();
        let want = ["kb", "hi", "ok", "42", "ok", "shorter", "ok", "sent"];
        assert_eq!(texts, want);

        let j = recs();
        let waits = |n: usize| fold(&run, &j[..n]).unwrap().waits;
        let (id, until) = (WaitId::new("timer-14"), Timestamp::new(AT + 60_000));
        assert_eq!(waits(14), [Wait::Timer { id, until }]);
        let (id, call) = (WaitId::new("lost-20"), CallId::new("c2"));
        assert_eq!(waits(20), [Wait::UnknownOutcome { id, call }]);
    }

    #[test]
    fn a_claim_at_the_same_epoch_is_fenced() {
        let (run, j) = (RunId::new("r1"), recs());
        let claimed = fold(&run, &j[..21]).unwrap();
        let again = rec(22, j[20].event.clone());
        let err = fold_one(claimed.clone(), &again).unwrap_err();
        assert!(matches!(err, HarnessError::Fenced(e) if e == Epoch::new(1)));
        assert_eq!(fold_one(claimed, &j[21]).unwrap().state, State::Compose);
    }

    #[test]
    fn folding_a_suffix_onto_a_prefix_equals_the_whole_fold() {
        let (run, j) = (RunId::new("r1"), recs());
        let whole = fold(&run, &j).unwrap();
        for k in 0..=j.len() {
            let prefix = fold(&run, &j[..k]).unwrap();
            let resumed = j[k..].iter().try_fold(prefix, fold_one).unwrap();
            assert_eq!(resumed, whole, "split at {k}");
        }
    }

    #[test]
    fn empty_journal_is_start() {
        let s = fold(&RunId::new("r1"), &[]).unwrap();
        assert_eq!(s, RunState::new(RunId::new("r1")));
        let start = (State::Start, Seq::new(0), Epoch::new(0));
        assert_eq!((s.state, s.seq, s.epoch), start);
    }

    fn assert_illegal(r: Result<RunState, FoldError>, want: State, kind: &str) {
        let got = matches!(&r, Err(HarnessError::IllegalTransition { from, event })
            if *from == want && *event == kind);
        assert!(got, "want illegal {kind} from {want:?}, got {r:?}");
    }

    #[test]
    fn illegal_events_are_errors_not_panics() {
        let (run, j) = (RunId::new("r1"), recs());
        let model = j[2].event.clone();
        let first = fold(&run, &[rec(1, model.clone())]);
        assert_illegal(first, State::Start, "model_started");
        let compose = fold(&run, &j[..1]).unwrap();
        let gap = fold_one(compose.clone(), &rec(3, model));
        assert_illegal(gap, State::Compose, "model_started");
        let child = RunId::new("kid");
        let kid = fold_one(
            compose.clone(),
            &rec(2, Event::ChildCancelRequested { child }),
        );
        assert_illegal(kid, State::Compose, "child_cancel_requested");
        let mut edit = j[1].clone();
        if let Event::HistoryEdited { edit: e, .. } = &mut edit.event {
            e.to = 2;
        }
        assert_illegal(fold_one(compose, &edit), State::Compose, "history_edited");
    }

    #[test]
    fn resolving_an_unknown_wait_is_a_stale_signal() {
        let j = recs();
        let suspended = fold(&RunId::new("r1"), &j[..14]).unwrap();
        let err = fold_one(suspended, &rec(15, j[21].event.clone())).unwrap_err();
        assert!(matches!(err, HarnessError::StaleSignal));
    }
}
