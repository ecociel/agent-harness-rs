//! Run state folded from the journal. Folding does no IO, reads no clock and
//! uses no randomness, so a replay always rebuilds the same state.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use crate::compact::COMPACT;
use crate::{
    CallId, Cancelled, ChildKey, Completion, Decision, EDGES, Effect, Epoch, Event, FinishReason,
    HarnessError, IdemKey, Message, ParentRef, Pin, Recorded, Recovery, Resolution, Role, RunId,
    Seq, Signal, State, StopReason, StoredCall, Tag, Timestamp, ToolCall, ToolOutcome, ToolTexts,
    Usage, Verdict, Wait, WaitId,
};

pub type FoldError = HarnessError;

#[derive(Clone, Debug, PartialEq)]
pub struct PendingModel {
    pub turn: u32,
    pub attempt: u32,
}

/// A model retry recorded at `at`, due `after` later.
#[derive(Clone, Debug, PartialEq)]
pub struct PendingRetry {
    pub at: Timestamp,
    pub after: Duration,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CallState {
    /// The call as the model made it. Gate hooks rule on this.
    pub call: ToolCall,
    /// The latest ruling. A tool that asked for a wait leaves `Await` here,
    /// as a gate's wait does.
    pub decision: Option<Decision>,
    /// Tags of the latest gate ruling on this call, or of the wait its tool
    /// asked for.
    pub tags: Vec<Tag>,
    /// Arguments of the latest gate ruling, which the tool runs with in
    /// place of the model's. `None` runs the model's.
    pub arguments: Option<serde_json::Value>,
    /// The waits that held this call, in the order they resolved.
    pub resolved: Vec<ResolvedWait>,
    pub started: Option<Effect>,
    /// The key the call started under. A call lost in a crash keeps it for
    /// its reruns, unless its effect is [`Effect::Once`]. Otherwise a wait the
    /// tool asks for ends it.
    pub key: Option<IdemKey>,
    /// An earlier run of the call was lost, so it may have taken effect.
    pub lost: bool,
    /// A later denial or proposal tells the model of that lost run. False for
    /// a loss recorded before 0.8.0.
    pub noted: bool,
    /// The latest start was of an untrusted tool.
    pub untrusted: bool,
    /// The call has started or a person approved it, so no later ruling
    /// changes its arguments.
    pub fixed: bool,
    pub outcome: Option<ToolOutcome>,
}

impl CallState {
    /// True when `wait` let this call run: a person approved it, or its
    /// timer expired.
    pub fn granted(&self, wait: &WaitId) -> bool {
        self.resolved.iter().any(|r| {
            r.wait.id() == wait
                && matches!(
                    (&r.wait, &r.signal.resolution),
                    (Wait::Approval { .. }, Resolution::Approved)
                        | (Wait::Timer { .. }, Resolution::Expired)
                )
        })
    }

    /// The call the tool runs: the model's, with the ruling's arguments.
    pub fn runs(&self) -> ToolCall {
        ToolCall {
            arguments: self
                .arguments
                .clone()
                .unwrap_or_else(|| self.call.arguments.clone()),
            ..self.call.clone()
        }
    }
}

/// A wait that held a tool call, and the signal that resolved it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedWait {
    pub wait: Wait,
    pub signal: Signal,
}

/// Consecutive identical tool calls seen in model replies.
#[derive(Clone, Debug, PartialEq)]
pub struct RepeatStreak {
    pub name: String,
    pub arguments: serde_json::Value,
    pub count: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChildState {
    pub key: ChildKey,
    pub usage_credited: Usage,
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
    /// The tools the latest `ModelStarted` sent the model.
    pub tools: Vec<crate::ToolSpec>,
    pub turn: u32,
    pub pending_model: Option<PendingModel>,
    pub retry: Option<PendingRetry>,
    /// Model to use instead of `pin.model` until this turn finishes.
    pub model_override: Option<String>,
    /// Index into `pin.fallback_models` for the active override.
    pub fallback_index: Option<u32>,
    pub calls: Vec<CallState>,
    pub waits: Vec<Wait>,
    pub children: BTreeMap<RunId, ChildState>,
    pub undelivered: Vec<Completion>,
    /// Same `(child, end_seq)` already handed off. A later `ChildCompleted` does not re-enter `undelivered`.
    pub delivered: Vec<Completion>,
    pub stop: Option<StopReason>,
    /// Why the run stopped: the `RunStopping` detail, a given-up model call's
    /// message, or a guardrail's block reason.
    pub stop_detail: Option<String>,
    pub usage: Usage,
    pub repairs: u32,
    pub repeat: Option<RepeatStreak>,
    /// Model starts in the current turn. Used by the default recover policy.
    pub model_attempts: u32,
    /// Model calls lost in the current turn.
    pub model_losses: u32,
    /// A context-length failure is waiting for one compaction before retry.
    pub compact_now: bool,
    /// Compaction already ran for this turn number.
    pub block_through: Option<u32>,
    /// An untrusted tool has returned content, or a person entered it for a
    /// lost call. Sticky for the rest of the run.
    pub tainted: bool,
    /// Admission hooks have already run once for this journal.
    pub before_run_done: bool,
    /// Non-compact `HistoryEdited` events in the current turn.
    pub context_edits: u32,
    pub pending_user: Vec<String>,
    /// Set when a token fired while an [`Effect::Once`] call ran. The run ends
    /// `Cancelled` once no unknown outcome is open.
    pub cancelled: Option<Cancelled>,
    /// The call a run from `run_call` makes. Such a run asks no model and
    /// ends when the call settles.
    pub stored: Option<StoredCall>,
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
            tools: Vec::new(),
            turn: 0,
            pending_model: None,
            retry: None,
            model_override: None,
            fallback_index: None,
            calls: Vec::new(),
            waits: Vec::new(),
            children: BTreeMap::new(),
            undelivered: Vec::new(),
            delivered: Vec::new(),
            stop: None,
            stop_detail: None,
            usage: Usage::default(),
            repairs: 0,
            repeat: None,
            model_attempts: 0,
            model_losses: 0,
            compact_now: false,
            block_through: None,
            tainted: false,
            before_run_done: false,
            context_edits: 0,
            pending_user: Vec::new(),
            cancelled: None,
            stored: None,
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
    if rec.schema != crate::SCHEMA_VERSION {
        return Err(HarnessError::Decode(format!(
            "schema version {}",
            rec.schema
        )));
    }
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
        Event::RunStarted {
            input,
            pin,
            parent,
            tainted,
            stored,
        } => {
            s.pin = Some(pin.clone());
            s.parent = parent.clone();
            s.history = input.messages.clone();
            if *tainted {
                s.tainted = true;
            }
            match stored {
                None => State::Compose,
                Some(stored) => {
                    if stored.call.id.as_str().is_empty() {
                        return Err(illegal());
                    }
                    s.history.push(Message {
                        tool_calls: vec![stored.call.clone()],
                        ..message(Role::Assistant, String::new())
                    });
                    s.calls = vec![open_call(&stored.call)];
                    s.stored = Some(StoredCall::clone(stored));
                    settle(&mut s)
                }
            }
        }
        Event::RunClaimed { epoch } => {
            if *epoch <= s.epoch {
                return Err(HarnessError::Fenced(s.epoch));
            }
            s.epoch = *epoch;
            from
        }
        Event::BeforeRunPassed => {
            s.before_run_done = true;
            State::Compose
        }
        Event::HistoryEdited { hook, edit } => {
            let (start, end) = (edit.from as usize, edit.to as usize);
            if start > end || s.history.get(start..end).is_none() {
                return Err(illegal());
            }
            s.history.splice(start..end, edit.insert.iter().cloned());
            s.usage = s.usage.add(&edit.usage);
            if hook == COMPACT && edit.source.as_deref() == Some(COMPACT) {
                let served = if s.compact_now {
                    s.turn
                } else {
                    s.turn.saturating_add(1)
                };
                s.block_through = Some(served);
            } else {
                s.context_edits = s.context_edits.saturating_add(1);
            }
            s.compact_now = false;
            State::Compose
        }
        Event::ModelStarted {
            turn,
            attempt,
            request,
        } => {
            let (turn, attempt) = (*turn, *attempt);
            if let Some(tools) = &request.tools {
                s.tools = tools.clone();
            }
            if attempt == 0 {
                s.turn = s.turn.saturating_add(1);
                s.model_override = None;
                s.fallback_index = None;
                s.model_attempts = 1;
                s.model_losses = 0;
                s.compact_now = false;
                s.context_edits = 0;
                if s.block_through.is_some_and(|turn| s.turn > turn) {
                    s.block_through = None;
                }
            } else {
                s.model_attempts = s.model_attempts.saturating_add(1);
            }
            s.pending_model = Some(PendingModel { turn, attempt });
            s.retry = None;
            State::Model
        }
        Event::ModelDone {
            reply,
            usage,
            finish,
            ..
        } => {
            if unusable_ids(&reply.tool_calls).is_some() {
                return Err(illegal());
            }
            s.usage = s.usage.add(usage);
            s.pending_model = None;
            s.model_override = None;
            s.fallback_index = None;
            s.history.push(reply.clone());
            track_repeat(&mut s, &reply.tool_calls);
            s.calls = reply.tool_calls.iter().map(open_call).collect();
            let stop = match finish {
                FinishReason::Refusal | FinishReason::ContentFilter => Some(StopReason::Refused),
                FinishReason::Length => Some(StopReason::Truncated),
                FinishReason::Stop | FinishReason::ToolCalls => None,
            };
            match stop {
                // A cut-off reply's calls may carry partial arguments, so none
                // runs. Each is answered "skipped" to keep the history valid.
                Some(reason) => {
                    s.stop = Some(reason);
                    s.waits.clear();
                    close_batch(&mut s);
                    State::Closing
                }
                None if s.calls.is_empty() => State::Verify,
                None => settle(&mut s),
            }
        }
        Event::ModelFailed {
            recovery,
            class,
            usage,
            message,
            ..
        } => {
            s.usage = s.usage.add(usage);
            s.retry = None;
            s.compact_now = false;
            match recovery {
                Recovery::GiveUp => {
                    s.pending_model = None;
                    s.model_override = None;
                    s.fallback_index = None;
                    s.stop = Some(StopReason::Failed);
                    s.stop_detail = (!message.is_empty()).then(|| message.clone());
                    s.calls.clear();
                    s.waits.clear();
                    State::Closing
                }
                Recovery::Retry { after } => {
                    s.pending_model = None;
                    s.retry = Some(PendingRetry {
                        at: rec.at,
                        after: *after,
                    });
                    s.compact_now = *class == crate::ErrorClass::ContextLength;
                    State::Compose
                }
                // The attempt is unfinished, so the turn stays open, as with ModelLost.
                Recovery::Fallback { model, at } => {
                    s.model_override = Some(model.clone());
                    s.fallback_index = *at;
                    State::Compose
                }
            }
        }
        Event::ModelLost { .. } => {
            s.model_losses = s.model_losses.saturating_add(1);
            State::Compose
        }
        Event::ToolGated {
            call,
            decision,
            tags,
            arguments,
            ..
        } => {
            let c = call_mut(&mut s.calls, call).ok_or_else(illegal)?;
            c.decision = Some(decision.clone());
            c.tags = tags.clone();
            c.arguments = arguments.clone();
            match decision {
                Decision::Deny { reason } => {
                    let reason = reason.clone();
                    c.outcome = Some(ToolOutcome::Denied { reason });
                }
                Decision::Propose { approval } => {
                    let approval = approval.clone();
                    c.outcome = Some(ToolOutcome::Proposed { approval });
                }
                Decision::Await { wait } => open_wait(&mut s, wait),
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
        Event::ToolStarted {
            call,
            effect,
            key,
            untrusted,
        } => {
            let c = call_mut(&mut s.calls, call).ok_or_else(illegal)?;
            c.started = Some(*effect);
            c.key = Some(key.clone());
            c.untrusted = *untrusted;
            c.fixed = true;
            State::Tools
        }
        Event::ToolDone {
            call,
            outcome,
            untrusted,
        } => {
            if *untrusted {
                s.tainted = true;
            }
            call_mut(&mut s.calls, call).ok_or_else(illegal)?.outcome = Some(outcome.clone());
            settle(&mut s)
        }
        Event::ToolLost {
            call,
            cancelled,
            noted,
        } => {
            if cancelled.is_some() {
                s.cancelled = cancelled.clone();
            }
            let c = call_mut(&mut s.calls, call).ok_or_else(illegal)?;
            c.lost = true;
            c.noted |= *noted;
            match c.started.take() {
                Some(Effect::Read | Effect::Idempotent | Effect::Atomic) => c.decision = None,
                Some(Effect::Once) | None => {
                    c.key = None;
                    s.waits.push(Wait::UnknownOutcome {
                        id: WaitId::lost(rec.seq),
                        call: call.clone(),
                    });
                }
            }
            settle(&mut s)
        }
        Event::ToolAwaited { call, wait, tags } => {
            let c = call_mut(&mut s.calls, call).ok_or_else(illegal)?;
            let effect = c.started.take().ok_or_else(illegal)?;
            // The run that asked did nothing yet, but a lost one may have.
            if !c.lost || effect == Effect::Once {
                c.key = None;
            }
            c.decision = Some(Decision::Await { wait: wait.clone() });
            c.tags = tags.clone();
            open_wait(&mut s, wait);
            settle(&mut s)
        }
        Event::WaitResolved { wait, signal } => {
            let Some(at) = s.waits.iter().position(|w| w.id() == wait) else {
                return Err(illegal());
            };
            let wait = s.waits.remove(at);
            if let Some(c) = wait.call().and_then(|call| call_mut(&mut s.calls, call)) {
                c.resolved.push(ResolvedWait {
                    wait: wait.clone(),
                    signal: signal.clone(),
                });
            }
            let denial = match (&wait, &signal.resolution) {
                (Wait::Approval { .. }, Resolution::Rejected { reason })
                    if s.pin.as_ref().is_some_and(|pin| pin.stop_on_reject) =>
                {
                    Some(reason.clone())
                }
                _ => None,
            };
            match (wait, &signal.resolution) {
                (Wait::Approval { call, .. }, Resolution::Approved) => {
                    if let Some(c) = call_mut(&mut s.calls, &call) {
                        c.decision = Some(Decision::Allow);
                        c.fixed = true;
                    }
                }
                (
                    Wait::Approval { call, .. } | Wait::Connector { call, .. },
                    Resolution::Rejected { reason },
                ) => {
                    if let Some(c) = call_mut(&mut s.calls, &call) {
                        c.outcome = Some(ToolOutcome::Denied {
                            reason: reason.clone(),
                        });
                    }
                }
                (
                    Wait::Approval { call, .. } | Wait::Connector { call, .. },
                    Resolution::Expired,
                ) => {
                    if let Some(c) = call_mut(&mut s.calls, &call) {
                        c.outcome = Some(ToolOutcome::Denied {
                            reason: "expired".into(),
                        });
                    }
                }
                (Wait::Connector { call, .. }, Resolution::Approved | Resolution::Rerun)
                | (Wait::UnknownOutcome { call, .. }, Resolution::Rerun) => {
                    if let Some(c) = call_mut(&mut s.calls, &call) {
                        c.decision = None;
                    }
                }
                (Wait::UnknownOutcome { call, .. }, Resolution::Value { content }) => {
                    if let Some(c) = call_mut(&mut s.calls, &call) {
                        c.outcome = Some(ToolOutcome::Ok {
                            content: content.clone(),
                            meta: None,
                        });
                        c.started = None;
                        s.tainted |= c.untrusted;
                    }
                }
                (Wait::UnknownOutcome { call, .. }, Resolution::Rejected { reason }) => {
                    if let Some(c) = call_mut(&mut s.calls, &call) {
                        c.outcome = Some(ToolOutcome::Failed {
                            message: reason.clone(),
                        });
                        c.started = None;
                    }
                }
                (Wait::UnknownOutcome { call, .. }, Resolution::Expired) => {
                    if let Some(c) = call_mut(&mut s.calls, &call) {
                        c.outcome = Some(ToolOutcome::Failed {
                            message: "expired".into(),
                        });
                        c.started = None;
                    }
                }
                (Wait::User { .. }, Resolution::Value { content }) => {
                    s.pending_user.push(content.clone());
                }
                (Wait::Timer { call, .. }, Resolution::Expired) => {
                    if let Some(c) = call_mut(&mut s.calls, &call) {
                        c.decision = Some(Decision::Allow);
                    }
                }
                (Wait::User { .. }, Resolution::Expired | Resolution::Rejected { .. })
                | (
                    Wait::Child { .. },
                    Resolution::Expired | Resolution::Value { .. } | Resolution::Rejected { .. },
                ) => {}
                _ => return Err(illegal()),
            }
            match denial {
                Some(reason) => {
                    s.stop = Some(StopReason::Denied);
                    s.stop_detail = (!reason.is_empty()).then_some(reason);
                    s.waits.clear();
                    close_batch(&mut s);
                    State::Closing
                }
                None => settle(&mut s),
            }
        }
        Event::OutputChecked { verdict, .. } => {
            s.stop = match verdict {
                Verdict::Accept => Some(StopReason::Completed),
                Verdict::Block { reason } => {
                    s.stop_detail = Some(reason.clone());
                    Some(StopReason::Guardrail)
                }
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
        Event::RunStopping { reason, detail, .. } => {
            s.stop = Some(*reason);
            s.stop_detail = detail.clone();
            for wait in std::mem::take(&mut s.waits) {
                if let Wait::UnknownOutcome { call, .. } = wait
                    && let Some(c) = call_mut(&mut s.calls, &call)
                {
                    c.outcome = Some(ToolOutcome::Unknown);
                }
            }
            close_batch(&mut s);
            s.pending_model = None;
            s.retry = None;
            s.model_override = None;
            s.fallback_index = None;
            State::Closing
        }
        Event::RunEnded { reason, .. } => {
            if from == State::Compose && s.stored.is_none() {
                return Err(illegal());
            }
            s.stop = Some(*reason);
            match reason {
                StopReason::Completed => State::Done,
                StopReason::Failed => State::Failed,
                _ => State::Stopped,
            }
        }
        Event::ChildSpawned { child, key, .. } => {
            if let Some(existing) = s.children.get(child) {
                if &existing.key != key {
                    return Err(illegal());
                }
            } else {
                let usage_credited = credited(&s, child);
                s.children.insert(
                    child.clone(),
                    ChildState {
                        key: key.clone(),
                        usage_credited,
                    },
                );
            }
            from
        }
        Event::ChildCompleted { completion } => note_completion(&mut s, from, completion),
        Event::ChildSteered { .. } | Event::ChildCancelRequested { .. } => from,
        Event::CompletionDelivered { child, completion } => {
            let Some(at) = s
                .undelivered
                .iter()
                .position(|c| c.child == *child && c.end_seq == *completion)
            else {
                return Err(illegal());
            };
            let entry = s.undelivered.remove(at);
            let content = match (entry.reason, entry.output.as_deref()) {
                (StopReason::Completed, Some(out)) if !out.is_empty() => out.to_owned(),
                _ => format!("child {} ended: {}", entry.child, entry.reason.as_str()),
            };
            s.history.push(Message {
                source: Some(format!("child:{}", entry.child)),
                ..message(Role::User, content)
            });
            s.delivered.push(entry);
            State::Compose
        }
    };

    if !row.contains(&to) {
        return Err(illegal());
    }
    s.state = to;
    s.seq = rec.seq;
    Ok(s)
}

/// The usage `child` has billed to `s` so far, from the completions `s` holds.
/// One may land before the child's `ChildSpawned`.
pub(crate) fn credited(s: &RunState, child: &RunId) -> Usage {
    s.undelivered
        .iter()
        .chain(&s.delivered)
        .filter(|have| &have.child == child)
        .fold(Usage::default(), |sum, have| sum.add(&have.usage))
}

fn note_completion(s: &mut RunState, from: State, completion: &Completion) -> State {
    let seen = |list: &[Completion]| {
        list.iter()
            .any(|have| have.child == completion.child && have.end_seq == completion.end_seq)
    };
    if !seen(&s.undelivered) && !seen(&s.delivered) {
        s.undelivered.push(completion.clone());
        s.usage = s.usage.add(&completion.usage);
        if let Some(child) = s.children.get_mut(&completion.child) {
            child.usage_credited = child.usage_credited.add(&completion.usage);
        }
        if completion.untrusted {
            s.tainted = true;
        }
    }
    let Some(at) = s
        .waits
        .iter()
        .position(|wait| matches!(wait, Wait::Child { child, .. } if child == &completion.child))
    else {
        return from;
    };
    s.waits.remove(at);
    if from == State::Suspended {
        settle(s)
    } else {
        from
    }
}

/// Holds the run on `wait`, unless it waits for a child that has already
/// completed.
fn open_wait(s: &mut RunState, wait: &Wait) {
    let child_done = match wait {
        Wait::Child { child, .. } => s
            .undelivered
            .iter()
            .chain(s.delivered.iter())
            .any(|have| &have.child == child),
        _ => false,
    };
    if !child_done {
        s.waits.push(wait.clone());
    }
}

/// A call the run has yet to rule on. One whose arguments could not be
/// read settles as failed and never runs.
fn open_call(call: &ToolCall) -> CallState {
    CallState {
        call: call.clone(),
        decision: None,
        tags: Vec::new(),
        arguments: None,
        resolved: Vec::new(),
        started: None,
        key: None,
        lost: false,
        noted: false,
        untrusted: false,
        fixed: false,
        outcome: call
            .invalid
            .clone()
            .map(|message| ToolOutcome::Failed { message }),
    }
}

/// The first empty or repeated call id in a reply, as an error message.
pub(crate) fn unusable_ids(calls: &[ToolCall]) -> Option<String> {
    let mut seen = BTreeSet::new();
    calls.iter().find_map(|call| {
        if call.id.as_str().is_empty() {
            return Some(format!("empty tool call id: {}", call.name));
        }
        (!seen.insert(&call.id)).then(|| format!("repeated tool call id: {}", call.id))
    })
}

fn call_mut<'a>(calls: &'a mut [CallState], id: &CallId) -> Option<&'a mut CallState> {
    calls.iter_mut().find(|c| c.call.id == *id)
}

/// A text-only reply clears the streak. Each tool call continues or resets it.
fn track_repeat(s: &mut RunState, calls: &[ToolCall]) {
    if calls.is_empty() {
        s.repeat = None;
        return;
    }
    for call in calls {
        match &mut s.repeat {
            Some(streak) if streak.name == call.name && streak.arguments == call.arguments => {
                streak.count = streak.count.saturating_add(1);
            }
            _ => {
                s.repeat = Some(RepeatStreak {
                    name: call.name.clone(),
                    arguments: call.arguments.clone(),
                    count: 1,
                });
            }
        }
    }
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
    let ran = s
        .calls
        .iter()
        .all(|c| matches!(c.outcome, Some(ToolOutcome::Ok { .. })));
    close_batch(s);
    if s.stored.is_some() {
        end_stored(s, ran);
    }
    State::Compose
}

/// A stored run ends with its call. It completes when the call returned
/// content, and fails with the call's reply as the detail otherwise. `next`
/// then writes `RunEnded`, unless a stop comes first with its own reason.
fn end_stored(s: &mut RunState, ran: bool) {
    if ran {
        s.stop = Some(StopReason::Completed);
        return;
    }
    s.stop = Some(StopReason::Failed);
    s.stop_detail = s
        .history
        .iter()
        .rev()
        .find(|m| m.role == Role::Tool)
        .map(|m| m.content.clone());
}

/// Answers every call in the history and empties the batch. A call that may
/// have run never reads as skipped.
fn close_batch(s: &mut RunState) {
    let defaults = ToolTexts::default();
    let texts = s.pin.as_ref().map_or(&defaults, |pin| &pin.texts);
    for mut c in s.calls.drain(..) {
        if c.started.is_some() || c.lost {
            c.outcome.get_or_insert(ToolOutcome::Unknown);
        }
        let content = reply(&c, texts);
        s.history.push(Message {
            failed: matches!(c.outcome, Some(ToolOutcome::Failed { .. })),
            tool_call_id: Some(c.call.id),
            name: Some(c.call.name),
            ..message(Role::Tool, content)
        });
    }
    for content in s.pending_user.drain(..) {
        s.history.push(message(Role::User, content));
    }
}

/// What the model reads for a call: its content, or the pin's text for how
/// it settled, or the default text.
fn reply(c: &CallState, texts: &ToolTexts) -> String {
    let fill = |text: &Option<String>, slot: &str, value: &str, default: String| {
        text.as_ref()
            .map_or(default, |text| text.replace(slot, value))
    };
    let plain = |text: &Option<String>, default: &str| text.clone().unwrap_or(default.into());
    // A refusal alone would read as if the call never ran.
    let after_loss = |text: String| {
        if !c.noted {
            return text;
        }
        let lost = plain(
            &texts.lost,
            "an earlier run of this call may have taken effect",
        );
        format!("{text}\n{lost}")
    };
    match &c.outcome {
        Some(ToolOutcome::Ok { content, .. }) => content.clone(),
        Some(ToolOutcome::Failed { message }) => message.clone(),
        Some(ToolOutcome::Denied { reason }) => {
            let rejected = c
                .resolved
                .last()
                .filter(|r| matches!(r.signal.resolution, Resolution::Rejected { .. }));
            let text = match rejected.map(|r| &r.wait) {
                Some(Wait::Approval { .. }) => &texts.rejected,
                Some(Wait::Connector { .. }) => &texts.dismissed,
                _ => &texts.denied,
            };
            let default = if reason.is_empty() {
                "denied".into()
            } else {
                format!("denied: {reason}")
            };
            after_loss(fill(text, "{reason}", reason, default))
        }
        Some(ToolOutcome::Proposed { approval }) => after_loss(fill(
            &texts.proposed,
            "{approval}",
            approval,
            format!("proposed for approval: {approval}"),
        )),
        Some(ToolOutcome::Cancelled) => plain(&texts.cancelled, "cancelled"),
        Some(ToolOutcome::Unknown) => plain(&texts.unknown, "outcome unknown"),
        None => plain(&texts.skipped, "skipped"),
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
        failed: false,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use serde_json::json;

    use super::*;
    use crate::{ChildTask, ErrorClass, HistoryEdit, RequestRecord, RunInput, RunMeta, Signal};

    #[rustfmt::skip]
    fn rec(seq: u64, event: Event) -> Recorded {
        Recorded { schema: crate::SCHEMA_VERSION, seq: Seq::new(seq), at: Timestamp::new(1_000), event }
    }

    /// One run: each entry and the state it must land on. Seq is position + 1.
    #[rustfmt::skip]
    pub(crate) fn journal() -> (Vec<Recorded>, Vec<State>) {
        use State as S;
        let msg = |role, text: &str| message(role, text.into());
        let model = |attempt| Event::ModelStarted { turn: 1, attempt, request: RequestRecord::stub("m") };
        let reply = |calls: &[&str]| Event::ModelDone { turn: 1, usage: Usage { input: 2, output: 1, ..Usage::default() },
            reply: Message { tool_calls: calls.iter().map(|id| ToolCall { id: CallId::new(*id), name: "grep".into(),
                arguments: json!({}), invalid: None }).collect(), ..msg(Role::Assistant, "ok") },
            finish: FinishReason::ToolCalls };
        let gate = |call, decision| Event::ToolGated { call: CallId::new(call), decision, by: None, tags: vec![], arguments: None };
        let ask = |call, wait| gate(call, Decision::Await { wait });
        let start = |call, effect| Event::ToolStarted { call: CallId::new(call), effect, key: IdemKey::new(call), untrusted: false };
        let resolved = |wait, signal| Event::WaitResolved { wait: WaitId::new(wait), signal };
        let failed = |recovery| Event::ModelFailed { turn: 1, class: ErrorClass::Transient, recovery, hook: None,
            usage: Usage::default(), message: String::new() };
        let pin = Pin { schema: 1, instructions: String::new(), model: "m".into(), max_turns: 8,
            max_repairs: 1, max_tokens: None, budget_tokens: None, temperature: None, max_child_depth: None,
            max_children: None, max_repeat_calls: None, max_model_attempts: None, max_model_losses: None, fallback_models: Vec::new(),
            compact_tokens: None, meta: RunMeta::default(), response_format: None, tools: BTreeMap::new(),
            texts: Box::default(), stop_on_reject: false };
        let kb = HistoryEdit { from: 0, to: 0, insert: vec![msg(Role::System, "kb")], source: None, usage: Usage::default() };
        let (w, c) = (|id: &str| WaitId::new(id), |id: &str| CallId::new(id));
        let script = vec![
            (Event::RunStarted { input: RunInput { messages: vec![msg(Role::User, "hi")] }, pin, parent: None, tainted: false, stored: None }, S::Compose),
            (Event::HistoryEdited { hook: "memory".into(), edit: kb }, S::Compose),
            (model(0), S::Model),
            (reply(&["c1"]), S::Gate),
            (gate("c1", Decision::Allow), S::Tools),
            (start("c1", Effect::Read), S::Tools),
            (Event::ToolDone { call: c("c1"), outcome: ToolOutcome::Ok { content: "42".into(), meta: None }, untrusted: false }, S::Compose),
            (model(0), S::Model),
            (Event::ModelLost { turn: 2 }, S::Compose),
            (model(1), S::Model),
            (reply(&[]), S::Verify),
            (Event::OutputChecked { verdict: Verdict::Revise { output: "shorter".into() }, hook: None }, S::Compose),
            (model(0), S::Model),
            (failed(Recovery::Retry { after: Duration::from_secs(60) }), S::Compose),
            (model(1), S::Model),
            (reply(&["c2", "c3"]), S::Gate),
            (gate("c2", Decision::Allow), S::Gate),
            (gate("c3", Decision::Allow), S::Tools),
            (start("c2", Effect::Once), S::Tools),
            (start("c3", Effect::Once), S::Tools),
            (Event::ToolLost { call: c("c2"), cancelled: None, noted: false }, S::Tools),
            (Event::ToolLost { call: c("c3"), cancelled: None, noted: false }, S::Suspended),
            (Event::RunClaimed { epoch: Epoch::new(1) }, S::Suspended),
            (resolved("lost-22", Signal::expired()), S::Suspended),
            (resolved("lost-21", Signal::value("sent", None)), S::Compose),
            (model(0), S::Model),
            (reply(&["c4", "c5", "c6"]), S::Gate),
            (ask("c4", Wait::Approval { id: w("approve"), call: c("c4") }), S::Gate),
            (ask("c5", Wait::Connector { id: w("connect"), call: c("c5") }), S::Gate),
            (ask("c6", Wait::User { id: w("user") }), S::Suspended),
            (resolved("approve", Signal::expired()), S::Suspended),
            (resolved("connect", Signal::expired()), S::Suspended),
            (resolved("user", Signal::value("go", None)), S::Compose),
            (model(0), S::Model),
            (failed(Recovery::GiveUp), S::Closing),
            (Event::RunEnded { reason: StopReason::Failed, output: None, detail: None }, S::Failed),
        ];
        script.into_iter().zip(1..).map(|((event, state), seq)| (rec(seq, event), state)).unzip()
    }

    #[test]
    fn every_step_lands_on_an_edge_destination() {
        let (run, (j, states)) = (RunId::new("r1"), journal());
        let mut s = RunState::new(run.clone());
        for (rec, want) in j.iter().zip(states) {
            let (from, kind) = (s.state, rec.event.kind());
            s = fold_one(s, rec).unwrap();
            let row = EDGES.iter().find(|e| (e.0, e.1) == (from, kind)).unwrap();
            assert!(row.2.contains(&s.state), "{from:?} on {kind:?}");
            assert_eq!((s.state, s.seq), (want, rec.seq));
        }
        assert_eq!((s.turn, s.repairs, s.usage.input), (5, 1, 8));
        let texts: Vec<_> = s.history.iter().map(|m| m.content.as_str()).collect();
        let want =
            "kb hi ok 42 ok shorter ok sent expired ok denied: expired denied: expired skipped go";
        assert_eq!(texts.join(" "), want);
        assert_eq!(s.history[13].role, Role::User);
        assert_eq!(s.history[13].content, "go");
        assert!(s.history[10..13].iter().all(|m| m.role == Role::Tool));

        let at = |n: usize| fold(&run, &j[..n]).unwrap();
        let expired = || String::from("expired");
        let outcomes = |n: usize| Vec::from_iter(at(n).calls.into_iter().map(|c| c.outcome));
        let failed = Some(ToolOutcome::Failed { message: expired() });
        assert_eq!(outcomes(24), [None, failed]);
        let denied = Some(ToolOutcome::Denied { reason: expired() });
        assert_eq!(outcomes(32), [denied.clone(), denied, None]);
    }

    #[test]
    fn empty_is_start_and_a_suffix_onto_any_prefix_equals_the_whole_fold() {
        let (run, (j, _)) = (RunId::new("r1"), journal());
        assert_eq!(fold(&run, &[]).unwrap(), RunState::new(run.clone()));
        assert_eq!(fold(&run, &[]).unwrap().state, State::Start);
        let whole = fold(&run, &j).unwrap();
        for k in 0..=j.len() {
            let prefix = fold(&run, &j[..k]).unwrap();
            let resumed = j[k..].iter().try_fold(prefix, fold_one).unwrap();
            assert_eq!(resumed, whole, "split at {k}");
        }
    }

    #[test]
    fn an_old_pin_without_budget_tokens_still_folds() {
        let pin: Pin = serde_json::from_value(json!({
            "schema": 1,
            "instructions": "",
            "model": "m",
            "max_turns": 4,
            "max_repairs": 1,
            "tools": {}
        }))
        .unwrap();
        assert_eq!(pin.budget_tokens, None);
        assert_eq!(pin.max_tokens, None);
        assert_eq!(pin.max_repeat_calls, None);
        assert_eq!(pin.max_model_attempts, None);
        assert!(pin.fallback_models.is_empty());
        assert_eq!(pin.compact_tokens, None);
        assert!(pin.meta.is_empty());
        assert_eq!(pin.response_format, None);
        assert!(pin.texts.is_empty() && !pin.stop_on_reject);
    }

    /// One batch whose calls settle every way a call can without content,
    /// and what the model reads for each, with the default texts or the
    /// pin's.
    #[test]
    fn each_settled_call_reads_the_pins_text_or_the_default() {
        let (j, _) = journal();
        let Event::RunStarted { pin, .. } = &j[0].event else {
            panic!("journal starts with RunStarted");
        };
        let ids = ["c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8"];
        let (c, w) = (|id: &str| CallId::new(id), |id: &str| WaitId::new(id));
        let gate = |id: &str, decision| Event::ToolGated {
            call: c(id),
            decision,
            by: None,
            tags: vec![],
            arguments: None,
        };
        let ask = |id: &str, wait| gate(id, Decision::Await { wait });
        let done = |id: &str, outcome| Event::ToolDone {
            call: c(id),
            outcome,
            untrusted: false,
        };
        let start = |id: &str, effect| Event::ToolStarted {
            call: c(id),
            effect,
            key: IdemKey::new(id),
            untrusted: false,
        };
        let resolved = |id: &str, signal| Event::WaitResolved {
            wait: w(id),
            signal,
        };
        let events = |pin: Pin| {
            vec![
                Event::RunStarted {
                    input: RunInput::default(),
                    pin,
                    parent: None,
                    tainted: false,
                    stored: None,
                },
                Event::ModelStarted {
                    turn: 1,
                    attempt: 0,
                    request: RequestRecord::stub("m"),
                },
                Event::ModelDone {
                    turn: 1,
                    usage: Usage::default(),
                    finish: FinishReason::ToolCalls,
                    reply: Message {
                        tool_calls: ids
                            .iter()
                            .map(|id| ToolCall {
                                id: c(id),
                                name: "grep".into(),
                                arguments: json!({}),
                                invalid: None,
                            })
                            .collect(),
                        ..message(Role::Assistant, String::new())
                    },
                },
                gate(
                    "c1",
                    Decision::Deny {
                        reason: "outside scope".into(),
                    },
                ),
                gate(
                    "c2",
                    Decision::Propose {
                        approval: "ap-2".into(),
                    },
                ),
                ask(
                    "c3",
                    Wait::Approval {
                        id: w("w3"),
                        call: c("c3"),
                    },
                ),
                ask(
                    "c4",
                    Wait::Connector {
                        id: w("w4"),
                        call: c("c4"),
                    },
                ),
                ask(
                    "c5",
                    Wait::Approval {
                        id: w("w5"),
                        call: c("c5"),
                    },
                ),
                gate("c6", Decision::Allow),
                gate("c7", Decision::Allow),
                gate("c8", Decision::Allow),
                resolved("w3", Signal::rejected("not now", None)),
                resolved("w4", Signal::rejected("closed", None)),
                resolved("w5", Signal::expired()),
                start("c6", Effect::Read),
                done("c6", ToolOutcome::Cancelled),
                start("c7", Effect::Idempotent),
                done("c7", ToolOutcome::Unknown),
                Event::RunStopping {
                    reason: StopReason::Cancelled,
                    hook: None,
                    detail: None,
                },
            ]
        };
        let read = |pin: Pin| {
            let log: Vec<_> = (1..).zip(events(pin)).map(|(n, e)| rec(n, e)).collect();
            let s = fold(&RunId::new("r1"), &log).unwrap();
            assert_eq!(s.state, State::Closing);
            let replies = s.history.iter().filter(|m| m.role == Role::Tool);
            replies.map(|m| m.content.clone()).collect::<Vec<_>>()
        };
        assert_eq!(
            read(pin.clone()),
            [
                "denied: outside scope",
                "proposed for approval: ap-2",
                "denied: not now",
                "denied: closed",
                "denied: expired",
                "cancelled",
                "outcome unknown",
                "skipped",
            ]
        );
        let texts = ToolTexts {
            denied: Some("{reason}".into()),
            rejected: Some("user denied approval".into()),
            dismissed: Some("the person dismissed the connector".into()),
            proposed: Some("Proposed as {approval}. It has not run.".into()),
            cancelled: Some("stopped while running".into()),
            unknown: Some("outcome unknown: check first".into()),
            skipped: Some("not run".into()),
            lost: Some("it may have run before".into()),
        };
        assert_eq!(
            read(Pin {
                texts: Box::new(texts),
                ..pin.clone()
            }),
            [
                "outside scope",
                "Proposed as ap-2. It has not run.",
                "user denied approval",
                "the person dismissed the connector",
                "expired",
                "stopped while running",
                "outcome unknown: check first",
                "not run",
            ]
        );
    }

    #[test]
    fn an_old_tool_done_does_not_taint() {
        let event: Event = serde_json::from_value(json!({
            "kind": "tool_done",
            "call": "c1",
            "outcome": {"kind": "ok", "content": "42"}
        }))
        .unwrap();
        let mut state = RunState::new(RunId::new("r1"));
        state.state = State::Tools;
        state.calls.push(CallState {
            arguments: None,
            call: ToolCall {
                id: CallId::new("c1"),
                name: "grep".into(),
                arguments: json!({}),
                invalid: None,
            },
            decision: Some(Decision::Allow),
            tags: Vec::new(),
            resolved: Vec::new(),
            started: Some(Effect::Read),
            key: None,
            lost: false,
            noted: false,
            untrusted: false,
            fixed: false,
            outcome: None,
        });
        assert!(!fold_one(state, &rec(1, event)).unwrap().tainted);
    }

    #[test]
    fn model_done_finish_maps_to_stop_reasons() {
        let model = |finish| {
            let mut s = RunState::new(RunId::new("r1"));
            s.state = State::Model;
            s.pending_model = Some(PendingModel {
                turn: 1,
                attempt: 0,
            });
            fold_one(
                s,
                &rec(
                    1,
                    Event::ModelDone {
                        turn: 1,
                        usage: Usage::default(),
                        reply: message(Role::Assistant, "partial".into()),
                        finish,
                    },
                ),
            )
            .unwrap()
        };
        let refused = model(FinishReason::Refusal);
        assert_eq!(
            (refused.state, refused.stop),
            (State::Closing, Some(StopReason::Refused))
        );
        let filtered = model(FinishReason::ContentFilter);
        assert_eq!(
            (filtered.state, filtered.stop),
            (State::Closing, Some(StopReason::Refused))
        );
        let truncated = model(FinishReason::Length);
        assert_eq!(
            (truncated.state, truncated.stop),
            (State::Closing, Some(StopReason::Truncated))
        );
        let ok = model(FinishReason::Stop);
        assert_eq!((ok.state, ok.stop), (State::Verify, None));
    }

    #[test]
    fn identical_tool_calls_grow_a_streak_and_a_text_reply_clears_it() {
        let (run, (j, _)) = (RunId::new("r1"), journal());
        let after_first = fold(&run, &j[..4]).unwrap();
        assert_eq!(
            after_first
                .repeat
                .as_ref()
                .map(|r| (r.name.as_str(), r.count)),
            Some(("grep", 1))
        );

        let compose = fold(&run, &j[..7]).unwrap();
        assert_eq!(
            (compose.state, compose.repeat.as_ref().map(|r| r.count)),
            (State::Compose, Some(1))
        );
        let started = rec(
            8,
            Event::ModelStarted {
                turn: 2,
                attempt: 0,
                request: RequestRecord::stub("m"),
            },
        );
        let same = |seq, args| {
            rec(
                seq,
                Event::ModelDone {
                    turn: 2,
                    usage: Usage::default(),
                    reply: Message {
                        tool_calls: vec![ToolCall {
                            id: CallId::new("c9"),
                            name: "grep".into(),
                            arguments: args,
                            invalid: None,
                        }],
                        ..message(Role::Assistant, "again".into())
                    },
                    finish: FinishReason::ToolCalls,
                },
            )
        };

        let twin = fold_one(
            fold_one(compose.clone(), &started).unwrap(),
            &same(9, json!({})),
        )
        .unwrap();
        assert_eq!(twin.repeat.as_ref().map(|r| r.count), Some(2));

        let different = fold_one(
            fold_one(compose.clone(), &started).unwrap(),
            &same(9, json!({"q": 1})),
        )
        .unwrap();
        assert_eq!(
            different
                .repeat
                .as_ref()
                .map(|r| (r.count, r.arguments.clone())),
            Some((1, json!({"q": 1})))
        );

        let text = rec(
            9,
            Event::ModelDone {
                turn: 2,
                usage: Usage::default(),
                reply: message(Role::Assistant, "done".into()),
                finish: FinishReason::Stop,
            },
        );
        let cleared = fold_one(fold_one(compose, &started).unwrap(), &text).unwrap();
        assert_eq!(cleared.repeat, None);
    }

    #[test]
    fn bad_events_are_errors_not_panics() {
        let (run, (j, _)) = (RunId::new("r1"), journal());
        let illegal = |from, event| HarnessError::IllegalTransition { from, event };
        let mut unnamed_call = j[0].event.clone();
        if let Event::RunStarted { stored, .. } = &mut unnamed_call {
            *stored = Some(Box::new(StoredCall {
                call: ToolCall {
                    id: CallId::new(""),
                    name: "send".into(),
                    arguments: json!({}),
                    invalid: None,
                },
                tags: Vec::new(),
            }));
        }
        #[rustfmt::skip]
        let cases = [
            (0, rec(1, j[2].event.clone()), illegal(State::Start, "model_started")),
            (1, rec(3, j[2].event.clone()), illegal(State::Compose, "model_started")),
            (1, rec(2, Event::HistoryEdited { hook: "memory".into(), edit: HistoryEdit { from: 1, to: 0,
                insert: vec![], source: None, usage: Usage::default() } }), illegal(State::Compose, "history_edited")),
            (23, rec(24, j[22].event.clone()), HarnessError::Fenced(Epoch::new(1))),
            (24, rec(25, j[23].event.clone()), illegal(State::Suspended, "wait_resolved")),
            (1, rec(2, Event::RunEnded { reason: StopReason::Completed, output: None, detail: None }),
                illegal(State::Compose, "run_ended")),
            (0, rec(1, unnamed_call), illegal(State::Start, "run_started")),
        ];
        for (n, bad, want) in cases {
            let err = fold(&run, &j[..n]).and_then(|s| fold_one(s, &bad));
            assert_eq!(format!("{:?}", err.unwrap_err()), format!("{want:?}"));
        }
    }

    #[test]
    fn an_approved_wait_allows_the_call_without_reopening_a_wait() {
        let run = RunId::new("r1");
        let call = CallId::new("c1");
        let wait = WaitId::new("approve");
        let pin = Pin {
            texts: Default::default(),
            stop_on_reject: false,
            schema: 1,
            instructions: String::new(),
            model: "m".into(),
            max_turns: 8,
            max_repairs: 1,
            max_tokens: None,
            budget_tokens: None,
            temperature: None,
            max_child_depth: None,
            max_children: None,
            max_repeat_calls: None,
            max_model_attempts: None,
            max_model_losses: None,
            fallback_models: Vec::new(),
            compact_tokens: None,
            meta: RunMeta::default(),
            response_format: None,
            tools: BTreeMap::new(),
        };
        let events = [
            Event::RunStarted {
                input: RunInput {
                    messages: vec![message(Role::User, "hi".into())],
                },
                pin,
                parent: None,
                tainted: false,
                stored: None,
            },
            Event::ModelStarted {
                turn: 1,
                attempt: 0,
                request: RequestRecord::stub("m"),
            },
            Event::ModelDone {
                turn: 1,
                usage: Usage {
                    input: 1,
                    output: 1,
                    ..Usage::default()
                },
                reply: Message {
                    tool_calls: vec![ToolCall {
                        id: call.clone(),
                        name: "grep".into(),
                        arguments: json!({}),
                        invalid: None,
                    }],
                    ..message(Role::Assistant, "ok".into())
                },
                finish: FinishReason::ToolCalls,
            },
            Event::ToolGated {
                arguments: None,
                call: call.clone(),
                decision: Decision::Await {
                    wait: Wait::Approval {
                        id: wait.clone(),
                        call: call.clone(),
                    },
                },
                by: None,
                tags: vec![],
            },
            Event::WaitResolved {
                wait,
                signal: Signal::approved(None),
            },
        ];
        let log: Vec<_> = events
            .into_iter()
            .enumerate()
            .map(|(i, event)| rec(i as u64 + 1, event))
            .collect();
        let s = fold(&run, &log).unwrap();
        assert_eq!(s.state, State::Tools);
        assert!(s.waits.is_empty());
        assert_eq!(s.calls.len(), 1);
        assert_eq!(s.calls[0].decision, Some(Decision::Allow));
        assert_eq!(s.calls[0].outcome, None);
    }

    #[test]
    fn a_duplicate_completion_folds_once() {
        let parent = RunId::new("parent");
        let child = RunId::new("kid");
        let pin = Pin {
            texts: Default::default(),
            stop_on_reject: false,
            schema: 1,
            instructions: String::new(),
            model: "m".into(),
            max_turns: 4,
            max_repairs: 0,
            max_tokens: None,
            budget_tokens: None,
            temperature: None,
            max_child_depth: None,
            max_children: None,
            max_repeat_calls: None,
            max_model_attempts: None,
            max_model_losses: None,
            fallback_models: Vec::new(),
            compact_tokens: None,
            meta: RunMeta::default(),
            response_format: None,
            tools: BTreeMap::new(),
        };
        let completion = Completion {
            child: child.clone(),
            end_seq: Seq::new(4),
            reason: StopReason::Completed,
            output: Some("ok".into()),
            usage: Usage {
                input: 4,
                output: 0,
                cached: 0,
                reasoning: 0,
            },
            untrusted: false,
        };
        let started = rec(
            1,
            Event::RunStarted {
                input: RunInput {
                    messages: vec![message(Role::User, "hi".into())],
                },
                pin,
                parent: None,
                tainted: false,
                stored: None,
            },
        );
        let first = rec(
            2,
            Event::ChildCompleted {
                completion: completion.clone(),
            },
        );
        let second = rec(
            3,
            Event::ChildCompleted {
                completion: completion.clone(),
            },
        );
        let once = fold(&parent, &[started.clone(), first.clone()]).unwrap();
        let twice = fold(&parent, &[started, first, second]).unwrap();
        assert_eq!(once.undelivered, vec![completion]);
        assert_eq!(twice.undelivered, once.undelivered);
        assert_eq!(twice.state, State::Compose);
        assert_eq!(twice.usage.total(), 4);
    }

    #[test]
    fn child_usage_deltas_accumulate_per_child() {
        let parent = RunId::new("parent");
        let child = RunId::new("kid");
        let pin = Pin {
            texts: Default::default(),
            stop_on_reject: false,
            schema: 1,
            instructions: String::new(),
            model: "m".into(),
            max_turns: 4,
            max_repairs: 0,
            max_tokens: None,
            budget_tokens: None,
            temperature: None,
            max_child_depth: None,
            max_children: None,
            max_repeat_calls: None,
            max_model_attempts: None,
            max_model_losses: None,
            fallback_models: Vec::new(),
            compact_tokens: None,
            meta: RunMeta::default(),
            response_format: None,
            tools: BTreeMap::new(),
        };
        let started = rec(
            1,
            Event::RunStarted {
                input: RunInput::default(),
                pin,
                parent: None,
                tainted: false,
                stored: None,
            },
        );
        let spawned = rec(
            2,
            Event::ChildSpawned {
                child: child.clone(),
                key: ChildKey::new("k"),
                task: ChildTask {
                    prompt: "look".into(),
                },
            },
        );
        let park = rec(
            3,
            Event::ChildCompleted {
                completion: Completion {
                    child: child.clone(),
                    end_seq: Seq::new(5),
                    reason: StopReason::Suspended,
                    output: None,
                    usage: Usage {
                        input: 10,
                        output: 0,
                        cached: 0,
                        reasoning: 0,
                    },
                    untrusted: false,
                },
            },
        );
        let done = rec(
            4,
            Event::ChildCompleted {
                completion: Completion {
                    child: child.clone(),
                    end_seq: Seq::new(9),
                    reason: StopReason::Completed,
                    output: Some("ok".into()),
                    usage: Usage {
                        input: 5,
                        output: 2,
                        cached: 0,
                        reasoning: 0,
                    },
                    untrusted: false,
                },
            },
        );
        let state = fold(&parent, &[started, spawned, park, done]).unwrap();
        assert_eq!(state.usage.total(), 17);
        assert_eq!(
            state.children.get(&child).map(|c| c.usage_credited.total()),
            Some(17)
        );
        assert_eq!(state.undelivered.len(), 2);
    }

    #[test]
    fn child_usage_stops_the_parent_at_the_next_turn() {
        let parent = RunId::new("parent");
        let pin = Pin {
            texts: Default::default(),
            stop_on_reject: false,
            schema: 1,
            instructions: String::new(),
            model: "m".into(),
            max_turns: 4,
            max_repairs: 0,
            max_tokens: None,
            budget_tokens: Some(15),
            temperature: None,
            max_child_depth: None,
            max_children: None,
            max_repeat_calls: None,
            max_model_attempts: None,
            max_model_losses: None,
            fallback_models: Vec::new(),
            compact_tokens: None,
            meta: RunMeta::default(),
            response_format: None,
            tools: BTreeMap::new(),
        };
        let started = rec(
            1,
            Event::RunStarted {
                input: RunInput::default(),
                pin,
                parent: None,
                tainted: false,
                stored: None,
            },
        );
        let done = rec(
            2,
            Event::ChildCompleted {
                completion: Completion {
                    child: RunId::new("kid"),
                    end_seq: Seq::new(3),
                    reason: StopReason::Completed,
                    output: None,
                    usage: Usage {
                        input: 9,
                        output: 6,
                        cached: 0,
                        reasoning: 0,
                    },
                    untrusted: false,
                },
            },
        );
        let state = fold(&parent, &[started, done]).unwrap();
        assert_eq!(state.usage.total(), 15);
        assert!(matches!(
            crate::next(&state, Timestamp::new(0)),
            crate::Step::Limit {
                reason: StopReason::BudgetExhausted
            }
        ));
    }

    #[test]
    fn an_old_child_completed_without_usage_folds() {
        let parent = RunId::new("parent");
        let pin = Pin {
            texts: Default::default(),
            stop_on_reject: false,
            schema: 1,
            instructions: String::new(),
            model: "m".into(),
            max_turns: 4,
            max_repairs: 0,
            max_tokens: None,
            budget_tokens: Some(15),
            temperature: None,
            max_child_depth: None,
            max_children: None,
            max_repeat_calls: None,
            max_model_attempts: None,
            max_model_losses: None,
            fallback_models: Vec::new(),
            compact_tokens: None,
            meta: RunMeta::default(),
            response_format: None,
            tools: BTreeMap::new(),
        };
        let started = rec(
            1,
            Event::RunStarted {
                input: RunInput::default(),
                pin,
                parent: None,
                tainted: false,
                stored: None,
            },
        );
        let raw = format!(
            r#"{{"schema":{},"seq":2,"at":1,"kind":"child_completed","completion":{{"child":"kid","end_seq":1,"reason":"completed","output":"ok"}}}}"#,
            crate::SCHEMA_VERSION
        );
        let done: Recorded = serde_json::from_str(&raw).unwrap();
        let state = fold(&parent, &[started, done]).unwrap();
        assert_eq!((state.usage.total(), state.tainted), (0, false));
        assert_eq!(state.undelivered[0].output.as_deref(), Some("ok"));
    }

    #[test]
    fn only_a_failed_call_is_answered_with_a_failed_message() {
        let outcomes = [
            (
                ToolOutcome::Failed {
                    message: "no".into(),
                },
                true,
            ),
            (
                ToolOutcome::Ok {
                    content: "yes".into(),
                    meta: None,
                },
                false,
            ),
        ];
        for (outcome, want) in outcomes {
            let (mut log, _) = journal();
            log.truncate(7);
            log[6].event = Event::ToolDone {
                call: CallId::new("c1"),
                outcome,
                untrusted: false,
            };
            let state = fold(&RunId::new("r1"), &log).unwrap();
            let answer = state.history.last().unwrap();
            assert_eq!((answer.role, answer.failed), (Role::Tool, want));
        }
    }

    #[test]
    fn model_failed_usage_folds_and_old_records_without_usage_still_fold() {
        let (run, (j, _)) = (RunId::new("r1"), journal());
        let model = fold(&run, &j[..3]).unwrap();
        let old: Recorded = serde_json::from_str(&format!(
            r#"{{"schema":{},"seq":4,"at":1,"kind":"model_failed","turn":1,"class":"transient","recovery":{{"kind":"give_up"}}}}"#,
            crate::SCHEMA_VERSION
        ))
        .unwrap();
        let without_usage = fold_one(model.clone(), &old).unwrap();
        assert_eq!(without_usage.usage.total(), 0);

        let billed = rec(
            4,
            Event::ModelFailed {
                turn: 1,
                class: ErrorClass::Transient,
                recovery: Recovery::Retry {
                    after: Duration::from_secs(1),
                },
                hook: None,
                usage: Usage {
                    input: 7,
                    output: 3,
                    cached: 0,
                    reasoning: 0,
                },
                message: String::new(),
            },
        );
        let with_usage = fold_one(model, &billed).unwrap();
        assert_eq!(with_usage.usage.total(), 10);
    }

    #[test]
    fn completion_delivered_moves_entry_and_formats_fallback() {
        let parent = RunId::new("parent");
        let pin = Pin {
            texts: Default::default(),
            stop_on_reject: false,
            schema: 1,
            instructions: String::new(),
            model: "m".into(),
            max_turns: 4,
            max_repairs: 0,
            max_tokens: None,
            budget_tokens: None,
            temperature: None,
            max_child_depth: None,
            max_children: None,
            max_repeat_calls: None,
            max_model_attempts: None,
            max_model_losses: None,
            fallback_models: Vec::new(),
            compact_tokens: None,
            meta: RunMeta::default(),
            response_format: None,
            tools: BTreeMap::new(),
        };
        let c1 = Completion {
            child: RunId::new("kid-1"),
            end_seq: Seq::new(4),
            reason: StopReason::Completed,
            output: Some("summary".into()),
            usage: Usage::default(),
            untrusted: false,
        };
        let c2 = Completion {
            child: RunId::new("kid-2"),
            end_seq: Seq::new(7),
            reason: StopReason::Failed,
            output: Some("secret failure text".into()),
            usage: Usage::default(),
            untrusted: false,
        };
        let log = vec![
            rec(
                1,
                Event::RunStarted {
                    input: RunInput::default(),
                    pin,
                    parent: None,
                    tainted: false,
                    stored: None,
                },
            ),
            rec(
                2,
                Event::ChildCompleted {
                    completion: c1.clone(),
                },
            ),
            rec(
                3,
                Event::ChildCompleted {
                    completion: c2.clone(),
                },
            ),
            rec(
                4,
                Event::CompletionDelivered {
                    child: c1.child.clone(),
                    completion: c1.end_seq,
                },
            ),
            rec(
                5,
                Event::CompletionDelivered {
                    child: c2.child.clone(),
                    completion: c2.end_seq,
                },
            ),
        ];
        let state = fold(&parent, &log).unwrap();
        assert_eq!(state.state, State::Compose);
        assert!(state.undelivered.is_empty());
        assert_eq!(state.delivered, vec![c1, c2]);
        assert_eq!(state.history.len(), 2);
        assert_eq!(
            (
                state.history[0].role,
                state.history[0].content.as_str(),
                state.history[0].source.as_deref()
            ),
            (Role::User, "summary", Some("child:kid-1"))
        );
        assert_eq!(
            (
                state.history[1].role,
                state.history[1].content.as_str(),
                state.history[1].source.as_deref()
            ),
            (Role::User, "child kid-2 ended: failed", Some("child:kid-2"))
        );

        let missing = rec(
            6,
            Event::CompletionDelivered {
                child: RunId::new("kid-1"),
                completion: Seq::new(4),
            },
        );
        assert!(matches!(
            fold_one(state, &missing),
            Err(HarnessError::IllegalTransition {
                from: State::Compose,
                event: "completion_delivered"
            })
        ));
    }

    #[test]
    fn wait_resolution_matrix_matches_rules_and_rejects_without_mutating_state() {
        let call_id = CallId::new("c1");
        let wait_id = WaitId::new("w1");
        let base_call = || CallState {
            arguments: None,
            call: ToolCall {
                id: call_id.clone(),
                name: "grep".into(),
                arguments: json!({}),
                invalid: None,
            },
            decision: Some(Decision::Await {
                wait: Wait::Approval {
                    id: wait_id.clone(),
                    call: call_id.clone(),
                },
            }),
            tags: Vec::new(),
            resolved: Vec::new(),
            started: None,
            key: None,
            lost: false,
            noted: false,
            untrusted: false,
            fixed: false,
            outcome: None,
        };
        let suspended = |wait: Wait, with_call: bool| {
            let mut s = RunState::new(RunId::new("r1"));
            s.state = State::Suspended;
            s.waits.push(wait);
            if with_call {
                s.calls.push(base_call());
            }
            s
        };
        let resolve = |s: RunState, signal: Signal| {
            fold_one(
                s,
                &rec(
                    1,
                    Event::WaitResolved {
                        wait: wait_id.clone(),
                        signal,
                    },
                ),
            )
        };

        let all_signals = || {
            [
                ("approved", Signal::approved(None)),
                ("rejected", Signal::rejected("no", None)),
                ("expired", Signal::expired()),
                ("rerun", Signal::rerun(None)),
                ("value", Signal::value("v", None)),
            ]
        };

        let matrix: Vec<(Wait, bool, &[&str])> = vec![
            (
                Wait::Approval {
                    id: wait_id.clone(),
                    call: call_id.clone(),
                },
                true,
                &["approved", "rejected", "expired"],
            ),
            (
                Wait::Connector {
                    id: wait_id.clone(),
                    call: call_id.clone(),
                },
                true,
                &["approved", "rerun", "rejected", "expired"],
            ),
            (
                Wait::UnknownOutcome {
                    id: wait_id.clone(),
                    call: call_id.clone(),
                },
                true,
                &["rerun", "value", "rejected", "expired"],
            ),
            (
                Wait::User {
                    id: wait_id.clone(),
                },
                false,
                &["value", "expired", "rejected"],
            ),
            (
                Wait::Timer {
                    id: wait_id.clone(),
                    until: Timestamp::new(10),
                    call: call_id.clone(),
                },
                true,
                &["expired"],
            ),
            (
                Wait::Child {
                    id: wait_id.clone(),
                    child: RunId::new("kid"),
                },
                false,
                &["expired", "value", "rejected"],
            ),
        ];

        for (wait, with_call, allowed) in matrix {
            for (name, signal) in all_signals() {
                let result = resolve(suspended(wait.clone(), with_call), signal);
                if allowed.contains(&name) {
                    let next = result.unwrap_or_else(|e| {
                        panic!("expected {wait:?} to accept {name}, got {e:?}")
                    });
                    assert!(next.waits.is_empty(), "{wait:?} on {name}");
                } else {
                    assert!(
                        matches!(
                            result,
                            Err(HarnessError::IllegalTransition {
                                event: "wait_resolved",
                                ..
                            })
                        ),
                        "expected {wait:?} to reject {name}"
                    );
                }
            }
        }

        let rejected = resolve(
            suspended(
                Wait::Approval {
                    id: wait_id.clone(),
                    call: call_id.clone(),
                },
                true,
            ),
            Signal::rejected("denied by cfo", Some("cfo".into())),
        )
        .unwrap();
        assert_eq!(rejected.state, State::Compose);
        assert_eq!(rejected.history[0].content, "denied: denied by cfo");

        let connector_rerun = resolve(
            suspended(
                Wait::Connector {
                    id: wait_id.clone(),
                    call: call_id.clone(),
                },
                true,
            ),
            Signal::approved(None),
        )
        .unwrap();
        assert_eq!(connector_rerun.state, State::Gate);
        assert_eq!(connector_rerun.calls[0].decision, None);

        let unknown_rejected = resolve(
            suspended(
                Wait::UnknownOutcome {
                    id: wait_id.clone(),
                    call: call_id.clone(),
                },
                true,
            ),
            Signal::rejected("not applied", None),
        )
        .unwrap();
        assert_eq!(unknown_rejected.state, State::Compose);
        assert_eq!(unknown_rejected.history[0].content, "not applied");

        let user_rejected = resolve(
            suspended(
                Wait::User {
                    id: wait_id.clone(),
                },
                false,
            ),
            Signal::rejected("cancelled", None),
        )
        .unwrap();
        assert_eq!(user_rejected.state, State::Compose);
        assert!(user_rejected.history.is_empty());

        let timer_expired = resolve(
            suspended(
                Wait::Timer {
                    id: wait_id.clone(),
                    until: Timestamp::new(10),
                    call: call_id.clone(),
                },
                true,
            ),
            Signal::expired(),
        )
        .unwrap();
        assert_eq!(timer_expired.state, State::Tools);
        assert_eq!(timer_expired.calls[0].decision, Some(Decision::Allow));
        assert!(timer_expired.calls[0].granted(&wait_id));
    }

    #[test]
    fn run_ended_follows_event_reason_not_prior_stop() {
        let mut s = RunState::new(RunId::new("r1"));
        s.state = State::Closing;
        s.seq = Seq::new(1);
        s.stop = Some(StopReason::Completed);
        let next = fold_one(
            s,
            &rec(
                2,
                Event::RunEnded {
                    reason: StopReason::Failed,
                    output: None,
                    detail: None,
                },
            ),
        )
        .unwrap();
        assert_eq!(next.state, State::Failed);
        assert_eq!(next.stop, Some(StopReason::Failed));
    }

    #[test]
    fn fold_rejects_wrong_schema_version() {
        let mut bad = rec(
            1,
            Event::RunStarted {
                input: RunInput::default(),
                pin: Pin {
                    schema: 1,
                    instructions: String::new(),
                    model: "m".into(),
                    max_turns: 1,
                    max_repairs: 0,
                    max_tokens: None,
                    budget_tokens: None,
                    temperature: None,
                    max_child_depth: None,
                    max_children: None,
                    max_repeat_calls: None,
                    max_model_attempts: None,
                    max_model_losses: None,
                    fallback_models: Vec::new(),
                    compact_tokens: None,
                    meta: RunMeta::default(),
                    response_format: None,
                    tools: BTreeMap::new(),
                    texts: Default::default(),
                    stop_on_reject: false,
                },
                parent: None,
                tainted: false,
                stored: None,
            },
        );
        bad.schema = crate::SCHEMA_VERSION.wrapping_add(1);
        let err = fold_one(RunState::new(RunId::new("r1")), &bad).unwrap_err();
        assert!(matches!(err, HarnessError::Decode(_)));
    }

    #[test]
    fn run_claimed_leaves_calls_and_waits_unchanged() {
        let wait = Wait::Approval {
            id: WaitId::new("approve"),
            call: CallId::new("c1"),
        };
        let mut s = RunState::new(RunId::new("r1"));
        s.state = State::Gate;
        s.calls.push(CallState {
            arguments: None,
            call: ToolCall {
                id: CallId::new("c1"),
                name: "grep".into(),
                arguments: json!({}),
                invalid: None,
            },
            decision: Some(Decision::Await { wait: wait.clone() }),
            tags: Vec::new(),
            resolved: Vec::new(),
            started: None,
            key: None,
            lost: false,
            noted: false,
            untrusted: false,
            fixed: false,
            outcome: None,
        });
        s.waits.push(wait.clone());
        let next = fold_one(
            s.clone(),
            &rec(
                1,
                Event::RunClaimed {
                    epoch: Epoch::new(1),
                },
            ),
        )
        .unwrap();
        assert_eq!(next.state, State::Gate);
        assert_eq!(next.epoch, Epoch::new(1));
        assert_eq!(next.calls[0].decision, s.calls[0].decision);
        assert_eq!(next.waits, s.waits);
    }

    #[test]
    fn child_completion_clears_wait_outside_suspended() {
        let child = RunId::new("kid");
        let mut s = RunState::new(RunId::new("r1"));
        s.state = State::Gate;
        s.waits.push(Wait::Child {
            id: WaitId::new("kid-wait"),
            child: child.clone(),
        });
        let completion = Completion {
            child,
            end_seq: Seq::new(2),
            reason: StopReason::Completed,
            output: Some("ok".into()),
            usage: Usage::default(),
            untrusted: false,
        };
        let next = fold_one(s, &rec(1, Event::ChildCompleted { completion })).unwrap();
        assert_eq!(next.state, State::Gate);
        assert!(next.waits.is_empty());
        assert_eq!(next.undelivered.len(), 1);
    }

    #[test]
    fn tool_gated_child_wait_skips_already_completed_children() {
        let child = RunId::new("kid");
        let call = CallId::new("c1");
        let mut s = RunState::new(RunId::new("r1"));
        s.state = State::Gate;
        s.calls.push(CallState {
            arguments: None,
            call: ToolCall {
                id: call.clone(),
                name: "await_child".into(),
                arguments: json!({}),
                invalid: None,
            },
            decision: None,
            tags: Vec::new(),
            resolved: Vec::new(),
            started: None,
            key: None,
            lost: false,
            noted: false,
            untrusted: false,
            fixed: false,
            outcome: None,
        });
        s.undelivered.push(Completion {
            child: child.clone(),
            end_seq: Seq::new(2),
            reason: StopReason::Completed,
            output: Some("ok".into()),
            usage: Usage::default(),
            untrusted: false,
        });
        let next = fold_one(
            s,
            &rec(
                1,
                Event::ToolGated {
                    arguments: None,
                    call,
                    decision: Decision::Await {
                        wait: Wait::Child {
                            id: WaitId::new("kid-wait"),
                            child,
                        },
                    },
                    by: None,
                    tags: vec![],
                },
            ),
        )
        .unwrap();
        assert!(next.waits.is_empty());
        assert_eq!(next.state, State::Compose);
    }

    #[test]
    fn user_wait_value_lands_after_tool_replies() {
        let run = RunId::new("r1");
        let call = CallId::new("c1");
        let wait = WaitId::new("user");
        let mut s = RunState::new(run);
        s.state = State::Suspended;
        s.history.push(Message {
            tool_calls: vec![ToolCall {
                id: call.clone(),
                name: "grep".into(),
                arguments: json!({}),
                invalid: None,
            }],
            ..message(Role::Assistant, "ask".into())
        });
        s.calls.push(CallState {
            arguments: None,
            call: ToolCall {
                id: call.clone(),
                name: "grep".into(),
                arguments: json!({}),
                invalid: None,
            },
            decision: Some(Decision::Await {
                wait: Wait::User { id: wait.clone() },
            }),
            tags: Vec::new(),
            resolved: Vec::new(),
            started: None,
            key: None,
            lost: false,
            noted: false,
            untrusted: false,
            fixed: false,
            outcome: Some(ToolOutcome::Ok {
                content: "42".into(),
                meta: None,
            }),
        });
        s.waits.push(Wait::User { id: wait.clone() });
        let next = fold_one(
            s,
            &rec(
                1,
                Event::WaitResolved {
                    wait,
                    signal: Signal::value("go", None),
                },
            ),
        )
        .unwrap();
        assert_eq!(next.state, State::Compose);
        assert!(next.pending_user.is_empty());
        assert_eq!(
            next.history
                .iter()
                .map(|m| (m.role, m.content.as_str()))
                .collect::<Vec<_>>(),
            [
                (Role::Assistant, "ask"),
                (Role::Tool, "42"),
                (Role::User, "go"),
            ]
        );
    }

    #[test]
    fn model_done_rejects_empty_or_duplicate_call_ids() {
        let base = || {
            let mut s = RunState::new(RunId::new("r1"));
            s.state = State::Model;
            s
        };
        let done = |ids: &[&str]| Event::ModelDone {
            turn: 1,
            usage: Usage::default(),
            reply: Message {
                tool_calls: ids
                    .iter()
                    .map(|id| ToolCall {
                        id: CallId::new(*id),
                        name: "grep".into(),
                        arguments: json!({}),
                        invalid: None,
                    })
                    .collect(),
                ..message(Role::Assistant, "ok".into())
            },
            finish: FinishReason::ToolCalls,
        };
        let reject = |ids: &[&str]| {
            assert!(matches!(
                fold_one(base(), &rec(1, done(ids))),
                Err(HarnessError::IllegalTransition {
                    from: State::Model,
                    event: "model_done",
                })
            ));
        };
        reject(&[""]);
        reject(&["c1", ""]);
        reject(&["c1", "c1"]);
        let ok = fold_one(base(), &rec(1, done(&["c1", "c2"]))).unwrap();
        assert_eq!(ok.calls.len(), 2);
        assert_eq!(ok.state, State::Gate);
    }
}
