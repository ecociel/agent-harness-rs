//! Journal events: the facts a run records, one JSON object per entry.
//!
//! A `Recorded` is the journal entry. Its header (`schema`, `seq`, `at`) and
//! the event's `kind` and fields share one object. Unknown fields are ignored
//! so older readers accept newer writers, and an unknown `kind` is a decode
//! error rather than a silent skip.

use std::collections::BTreeMap;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::{CallId, ChildKey, Epoch, IdemKey, RunId, Seq};

/// The journal format version every `Recorded` carries.
pub const SCHEMA_VERSION: u16 = 10;

/// Wall-clock time in unix milliseconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Timestamp(u64);

impl Timestamp {
    pub const fn new(millis: u64) -> Self {
        Self(millis)
    }

    pub const fn as_millis(self) -> u64 {
        self.0
    }
}

/// Names a wait, so a later signal can resolve it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct WaitId(String);

impl WaitId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// The [`Wait::UnknownOutcome`] that the `ToolLost` at `seq` opens.
    pub fn lost(seq: Seq) -> Self {
        Self(format!("lost-{seq}"))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RunInput {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub messages: Vec<crate::model::Message>,
}

/// Host attribution metadata pinned at run start.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunMeta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tenant: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tags: BTreeMap<String, String>,
}

impl RunMeta {
    pub fn is_empty(&self) -> bool {
        self.owner.is_none() && self.tenant.is_none() && self.tags.is_empty()
    }
}

/// Settings fixed when a run starts, so a replay runs under the same terms.
/// `tools` maps the tools the host pinned at start to their fingerprints.
/// The runner reads only its [`crate::START_BACKGROUND`] key. The tools a run
/// may call come from its [`crate::ToolSource`] on each step, and each
/// `ModelStarted` records the advertised tools whenever they change, so a
/// tool that appears mid-run is on the record of the call that first
/// advertised it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pin {
    pub schema: u16,
    pub instructions: String,
    pub model: String,
    pub max_turns: u32,
    pub max_repairs: u32,
    /// Per-call ceiling passed to the model request. Not a run budget.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// Cap on cumulative `Usage::total` (input + output) for the run.
    /// Checked when a new turn would open. `None` does not cap spend.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tools: BTreeMap<String, String>,
    /// Deepest child allowed. A root is depth 0. `None` does not cap depth.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_child_depth: Option<u32>,
    /// Children this run may spawn. `None` does not cap fan-out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_children: Option<u32>,
    /// Consecutive identical tool calls (same name and arguments) allowed
    /// before `next` stops with `LoopDetected`. `None` leaves detection off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_repeat_calls: Option<u32>,
    /// Model calls allowed on the pinned model before a recovery policy
    /// gives up or falls back. `None` defers to the policy's default. The
    /// runner holds a compaction to this many calls, or 3 for `None`, plus
    /// one for each of `fallback_models`, whatever the policy asks for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_model_attempts: Option<u32>,
    /// Lost model calls one turn sends again. A call is lost when its worker
    /// dies before the reply is recorded. One more loss ends the run
    /// `Failed`. `None` allows 3. A lost call does not use up
    /// `max_turns` or `budget_tokens`, because its usage is unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_model_losses: Option<u32>,
    /// Models tried in order after the pinned model's attempts are spent.
    /// Each entry gets one call; the override clears when the turn ends.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fallback_models: Vec<String>,
    /// Compact when a new turn would open and the compactor's token estimate
    /// is at or over this. `None` leaves compaction off, including after
    /// `ContextLength`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compact_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "RunMeta::is_empty")]
    pub meta: RunMeta,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<crate::model::ResponseFormat>,
    /// What the model reads for a call that returned no content. Boxed to
    /// keep [`Event`] small.
    #[serde(default, skip_serializing_if = "ToolTexts::is_empty")]
    pub texts: Box<ToolTexts>,
    /// A person's rejection of an approval ends the run `Denied`, with the
    /// rejection's reason as the detail and no further model call. Calls of
    /// the batch that have not run are skipped. `false` hands the rejection
    /// to the model and goes on.
    #[serde(default, skip_serializing_if = "is_false")]
    pub stop_on_reject: bool,
}

/// The text the model reads for a call that returned no content, in place
/// of the default. `{reason}` stands for the reason and `{approval}` for
/// the approval id. The pin carries them, so a fold of the journal gives
/// the same history on every replay.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolTexts {
    /// A gate denied the call, or the wait that held it expired, with
    /// `{reason}` then `expired`. Default `denied: {reason}`, or `denied`
    /// when the reason is empty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub denied: Option<String>,
    /// A person rejected the call's approval. Default as `denied`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejected: Option<String>,
    /// A person dismissed the sign-in the call waited on. Default as `denied`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dismissed: Option<String>,
    /// A gate proposed the call. Default `proposed for approval: {approval}`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proposed: Option<String>,
    /// The run was cancelled while the call ran. Default `cancelled`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancelled: Option<String>,
    /// The call started and no result was recorded. Default `outcome unknown`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unknown: Option<String>,
    /// The run stopped before the call ran. Default `skipped`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skipped: Option<String>,
    /// Added on a line of its own after the text of a denied, rejected,
    /// dismissed or proposed call when a crash lost an earlier run of it.
    /// Default `an earlier run of this call may have taken effect`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lost: Option<String>,
}

impl ToolTexts {
    pub fn is_empty(&self) -> bool {
        self == &Self::default()
    }

    /// Every text, for a guard to pass over.
    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = &mut String> {
        [
            &mut self.denied,
            &mut self.rejected,
            &mut self.dismissed,
            &mut self.proposed,
            &mut self.cancelled,
            &mut self.unknown,
            &mut self.skipped,
            &mut self.lost,
        ]
        .into_iter()
        .flatten()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParentRef {
    pub run: RunId,
}

/// Replaces history entries `from..to` with `insert`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HistoryEdit {
    pub from: u32,
    pub to: u32,
    #[serde(rename = "with", default, skip_serializing_if = "Vec::is_empty")]
    pub insert: Vec<crate::model::Message>,
    /// Where the edit came from. `compact` is reserved for the runner's own
    /// compaction, and a hook's edit that claims it loses its source.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Model spend for this edit. Empty for a hook that did not call a model.
    #[serde(default, skip_serializing_if = "usage_empty")]
    pub usage: crate::Usage,
}

fn usage_empty(usage: &crate::Usage) -> bool {
    *usage == crate::Usage::default()
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tag {
    pub key: String,
    pub value: String,
}

/// A call a person approved before its run started, such as an accepted
/// proposal. A run that starts with one makes this call and asks no model.
/// See [`crate::Agent::run_call`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StoredCall {
    pub call: crate::model::ToolCall,
    /// The approval's tags, which each gate ruling on the call carries.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<Tag>,
}

/// What a suspended run is waiting for. `id` is what a `WaitResolved` names.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Wait {
    Approval {
        id: WaitId,
        call: CallId,
    },
    Connector {
        id: WaitId,
        call: CallId,
    },
    User {
        id: WaitId,
    },
    Timer {
        id: WaitId,
        until: Timestamp,
        #[serde(default = "empty_call")]
        call: CallId,
    },
    UnknownOutcome {
        id: WaitId,
        call: CallId,
    },
    Child {
        id: WaitId,
        child: RunId,
    },
}

fn empty_call() -> CallId {
    CallId::new("")
}

impl Wait {
    /// The tool call this wait holds, for the kinds that hold one.
    pub fn call(&self) -> Option<&CallId> {
        match self {
            Wait::Approval { call, .. }
            | Wait::Connector { call, .. }
            | Wait::Timer { call, .. }
            | Wait::UnknownOutcome { call, .. } => Some(call),
            Wait::User { .. } | Wait::Child { .. } => None,
        }
    }

    pub fn id(&self) -> &WaitId {
        match self {
            Wait::Approval { id, .. }
            | Wait::Connector { id, .. }
            | Wait::User { id }
            | Wait::Timer { id, .. }
            | Wait::UnknownOutcome { id, .. }
            | Wait::Child { id, .. } => id,
        }
    }
}

/// A gate's ruling on one tool call.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Decision {
    Allow,
    Deny {
        reason: String,
    },
    Await {
        wait: Wait,
    },
    Halt {
        reason: StopReason,
    },
    /// The call never runs. It settles as [`crate::ToolOutcome::Proposed`]
    /// with the host's `approval` id, and the run goes on. The gate does not
    /// rule on the call again.
    Propose {
        approval: String,
    },
}

/// An output check's ruling on the final answer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Verdict {
    Accept,
    Revise { output: String },
    Block { reason: String },
}

/// What to do after a failed model call. `after` is recorded in milliseconds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Recovery {
    Retry {
        #[serde(with = "millis")]
        after: Duration,
    },
    Fallback {
        model: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        at: Option<u32>,
    },
    GiveUp,
}

mod millis {
    use std::time::Duration;

    use serde::{Deserialize, Deserializer, Serializer, ser::Error};

    pub fn serialize<S: Serializer>(d: &Duration, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_u64(u64::try_from(d.as_millis()).map_err(S::Error::custom)?)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Duration, D::Error> {
        u64::deserialize(d).map(Duration::from_millis)
    }
}

/// Why a run stopped. `RunEnded` ends `Completed` in `Done`, `Failed` in
/// `Failed`, and every other reason in `Stopped`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    Completed,
    MaxTurns,
    MaxRepairs,
    BudgetExhausted,
    Guardrail,
    Policy,
    LoopDetected,
    Cancelled,
    Failed,
    Refused,
    /// A person rejected an approval in a run pinned with
    /// [`Pin::stop_on_reject`], or the host stopped the run for a denial.
    Denied,
    Truncated,
    Suspended,
}

impl StopReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            StopReason::Completed => "completed",
            StopReason::MaxTurns => "max_turns",
            StopReason::MaxRepairs => "max_repairs",
            StopReason::BudgetExhausted => "budget_exhausted",
            StopReason::Guardrail => "guardrail",
            StopReason::Policy => "policy",
            StopReason::LoopDetected => "loop_detected",
            StopReason::Cancelled => "cancelled",
            StopReason::Failed => "failed",
            StopReason::Refused => "refused",
            StopReason::Denied => "denied",
            StopReason::Truncated => "truncated",
            StopReason::Suspended => "suspended",
        }
    }
}

/// How an open wait resolved.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Resolution {
    Approved,
    Rejected { reason: String },
    Expired,
    Rerun,
    Value { content: String },
}

/// The answer that resolves a wait.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Signal {
    pub resolution: Resolution,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub by: Option<String>,
}

impl Signal {
    pub fn approved(by: Option<String>) -> Self {
        Self {
            resolution: Resolution::Approved,
            by,
        }
    }

    pub fn rejected(reason: impl Into<String>, by: Option<String>) -> Self {
        Self {
            resolution: Resolution::Rejected {
                reason: reason.into(),
            },
            by,
        }
    }

    pub fn expired() -> Self {
        Self {
            resolution: Resolution::Expired,
            by: None,
        }
    }

    pub fn rerun(by: Option<String>) -> Self {
        Self {
            resolution: Resolution::Rerun,
            by,
        }
    }

    /// Answers a user wait, or gives the result of a lost call. The model
    /// reads `content` as the tool's result, so it taints the run when the
    /// lost call's tool is untrusted. Any other text a person enters, such as
    /// the reason of [`Signal::rejected`], counts as trusted.
    pub fn value(content: impl Into<String>, by: Option<String>) -> Self {
        Self {
            resolution: Resolution::Value {
                content: content.into(),
            },
            by,
        }
    }
}

/// A fired [`crate::CancelToken`] that could not stop its run yet.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Cancelled {
    /// The token's detail. Redacted, then capped at 1000 characters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

fn finish_is_stop(finish: &crate::model::FinishReason) -> bool {
    *finish == crate::model::FinishReason::Stop
}

fn is_false(b: &bool) -> bool {
    !*b
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChildTask {
    pub prompt: String,
}

/// How a child run ended, as its parent records it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Completion {
    pub child: RunId,
    pub end_seq: Seq,
    pub reason: StopReason,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    #[serde(default, skip_serializing_if = "usage_empty")]
    pub usage: crate::Usage,
    /// The child was tainted, so this result sticks taint on the parent.
    #[serde(default, skip_serializing_if = "is_false")]
    pub untrusted: bool,
}

/// One fact in a run's journal.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum Event {
    RunStarted {
        input: RunInput,
        pin: Pin,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        parent: Option<ParentRef>,
        /// Sticky when the parent was tainted at spawn. Old starts stay clean.
        #[serde(default, skip_serializing_if = "is_false")]
        tainted: bool,
        /// The one call a run from [`crate::Agent::run_call`] makes, in
        /// place of any model call. Boxed to keep [`Event`] small. Absent
        /// before schema 10.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stored: Option<Box<StoredCall>>,
    },
    /// Fences writes from the previous worker.
    RunClaimed {
        epoch: Epoch,
    },
    /// Admission hooks accepted the run.
    BeforeRunPassed,
    HistoryEdited {
        hook: String,
        edit: HistoryEdit,
    },
    /// `request` holds what the journal before it does not. Rebuild the
    /// request with [`crate::RequestRecord::rebuild`] or [`crate::requests`].
    /// Before schema 3 it held the whole request, which this version does
    /// not read.
    ModelStarted {
        turn: u32,
        attempt: u32,
        request: crate::RequestRecord,
    },
    ModelDone {
        turn: u32,
        reply: crate::model::Message,
        usage: crate::model::Usage,
        /// Why the provider stopped. Absent in journals written before this field.
        #[serde(default, skip_serializing_if = "finish_is_stop")]
        finish: crate::model::FinishReason,
    },
    ModelFailed {
        turn: u32,
        class: crate::model::ErrorClass,
        recovery: Recovery,
        /// Hook that chose this recovery. Absent when no hook decided.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        hook: Option<String>,
        /// Spend billed before the call failed. Absent when zero.
        #[serde(default, skip_serializing_if = "usage_empty")]
        usage: crate::model::Usage,
        /// The provider's error text, redacted, then capped at 1000
        /// characters. A `GiveUp` hands it to `RunEnded` as the detail.
        /// Absent when empty, and before schema 6.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        message: String,
    },
    ModelLost {
        turn: u32,
    },
    ToolGated {
        call: CallId,
        decision: Decision,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        by: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        tags: Vec<Tag>,
        /// Arguments the tool runs with in place of the model's, redacted.
        /// The model's history keeps the arguments it asked for. Absent
        /// before schema 8.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        arguments: Option<serde_json::Value>,
    },
    ToolStarted {
        call: CallId,
        effect: crate::tool::Effect,
        key: IdemKey,
        /// The tool is untrusted, so a person's [`Resolution::Value`] for the
        /// call taints the run if the call is lost. Absent before 0.8.0.
        #[serde(default, skip_serializing_if = "is_false")]
        untrusted: bool,
    },
    ToolDone {
        call: CallId,
        outcome: crate::tool::ToolOutcome,
        /// Set when the outcome carries an untrusted tool's text, its content or
        /// its error. Fold turns this into taint.
        #[serde(default, skip_serializing_if = "is_false")]
        untrusted: bool,
    },
    /// A started call has no result, because its worker died or a token
    /// fired while a [`crate::Effect::Once`] tool ran.
    ToolLost {
        call: CallId,
        /// Set when a token fired. The run then ends `Cancelled` once the
        /// host has answered the unknown outcome, whichever worker drives it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cancelled: Option<Cancelled>,
        /// The model reads of this loss if the call is denied or proposed
        /// later. Absent before 0.8.0, so older journals rebuild the
        /// requests they recorded.
        #[serde(default, skip_serializing_if = "is_false")]
        noted: bool,
    },
    /// A started call ended without a result because it needs `wait` first,
    /// such as a sign-in. `tags` describe the wait for a client, as a gate's
    /// tags describe its ruling. The run parks, and the resolution reruns or
    /// settles the call as it would a gate's wait. A wait for a child that
    /// has already completed does not park. Absent before schema 9.
    ToolAwaited {
        call: CallId,
        wait: Wait,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        tags: Vec<Tag>,
    },
    WaitResolved {
        wait: WaitId,
        signal: Signal,
    },
    OutputChecked {
        verdict: Verdict,
        /// Hook that returned this verdict.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        hook: Option<String>,
    },
    RunStopping {
        reason: StopReason,
        /// Hook that stopped the run. Absent when `next` stops it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        hook: Option<String>,
        /// Why, in the stopper's words, such as a [`crate::CancelToken`]'s
        /// detail. Redacted, then capped at 1000 characters. Absent before
        /// schema 5.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
    },
    RunEnded {
        reason: StopReason,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output: Option<String>,
        /// Why the run ended: the `RunStopping` detail, the failed model
        /// call's message, or a guardrail's block reason.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
    },
    ChildSpawned {
        child: RunId,
        key: ChildKey,
        task: ChildTask,
    },
    ChildSteered {
        child: RunId,
        message: String,
    },
    ChildCancelRequested {
        child: RunId,
    },
    /// Written to the parent's journal.
    ChildCompleted {
        completion: Completion,
    },
    CompletionDelivered {
        child: RunId,
        completion: Seq,
    },
}

/// A journal entry: the header and the event in one JSON object.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Recorded {
    pub schema: u16,
    pub seq: Seq,
    pub at: Timestamp,
    #[serde(flatten)]
    pub event: Event,
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;
    use crate::model::{ErrorClass, Message, Request, Role, ToolCall, Usage};
    use crate::tool::{Effect, ToolOutcome};
    use crate::{Params, RequestHash, RequestRecord, Splice};

    fn msg(role: Role, text: &str) -> Message {
        Message {
            role,
            content: text.into(),
            parts: vec![],
            tool_calls: vec![],
            tool_call_id: None,
            name: None,
            source: None,
            opaque: None,
            failed: false,
        }
    }

    fn recorded(seq: u64, event: Event) -> Recorded {
        Recorded {
            schema: SCHEMA_VERSION,
            seq: Seq::new(seq),
            at: Timestamp::new(1_700_000_000_000),
            event,
        }
    }

    #[test]
    fn a_failed_answer_keeps_the_request_hash_of_older_journals() {
        let answer = msg(Role::Tool, "no");
        let failed = Message {
            failed: true,
            ..answer.clone()
        };
        assert_eq!(
            serde_json::to_value(&answer).unwrap(),
            json!({"role": "tool", "content": "no"})
        );
        assert_eq!(
            serde_json::to_value(&failed).unwrap(),
            json!({"role": "tool", "content": "no", "failed": true})
        );
        let hash = |message: Message| {
            RequestHash::of(&Request {
                model: "m1".into(),
                messages: vec![message],
                tools: vec![],
                max_tokens: None,
                temperature: None,
                response_format: None,
            })
        };
        assert_eq!(hash(answer), hash(failed));
    }

    #[test]
    fn every_event_round_trips_as_one_object() {
        let (c1, kid, hi) = (CallId::new("c1"), RunId::new("kid"), msg(Role::User, "hi"));
        let hi_json = json!({"role": "user", "content": "hi"});
        let hash = RequestHash::of(&Request {
            model: "m1".into(),
            messages: vec![hi.clone()],
            tools: vec![],
            max_tokens: Some(64),
            temperature: None,
            response_format: None,
        });
        #[rustfmt::skip]
        let cases: Vec<(Event, Value)> = vec![
            (Event::RunStarted {
                input: RunInput { messages: vec![hi.clone()] },
                pin: Pin { schema: 1, instructions: "be brief".into(), model: "m1".into(), max_turns: 8,
                    max_repairs: 2, max_tokens: Some(512), temperature: None,
                    budget_tokens: None,
                    max_child_depth: None, max_children: None,
                    max_repeat_calls: None,
                    max_model_attempts: None, max_model_losses: None,
                    fallback_models: Vec::new(),
                    compact_tokens: None,
                    meta: RunMeta::default(),
                    response_format: None,
                    tools: BTreeMap::from([("grep".into(), "fp1".into())]),
                    texts: Box::new(ToolTexts { rejected: Some("user denied approval".into()),
                        denied: Some("{reason}".into()), ..ToolTexts::default() }),
                    stop_on_reject: true },
                parent: Some(ParentRef { run: RunId::new("p") }), tainted: false, stored: None },
             json!({"kind": "run_started", "input": {"messages": [hi_json]},
                "pin": {"schema": 1, "instructions": "be brief", "model": "m1", "max_turns": 8,
                    "max_repairs": 2, "max_tokens": 512, "tools": {"grep": "fp1"},
                    "texts": {"denied": "{reason}", "rejected": "user denied approval"},
                    "stop_on_reject": true},
                "parent": {"run": "p"}})),
            (Event::RunStarted { input: RunInput::default(),
                pin: Pin { schema: 1, instructions: String::new(), model: "m1".into(), max_turns: 1,
                    max_repairs: 0, max_tokens: None, temperature: None, budget_tokens: None,
                    max_child_depth: None, max_children: None, max_repeat_calls: None,
                    max_model_attempts: None, max_model_losses: None, fallback_models: Vec::new(), compact_tokens: None,
                    meta: RunMeta::default(), response_format: None, tools: BTreeMap::new(),
                    texts: Box::default(), stop_on_reject: false },
                parent: None, tainted: false, stored: Some(Box::new(StoredCall {
                    call: ToolCall { id: c1.clone(), name: "send".into(), arguments: json!({"to": "ada"}), invalid: None },
                    tags: vec![Tag { key: "approval_id".into(), value: "ap-1".into() }] })) },
             json!({"kind": "run_started", "input": {},
                "pin": {"schema": 1, "instructions": "", "model": "m1", "max_turns": 1, "max_repairs": 0},
                "stored": {"call": {"id": "c1", "name": "send", "arguments": {"to": "ada"}},
                    "tags": [{"key": "approval_id", "value": "ap-1"}]}})),
            (Event::RunClaimed { epoch: Epoch::new(2) }, json!({"kind": "run_claimed", "epoch": 2})),
            (Event::BeforeRunPassed, json!({"kind": "before_run_passed"})),
            (Event::HistoryEdited { hook: "compact".into(),
                edit: HistoryEdit { from: 0, to: 3, insert: vec![hi.clone()], source: None, usage: Usage::default() } },
             json!({"kind": "history_edited", "hook": "compact", "edit": {"from": 0, "to": 3, "with": [hi_json]}})),
            (Event::ModelStarted { turn: 1, attempt: 0, request: RequestRecord { model: "m1".into(),
                params: Some(Params { max_tokens: Some(64), temperature: None, response_format: None }),
                tools: Some(vec![]), edits: vec![Splice { from: 0, to: 0, with: vec![hi] }],
                settings: None, hash: hash.clone() } },
             json!({"kind": "model_started", "turn": 1, "attempt": 0,
                "request": {"model": "m1", "params": {"max_tokens": 64}, "tools": [],
                    "edits": [{"from": 0, "to": 0, "with": [hi_json]}], "hash": hash.as_str()}})),
            (Event::ModelStarted { turn: 1, attempt: 1, request: RequestRecord {
                settings: Some(json!({"effort": "high"})), ..RequestRecord::stub("m1") } },
             json!({"kind": "model_started", "turn": 1, "attempt": 1,
                "request": {"model": "m1", "settings": {"effort": "high"}, "hash": ""}})),
            (Event::ModelDone { turn: 1, reply: msg(Role::Assistant, "yo"),
                usage: Usage { input: 3, output: 1, ..Usage::default() },
                finish: crate::model::FinishReason::Stop },
             json!({"kind": "model_done", "turn": 1, "reply": {"role": "assistant", "content": "yo"},
                "usage": {"input": 3, "output": 1}})),
            (Event::ModelDone { turn: 2, reply: msg(Role::Assistant, "no"),
                usage: Usage::default(), finish: crate::model::FinishReason::Refusal },
             json!({"kind": "model_done", "turn": 2, "reply": {"role": "assistant", "content": "no"},
                "usage": {"input": 0, "output": 0}, "finish": "refusal"})),
            (Event::ModelFailed { turn: 1, class: ErrorClass::RateLimit,
                recovery: Recovery::Retry { after: Duration::from_millis(1500) }, hook: None,
                usage: Usage::default(), message: "429 slow down".into() },
             json!({"kind": "model_failed", "turn": 1, "class": "rate_limit",
                "recovery": {"kind": "retry", "after": 1500}, "message": "429 slow down"})),
            (Event::ModelLost { turn: 2 }, json!({"kind": "model_lost", "turn": 2})),
            (Event::ToolGated { call: c1.clone(),
                decision: Decision::Await { wait: Wait::Approval { id: WaitId::new("w1"), call: c1.clone() } },
                by: Some("policy".into()), tags: vec![Tag { key: "risk".into(), value: "write".into() }],
                arguments: None },
             json!({"kind": "tool_gated", "call": "c1",
                "decision": {"kind": "await", "wait": {"kind": "approval", "id": "w1", "call": "c1"}},
                "by": "policy", "tags": [{"key": "risk", "value": "write"}]})),
            (Event::ToolGated { call: c1.clone(), decision: Decision::Propose { approval: "ap-1".into() },
                by: Some("desk".into()), tags: vec![], arguments: Some(json!({"plugin": "crm@2"})) },
             json!({"kind": "tool_gated", "call": "c1", "decision": {"kind": "propose", "approval": "ap-1"},
                "by": "desk", "arguments": {"plugin": "crm@2"}})),
            (Event::ToolStarted { call: c1.clone(), effect: Effect::Once, key: IdemKey::new("k1"), untrusted: false },
             json!({"kind": "tool_started", "call": "c1", "effect": "once", "key": "k1"})),
            (Event::ToolDone { call: c1.clone(), outcome: ToolOutcome::Ok { content: "42".into(), meta: None }, untrusted: false },
             json!({"kind": "tool_done", "call": "c1", "outcome": {"kind": "ok", "content": "42"}})),
            (Event::ToolLost { call: c1.clone(), cancelled: None, noted: false }, json!({"kind": "tool_lost", "call": "c1"})),
            (Event::ToolStarted { call: c1.clone(), effect: Effect::Once, key: IdemKey::new("k1"), untrusted: true },
                json!({"kind": "tool_started", "call": "c1", "effect": "once", "key": "k1", "untrusted": true})),
            (Event::ToolLost { call: c1.clone(), cancelled: None, noted: true }, json!({"kind": "tool_lost", "call": "c1", "noted": true})),
            (Event::ToolLost { call: c1.clone(), cancelled: Some(Cancelled { detail: Some("paused".into()) }), noted: false },
             json!({"kind": "tool_lost", "call": "c1", "cancelled": {"detail": "paused"}})),
            (Event::ToolAwaited { call: c1.clone(),
                wait: Wait::Connector { id: WaitId::new("sign-in"), call: c1.clone() },
                tags: vec![Tag { key: "connector_id".into(), value: "github".into() }] },
             json!({"kind": "tool_awaited", "call": "c1",
                "wait": {"kind": "connector", "id": "sign-in", "call": "c1"},
                "tags": [{"key": "connector_id", "value": "github"}]})),
            (Event::ToolAwaited { call: c1.clone(),
                wait: Wait::Approval { id: WaitId::new("w2"), call: c1 }, tags: vec![] },
             json!({"kind": "tool_awaited", "call": "c1",
                "wait": {"kind": "approval", "id": "w2", "call": "c1"}})),
            (Event::WaitResolved { wait: WaitId::new("w1"),
                signal: Signal::rejected("denied by cfo", Some("cfo".into())) },
             json!({"kind": "wait_resolved", "wait": "w1",
                "signal": {"resolution": {"kind": "rejected", "reason": "denied by cfo"}, "by": "cfo"}})),
            (Event::OutputChecked { verdict: Verdict::Revise { output: "shorter".into() }, hook: None },
             json!({"kind": "output_checked", "verdict": {"kind": "revise", "output": "shorter"}})),
            (Event::RunStopping { reason: StopReason::BudgetExhausted, hook: None, detail: None },
             json!({"kind": "run_stopping", "reason": "budget_exhausted"})),
            (Event::RunStopping { reason: StopReason::Cancelled, hook: None, detail: Some("paused".into()) },
             json!({"kind": "run_stopping", "reason": "cancelled", "detail": "paused"})),
            (Event::RunEnded { reason: StopReason::Completed, output: Some("ok".into()), detail: None },
             json!({"kind": "run_ended", "reason": "completed", "output": "ok"})),
            (Event::RunEnded { reason: StopReason::Cancelled, output: None, detail: Some("paused".into()) },
             json!({"kind": "run_ended", "reason": "cancelled", "detail": "paused"})),
            (Event::RunEnded { reason: StopReason::Denied, output: None, detail: Some("not now".into()) },
             json!({"kind": "run_ended", "reason": "denied", "detail": "not now"})),
            (Event::ChildSpawned { child: kid.clone(), key: ChildKey::new("ck"),
                task: ChildTask { prompt: "dig".into() } },
             json!({"kind": "child_spawned", "child": "kid", "key": "ck", "task": {"prompt": "dig"}})),
            (Event::ChildSteered { child: kid.clone(), message: "faster".into() },
             json!({"kind": "child_steered", "child": "kid", "message": "faster"})),
            (Event::ChildCancelRequested { child: kid.clone() },
             json!({"kind": "child_cancel_requested", "child": "kid"})),
            (Event::ChildCompleted { completion: Completion { child: kid.clone(), end_seq: Seq::new(9),
                reason: StopReason::Completed, output: Some("done".into()),
                usage: Usage::default(), untrusted: false } },
             json!({"kind": "child_completed",
                "completion": {"child": "kid", "end_seq": 9, "reason": "completed", "output": "done"}})),
            (Event::CompletionDelivered { child: kid, completion: Seq::new(4) },
             json!({"kind": "completion_delivered", "child": "kid", "completion": 4})),
        ];

        for (i, (event, mut want)) in cases.into_iter().enumerate() {
            let rec = recorded(i as u64, event);
            assert_eq!(rec.event.kind().as_str(), want["kind"], "kind {i}");
            let fields = want.as_object_mut().unwrap();
            fields.insert("schema".into(), json!(SCHEMA_VERSION));
            fields.insert("seq".into(), json!(i));
            fields.insert("at".into(), json!(1_700_000_000_000u64));
            assert_eq!(serde_json::to_value(&rec).unwrap(), want, "encode {i}");
            assert_eq!(
                serde_json::from_value::<Recorded>(want).unwrap(),
                rec,
                "decode {i}"
            );
        }
    }

    #[test]
    fn wait_id_names_every_wait() {
        let approval = Wait::Approval {
            id: WaitId::new("w1"),
            call: CallId::new("c1"),
        };
        let timer = Wait::Timer {
            id: WaitId::new("t1"),
            until: Timestamp::new(5),
            call: CallId::new("c1"),
        };
        assert_eq!(approval.id(), &WaitId::new("w1"));
        assert_eq!(timer.id(), &WaitId::new("t1"));
    }

    #[test]
    fn unknown_kind_is_an_error() {
        let raw = json!({"schema": 1, "seq": 0, "at": 0, "kind": "tool_exploded", "call": "c1"});
        assert!(serde_json::from_value::<Recorded>(raw).is_err());
    }

    #[test]
    fn extra_fields_are_ignored() {
        let raw = json!({"schema": SCHEMA_VERSION, "seq": 3, "at": 1_700_000_000_000u64,
            "kind": "tool_lost", "call": "c1", "trace": "abc", "extra": {"nested": true}});
        let want = recorded(
            3,
            Event::ToolLost {
                call: CallId::new("c1"),
                cancelled: None,
                noted: false,
            },
        );
        assert_eq!(serde_json::from_value::<Recorded>(raw).unwrap(), want);
    }

    #[test]
    fn model_done_finish_defaults_on_old_journals() {
        let raw = json!({"schema": SCHEMA_VERSION, "seq": 1, "at": 1_700_000_000_000u64,
            "kind": "model_done", "turn": 1,
            "reply": {"role": "assistant", "content": "yo"},
            "usage": {"input": 1, "output": 1}});
        let got = serde_json::from_value::<Recorded>(raw).unwrap();
        assert!(matches!(
            got.event,
            Event::ModelDone {
                finish: crate::model::FinishReason::Stop,
                ..
            }
        ));
    }

    #[test]
    fn stop_reason_as_str_matches_serde() {
        for reason in [
            StopReason::Completed,
            StopReason::MaxTurns,
            StopReason::MaxRepairs,
            StopReason::BudgetExhausted,
            StopReason::Guardrail,
            StopReason::Policy,
            StopReason::LoopDetected,
            StopReason::Cancelled,
            StopReason::Failed,
            StopReason::Refused,
            StopReason::Denied,
            StopReason::Truncated,
            StopReason::Suspended,
        ] {
            assert_eq!(
                serde_json::to_value(reason).unwrap(),
                json!(reason.as_str())
            );
        }
    }

    #[test]
    fn resolution_and_model_failed_usage_round_trip() {
        for (signal, wire) in [
            (
                Signal::approved(Some("ops".into())),
                json!({"resolution": {"kind": "approved"}, "by": "ops"}),
            ),
            (
                Signal::rejected("nope", None),
                json!({"resolution": {"kind": "rejected", "reason": "nope"}}),
            ),
            (
                Signal::expired(),
                json!({"resolution": {"kind": "expired"}}),
            ),
            (
                Signal::rerun(Some("bot".into())),
                json!({"resolution": {"kind": "rerun"}, "by": "bot"}),
            ),
            (
                Signal::value("42", None),
                json!({"resolution": {"kind": "value", "content": "42"}}),
            ),
        ] {
            assert_eq!(serde_json::to_value(&signal).unwrap(), wire);
            assert_eq!(serde_json::from_value::<Signal>(wire).unwrap(), signal);
        }

        let failed = Event::ModelFailed {
            turn: 2,
            class: ErrorClass::Transient,
            recovery: Recovery::GiveUp,
            hook: None,
            usage: Usage {
                input: 12,
                output: 3,
                ..Usage::default()
            },
            message: String::new(),
        };
        let wire = json!({
            "kind": "model_failed",
            "turn": 2,
            "class": "transient",
            "recovery": {"kind": "give_up"},
            "usage": {"input": 12, "output": 3},
        });
        assert_eq!(serde_json::to_value(&failed).unwrap(), wire);
        assert_eq!(serde_json::from_value::<Event>(wire).unwrap(), failed);
    }
}
