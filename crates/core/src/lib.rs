#![forbid(unsafe_code)]

mod cancel;
mod compact;
mod delta;
mod error;
mod event;
mod fold;
mod hooks;
mod ids;
mod journal;
mod journaltest;
mod lineage;
mod model;
mod next;
mod request;
mod run;
mod scrub;
mod sink;
mod state;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
pub mod tool;
mod wake;
mod wrap;

pub use cancel::CancelToken;
pub use compact::{CompactionPlan, Compactor, NoCompact};
pub use delta::{Delta, DeltaKind, DeltaSink, Deltas};
pub use error::{HarnessError, ResolveError, RevealError};
pub use event::{
    Cancelled, ChildTask, Completion, Decision, Event, HistoryEdit, ParentRef, Pin, Recorded,
    Recovery, Resolution, RunInput, RunMeta, SCHEMA_VERSION, Signal, StopReason, StoredCall, Tag,
    Timestamp, ToolTexts, Verdict, Wait, WaitId,
};
pub use fold::{
    CallState, ChildState, FoldError, PendingModel, PendingRetry, RepeatStreak, ResolvedWait,
    RunState, fold, fold_one,
};
pub use hooks::{Gate, HookFuture, HookList, Hooks, MAX_CONTEXT_EDITS_PER_TURN, hook_ready};
pub use ids::{CallId, ChildKey, Epoch, IdemKey, RunId, Seq};
pub use journal::{Journal, MemJournal};
pub use journaltest::conformance;
pub use lineage::{ChildPin, LineageReader, Started, child_id, start_child, unfinished_children};
pub use model::{
    ErrorClass, FinishReason, Message, ModelContext, ModelError, ModelProvider, Part, PartKind,
    Request, Response, ResponseFormat, Role, ToolCall, ToolSpec, Usage,
};
pub use next::{Step, next};
pub use request::{Params, RequestHash, RequestRecord, Splice, requests};
pub use run::{Agent, Clock, Input, Outcome, START_BACKGROUND, resolve};
pub use scrub::{Engine, NoopEngine, TextStream};
pub use sink::{EventSink, SinkFuture, observe};
pub use state::{EDGES, EventKind, State, legal};
#[cfg(any(test, feature = "testing"))]
pub use testing::ScriptedProvider;
pub use tool::{
    Effect, RevealPaths, Risk, Tool, ToolCtx, ToolError, ToolFuture, ToolOutcome, ToolOutput,
    ToolRegistry, ToolSource,
};
pub use wake::{NoopWaker, Waker, undelivered_parents};
pub use wrap::{ModelObserve, ToolObserve, WrapModel, WrapTool};
