//! A generic agent harness built on a durable journal.
//!
//! The journal is the only source of truth. Run state is folded from recorded
//! events, and the next step is decided from that state and a timestamp.

#![forbid(unsafe_code)]

#[cfg(feature = "anthropic")]
pub mod anthropic;
mod compact;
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
mod recover;
mod redact;
mod reveal;
mod run;
mod scrub;
mod sink;
mod state;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
pub mod tool;
mod wake;
mod wrap;

pub use compact::{Compactor, NoCompact};
pub use error::HarnessError;
pub use event::{
    ChildTask, Completion, Decision, Event, HistoryEdit, ParentRef, Pin, Recorded, Recovery,
    RunInput, SCHEMA_VERSION, Signal, StopReason, Tag, Timestamp, Verdict, Wait, WaitId,
};
pub use fold::{
    CallState, ChildState, FoldError, PendingModel, PendingRetry, RepeatStreak, RunState, fold,
    fold_one,
};
pub use hooks::{HookList, Hooks, PHASE3, Phase3};
pub use ids::{CallId, ChildKey, Epoch, IdemKey, RunId, Seq};
pub use journal::{Journal, MemJournal};
pub use journaltest::conformance;
pub use lineage::{ChildPin, LineageReader, Started, child_id, start_child, unfinished_children};
pub use model::{
    ErrorClass, FinishReason, Message, ModelError, ModelProvider, Part, PartKind, Request,
    Response, Role, ToolCall, ToolSpec, Usage,
};
pub use next::{Step, next};
pub use recover::{DEFAULT_ATTEMPTS, default_recover};
pub use redact::{
    Finders, MemVault, Piece, PseudonymError, Pseudonymizer, RedactError, Redacted, Ring,
    TenantKey, Term, Token, Vault, VaultError, redact, redact_json,
};
pub use reveal::{RevealError, reveal_text};
pub use run::{Agent, Clock, Input, Outcome, START_BACKGROUND};
pub use scrub::{Engine, Rules};
pub use sink::{EventSink, observe};
pub use state::{EDGES, EventKind, State, legal};
#[cfg(any(test, feature = "testing"))]
pub use testing::ScriptedProvider;
pub use tool::{Effect, RevealPaths, Risk, Tool, ToolError, ToolOutcome, ToolRegistry};
pub use wake::{NoopWaker, Waker, undelivered_parents};
pub use wrap::{ModelObserve, ToolObserve, WrapModel, WrapTool};
