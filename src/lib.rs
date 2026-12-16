//! A generic agent harness built on a durable journal.
//!
//! The journal is the only source of truth. Run state is folded from recorded
//! events, and the next step is decided from that state alone.

#![forbid(unsafe_code)]

mod error;
mod ids;
mod model;
mod state;
pub mod tool;

pub use error::HarnessError;
pub use ids::{CallId, ChildKey, Epoch, IdemKey, RunId, Seq};
pub use model::{
    ErrorClass, FinishReason, Message, ModelError, ModelProvider, Part, PartKind, Request,
    Response, Role, ToolCall, ToolSpec, Usage,
};
pub use state::State;
pub use tool::{Effect, Risk, Tool, ToolError, ToolOutcome, ToolRegistry};
