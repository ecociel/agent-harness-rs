//! A generic agent harness built on a durable journal.
//!
//! The journal is the only source of truth. Run state is folded from recorded
//! events, and the next step is decided from that state alone.

#![forbid(unsafe_code)]

mod error;
mod ids;
mod state;

pub use error::HarnessError;
pub use ids::{CallId, ChildKey, Epoch, IdemKey, RunId, Seq};
pub use state::State;
