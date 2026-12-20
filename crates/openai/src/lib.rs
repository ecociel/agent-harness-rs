//! OpenAI-compatible chat completions: request mapping, streamed and whole
//! replies, and error classes, as a [`ecociel_agent_core::ModelProvider`]
//! over a host [`Transport`].
//!
//! Streamed text goes to `ctx.deltas` as it arrives. Tool calls are put
//! together by index. A call whose arguments are not JSON comes back with
//! [`ToolCall::invalid`](ecociel_agent_core::ToolCall) set, so the run fails
//! it without running it and the model reads why.

#![forbid(unsafe_code)]

mod client;
mod request;
mod response;
mod stream;

pub use client::{Body, OpenAi, RawReply, Transport};
pub use request::build_body;
pub use response::classify;

#[cfg(test)]
mod tests;
