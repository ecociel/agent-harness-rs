//! Anthropic Messages API: request mapping, streamed and whole replies,
//! thinking blocks, and error classes, as a
//! [`ecociel_agent_core::ModelProvider`] over a host [`Transport`].
//!
//! Streamed text goes to `ctx.deltas` as it arrives. Thinking never does. A
//! tool call whose input is not a JSON object comes back with
//! [`ToolCall::invalid`](ecociel_agent_core::ToolCall) set, so the run fails
//! it without running it and the model reads why.
//!
//! # API version
//!
//! The crate targets `anthropic-version: 2026-10-21`, and its requests are
//! also valid on `2023-06-01`. The host sends the header.
//! [`Request::temperature`](ecociel_agent_core::Request) is sent as given.
//! `2026-10-21` rejects it on every model, and `2023-06-01` rejects any value
//! but 1 on Claude 4.7 and later. The call then fails as `Invalid`, so leave
//! the temperature unset for those.
//!
//! # Thinking
//!
//! A reply's thinking blocks go to [`Message::opaque`](ecociel_agent_core::Message)
//! and back to the API in their place. Each is stored with a fingerprint of
//! everything before it. A block whose prefix has changed since, through a
//! compaction, a tool change or a history edit, is left out, because the API
//! would reject the request. Turning caching on or off changes the prefix too
//! if there is more than one system message. The models that take
//! [`Thinking::Budget`] have no such check, so with it every block goes back.
//!
//! The run's guard does not scrub `opaque`, so the text of a thinking block is
//! blanked before it gets there. The signature holds the reasoning, encrypted,
//! and the API reads only that. A host that wants summaries asks for
//! [`Display::Summarized`] and reads them from the bytes its [`Body`] returns.
//!
//! # Audio
//!
//! The Messages API has no audio input. An audio part with `text` is sent as
//! a labelled transcript, which the host has to make. One without `text` is
//! sent as a placeholder that names it.

#![forbid(unsafe_code)]

mod client;
mod request;
mod response;
mod settings;
mod stream;
mod thinking;

pub use client::{Anthropic, Body, RawReply, Transport};
pub use request::build_body;
pub use response::classify;
pub use settings::{Cache, Display, Effort, Settings, Thinking};

#[cfg(test)]
mod tests;
