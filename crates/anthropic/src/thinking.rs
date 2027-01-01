//! Thinking blocks in [`Message::opaque`](ecociel_agent_core::Message), and
//! the check that they still fit the conversation around them.
//!
//! The API accepts a thinking block only after the exact `system`, `tools` and
//! content it was produced after. [`Prefix`] is a running fingerprint of that.
//! A reply stores the fingerprint before each of its blocks, and a later
//! request sends a block only where its own running fingerprint is the same.
//! Blocks that were sent are part of the fingerprint too, so none goes back
//! without the one it followed.

use ecociel_agent_core::RequestHash;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// The fingerprint of `system`, `tools` and every block so far.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub(crate) struct Prefix(RequestHash);

impl Prefix {
    /// `system` is the text as it is sent: a string, or an array of the
    /// strings of more than one block.
    pub(crate) fn new(system: &Value, tools: &Value) -> Self {
        Self(RequestHash::of_json(json!([system, tools])))
    }

    /// Starts a message of `role`.
    pub(crate) fn role(&mut self, role: &str) {
        self.add(&json!(role));
    }

    pub(crate) fn add(&mut self, block: &Value) {
        self.0 = RequestHash::of_json(json!([self.0, block]));
    }
}

/// One content block of a reply, in the reply's order. Text and calls live in
/// the message itself, where the guard sees them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Piece {
    Thinking {
        prefix: Prefix,
        block: Value,
    },
    /// This many bytes of the message's text.
    Text(usize),
    Call,
}

#[derive(Serialize, Deserialize)]
struct Opaque {
    anthropic: Vec<Piece>,
}

/// `None` for a reply without thinking, which needs no layout.
pub(crate) fn store(pieces: Vec<Piece>) -> Option<Value> {
    pieces
        .iter()
        .any(|piece| matches!(piece, Piece::Thinking { .. }))
        .then(|| json!(Opaque { anthropic: pieces }))
}

/// The layout of a stored reply. One that no longer fits the message's text
/// and calls keeps only the thinking the reply began with. Anything another
/// provider or an older version stored is no layout.
pub(crate) fn load(opaque: Option<&Value>, text: &str, calls: usize) -> Vec<Piece> {
    let mut pieces = opaque
        .and_then(|opaque| Opaque::deserialize(opaque).ok())
        .map_or_else(Vec::new, |opaque| opaque.anthropic);
    let mut at = Some(0);
    let mut called = 0;
    for piece in &pieces {
        match piece {
            Piece::Thinking { .. } => {}
            Piece::Text(len) => {
                at = at
                    .and_then(|at: usize| at.checked_add(*len))
                    .filter(|at| text.is_char_boundary(*at));
            }
            Piece::Call => called += 1,
        }
    }
    if at != Some(text.len()) || called != calls {
        let leading = pieces
            .iter()
            .take_while(|piece| matches!(piece, Piece::Thinking { .. }))
            .count();
        pieces.truncate(leading);
        pieces.push(Piece::Text(text.len()));
        pieces.extend(std::iter::repeat_n(Piece::Call, calls));
    }
    pieces
}
