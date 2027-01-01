//! What `ModelStarted` journals of a model request, and the rebuild from it.
//!
//! A request starts from the pin's instructions and the history, which the
//! journal already holds. [`RequestRecord`] keeps the rest: the model, the
//! settings when they differ from the pin, the tools when they differ from
//! the previous call, the `before_model` edits to the messages, the
//! provider's settings, and a hash of the whole request. Its size does not
//! grow with the history.

use std::borrow::Cow;
use std::ops::Range;

use serde::{Deserialize, Serialize};
use serde_json::{Number, Value};

use crate::{
    HarnessError, Message, Recorded, Request, ResponseFormat, Role, RunId, RunState, Seq, ToolSpec,
    fold_one,
};

/// The parts of one model request that the journal before its
/// `ModelStarted` does not hold, and the hash of the whole request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RequestRecord {
    pub model: String,
    /// Present when the request's settings differ from the pin's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params: Option<Params>,
    /// Present when the tools differ from the previous `ModelStarted`'s.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ToolSpec>>,
    /// Changes to the base messages, the system instructions then the
    /// history, in ascending order and not overlapping.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub edits: Vec<Splice>,
    /// What the provider sent beyond the request, from
    /// [`ModelProvider::settings`](crate::ModelProvider::settings). Neither
    /// the hash nor [`rebuild`](Self::rebuild) covers it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settings: Option<Value>,
    pub hash: RequestHash,
}

/// The request settings a pin sets and a `before_model` hook may change.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Params {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormat>,
}

/// Replaces base messages `from..to` with `with`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Splice {
    pub from: u32,
    pub to: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub with: Vec<Message>,
}

/// FNV-1a 64 of a request's canonical JSON, as 16 hex digits. The canonical
/// form sorts object keys and writes a float that holds an integer as that
/// integer, so the hash survives a store that reorders keys or rewrites
/// numbers, as Postgres `jsonb` does with `-0.0` and `1e17`.
///
/// The hash leaves out [`Message::failed`], which fold derives from the
/// journal. Requests journaled before that field existed keep their hash.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RequestHash(String);

impl RequestHash {
    pub fn of(request: &Request) -> Self {
        let mut json = serde_json::to_value(request).expect("a request serializes to JSON");
        let messages = json.get_mut("messages").and_then(Value::as_array_mut);
        for message in messages
            .into_iter()
            .flatten()
            .filter_map(Value::as_object_mut)
        {
            message.remove("failed");
        }
        Self::of_json(json)
    }

    /// The hash of any JSON value, in the same canonical form.
    pub fn of_json(mut json: Value) -> Self {
        canonical(&mut json);
        let mut fnv = Fnv(0xcbf2_9ce4_8422_2325);
        serde_json::to_writer(&mut fnv, &json).expect("JSON writes");
        Self(format!("{:016x}", fnv.0))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

fn canonical(json: &mut Value) {
    match json {
        Value::Object(map) => {
            map.sort_keys();
            map.values_mut().for_each(canonical);
        }
        Value::Array(items) => items.iter_mut().for_each(canonical),
        Value::Number(number) if number.is_f64() => {
            if let Some(int) = number.as_f64().and_then(integer) {
                *number = int;
            }
        }
        _ => {}
    }
}

/// The integer `float` holds, when an `i64` or `u64` can hold it.
fn integer(float: f64) -> Option<Number> {
    const TWO_63: f64 = 9_223_372_036_854_775_808.0;
    if float.fract() != 0.0 {
        None
    } else if (0.0..2.0 * TWO_63).contains(&float) {
        Some((float as u64).into())
    } else if (-TWO_63..0.0).contains(&float) {
        Some((float as i64).into())
    } else {
        None
    }
}

struct Fnv(u64);

impl std::io::Write for Fnv {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        for byte in bytes {
            self.0 = (self.0 ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3);
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Params {
    fn pinned(state: &RunState) -> Self {
        let pin = state.pin.as_ref();
        Self {
            max_tokens: pin.and_then(|pin| pin.max_tokens),
            temperature: pin.and_then(|pin| pin.temperature),
            response_format: pin.and_then(|pin| pin.response_format.clone()),
        }
    }
}

impl RequestRecord {
    /// The record of `request`, sent from `state`, without provider settings.
    pub fn new(state: &RunState, request: &Request) -> Self {
        Self::of(state, request, &diff(state, &request.messages))
    }

    /// `changes` pairs ranges of the base messages with the ranges of
    /// `request.messages` that replace them.
    pub(crate) fn of(state: &RunState, request: &Request, changes: &[Change]) -> Self {
        let params = Params {
            max_tokens: request.max_tokens,
            temperature: request.temperature,
            response_format: request.response_format.clone(),
        };
        let edits = changes
            .iter()
            .map(|(base, sent)| Splice {
                from: base.start as u32,
                to: base.end as u32,
                with: request.messages[sent.clone()].to_vec(),
            })
            .collect();
        Self {
            model: request.model.clone(),
            params: (params != Params::pinned(state)).then_some(params),
            tools: (request.tools != state.tools).then(|| request.tools.clone()),
            edits,
            settings: None,
            hash: RequestHash::of(request),
        }
    }

    /// The exact request this record was written for. `state` is the run
    /// folded through the event before this record's `ModelStarted`. A
    /// request that does not match the recorded hash is
    /// [`HarnessError::RequestMismatch`].
    pub fn rebuild(&self, state: &RunState) -> Result<Request, HarnessError> {
        let mismatch =
            || HarnessError::RequestMismatch(Seq::new(state.seq.as_u64().saturating_add(1)));
        let request = self.apply(state).ok_or_else(mismatch)?;
        if RequestHash::of(&request) != self.hash {
            return Err(mismatch());
        }
        Ok(request)
    }

    fn apply(&self, state: &RunState) -> Option<Request> {
        let len = base(state).count();
        let mut base = base(state).map(Cow::into_owned);
        let mut messages = Vec::with_capacity(len);
        let mut at = 0;
        for splice in &self.edits {
            let (from, to) = (splice.from as usize, splice.to as usize);
            if from < at || to < from || to > len {
                return None;
            }
            messages.extend(base.by_ref().take(from - at));
            base.by_ref().take(to - from).for_each(drop);
            messages.extend(splice.with.iter().cloned());
            at = to;
        }
        messages.extend(base);
        let params = self.params.clone().unwrap_or_else(|| Params::pinned(state));
        Some(Request {
            model: self.model.clone(),
            messages,
            tools: self.tools.clone().unwrap_or_else(|| state.tools.clone()),
            max_tokens: params.max_tokens,
            temperature: params.temperature,
            response_format: params.response_format,
        })
    }
}

#[cfg(test)]
impl RequestRecord {
    /// A record that folds but does not rebuild.
    pub(crate) fn stub(model: &str) -> Self {
        Self {
            model: model.into(),
            params: None,
            tools: None,
            edits: Vec::new(),
            settings: None,
            hash: RequestHash(String::new()),
        }
    }
}

/// The request of every `ModelStarted` in `log`, with its seq. Folds `log`,
/// which starts at seq 1, once, and stops at the first record that does not
/// fold or rebuild.
pub fn requests(run: &RunId, log: &[Recorded]) -> Result<Vec<(Seq, Request)>, HarnessError> {
    let mut state = RunState::new(run.clone());
    let mut out = Vec::new();
    for rec in log {
        if let crate::Event::ModelStarted { request, .. } = &rec.event {
            out.push((rec.seq, request.rebuild(&state)?));
        }
        state = fold_one(state, rec)?;
    }
    Ok(out)
}

/// The messages a request starts from: the pin's instructions as a system
/// message, then the history.
pub(crate) fn base(state: &RunState) -> impl Iterator<Item = Cow<'_, Message>> {
    let system = state
        .pin
        .as_ref()
        .filter(|pin| !pin.instructions.is_empty())
        .map(|pin| {
            Cow::Owned(Message {
                role: Role::System,
                content: pin.instructions.clone(),
                parts: Vec::new(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                name: None,
                source: None,
                opaque: None,
                failed: false,
            })
        });
    system
        .into_iter()
        .chain(state.history.iter().map(Cow::Borrowed))
}

/// How far ahead `diff` looks for the next message both lists share.
const WINDOW: usize = 64;

/// A range of base messages and the range of sent messages that replaces it.
pub(crate) type Change = (Range<usize>, Range<usize>);

/// The changes that turn the base messages of `state` into `sent`. Messages
/// are matched in order. A change the matcher cannot align within [`WINDOW`]
/// messages becomes one change up to the common tail.
pub(crate) fn diff(state: &RunState, sent: &[Message]) -> Vec<Change> {
    let base: Vec<_> = base(state).collect();
    let same = |i: usize, j: usize| *base[i] == sent[j];
    let (mut n, mut m) = (base.len(), sent.len());
    while n > 0 && m > 0 && same(n - 1, m - 1) {
        n -= 1;
        m -= 1;
    }
    let resync = |i: usize, j: usize| {
        (1..=WINDOW).find_map(|step| {
            (0..=step).find_map(|skip| {
                let (a, b) = (i + skip, j + step - skip);
                (a < n && b < m && same(a, b)).then_some((skip, step - skip))
            })
        })
    };
    let (mut i, mut j) = (0, 0);
    let mut changes = Vec::new();
    while i < n || j < m {
        if i < n && j < m && same(i, j) {
            i += 1;
            j += 1;
            continue;
        }
        let (dropped, added) = resync(i, j).unwrap_or((n - i, m - j));
        changes.push((i..i + dropped, j..j + added));
        i += dropped;
        j += added;
    }
    changes
}
