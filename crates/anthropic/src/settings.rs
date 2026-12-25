//! What the provider sends beyond the harness [`Request`](ecociel_agent_core::Request).

use serde_json::{Value, json};

/// Settings of every request a provider makes. `None` leaves the field out,
/// and the model's own default applies.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Settings {
    pub thinking: Option<Thinking>,
    pub effort: Option<Effort>,
    pub cache: Option<Cache>,
}

/// The request's `thinking` field. Which values a model accepts is the API's
/// to say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Thinking {
    /// The model decides when and how much to think. For Claude 4.6 and later.
    Adaptive(Display),
    /// A fixed token budget, for models before Claude 4.6.
    Budget {
        tokens: u32,
        display: Display,
    },
    Disabled,
}

/// What the thinking blocks on the wire hold as text. The journal never gets
/// it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Display {
    #[default]
    Omitted,
    /// A readable summary, for a host that reads it from its
    /// [`Body`](crate::Body).
    Summarized,
}

/// `output_config.effort`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort {
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

/// Prompt caching up to the last block of each request, kept for this long.
/// Amazon Bedrock's `bedrock-runtime` endpoint rejects the field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cache {
    FiveMinutes,
    OneHour,
}

impl Thinking {
    pub(crate) fn json(self) -> Value {
        match self {
            Self::Adaptive(display) => json!({"type": "adaptive", "display": display.as_str()}),
            Self::Budget { tokens, display } => {
                json!({"type": "enabled", "budget_tokens": tokens, "display": display.as_str()})
            }
            Self::Disabled => json!({"type": "disabled"}),
        }
    }
}

impl Display {
    fn as_str(self) -> &'static str {
        match self {
            Self::Omitted => "omitted",
            Self::Summarized => "summarized",
        }
    }
}

impl Effort {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
            Self::Max => "max",
        }
    }
}

impl Cache {
    pub(crate) fn json(self) -> Value {
        match self {
            Self::FiveMinutes => json!({"type": "ephemeral"}),
            Self::OneHour => json!({"type": "ephemeral", "ttl": "1h"}),
        }
    }
}
