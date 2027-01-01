//! What the provider sends beyond the harness [`Request`](ecociel_agent_core::Request).

use serde::Serialize;
use serde_json::{Value, json};

/// Settings of every request a provider makes. `None` leaves the field out,
/// and the model's own default applies. The journal records them as JSON on
/// each `ModelStarted`, see [`RequestRecord::settings`](ecociel_agent_core::RequestRecord).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Settings {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<Thinking>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effort: Option<Effort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache: Option<Cache>,
}

/// The request's `thinking` field. Which values a model accepts is the API's
/// to say.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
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
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Display {
    #[default]
    Omitted,
    /// A readable summary, for a host that reads it from its
    /// [`Body`](crate::Body).
    Summarized,
}

/// `output_config.effort`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Effort {
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

/// Prompt caching, and how long the cache keeps what a request wrote.
///
/// Each request has two markers. The first is after the first system message,
/// where the runner puts [`Pin::instructions`](ecociel_agent_core::Pin), so a
/// new run with the same tools and instructions reads both from the cache.
/// Without instructions it comes after the host's own first system message.
/// The second is on the last block, for the next request of the same run. A
/// request without system text has only the second.
///
/// A read restarts the lifetime. Writing for an hour costs more than writing
/// for five minutes.
///
/// Amazon Bedrock's `bedrock-runtime` endpoint rejects the second marker.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Cache {
    /// Both markers last five minutes. For turns less than 5 minutes apart.
    FiveMinutes,
    /// Both markers last an hour. For turns 5 to 60 minutes apart that go on
    /// with the same messages.
    OneHour,
    /// The first marker lasts an hour and the second five minutes. For new
    /// runs 5 to 60 minutes apart that share only tools and instructions.
    OneHourPrefix,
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
    /// The marker after the first system message.
    pub(crate) fn prefix(self) -> Value {
        match self {
            Self::FiveMinutes => json!({"type": "ephemeral"}),
            Self::OneHour | Self::OneHourPrefix => json!({"type": "ephemeral", "ttl": "1h"}),
        }
    }

    /// The marker on the last block.
    pub(crate) fn tail(self) -> Value {
        match self {
            Self::FiveMinutes | Self::OneHourPrefix => json!({"type": "ephemeral"}),
            Self::OneHour => json!({"type": "ephemeral", "ttl": "1h"}),
        }
    }
}
