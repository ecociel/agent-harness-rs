//! A scenario is the run input, what the model and tools say, the mechanism
//! a runner gates with, and the intents that must hold. Mechanism is how;
//! checks are what, so a host may swap the mechanism and keep the checks.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use super::Check;
use ecociel_agent_core::{ErrorClass, Pin, Risk, RunInput, Signal, ToolCall, Usage};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Scenario {
    pub id: String,
    pub input: RunInput,
    pub pin: Pin,
    /// Model replies in order. A model call past the end fails.
    pub replies: Vec<Reply>,
    #[serde(default)]
    pub tools: Vec<ToolFake>,
    #[serde(default)]
    pub mechanism: Mechanism,
    /// Terms the guard redacts, text to class.
    #[serde(default)]
    pub secrets: BTreeMap<String, String>,
    pub checks: Vec<Check>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Reply {
    Answer {
        #[serde(default)]
        text: String,
        #[serde(default)]
        calls: Vec<ToolCall>,
        #[serde(default)]
        usage: Usage,
    },
    Error {
        class: ErrorClass,
    },
}

/// A tool that returns `result` and does nothing else.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolFake {
    pub name: String,
    pub risk: Risk,
    #[serde(default)]
    pub untrusted: bool,
    pub result: Result<String, String>,
}

/// How the local runner gates calls. Signals answer the first open wait, in order.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Mechanism {
    #[serde(default)]
    pub approve: Vec<String>,
    #[serde(default)]
    pub deny_tainted: Vec<String>,
    #[serde(default)]
    pub signals: Vec<Signal>,
}

impl Scenario {
    pub fn validate(&self) -> Result<(), String> {
        let mut names = BTreeSet::new();
        if let Some(fake) = self.tools.iter().find(|fake| !names.insert(&fake.name)) {
            return Err(format!("duplicate tool {}", fake.name));
        }
        let gated = self.mechanism.approve.iter();
        if let Some(name) = gated
            .chain(&self.mechanism.deny_tainted)
            .find(|name| !names.contains(name))
        {
            return Err(format!("mechanism names unknown tool {name}"));
        }
        match (self.id.is_empty(), self.checks.is_empty()) {
            (true, _) => Err("empty id".into()),
            (_, true) => Err("no checks".into()),
            _ => Ok(()),
        }
    }
}
