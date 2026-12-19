//! `Engine` implementations backed by [`Rules`] and [`Pseudonymizer`].

use std::future::Future;

use ecociel_agent_core::{Engine, HarnessError, RevealError, RevealPaths};
use serde_json::Value;

use crate::{Finders, Pseudonymizer, RedactError, Redacted, RuleSet, Vault, reveal};

#[derive(Clone, Default)]
pub struct Rules {
    rules: RuleSet,
    finders: Option<Finders>,
}

impl Rules {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_finders(finders: Finders) -> Self {
        Self {
            rules: RuleSet::universal(),
            finders: Some(finders),
        }
    }

    pub fn with_rules(mut self, rules: RuleSet) -> Self {
        self.rules = rules;
        self
    }

    pub fn with_swiss(mut self) -> Self {
        self.rules = self.rules.with_swiss();
        self
    }

    pub fn redact(&self, text: &str) -> Result<Redacted, RedactError> {
        crate::apply_text(text, self.rules, self.finders.as_ref())
    }

    pub fn redact_json(&self, value: &mut Value) -> Result<(), RedactError> {
        crate::apply_json(value, self.rules, self.finders.as_ref())
    }

    fn apply_text(&self, input: &str) -> Result<String, HarnessError> {
        self.redact(input)
            .map(|redacted| redacted.text)
            .map_err(|_| HarnessError::Redaction)
    }

    fn apply_value(&self, value: &mut Value) -> Result<(), HarnessError> {
        self.redact_json(value).map_err(|_| HarnessError::Redaction)
    }
}

impl Engine for Rules {
    fn text<'a>(
        &'a self,
        input: &'a str,
    ) -> impl Future<Output = Result<String, HarnessError>> + Send {
        std::future::ready(self.apply_text(input))
    }

    fn value<'a>(
        &'a self,
        value: &'a mut Value,
    ) -> impl Future<Output = Result<(), HarnessError>> + Send {
        std::future::ready(self.apply_value(value))
    }

    async fn reveal(&self, paths: &RevealPaths, args: &Value) -> Result<Value, RevealError> {
        reveal::reveal_rules(paths, args).await
    }
}

impl<V: Vault> Engine for Pseudonymizer<V> {
    async fn text(&self, input: &str) -> Result<String, HarnessError> {
        self.pseudonymize(input)
            .await
            .map(|redacted| redacted.text)
            .map_err(|_| HarnessError::Redaction)
    }

    async fn value(&self, value: &mut Value) -> Result<(), HarnessError> {
        self.pseudonymize_json(value)
            .await
            .map_err(|_| HarnessError::Redaction)
    }

    async fn reveal(&self, paths: &RevealPaths, args: &Value) -> Result<Value, RevealError> {
        reveal::reveal_paths(self.vault(), paths, args).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rules_with_swiss_enables_swiss_pack() {
        let universal = Rules::new();
        let swiss = Rules::new().with_swiss();
        assert_eq!(
            universal.redact("ahv 756.1234.5678.97").unwrap().text,
            "ahv 756.1234.5678.97"
        );
        assert_eq!(
            swiss.redact("ahv 756.1234.5678.97").unwrap().text,
            "ahv [redacted:ahv]"
        );
    }
}
