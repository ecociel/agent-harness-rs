#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

pub use ecociel_agent_core as core;
pub use ecociel_agent_core::*;

#[cfg(feature = "policies")]
pub use ecociel_agent_policies as policies;
#[cfg(feature = "policies")]
pub use ecociel_agent_policies::*;

#[cfg(feature = "redact")]
pub use ecociel_agent_redact as redaction;
#[cfg(feature = "redact")]
pub use ecociel_agent_redact::{
    Finders, MemVault, Piece, PseudonymError, Pseudonymizer, RedactError, Redacted, Ring, RuleSet,
    Rules, TenantKey, Term, Token, Vault, VaultError, redact, redact_json, reveal_paths,
    reveal_rules, reveal_text,
};

#[cfg(feature = "anthropic")]
pub use ecociel_agent_anthropic as anthropic;

#[cfg(feature = "openai")]
pub use ecociel_agent_openai as openai;

#[cfg(feature = "eval")]
pub use ecociel_agent_eval as eval;

#[cfg(all(feature = "policies", feature = "redact"))]
/// Builds an [`Agent`] with [`default_hooks`] and universal [`Rules`] redaction.
pub fn default_agent<J, M, C>(journal: J, model: M, clock: C) -> Agent<J, M, C, NoopWaker, Rules> {
    Agent::new(journal, model, clock)
        .with_hooks(default_hooks())
        .with_guard(Rules::new())
}
