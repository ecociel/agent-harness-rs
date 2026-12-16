//! Branded identifiers, so a run id cannot stand in for a call id or a seq for an epoch.

use std::fmt;

use serde::{Deserialize, Serialize};

macro_rules! string_id {
    ($($(#[$doc:meta])* $name:ident),* $(,)?) => {$(
        $(#[$doc])*
        #[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(String);

        impl $name {
            pub fn new(id: impl Into<String>) -> Self {
                Self(id.into())
            }

            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }
    )*};
}

macro_rules! counter {
    ($($(#[$doc:meta])* $name:ident),* $(,)?) => {$(
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(u64);

        impl $name {
            pub const fn new(n: u64) -> Self {
                Self(n)
            }

            pub const fn as_u64(self) -> u64 {
                self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                fmt::Display::fmt(&self.0, f)
            }
        }
    )*};
}

string_id! {
    /// Identifies one run and its journal stream.
    RunId,
    /// Identifies one tool call within a run.
    CallId,
    /// Deduplicates a retried append or tool effect.
    IdemKey,
    /// Names a child run within its parent, so a retried spawn reaches the same child.
    ChildKey,
}

counter! {
    /// Position of an event in a run's journal.
    Seq,
    /// Lease generation that fences writes from an older worker.
    Epoch,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn string_ids_keep_their_value() {
        let run = RunId::new("run-1");
        assert_eq!(run.as_str(), "run-1");
        assert_eq!(run.to_string(), "run-1");
        assert_eq!(CallId::new(String::from("call-2")).as_str(), "call-2");
    }

    #[test]
    fn counters_keep_their_value_and_order() {
        assert_eq!(Seq::new(42).as_u64(), 42);
        assert_eq!(Epoch::new(5).to_string(), "5");
        assert!(Seq::new(1) < Seq::new(2));
    }
}
