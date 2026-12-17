use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Mutex;

/// A stable name for one secret. The value lives only in the vault.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Token(String);

impl Token {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// A vault that cannot store the value. Callers fail closed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum VaultError {
    #[error("vault unavailable: {0}")]
    Unavailable(String),
}

/// Stores the clear text behind a [`Token`]. Latest `put` wins.
pub trait Vault: Send + Sync {
    fn put(
        &self,
        token: &Token,
        value: &str,
    ) -> impl Future<Output = Result<(), VaultError>> + Send;

    fn get(&self, token: &Token)
    -> impl Future<Output = Result<Option<String>, VaultError>> + Send;
}

/// An in-memory [`Vault`].
#[derive(Default)]
pub struct MemVault {
    values: Mutex<BTreeMap<Token, String>>,
}

impl MemVault {
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<Token, String>> {
        self.values.lock().unwrap_or_else(|p| p.into_inner())
    }
}

impl Vault for MemVault {
    fn put(
        &self,
        token: &Token,
        value: &str,
    ) -> impl Future<Output = Result<(), VaultError>> + Send {
        self.lock().insert(token.clone(), value.to_owned());
        std::future::ready(Ok(()))
    }

    fn get(
        &self,
        token: &Token,
    ) -> impl Future<Output = Result<Option<String>, VaultError>> + Send {
        std::future::ready(Ok(self.lock().get(token).cloned()))
    }
}

#[cfg(test)]
mod tests {
    use std::future::Future;

    use super::*;

    fn ready<F: Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let waker = std::task::Waker::noop();
        match fut
            .as_mut()
            .poll(&mut std::task::Context::from_waker(waker))
        {
            std::task::Poll::Ready(value) => value,
            std::task::Poll::Pending => panic!("vault future stayed pending"),
        }
    }

    #[test]
    fn latest_put_wins_and_a_missing_token_is_absent() {
        let vault = MemVault::new();
        let token = Token::new("email:ada");
        let other = Token::new("email:bea");
        ready(vault.put(&token, "ada@b.ch")).unwrap();
        ready(vault.put(&token, "ada@c.ch")).unwrap();
        assert_eq!(
            (
                ready(vault.get(&token)).unwrap().as_deref(),
                ready(vault.get(&other)).unwrap(),
            ),
            (Some("ada@c.ch"), None)
        );
    }

    #[test]
    fn vault_error_is_go_style() {
        let err = VaultError::Unavailable("down".into());
        assert_eq!(err.to_string(), "vault unavailable: down");
    }
}
