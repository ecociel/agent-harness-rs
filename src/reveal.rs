//! Restore vault values for a declared tool path or a trusted reader.
//!
//! The journal keeps the token. A missing entry is [`RevealError`] and does
//! not return the token in its place.

use std::future::Future;

use serde_json::Value;

use crate::{RevealPaths, Token, Vault, VaultError};

/// A declared path could not be restored. The source text is not in this error.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
#[error("reveal failed")]
pub struct RevealError;

/// Replaces each `⟦class:hmac⟧` in `text` with the vault value.
///
/// Text with no token is returned unchanged. A token the vault does not hold,
/// or a `⟦` with no closing `⟧`, is [`RevealError`].
pub async fn reveal_text<V: Vault>(text: &str, vault: &V) -> Result<String, RevealError> {
    if !text.contains('⟦') {
        return Ok(text.to_owned());
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find('⟦') {
        let Some(rel) = rest[start..].find('⟧') else {
            return Err(RevealError);
        };
        let end = start + rel + '⟧'.len_utf8();
        out.push_str(&rest[..start]);
        match vault.get(&Token::new(&rest[start..end])).await {
            Ok(Some(value)) => out.push_str(&value),
            _ => return Err(RevealError),
        }
        rest = &rest[end..];
    }
    out.push_str(rest);
    Ok(out)
}

/// Restores `paths` in a copy of `args`. Other paths are left alone.
///
/// A missing path or a value that is not a string is [`RevealError`].
pub async fn reveal_paths<V: Vault>(
    vault: &V,
    paths: &RevealPaths,
    args: &Value,
) -> Result<Value, RevealError> {
    if paths.iter().next().is_none() {
        return Ok(args.clone());
    }
    let mut copy = args.clone();
    for path in paths.iter() {
        let Some(slot) = copy.pointer_mut(path) else {
            return Err(RevealError);
        };
        let Some(text) = slot.as_str() else {
            return Err(RevealError);
        };
        let restored = reveal_text(text, vault).await?;
        *slot = Value::String(restored);
    }
    Ok(copy)
}

/// A vault with no entries. Rules-only reveal uses it, so a token cannot pass through.
struct Closed;

impl Vault for Closed {
    fn put(&self, _: &Token, _: &str) -> impl Future<Output = Result<(), VaultError>> + Send {
        std::future::ready(Ok(()))
    }

    fn get(&self, _: &Token) -> impl Future<Output = Result<Option<String>, VaultError>> + Send {
        std::future::ready(Ok(None))
    }
}

pub(crate) async fn reveal_rules(paths: &RevealPaths, args: &Value) -> Result<Value, RevealError> {
    reveal_paths(&Closed, paths, args).await
}

#[cfg(test)]
mod tests {
    use std::future::Future;

    use serde_json::json;

    use super::*;
    use crate::{MemVault, Pseudonymizer, RevealPaths, TenantKey};

    fn ready<F: Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let std::task::Poll::Ready(value) = fut
            .as_mut()
            .poll(&mut std::task::Context::from_waker(std::task::Waker::noop()))
        else {
            panic!("want a ready future");
        };
        value
    }

    #[test]
    fn reveal_text_restores_a_token_and_fails_closed() {
        let engine = Pseudonymizer::new(MemVault::new(), TenantKey::new([3; 32]));
        let token = ready(engine.pseudonymize("ada@b.ch")).unwrap().text;
        let mixed = format!("to {token} end");
        assert_eq!(
            ready(reveal_text(&mixed, engine.vault())).unwrap(),
            "to ada@b.ch end"
        );
        let missing = ready(reveal_text("⟦email:0123456789abcdef⟧", engine.vault())).unwrap_err();
        assert_eq!(missing.to_string(), "reveal failed");
        assert!(!missing.to_string().contains("ada@"));
        let args = json!({"to": token, "note": token});
        let paths = RevealPaths::new(["/to"]);
        let revealed = ready(reveal_paths(engine.vault(), &paths, &args)).unwrap();
        assert_eq!(revealed["to"], "ada@b.ch");
        assert_eq!(revealed["note"], token);
        let absent = ready(reveal_paths(
            engine.vault(),
            &RevealPaths::new(["/missing"]),
            &args,
        ));
        assert!(absent.is_err());
    }
}
