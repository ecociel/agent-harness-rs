//! Stable tokens for PII. Credentials stay `[redacted:<name>]`.

use std::fmt;

use hmac::{Hmac, Mac};
use serde_json::Value;
use sha2::Sha256;

use super::{
    Class, Finders, Hit, RedactError, Redacted, RuleSet, Source, Token, Vault, VaultError,
    select_in, splice,
};

type HmacSha256 = Hmac<Sha256>;

/// First 8 bytes of HMAC-SHA256, as hex. 64 bits per tenant.
const TAG_BYTES: usize = 8;

/// Per-tenant HMAC key. The bytes are not printed.
pub struct TenantKey([u8; 32]);

impl TenantKey {
    pub fn new(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    pub(crate) fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl fmt::Debug for TenantKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("TenantKey([redacted])")
    }
}

/// `pseudonymize` failed. The source text is not in this error.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PseudonymError {
    #[error(transparent)]
    Redact(#[from] RedactError),
    #[error(transparent)]
    Vault(#[from] VaultError),
    #[error("pseudonym key was rejected")]
    Key,
}

/// Turns PII into `⟦class:hmac⟧` and stores the matched text in `vault`.
pub struct Pseudonymizer<V> {
    vault: V,
    key: TenantKey,
    rules: RuleSet,
    finders: Option<Finders>,
}

impl<V> Pseudonymizer<V> {
    pub fn new(vault: V, key: TenantKey) -> Self {
        Self {
            vault,
            key,
            rules: RuleSet::universal(),
            finders: None,
        }
    }

    pub fn with_finders(vault: V, key: TenantKey, finders: Finders) -> Self {
        Self {
            vault,
            key,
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

    pub fn vault(&self) -> &V {
        &self.vault
    }
}

impl<V: Vault> Pseudonymizer<V> {
    pub async fn pseudonymize(&self, text: &str) -> Result<Redacted, PseudonymError> {
        let hits = select_in(text, self.rules, self.finders.as_ref())?;
        let mut pieces = Vec::with_capacity(hits.len());
        for hit in &hits {
            pieces.push(self.piece(text, hit).await?);
        }
        Ok(splice(text, &hits, &pieces))
    }

    pub async fn pseudonymize_json(&self, value: &mut Value) -> Result<(), PseudonymError> {
        let mut copy = value.clone();
        self.walk(&mut copy).await?;
        *value = copy;
        Ok(())
    }

    async fn piece(&self, text: &str, hit: &Hit) -> Result<String, PseudonymError> {
        let raw = &text[hit.start..hit.end];
        let (class_name, normalized) = match &hit.source {
            Source::Rule(class) if !class.is_pii() => {
                return Ok(format!("[redacted:{}]", class.name()));
            }
            Source::Rule(class) => (class.name(), normalize(*class, raw)),
            Source::Term { class, canonical } => (class.as_str(), canonical.clone()),
        };
        let tag = tag(&self.key, class_name, &normalized)?;
        let placeholder = format!("⟦{class_name}:{tag}⟧");
        self.vault
            .put(&Token::new(placeholder.clone()), raw)
            .await?;
        Ok(placeholder)
    }

    async fn walk(&self, value: &mut Value) -> Result<(), PseudonymError> {
        if let Some(text) = value.as_number().map(|number| number.to_string()) {
            let rewritten = self.pseudonymize(&text).await?;
            if !rewritten.rules.is_empty() {
                *value = Value::String(rewritten.text);
            }
            return Ok(());
        }
        match value {
            Value::String(text) => {
                let rewritten = self.pseudonymize(&text.clone()).await?.text;
                *text = rewritten;
            }
            Value::Array(items) => {
                for item in items {
                    Box::pin(self.walk(item)).await?;
                }
            }
            Value::Object(map) => {
                let old = std::mem::take(map);
                for (key, mut child) in old {
                    Box::pin(self.walk(&mut child)).await?;
                    let key = self.pseudonymize(&key).await?.text;
                    if map.contains_key(&key) {
                        return Err(RedactError::DuplicateKey { key }.into());
                    }
                    map.insert(key, child);
                }
            }
            Value::Null | Value::Bool(_) | Value::Number(_) => {}
        }
        Ok(())
    }
}

fn tag(key: &TenantKey, class: &str, normalized: &str) -> Result<String, PseudonymError> {
    let mut mac = HmacSha256::new_from_slice(key.as_bytes()).map_err(|_| PseudonymError::Key)?;
    mac.update(class.as_bytes());
    mac.update(&[0]);
    mac.update(normalized.as_bytes());
    let digest = mac.finalize().into_bytes();
    Ok(hex(&digest[..TAG_BYTES]))
}

fn normalize(class: Class, raw: &str) -> String {
    match class {
        Class::Email => raw.to_lowercase(),
        Class::Iban => raw
            .chars()
            .filter(|c| !matches!(c, ' ' | '.' | '-'))
            .flat_map(|c| c.to_uppercase())
            .collect(),
        Class::Ahv | Class::Card => raw
            .chars()
            .filter(|c| !matches!(c, ' ' | '.' | '-'))
            .collect(),
        Class::Phone => normalize_phone(raw),
        Class::ApiKey
        | Class::AwsKey
        | Class::GithubToken
        | Class::SlackToken
        | Class::Jwt
        | Class::Bearer
        | Class::PrivateKey
        | Class::Password => raw.to_owned(),
    }
}

fn normalize_phone(raw: &str) -> String {
    let digits: String = raw.chars().filter(|c| c.is_ascii_digit()).collect();
    let national = if let Some(rest) = digits.strip_prefix("0041") {
        rest
    } else if let Some(rest) = digits.strip_prefix("41") {
        rest
    } else {
        digits.as_str()
    };
    let national = national.strip_prefix('0').unwrap_or(national);
    format!("+41{national}")
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(nibble(byte >> 4));
        out.push(nibble(byte & 0x0f));
    }
    out
}

fn nibble(n: u8) -> char {
    match n {
        0..=9 => char::from(b'0' + n),
        _ => char::from(b'a' + (n - 10)),
    }
}

#[cfg(test)]
mod tests {
    use std::future::Future;

    use serde_json::json;

    use super::super::{MemVault, Vault, VaultError};
    use super::*;

    fn ready<F: Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let waker = std::task::Waker::noop();
        match fut
            .as_mut()
            .poll(&mut std::task::Context::from_waker(waker))
        {
            std::task::Poll::Ready(value) => value,
            std::task::Poll::Pending => panic!("pseudonym future stayed pending"),
        }
    }

    fn assert_send<T: Send>(value: T) -> T {
        value
    }

    fn engine(byte: u8) -> Pseudonymizer<MemVault> {
        Pseudonymizer::new(MemVault::new(), TenantKey::new([byte; 32]))
    }

    fn token(byte: u8, text: &str) -> String {
        let got = ready(assert_send(engine(byte).pseudonymize(text)))
            .unwrap()
            .text;
        let start = got.find('⟦').unwrap();
        let end = got[start..].find('⟧').unwrap();
        got[start..start + end + '⟧'.len_utf8()].to_owned()
    }

    fn swiss_token(byte: u8, text: &str) -> String {
        let got = ready(assert_send(engine(byte).with_swiss().pseudonymize(text)))
            .unwrap()
            .text;
        let start = got.find('⟦').unwrap();
        let end = got[start..].find('⟧').unwrap();
        got[start..start + end + '⟧'.len_utf8()].to_owned()
    }

    #[test]
    fn variants_share_a_token_and_tenants_do_not() {
        assert_eq!(token(1, "Ada@B.ch"), token(1, "ada@b.ch"));
        assert_ne!(token(1, "ada@b.ch"), token(2, "ada@b.ch"));
        assert_eq!(
            token(1, "CH93 0076 2011 6238 5295 7"),
            token(1, "CH9300762011623852957")
        );
        assert_eq!(
            token(1, "4111 1111 1111 1111"),
            token(1, "4111111111111111")
        );
        assert_eq!(
            token(1, "4111 1111 1111 1111"),
            token(1, "4111-1111-1111-1111")
        );
        assert_eq!(
            ready(engine(1).pseudonymize("+41 79 123 45 67"))
                .unwrap()
                .text,
            "+41 79 123 45 67"
        );
        assert_eq!(
            ready(engine(1).pseudonymize("756.1234.5678.97"))
                .unwrap()
                .text,
            "756.1234.5678.97"
        );
        let phone = swiss_token(1, "+41 79 123 45 67");
        for item in [
            "+41791234567",
            "0041 79 123 45 67",
            "079 123 45 67",
            "+41 (0)79 123 45 67",
        ] {
            assert_eq!(swiss_token(1, item), phone, "{item}");
        }
        assert_eq!(
            swiss_token(1, "756.1234.5678.97"),
            swiss_token(1, "7561234567897")
        );
        assert_eq!(
            swiss_token(1, "756.1234.5678.97"),
            swiss_token(1, "756 1234 5678 97")
        );
    }

    #[test]
    fn latest_spelling_wins_and_a_credential_is_not_stored() {
        let p = engine(1);
        let first = ready(p.pseudonymize("Ada@B.ch")).unwrap().text;
        let second = ready(p.pseudonymize("ada@b.ch and sk-1234567890abcdef")).unwrap();
        assert_eq!(token(1, "ada@b.ch"), first);
        assert!(second.text.starts_with(&first));
        assert!(second.text.contains("[redacted:api_key]"));
        assert!(!second.text.contains("sk-"));
        assert!(!second.text.contains("ada@"));
        assert_eq!(
            ready(p.vault().get(&Token::new(first))).unwrap().as_deref(),
            Some("ada@b.ch")
        );
        assert_eq!(
            ready(p.vault().get(&Token::new("[redacted:api_key]"))).unwrap(),
            None
        );
    }

    #[test]
    fn a_vault_error_returns_no_text() {
        let p = Pseudonymizer::new(DownVault, TenantKey::new([1; 32]));
        assert_eq!(ready(p.pseudonymize("hello")).unwrap().text, "hello");
        let err = ready(p.pseudonymize("ada@b.ch")).unwrap_err();
        assert_eq!(err.to_string(), "vault unavailable: down");
    }

    #[test]
    fn json_pseudonyms_collide_only_for_the_same_value() {
        let p = engine(1);
        let mut distinct = json!({"a@b.ch": "one", "c@d.ch": "two"});
        ready(p.pseudonymize_json(&mut distinct)).unwrap();
        let keys: Vec<_> = distinct.as_object().unwrap().keys().cloned().collect();
        assert_eq!(keys.len(), 2);
        assert_ne!(keys[0], keys[1]);
        assert!(keys.iter().all(|key| key.starts_with("⟦email:")));

        let mut same = json!({"a@b.ch": "one", "A@B.ch": "two"});
        let before = same.clone();
        let err = ready(p.pseudonymize_json(&mut same)).unwrap_err();
        assert_eq!(same, before);
        assert!(
            err.to_string()
                .starts_with("redaction failed: duplicate key ⟦email:")
        );
        assert!(!err.to_string().contains('@'));
    }

    #[test]
    fn json_rewrites_numbers_newlines_and_leaves_credentials_unstored() {
        let p = engine(1);
        let mut value = json!({
            "note": "line\na@b.ch",
            "n": 4111111111111111u64,
            "plain": 42,
            "secret": "sk-1234567890abcdef"
        });
        ready(p.pseudonymize_json(&mut value)).unwrap();
        assert_eq!(value["plain"], 42);
        assert_eq!(value["n"], token(1, "4111111111111111"));
        assert!(value["note"].as_str().unwrap().starts_with("line\n⟦email:"));
        assert_eq!(value["secret"], "[redacted:api_key]");
        assert_eq!(
            ready(p.vault().get(&Token::new("[redacted:api_key]"))).unwrap(),
            None
        );
    }

    #[test]
    fn tenant_key_debug_hides_the_bytes() {
        let key = TenantKey::new([0xab; 32]);
        assert_eq!(format!("{key:?}"), "TenantKey([redacted])");
    }

    struct DownVault;

    impl Vault for DownVault {
        fn put(&self, _: &Token, _: &str) -> impl Future<Output = Result<(), VaultError>> + Send {
            std::future::ready(Err(VaultError::Unavailable("down".into())))
        }

        fn get(
            &self,
            _: &Token,
        ) -> impl Future<Output = Result<Option<String>, VaultError>> + Send {
            std::future::ready(Ok(None))
        }
    }
}
