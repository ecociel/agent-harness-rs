//! Credential and PII rules. A match becomes `[redacted:<name>]`.
//!
//! Checksums reject candidates that only look like a card, an IBAN, or an AHV
//! number. `redact` returns the rewritten text and the rule names that hit.
//! A compile error is [`RedactError`] and carries no source text.

mod finder;
mod pseudonym;
mod ring;
mod vault;

use std::sync::OnceLock;

use regex::Regex;
use serde_json::Value;

pub use finder::{Finders, Term};
pub use pseudonym::{PseudonymError, Pseudonymizer, TenantKey};
pub use ring::{Piece, Ring};
pub use vault::{MemVault, Token, Vault, VaultError};

/// `redact` could not compile a rule. The source text is not in this error.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RedactError {
    #[error("redaction rule {name} failed: {detail}")]
    Rule { name: &'static str, detail: String },
    /// `key` is the redacted form. The source keys are not in this error.
    #[error("redaction failed: duplicate key {key}")]
    DuplicateKey { key: String },
    /// `class` is the caller-supplied name. The source text is not in this error.
    #[error("finder class {class} must be 1 to 64 runes with no space or colon")]
    FinderClass { class: String },
}

/// One pass of [`redact`]. `rules` lists each replacement, left to right.
#[derive(Debug, PartialEq, Eq)]
pub struct Redacted {
    pub text: String,
    pub rules: Vec<String>,
}

/// Declaration order is the tie-break. An earlier class wins an equal-length overlap.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Class {
    ApiKey,
    AwsKey,
    GithubToken,
    SlackToken,
    Jwt,
    Bearer,
    PrivateKey,
    Password,
    Email,
    Iban,
    Ahv,
    Phone,
    Card,
}

impl Class {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Class::ApiKey => "api_key",
            Class::AwsKey => "aws_key",
            Class::GithubToken => "github_token",
            Class::SlackToken => "slack_token",
            Class::Jwt => "jwt",
            Class::Bearer => "bearer",
            Class::PrivateKey => "private_key",
            Class::Password => "password",
            Class::Email => "email",
            Class::Iban => "iban",
            Class::Ahv => "ahv",
            Class::Phone => "phone",
            Class::Card => "card",
        }
    }

    pub(crate) const fn is_pii(self) -> bool {
        match self {
            Class::Email | Class::Iban | Class::Ahv | Class::Phone | Class::Card => true,
            Class::ApiKey
            | Class::AwsKey
            | Class::GithubToken
            | Class::SlackToken
            | Class::Jwt
            | Class::Bearer
            | Class::PrivateKey
            | Class::Password => false,
        }
    }
}

struct Rule {
    class: Class,
    pattern: Regex,
    check: fn(&str) -> bool,
}

pub(crate) enum Source {
    Rule(Class),
    Term { class: String, canonical: String },
}

pub(crate) struct Hit {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) source: Source,
}

/// Rewrites credentials and PII in `text`.
pub fn redact(text: &str) -> Result<Redacted, RedactError> {
    apply_text(text, None)
}

pub(crate) fn apply_text(text: &str, finders: Option<&Finders>) -> Result<Redacted, RedactError> {
    let hits = select_in(text, finders)?;
    let pieces: Vec<String> = hits
        .iter()
        .map(|hit| format!("[redacted:{}]", hit.name()))
        .collect();
    Ok(splice(text, &hits, &pieces))
}

/// Rewrites strings, object keys, and the decimal text of numbers in `value`.
///
/// On error `value` is unchanged, so a failure cannot publish a half-redacted tree.
pub fn redact_json(value: &mut Value) -> Result<(), RedactError> {
    apply_json(value, None)
}

pub(crate) fn apply_json(value: &mut Value, finders: Option<&Finders>) -> Result<(), RedactError> {
    let mut copy = value.clone();
    walk(&mut copy, finders)?;
    *value = copy;
    Ok(())
}

fn walk(value: &mut Value, finders: Option<&Finders>) -> Result<(), RedactError> {
    if let Some(text) = matched_number(value, finders)? {
        *value = Value::String(text);
        return Ok(());
    }
    match value {
        Value::String(text) => *text = apply_text(text, finders)?.text,
        Value::Array(items) => {
            for item in items {
                walk(item, finders)?;
            }
        }
        Value::Object(map) => {
            let old = std::mem::take(map);
            for (key, mut child) in old {
                walk(&mut child, finders)?;
                let key = apply_text(&key, finders)?.text;
                if map.contains_key(&key) {
                    return Err(RedactError::DuplicateKey { key });
                }
                map.insert(key, child);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
    Ok(())
}

fn matched_number(value: &Value, finders: Option<&Finders>) -> Result<Option<String>, RedactError> {
    let Some(number) = value.as_number() else {
        return Ok(None);
    };
    let redacted = apply_text(&number.to_string(), finders)?;
    if redacted.rules.is_empty() {
        Ok(None)
    } else {
        Ok(Some(redacted.text))
    }
}

fn rules() -> Result<&'static [Rule], RedactError> {
    static RULES: OnceLock<Result<Vec<Rule>, String>> = OnceLock::new();
    match RULES.get_or_init(compile) {
        Ok(rules) => Ok(rules),
        Err(detail) => Err(RedactError::Rule {
            name: "builtin",
            detail: detail.clone(),
        }),
    }
}

fn compile() -> Result<Vec<Rule>, String> {
    let mut out = Vec::new();
    for spec in PATTERNS {
        // `\S` stays in Unicode mode. The regex crate rejects `(?-u:\S)` on `&str`.
        let pattern =
            Regex::new(spec.pattern).map_err(|err| format!("{}: {err}", spec.class.name()))?;
        out.push(Rule {
            class: spec.class,
            pattern,
            check: spec.check,
        });
    }
    Ok(out)
}

pub(crate) fn select_in(text: &str, finders: Option<&Finders>) -> Result<Vec<Hit>, RedactError> {
    let mut found = Vec::new();
    for rule in rules()? {
        for hit in rule.pattern.find_iter(text) {
            if hit.start() == hit.end() || !(rule.check)(hit.as_str()) {
                continue;
            }
            found.push(Hit {
                start: hit.start(),
                end: hit.end(),
                source: Source::Rule(rule.class),
            });
        }
    }
    if let Some(finders) = finders {
        found.extend(finders.hits(text));
    }
    found.sort_by(|a, b| {
        b.len()
            .cmp(&a.len())
            .then(cmp_source(a, b))
            .then(a.start.cmp(&b.start))
    });
    let mut chosen = Vec::new();
    for hit in found {
        if chosen
            .iter()
            .any(|kept: &Hit| hit.start < kept.end && kept.start < hit.end)
        {
            continue;
        }
        chosen.push(hit);
    }
    chosen.sort_by_key(|hit| hit.start);
    Ok(chosen)
}

pub(crate) fn splice(text: &str, hits: &[Hit], pieces: &[String]) -> Redacted {
    let mut text_out = String::with_capacity(text.len());
    let mut rules_hit = Vec::new();
    let mut cursor = 0;
    for (hit, piece) in hits.iter().zip(pieces) {
        text_out.push_str(&text[cursor..hit.start]);
        text_out.push_str(piece);
        rules_hit.push(hit.name().to_owned());
        cursor = hit.end;
    }
    text_out.push_str(&text[cursor..]);
    Redacted {
        text: text_out,
        rules: rules_hit,
    }
}

impl Hit {
    fn len(&self) -> usize {
        self.end - self.start
    }

    pub(crate) fn name(&self) -> &str {
        match &self.source {
            Source::Rule(class) => class.name(),
            Source::Term { class, .. } => class,
        }
    }
}

fn cmp_source(a: &Hit, b: &Hit) -> std::cmp::Ordering {
    match (&a.source, &b.source) {
        (Source::Rule(left), Source::Rule(right)) => left.cmp(right),
        (Source::Rule(_), Source::Term { .. }) => std::cmp::Ordering::Less,
        (Source::Term { .. }, Source::Rule(_)) => std::cmp::Ordering::Greater,
        (Source::Term { class: left, .. }, Source::Term { class: right, .. }) => left.cmp(right),
    }
}

fn luhn_ok(digits: &str) -> bool {
    let mut sum = 0u32;
    let mut double = false;
    for byte in digits.bytes().rev() {
        let mut digit = u32::from(byte - b'0');
        if double {
            digit *= 2;
            if digit > 9 {
                digit -= 9;
            }
        }
        sum += digit;
        double = !double;
    }
    !digits.is_empty() && sum.is_multiple_of(10)
}

fn card_ok(raw: &str) -> bool {
    let digits: String = raw.chars().filter(|c| c.is_ascii_digit()).collect();
    (13..=16).contains(&digits.len()) && luhn_ok(&digits)
}

fn ean13_ok(digits: &str) -> bool {
    if digits.len() != 13 {
        return false;
    }
    let mut sum = 0u32;
    for (index, byte) in digits.bytes().enumerate() {
        let digit = u32::from(byte - b'0');
        sum += if index % 2 == 0 { digit } else { digit * 3 };
    }
    sum.is_multiple_of(10)
}

fn ahv_ok(raw: &str) -> bool {
    let digits: String = raw.chars().filter(|c| c.is_ascii_digit()).collect();
    digits.starts_with("756") && ean13_ok(&digits)
}

fn iban_ok(raw: &str) -> bool {
    let compact: String = raw.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    if !(15..=34).contains(&compact.len()) || !compact.chars().all(|c| c.is_ascii_alphanumeric()) {
        return false;
    }
    let bytes = compact.as_bytes();
    let (head, tail) = bytes.split_at(4);
    let mut acc = 0u32;
    for &byte in tail.iter().chain(head) {
        let expanded = if byte.is_ascii_digit() {
            u32::from(byte - b'0')
        } else {
            u32::from(byte.to_ascii_uppercase() - b'A') + 10
        };
        acc = if expanded < 10 {
            (acc * 10 + expanded) % 97
        } else {
            (acc * 100 + expanded) % 97
        };
    }
    acc == 1
}

const fn yes(_: &str) -> bool {
    true
}

struct Spec {
    class: Class,
    pattern: &'static str,
    check: fn(&str) -> bool,
    /// Longest match in bytes. `None` means the match can grow past [`Ring::bound`].
    max_bytes: Option<usize>,
}

const PATTERNS: &[Spec] = &[
    Spec {
        class: Class::Card,
        pattern: r"\b[0-9](?:[ -]?[0-9]){12,15}\b",
        check: card_ok,
        max_bytes: Some(31),
    },
    Spec {
        class: Class::ApiKey,
        pattern: r"\b(?:sk|pk|rk)-[A-Za-z0-9_-]{16,256}\b",
        check: yes,
        max_bytes: Some(259),
    },
    Spec {
        class: Class::AwsKey,
        pattern: r"\bAKIA[0-9A-Z]{16}\b",
        check: yes,
        max_bytes: Some(20),
    },
    Spec {
        class: Class::GithubToken,
        pattern: r"\bgh[pousr]_[A-Za-z0-9]{36,}\b|\bgithub_pat_[A-Za-z0-9_]{22,}\b",
        check: yes,
        max_bytes: None,
    },
    Spec {
        class: Class::SlackToken,
        pattern: r"\bxox[abprs]-[A-Za-z0-9-]{10,}",
        check: yes,
        max_bytes: None,
    },
    Spec {
        class: Class::Jwt,
        pattern: r"\beyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b",
        check: yes,
        max_bytes: None,
    },
    Spec {
        class: Class::Bearer,
        pattern: r"(?i)\bBearer [A-Za-z0-9\-._~+/=]{8,}",
        check: yes,
        max_bytes: None,
    },
    Spec {
        class: Class::PrivateKey,
        pattern: r"(?s)-----BEGIN [A-Z ]{0,32}PRIVATE KEY-----(?:.*?-----END [A-Z ]{0,32}PRIVATE KEY-----|.*)",
        check: yes,
        max_bytes: None,
    },
    Spec {
        class: Class::Password,
        // 8*4 keyword, 16*4 spaces, 2*4 separator, 16*4 spaces, 128*4 non-space.
        pattern: r"(?i)\b(?:password|passwort|pwd)\s{0,16}(?:[:=]|\bis\b)\s{0,16}\S{1,128}",
        check: yes,
        max_bytes: Some(680),
    },
    Spec {
        class: Class::Email,
        pattern: r"[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,255}\.[A-Za-z]{2,24}",
        check: yes,
        max_bytes: Some(345),
    },
    Spec {
        class: Class::Iban,
        pattern: r"\b[A-Z]{2}[0-9]{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?\b",
        check: iban_ok,
        max_bytes: Some(43),
    },
    Spec {
        class: Class::Ahv,
        pattern: r"\b756(?:[ .]?[0-9]{4}){2}[ .]?[0-9]{2}\b",
        check: ahv_ok,
        max_bytes: Some(16),
    },
    Spec {
        class: Class::Phone,
        pattern: r"(?:\+41|\b0041) ?\(?0?\)?[0-9]{2} ?[0-9]{3} ?[0-9]{2} ?[0-9]{2}\b|\b0[0-9]{2} [0-9]{3} [0-9]{2} [0-9]{2}\b",
        check: yes,
        max_bytes: Some(20),
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    fn text(input: &str) -> String {
        redact(input).unwrap().text
    }

    #[test]
    fn rules_from_the_go_guard() {
        let cases = [
            ("hello", "hello"),
            ("mail me at a@b.ch", "mail me at [redacted:email]"),
            ("call +41 79 123 45 67 now", "call [redacted:phone] now"),
            ("call +41791234567 now", "call [redacted:phone] now"),
            ("call 0041 79 123 45 67 now", "call [redacted:phone] now"),
            ("call 079 123 45 67 now", "call [redacted:phone] now"),
            ("call 044 123 45 67 now", "call [redacted:phone] now"),
            ("call 0041791234564 now", "call [redacted:phone] now"),
            (
                "order 20240131 of 1234567890",
                "order 20240131 of 1234567890",
            ),
            (
                "total 1 079 123 45 678 units",
                "total 1 079 123 45 678 units",
            ),
            ("card 4111 1111 1111 1111 ok", "card [redacted:card] ok"),
            ("iban CH93 0076 2011 6238 5295 7", "iban [redacted:iban]"),
            ("ahv 756.1234.5678.97", "ahv [redacted:ahv]"),
            ("ahv 7561234567897", "ahv [redacted:ahv]"),
            ("ahv 756 1234 5678 97", "ahv [redacted:ahv]"),
            ("key sk-1234567890abcdef", "key [redacted:api_key]"),
            ("-----BEGIN RSA PRIVATE KEY-----", "[redacted:private_key]"),
            ("my password: hunter2", "my [redacted:password]"),
            ("id AKIAIOSFODNN7EXAMPLE", "id [redacted:aws_key]"),
            (
                "ghp_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "[redacted:github_token]",
            ),
            (
                "github_pat_11AAAAAAAAAAAAAAAAAAAA",
                "[redacted:github_token]",
            ),
            ("bot xoxb-123456789012-abcdef", "bot [redacted:slack_token]"),
            (
                "tok eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.s1g",
                "tok [redacted:jwt]",
            ),
            (
                "Authorization: Bearer abcdefghijklmnop",
                "Authorization: [redacted:bearer]",
            ),
        ];
        for (input, want) in cases {
            assert_eq!(text(input), want, "{input}");
        }
    }

    #[test]
    fn checksums_drop_lookalikes() {
        let cases = [
            ("card 4111 1111 1111 1112 ok", "card 4111 1111 1111 1112 ok"),
            ("ahv 756.1234.5678.98", "ahv 756.1234.5678.98"),
            ("ahv 7561234567898", "ahv 7561234567898"),
            ("ahv 756 1234 5678 98", "ahv 756 1234 5678 98"),
            (
                "iban CH00 0076 2011 6238 5295 7",
                "iban CH00 0076 2011 6238 5295 7",
            ),
        ];
        for (input, want) in cases {
            assert_eq!(text(input), want, "{input}");
        }
    }

    #[test]
    fn two_hits_keep_both_names_in_order() {
        let got = redact("ada@b.ch and sk-1234567890abcdef").unwrap();
        assert_eq!(
            (got.text.as_str(), got.rules.join(" ")),
            (
                "[redacted:email] and [redacted:api_key]",
                "email api_key".to_owned()
            )
        );
    }

    #[test]
    fn private_key_covers_the_body_or_the_rest_of_the_text() {
        let closed =
            "before\n-----BEGIN RSA PRIVATE KEY-----\nMIIB\n-----END RSA PRIVATE KEY-----\nafter";
        let open = "before\n-----BEGIN RSA PRIVATE KEY-----\nMIIB still secret";
        let pair = "-----BEGIN RSA PRIVATE KEY-----\na\n-----END RSA PRIVATE KEY-----\n-----BEGIN EC PRIVATE KEY-----\nb\n-----END EC PRIVATE KEY-----";
        assert_eq!(text(closed), "before\n[redacted:private_key]\nafter");
        assert_eq!(text(open), "before\n[redacted:private_key]");
        assert_eq!(text(pair), "[redacted:private_key]\n[redacted:private_key]");
    }

    #[test]
    fn json_redacts_keys_strings_and_matching_numbers() {
        let mut value = serde_json::json!({
            "a@b.ch": "ok",
            "note": "line\na@b.ch",
            "nested": ["sk-1234567890abcdef"],
            "n": 4111111111111111u64,
            "plain": 42
        });
        redact_json(&mut value).unwrap();
        assert_eq!(
            value,
            serde_json::json!({
                "[redacted:email]": "ok",
                "note": "line\n[redacted:email]",
                "nested": ["[redacted:api_key]"],
                "n": "[redacted:card]",
                "plain": 42
            })
        );
    }

    #[test]
    fn duplicate_redacted_keys_fail_closed() {
        let mut value = serde_json::json!({"a@b.ch": "one", "c@d.ch": "two"});
        let before = value.clone();
        let err = redact_json(&mut value).unwrap_err();
        assert_eq!(value, before);
        assert_eq!(
            err.to_string(),
            "redaction failed: duplicate key [redacted:email]"
        );
    }

    #[test]
    fn a_rule_error_names_the_rule_and_not_the_source() {
        let err = RedactError::Rule {
            name: "email",
            detail: "unclosed group".into(),
        };
        assert_eq!(
            err.to_string(),
            "redaction rule email failed: unclosed group"
        );
    }
}
