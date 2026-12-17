//! Whole-word matches for caller-supplied terms. The automaton is built once.

use std::collections::BTreeSet;
use std::sync::Arc;

use aho_corasick::AhoCorasick;

use super::{Hit, RedactError, Redacted, Source};

const GAP: char = '\0';
const MAX_SPACE: usize = 16;

/// One caller-supplied term. `class` is the token class, for example `person`.
pub struct Term {
    pub text: String,
    pub class: String,
}

impl Term {
    pub fn new(text: impl Into<String>, class: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            class: class.into(),
        }
    }
}

struct OwnedTerm {
    class: String,
    canonical: String,
    len: usize,
}

struct Built {
    ac: Option<AhoCorasick>,
    terms: Vec<OwnedTerm>,
}

/// Terms for one tenant. `redact` and `redact_json` stay unchanged. This type
/// is the finder-aware entry point, and [`super::Pseudonymizer::with_finders`]
/// pseudonymizes the same hits.
#[derive(Clone)]
pub struct Finders {
    inner: Arc<Built>,
}

impl Finders {
    pub fn new(terms: &[Term]) -> Result<Self, RedactError> {
        let mut owned = Vec::new();
        let mut seen = BTreeSet::new();
        let mut patterns = Vec::new();
        for term in terms {
            if !class_ok(&term.class) {
                return Err(RedactError::FinderClass {
                    class: term.class.clone(),
                });
            }
            let folded = fold(term.text.trim());
            if folded.runes.is_empty() || !seen.insert(folded.runes.clone()) {
                continue;
            }
            patterns.push(folded.runes.iter().collect::<String>());
            owned.push(OwnedTerm {
                class: term.class.clone(),
                canonical: canonical(term.text.trim()),
                len: folded.runes.len(),
            });
        }
        let ac = if patterns.is_empty() {
            None
        } else {
            Some(
                AhoCorasick::new(&patterns).map_err(|err| RedactError::Rule {
                    name: "finder",
                    detail: err.to_string(),
                })?,
            )
        };
        Ok(Self {
            inner: Arc::new(Built { ac, terms: owned }),
        })
    }

    pub fn redact(&self, text: &str) -> Result<Redacted, RedactError> {
        super::apply_text(text, Some(self))
    }

    pub fn redact_json(&self, value: &mut serde_json::Value) -> Result<(), RedactError> {
        super::apply_json(value, Some(self))
    }

    pub(crate) fn hits(&self, text: &str) -> Vec<Hit> {
        let Some(ac) = &self.inner.ac else {
            return Vec::new();
        };
        let folded = fold(text);
        let mut out = Vec::new();
        let mut seen = BTreeSet::new();
        for mat in ac.find_overlapping_iter(&folded.bytes) {
            if mat.end() == 0 {
                continue;
            }
            let term = &self.inner.terms[mat.pattern().as_usize()];
            let start_rune = folded.at[mat.start()];
            let end_rune = folded.at[mat.end() - 1] + 1;
            if end_rune - start_rune != term.len
                || !word_start(&folded.runes, start_rune)
                || !word_end(&folded.runes, end_rune)
            {
                continue;
            }
            let start = folded.start[start_rune];
            let end = folded.end[end_rune - 1];
            if seen.insert((start, end, mat.pattern().as_usize())) {
                out.push(Hit {
                    start,
                    end,
                    source: Source::Term {
                        class: term.class.clone(),
                        canonical: term.canonical.clone(),
                    },
                });
            }
        }
        out
    }
}

fn class_ok(class: &str) -> bool {
    let n = class.chars().count();
    (1..=64).contains(&n)
        && class
            .chars()
            .all(|ch| !ch.is_whitespace() && ch != ':' && ch != '⟦' && ch != '⟧')
}

fn canonical(text: &str) -> String {
    let mut out = String::new();
    let mut gap = false;
    for ch in text.chars() {
        if ch.is_whitespace() {
            gap = true;
            continue;
        }
        if gap && !out.is_empty() {
            out.push(' ');
        }
        gap = false;
        for lower in ch.to_lowercase() {
            out.push(lower);
        }
    }
    out
}

#[derive(Default)]
struct Folded {
    runes: Vec<char>,
    start: Vec<usize>,
    end: Vec<usize>,
    bytes: String,
    at: Vec<usize>,
}

impl Folded {
    fn push(&mut self, ch: char, start: usize, end: usize) {
        let idx = self.runes.len();
        self.runes.push(ch);
        self.start.push(start);
        self.end.push(end);
        self.bytes.push(ch);
        self.at.resize(self.bytes.len(), idx);
    }
}

fn fold(text: &str) -> Folded {
    let mut out = Folded::default();
    let mut chars = text.char_indices().peekable();
    while let Some((i, ch)) = chars.next() {
        if ch.is_whitespace() {
            let mut j = i + ch.len_utf8();
            while let Some(&(k, next)) = chars.peek() {
                if !next.is_whitespace() {
                    break;
                }
                j = k + next.len_utf8();
                chars.next();
            }
            out.push(if j - i <= MAX_SPACE { ' ' } else { GAP }, i, j);
            continue;
        }
        let n = ch.len_utf8();
        let lowered: Vec<char> = ch.to_lowercase().collect();
        if lowered.len() == 1 {
            match lowered[0] {
                'ä' => {
                    out.push('a', i, i + n);
                    out.push('e', i, i + n);
                }
                'ö' => {
                    out.push('o', i, i + n);
                    out.push('e', i, i + n);
                }
                'ü' => {
                    out.push('u', i, i + n);
                    out.push('e', i, i + n);
                }
                'ß' => {
                    out.push('s', i, i + n);
                    out.push('s', i, i + n);
                }
                '̈' if out
                    .runes
                    .last()
                    .is_some_and(|prev| matches!(prev, 'a' | 'o' | 'u'))
                    && out.end.last() == Some(&i) =>
                {
                    out.push('e', i, i + n);
                }
                other => out.push(other, i, i + n),
            }
        } else {
            for lower in lowered {
                out.push(lower, i, i + n);
            }
        }
    }
    out
}

fn word_start(runes: &[char], s: usize) -> bool {
    s < runes.len() && is_word(runes[s]) && (s == 0 || !is_word(runes[s - 1]))
}

fn word_end(runes: &[char], e: usize) -> bool {
    e > 0 && e <= runes.len() && is_word(runes[e - 1]) && (e == runes.len() || !is_word(runes[e]))
}

fn is_word(ch: char) -> bool {
    ch.is_alphanumeric()
}

#[cfg(test)]
mod tests {
    use std::future::Future;

    use serde_json::json;

    use super::super::{MemVault, Pseudonymizer, TenantKey, Token, Vault};
    use super::*;

    fn ready<F: Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let waker = std::task::Waker::noop();
        match fut
            .as_mut()
            .poll(&mut std::task::Context::from_waker(waker))
        {
            std::task::Poll::Ready(value) => value,
            std::task::Poll::Pending => panic!("finder future stayed pending"),
        }
    }

    fn mask(terms: &[(&str, &str)], text: &str) -> String {
        let terms: Vec<Term> = terms
            .iter()
            .map(|(text, class)| Term::new(*text, *class))
            .collect();
        Finders::new(&terms).unwrap().redact(text).unwrap().text
    }

    #[test]
    fn dictionary_matches_whole_words_in_any_spelling() {
        let terms = [
            ("Anna Müller", "person"),
            ("Strasse", "street"),
            ("Mueller", "person"),
        ];
        let gap = format!("Anna{}Müller", " ".repeat(17));
        assert_eq!(mask(&terms, "Dear Anna Müller,"), "Dear [redacted:person],");
        assert_eq!(
            mask(&terms, "ANNA MUELLER signed"),
            "[redacted:person] signed"
        );
        assert_eq!(mask(&terms, "anna \n\t mueller"), "[redacted:person]");
        assert_eq!(mask(&terms, "Anna Mu\u{308}ller"), "[redacted:person]");
        assert_eq!(mask(&terms, "Haupt Straße 1"), "Haupt [redacted:street] 1");
        assert_eq!(mask(&terms, "MÜLLER"), "[redacted:person]");
        assert_eq!(mask(&terms, "Annabelle Müllerin"), "Annabelle Müllerin");
        assert_eq!(
            mask(&terms, "xMueller and Muellerx"),
            "xMueller and Muellerx"
        );
        assert_eq!(
            mask(&terms, &gap),
            format!("Anna{}[redacted:person]", " ".repeat(17))
        );
        assert_eq!(mask(&terms, "(Mueller)"), "([redacted:person])");
        assert_eq!(
            super::super::redact("Anna Müller").unwrap().text,
            "Anna Müller"
        );
    }

    #[test]
    fn the_first_equal_term_wins_and_a_credential_wins_a_tie() {
        assert_eq!(
            mask(
                &[("Keller AG", "person"), ("KELLER  AG", "org")],
                "KELLER AG"
            ),
            "[redacted:person]"
        );
        assert_eq!(
            mask(&[("sk-1234567890abcdef", "person")], "sk-1234567890abcdef"),
            "[redacted:api_key]"
        );
        assert_eq!(
            mask(&[("see ada@b.ch", "person")], "see ada@b.ch"),
            "[redacted:person]"
        );
        match Finders::new(&[Term::new("x", "a b")]) {
            Err(err) => assert_eq!(
                err.to_string(),
                "finder class a b must be 1 to 64 runes with no space or colon"
            ),
            Ok(_) => panic!("a class with a space was accepted"),
        }
    }

    #[test]
    fn spellings_of_one_term_share_a_token() {
        let finders = Finders::new(&[
            Term::new("Anna Müller", "person"),
            Term::new("Keller AG", "org"),
        ])
        .unwrap();
        let p = Pseudonymizer::with_finders(MemVault::new(), TenantKey::new([7; 32]), finders);
        let lower = ready(p.pseudonymize("anna mueller")).unwrap().text;
        let upper = ready(p.pseudonymize("ANNA MUELLER")).unwrap().text;
        assert_eq!(lower, upper);
        assert!(lower.starts_with("⟦person:"));
        assert_eq!(
            ready(p.vault().get(&Token::new(lower))).unwrap().as_deref(),
            Some("ANNA MUELLER")
        );
        let other = Pseudonymizer::with_finders(
            MemVault::new(),
            TenantKey::new([8; 32]),
            Finders::new(&[Term::new("Anna Müller", "person")]).unwrap(),
        );
        assert_ne!(
            upper,
            ready(other.pseudonymize("anna mueller")).unwrap().text
        );

        let mut distinct = json!({"Anna Müller": "1", "Keller AG": "2"});
        ready(p.pseudonymize_json(&mut distinct)).unwrap();
        let keys: Vec<_> = distinct.as_object().unwrap().keys().cloned().collect();
        assert_eq!(keys.len(), 2);
        assert_ne!(keys[0], keys[1]);

        let mut same = json!({"Anna Müller": "1", "ANNA MUELLER": "2"});
        let before = same.clone();
        let err = ready(p.pseudonymize_json(&mut same)).unwrap_err();
        assert_eq!(same, before);
        assert!(
            err.to_string()
                .starts_with("redaction failed: duplicate key ⟦person:")
        );
    }
}
