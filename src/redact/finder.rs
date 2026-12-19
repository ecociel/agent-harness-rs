//! Whole-word matches for caller-supplied terms. The automaton is built once.
//!
//! `fold` feeds the exact path and the edit path. Both lowercase, write ü ä ö
//! and ß as ue ae oe ss, fold a whitespace run of at most 16 bytes into one
//! space, then apply the OCR pairs rn/m, ii/ue, 0/o, and 1/l. An exact term
//! is matched after that fold, so a zero in the term matches `0` and `o`.
//!
//! A term under 5 runes is exact, so a short word does not hit its neighbours.
//! A term of 5 to 8 runes may be one Levenshtein edit away, and a longer term two.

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
    runes: Vec<char>,
    k: usize,
}

struct Pat {
    term: usize,
    off: usize,
    len: usize,
}

struct Built {
    ac: Option<AhoCorasick>,
    pats: Vec<Pat>,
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
        let mut pats = Vec::new();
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
            let k = edits(folded.runes.len());
            let term_idx = owned.len();
            for (off, len) in pieces(folded.runes.len(), k) {
                patterns.push(folded.runes[off..off + len].iter().collect::<String>());
                pats.push(Pat {
                    term: term_idx,
                    off,
                    len,
                });
            }
            owned.push(OwnedTerm {
                class: term.class.clone(),
                canonical: canonical(term.text.trim()),
                runes: folded.runes,
                k,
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
            inner: Arc::new(Built {
                ac,
                pats,
                terms: owned,
            }),
        })
    }

    /// Longest original span a term can cover, in bytes. Each folded rune may
    /// be 16 raw bytes, and the match may add `k` edits plus the boundary rune.
    pub(crate) fn hold_bytes(&self) -> usize {
        self.inner
            .terms
            .iter()
            .map(|term| (term.runes.len() + term.k + 1).saturating_mul(MAX_SPACE))
            .max()
            .unwrap_or(0)
    }

    pub fn redact(&self, text: &str) -> Result<Redacted, RedactError> {
        super::apply_text(text, super::RuleSet::universal(), Some(self))
    }

    pub fn redact_json(&self, value: &mut serde_json::Value) -> Result<(), RedactError> {
        super::apply_json(value, super::RuleSet::universal(), Some(self))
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
            let pat = &self.inner.pats[mat.pattern().as_usize()];
            let term = &self.inner.terms[pat.term];
            let start_rune = folded.at[mat.start()];
            let end_rune = folded.at[mat.end() - 1] + 1;
            if end_rune - start_rune != pat.len {
                continue;
            }
            consider(&folded, term, pat, end_rune, &mut out, &mut seen);
        }
        out
    }
}

fn consider(
    folded: &Folded,
    term: &OwnedTerm,
    pat: &Pat,
    end_rune: usize,
    out: &mut Vec<Hit>,
    seen: &mut BTreeSet<(usize, usize, usize)>,
) {
    let n = term.runes.len();
    let k = term.k;
    let last = folded.runes.len().saturating_sub(1);
    let (from, to) = match end_rune.checked_sub(pat.len + pat.off) {
        Some(aligned) => (
            aligned.saturating_sub(k),
            aligned.saturating_add(k).min(last),
        ),
        None => {
            let deficit = pat.len + pat.off - end_rune;
            (0, k.saturating_sub(deficit).min(last))
        }
    };
    if from > to {
        return;
    }
    for s in from..=to {
        if !word_start(&folded.runes, s) {
            continue;
        }
        let cand_end = (s + n + term.k).min(folded.runes.len());
        let cand = &folded.runes[s..cand_end];
        let dist = prefix_dist(&term.runes, cand);
        let mut best = term.k + 1;
        let mut best_end = 0;
        let e_from = (s + n).saturating_sub(term.k).max(s + 1);
        for e in e_from..=s + cand.len() {
            let d = dist[e - s];
            let closer = best_end == 0 || abs_delta(e - s, n) < abs_delta(best_end - s, n);
            if d > term.k || !word_end(&folded.runes, e) || has_gap(&folded.runes[s..e]) {
                continue;
            }
            if d < best || (d == best && closer) {
                best = d;
                best_end = e;
            }
        }
        if best > term.k {
            continue;
        }
        let start = folded.start[s];
        let end = folded.end[best_end - 1];
        if seen.insert((start, end, pat.term)) {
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
}

fn pieces(n: usize, k: usize) -> Vec<(usize, usize)> {
    let parts = k + 1;
    let size = n / parts;
    let extra = n % parts;
    let mut off = 0;
    let mut out = Vec::with_capacity(parts);
    for i in 0..parts {
        let len = size + usize::from(i < extra);
        if len == 0 {
            continue;
        }
        out.push((off, len));
        off += len;
    }
    out
}

fn edits(n: usize) -> usize {
    if n > 8 {
        2
    } else if n >= 5 {
        1
    } else {
        0
    }
}

fn prefix_dist(term: &[char], cand: &[char]) -> Vec<usize> {
    let mut prev: Vec<usize> = (0..=cand.len()).collect();
    let mut cur = vec![0; cand.len() + 1];
    for (i, tc) in term.iter().enumerate() {
        cur[0] = i + 1;
        for (j, cc) in cand.iter().enumerate() {
            let cost = usize::from(tc != cc);
            cur[j + 1] = (cur[j] + 1).min(prev[j + 1] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev
}

fn abs_delta(len: usize, n: usize) -> usize {
    len.abs_diff(n)
}

fn has_gap(runes: &[char]) -> bool {
    runes.contains(&GAP)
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
    ocr(out)
}

fn ocr(folded: Folded) -> Folded {
    let mut out = Folded::default();
    let mut i = 0;
    while i < folded.runes.len() {
        let ch = folded.runes[i];
        if i + 1 < folded.runes.len() {
            let next = folded.runes[i + 1];
            if ch == 'r' && next == 'n' {
                out.push('m', folded.start[i], folded.end[i + 1]);
                i += 2;
                continue;
            }
            if ch == 'i' && next == 'i' {
                out.push('u', folded.start[i], folded.end[i + 1]);
                out.push('e', folded.start[i], folded.end[i + 1]);
                i += 2;
                continue;
            }
        }
        let mapped = match ch {
            '0' => 'o',
            '1' => 'l',
            other => other,
        };
        out.push(mapped, folded.start[i], folded.end[i]);
        i += 1;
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
            "[redacted:person] and [redacted:person]"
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

    #[test]
    fn fuzzy_edits_follow_the_term_length() {
        let terms = [
            ("Arno", "person"),
            ("Mueller", "person"),
            ("Bernhard Keller", "person"),
        ];
        assert_eq!(mask(&terms, "Arno and Arne"), "[redacted:person] and Arne");
        assert_eq!(mask(&terms, "Muller signed"), "[redacted:person] signed");
        assert_eq!(mask(&terms, "Mülker signed"), "[redacted:person] signed");
        assert_eq!(mask(&terms, "Mxyler signed"), "Mxyler signed");
        assert_eq!(
            mask(&terms, "Bernhart Kelle signed"),
            "[redacted:person] signed"
        );
        assert_eq!(
            mask(&terms, "Bernhard Keller, Bemhard Keler"),
            "[redacted:person], [redacted:person]"
        );
        assert_eq!(mask(&terms, "Bernhrt Kele signed"), "Bernhrt Kele signed");
        assert_eq!(mask(&terms, "xMueller"), "[redacted:person]");
        assert_eq!(
            mask(&terms, "zzMueller and Muellerxy"),
            "zzMueller and Muellerxy"
        );
        let wide = format!("Bernhard{}Keller", " ".repeat(40));
        assert_eq!(mask(&terms, &wide), wide);
        let ocr_terms = [
            ("Arno", "person"),
            ("Lou", "person"),
            ("Jürg", "person"),
            ("Schmid", "person"),
        ];
        assert_eq!(mask(&ocr_terms, "Amo wrote"), "[redacted:person] wrote");
        assert_eq!(
            mask(&ocr_terms, "L0u and 1ou"),
            "[redacted:person] and [redacted:person]"
        );
        assert_eq!(mask(&ocr_terms, "Jiirg"), "[redacted:person]");
        assert_eq!(mask(&ocr_terms, "Schrnidt GmbH"), "[redacted:person] GmbH");
        assert_eq!(mask(&ocr_terms, "Lau"), "Lau");
    }

    #[test]
    fn a_digit_term_matches_its_spelling() {
        let terms = [("Name0007 Keller", "person")];
        assert_eq!(
            mask(&terms, "Name0007 Keller signed"),
            "[redacted:person] signed"
        );
        // 15 runes allow two edits. Folded, 0007 and 0008 are ooo7 and ooo8.
        assert_eq!(
            mask(&terms, "Name0008 Keller signed"),
            "[redacted:person] signed"
        );
    }

    #[test]
    fn a_typo_shares_the_term_token() {
        let finders = Finders::new(&[Term::new("Mueller", "person")]).unwrap();
        let p = Pseudonymizer::with_finders(MemVault::new(), TenantKey::new([3; 32]), finders);
        let exact = ready(p.pseudonymize("Mueller")).unwrap().text;
        let typo = ready(p.pseudonymize("Muller")).unwrap().text;
        assert_eq!(exact, typo);
        assert!(exact.starts_with("⟦person:"));
        assert_eq!(
            ready(p.vault().get(&Token::new(typo.clone())))
                .unwrap()
                .as_deref(),
            Some("Muller")
        );
    }

    #[test]
    fn a_long_text_redacts_a_misspelling_and_leaves_the_filler() {
        let terms: Vec<Term> = (0..200)
            .map(|i| Term::new(format!("Name{i:04} Keller"), "person"))
            .collect();
        let mut text = "The board met on Tuesday to review the accounts. ".repeat(80);
        text.push_str("Name0007 Keler signed. ");
        let got = Finders::new(&terms).unwrap().redact(&text).unwrap().text;
        assert!(got.contains("[redacted:person] signed."));
        assert!(got.contains("The board met on Tuesday"));
        assert!(!got.contains("Name0007"));
    }
}
