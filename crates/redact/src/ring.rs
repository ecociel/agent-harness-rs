//! Hold-back for one text stream. `push` and `finish` use [`super::select_in`].

use super::{Class, Finders, RedactError, RuleSet, Source, select_in};

#[derive(Debug, PartialEq, Eq)]
pub enum Piece {
    Text(String),
    Match {
        raw: String,
        class: String,
        /// Dictionary term, lowercased with whitespace collapsed. `None` for a regex rule.
        canonical: Option<String>,
    },
}

pub struct Ring {
    buf: String,
    carry: String,
    rules: RuleSet,
    finders: Option<Finders>,
    bound: usize,
    open: Option<Open>,
}

struct Open {
    class: Class,
    dots: u8,
    underscore: bool,
}

struct Adj {
    start: usize,
    end: usize,
    source: Source,
}

impl Ring {
    pub fn new() -> Self {
        Self::with(RuleSet::universal(), None)
    }

    pub fn with_finders(finders: Finders) -> Self {
        Self::with(RuleSet::universal(), Some(finders))
    }

    pub fn with_rules(mut self, rules: RuleSet) -> Self {
        self.rules = rules;
        self.bound = compute_bound(self.rules, self.finders.as_ref());
        self
    }

    pub fn with_swiss(mut self) -> Self {
        self.rules = self.rules.with_swiss();
        self.bound = compute_bound(self.rules, self.finders.as_ref());
        self
    }

    fn with(rules: RuleSet, finders: Option<Finders>) -> Self {
        let bound = compute_bound(rules, finders.as_ref());
        Self {
            buf: String::new(),
            carry: String::new(),
            rules,
            finders,
            bound,
            open: None,
        }
    }

    pub fn bound(&self) -> usize {
        self.bound
    }

    pub fn push(&mut self, delta: &str) -> Result<Vec<Piece>, RedactError> {
        let delta = self.eat(delta);
        self.buf.push_str(delta);
        self.drain(false)
    }

    pub fn finish(&mut self) -> Result<Vec<Piece>, RedactError> {
        self.open = None;
        let out = self.drain(true)?;
        self.carry.clear();
        Ok(out)
    }

    fn eat<'a>(&mut self, delta: &'a str) -> &'a str {
        if self.open.is_none() || delta.is_empty() {
            return delta;
        }
        let mut eaten = 0;
        for (i, ch) in delta.char_indices() {
            let keep = self.open.as_ref().is_some_and(|open| extends(open, ch));
            if !keep {
                self.open = None;
                break;
            }
            if ch == '.'
                && let Some(open) = self.open.as_mut()
            {
                open.dots = open.dots.saturating_add(1);
            }
            eaten = i + ch.len_utf8();
        }
        &delta[eaten..]
    }

    fn drain(&mut self, flush: bool) -> Result<Vec<Piece>, RedactError> {
        let mut out = Vec::new();
        while !self.buf.is_empty() {
            let (mut hits, hide) = self.scan()?;
            if hide > 0 {
                self.advance(hide.min(self.buf.len()));
                continue;
            }
            let (cut, swallow) = if flush {
                (self.buf.len(), None)
            } else {
                self.plan(&hits)
            };
            if cut == 0 {
                break;
            }
            cover_jwt(&mut hits, &self.buf, cut, self.bound);
            self.emit(cut, &hits, &mut out);
            if let Some(class) = swallow {
                self.arm(class, &hits);
            }
            self.advance(cut);
        }
        Ok(out)
    }

    fn scan(&self) -> Result<(Vec<Adj>, usize), RedactError> {
        let prefix = self.carry.len();
        let text = format!("{}{}", self.carry, self.buf);
        let mut out = Vec::new();
        let mut hide = 0;
        for hit in select_in(&text, self.rules, self.finders.as_ref())? {
            if hit.start < prefix && hit.end > prefix {
                hide = hide.max(hit.end - prefix);
            } else if hit.end > prefix && hit.start >= prefix {
                out.push(Adj {
                    start: hit.start - prefix,
                    end: hit.end - prefix,
                    source: hit.source,
                });
            }
        }
        Ok((out, hide))
    }

    fn plan(&self, hits: &[Adj]) -> (usize, Option<Class>) {
        let len = self.buf.len();
        let mut cut = floor_char(&self.buf, len.saturating_sub(self.bound));
        for hit in hits {
            if hit.start < cut && cut < hit.end {
                cut = hit.start;
            }
        }
        if let Some(class) = hits.iter().find_map(|hit| open_tail(hit, len, self.bound)) {
            // Past the hold and still open. One placeholder, then withhold the rest.
            return (len, Some(class));
        }
        if let Some((start, end)) = jwt_span(&self.buf, self.bound) {
            if end - start > self.bound {
                let swallow = (end == len).then_some(Class::Jwt);
                return (end, swallow);
            }
            if end == len {
                cut = cut.min(start);
            }
        }
        if let Some(hit) = hits
            .iter()
            .find(|hit| finished_long(hit, &self.buf, cut, self.bound))
        {
            return (hit.end, None);
        }
        (cut, None)
    }

    fn emit(&self, cut: usize, hits: &[Adj], out: &mut Vec<Piece>) {
        let mut cursor = 0;
        for hit in hits {
            if hit.end > cut || hit.start < cursor {
                continue;
            }
            if hit.start > cursor {
                out.push(Piece::Text(self.buf[cursor..hit.start].to_owned()));
            }
            let canonical = match &hit.source {
                Source::Term { canonical, .. } => Some(canonical.clone()),
                Source::Rule(_) => None,
            };
            out.push(Piece::Match {
                raw: self.buf[hit.start..hit.end].to_owned(),
                class: class_name(&hit.source),
                canonical,
            });
            cursor = hit.end;
        }
        if cursor < cut {
            out.push(Piece::Text(self.buf[cursor..cut].to_owned()));
        }
    }

    fn arm(&mut self, class: Class, hits: &[Adj]) {
        let raw = hits
            .iter()
            .rev()
            .find(|hit| hit.end == self.buf.len())
            .map(|hit| &self.buf[hit.start..hit.end])
            .unwrap_or("");
        let dots = raw.bytes().filter(|byte| *byte == b'.').count();
        self.open = Some(Open {
            class,
            dots: u8::try_from(dots).unwrap_or(u8::MAX),
            underscore: raw.contains("github_pat_"),
        });
    }

    fn advance(&mut self, cut: usize) {
        if cut == 0 {
            return;
        }
        // Two chars of context: a rule may need `\n` before a secret.
        self.carry = self.buf[..cut]
            .chars()
            .rev()
            .take(2)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        self.buf.drain(..cut);
    }
}

impl Default for Ring {
    fn default() -> Self {
        Self::new()
    }
}

fn compute_bound(rules: RuleSet, finders: Option<&Finders>) -> usize {
    let rules = rules.max_bytes();
    let terms = finders.map(Finders::hold_bytes).unwrap_or(0);
    rules.max(terms).max(1)
}

fn open_tail(hit: &Adj, len: usize, bound: usize) -> Option<Class> {
    let class = rule_class(&hit.source)?;
    (hit.end == len && hit.end - hit.start > bound && unbounded(class)).then_some(class)
}

fn finished_long(hit: &Adj, buf: &str, cut: usize, bound: usize) -> bool {
    if hit.start > cut || hit.end <= cut || hit.end - hit.start <= bound {
        return false;
    }
    match rule_class(&hit.source) {
        Some(class) if unbounded(class) => hit.end < buf.len(),
        Some(Class::PrivateKey) => buf[hit.start..hit.end]
            .split("-----END ")
            .skip(1)
            .any(|tail| tail.contains("PRIVATE KEY-----")),
        _ => false,
    }
}

fn rule_class(source: &Source) -> Option<Class> {
    match source {
        Source::Rule(class) => Some(*class),
        Source::Term { .. } => None,
    }
}

fn class_name(source: &Source) -> String {
    match source {
        Source::Rule(class) => class.name().to_owned(),
        Source::Term { class, .. } => class.clone(),
    }
}

fn unbounded(class: Class) -> bool {
    matches!(
        class,
        Class::GithubToken
            | Class::SlackToken
            | Class::Jwt
            | Class::Bearer
            | Class::ApiKey
            | Class::Password
    )
}

fn extends(open: &Open, ch: char) -> bool {
    match open.class {
        Class::GithubToken => ch.is_ascii_alphanumeric() || (open.underscore && ch == '_'),
        Class::SlackToken => ch.is_ascii_alphanumeric() || ch == '-',
        Class::Bearer => {
            ch.is_ascii_alphanumeric() || matches!(ch, '-' | '.' | '_' | '~' | '+' | '/' | '=')
        }
        Class::ApiKey => ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_'),
        Class::Password => !ch.is_whitespace(),
        Class::Jwt => jwt_step(ch, open.dots).is_some(),
        _ => false,
    }
}

fn jwt_step(ch: char, dots: u8) -> Option<u8> {
    if ch == '.' {
        (dots < 2).then_some(dots.saturating_add(1))
    } else if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
        Some(dots)
    } else {
        None
    }
}

fn jwt_span(buf: &str, bound: usize) -> Option<(usize, usize)> {
    let mut from = 0;
    let mut open = None;
    while let Some(rel) = buf[from..].find("eyJ") {
        let start = from + rel;
        let end = start + jwt_len(&buf[start..]);
        if end - start > bound {
            return Some((start, end));
        }
        if end == buf.len() && open.is_none() {
            open = Some((start, end));
        }
        from = end.max(start + "eyJ".len());
    }
    open
}

fn jwt_len(tail: &str) -> usize {
    let mut dots = 0u8;
    let mut len = 0;
    for ch in tail.chars() {
        let Some(next) = jwt_step(ch, dots) else {
            break;
        };
        dots = next;
        len += ch.len_utf8();
    }
    len
}

fn cover_jwt(hits: &mut Vec<Adj>, buf: &str, cut: usize, bound: usize) {
    let Some((start, end)) = jwt_span(buf, bound) else {
        return;
    };
    if end - start <= bound || end > cut {
        return;
    }
    if hits.iter().any(|hit| {
        hit.start == start && hit.end >= end && matches!(hit.source, Source::Rule(Class::Jwt))
    }) {
        return;
    }
    hits.retain(|hit| hit.end <= start);
    hits.push(Adj {
        start,
        end,
        source: Source::Rule(Class::Jwt),
    });
}

fn floor_char(text: &str, mut index: usize) -> usize {
    if index > text.len() {
        index = text.len();
    }
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

#[cfg(test)]
mod tests {
    use super::super::{Finders, Term, redact};
    use super::*;

    fn redact_all(pieces: &[Piece]) -> String {
        pieces
            .iter()
            .map(|piece| match piece {
                Piece::Text(text) => text.clone(),
                Piece::Match { class, .. } => format!("[redacted:{class}]"),
            })
            .collect()
    }

    fn whole(text: &str) -> bool {
        text.split('[').skip(1).all(|tail| {
            let Some(end) = tail.find(']') else {
                return false;
            };
            tail.starts_with("redacted:") && !tail[..end].contains('[')
        })
    }

    fn render(ring: &mut Ring, parts: &[&str]) -> String {
        let mut out = String::new();
        for part in parts {
            let rendered = redact_all(&ring.push(part).unwrap());
            assert!(whole(&rendered), "{rendered}");
            out.push_str(&rendered);
        }
        let rendered = redact_all(&ring.finish().unwrap());
        assert!(whole(&rendered), "{rendered}");
        out.push_str(&rendered);
        out
    }

    fn want(input: &str, rules: RuleSet, finders: Option<&Finders>) -> String {
        super::super::apply_text(input, rules, finders)
            .unwrap()
            .text
    }

    fn ring_for(rules: RuleSet, finders: Option<&Finders>) -> Ring {
        let ring = match finders {
            Some(finders) => Ring::with_finders(finders.clone()),
            None => Ring::new(),
        };
        ring.with_rules(rules)
    }

    fn assert_input(input: &str, finders: Option<&Finders>) {
        assert_input_with(input, RuleSet::universal(), finders);
    }

    fn assert_input_with(input: &str, rules: RuleSet, finders: Option<&Finders>) {
        let expected = want(input, rules, finders);
        let mut chars = Vec::new();
        let mut rest = input;
        while let Some(ch) = rest.chars().next() {
            let len = ch.len_utf8();
            chars.push(&rest[..len]);
            rest = &rest[len..];
        }
        assert_eq!(
            render(&mut ring_for(rules, finders), &chars),
            expected,
            "chars {input}"
        );
        for index in 0..=input.len() {
            if !input.is_char_boundary(index) {
                continue;
            }
            let parts = [&input[..index], &input[index..]];
            assert_eq!(
                render(&mut ring_for(rules, finders), &parts),
                expected,
                "cut {index} {input}"
            );
        }
    }

    #[test]
    fn every_split_matches_one_shot() {
        let cases = [
            "mail me at a@b.ch",
            "card 4111 1111 1111 1111 ok",
            "iban CH93 0076 2011 6238 5295 7",
            "key sk-1234567890abcdef",
            "id AKIAIOSFODNN7EXAMPLE",
            "ghp_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "github_pat_11AAAAAAAAAAAAAAAAAAAA",
            "bot xoxb-123456789012-abcdef",
            "tok eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.s1g",
            "Authorization: Bearer abcdefghijklmnop",
            "my password: hunter2",
            "before\n-----BEGIN RSA PRIVATE KEY-----\nMIIB\n-----END RSA PRIVATE KEY-----\nafter",
            "before\n-----BEGIN RSA PRIVATE KEY-----\nMIIB still secret",
            "café 😀 a@b.ch",
            "Anna Müller wrote",
        ];
        for case in cases {
            assert_input(case, None);
        }
        let swiss_cases = [
            "call +41 79 123 45 67 now",
            "ahv 756.1234.5678.97",
            "mein passwort: hunter2",
        ];
        for case in swiss_cases {
            assert_eq!(render(&mut Ring::new(), &[case]), case);
            assert_input_with(case, RuleSet::swiss(), None);
        }
        let finders = Finders::new(&[
            Term::new("Anna Müller", "person"),
            Term::new("Mueller", "person"),
        ])
        .unwrap();
        assert_input("see Anna Müller today", Some(&finders));
        assert_input("see Muller today", Some(&finders));
    }

    #[test]
    fn a_long_line_keeps_the_email_whole() {
        let mut line = "x".repeat(800);
        line.push_str(" a@b.ch ");
        line.push_str(&"y".repeat(40));
        assert_input(&line, None);
    }

    #[test]
    fn an_open_key_stays_held_until_end_or_finish() {
        let input = format!(
            "safe\n-----BEGIN RSA PRIVATE KEY-----\n{}\n",
            "A".repeat(800)
        );
        let mut ring = Ring::new();
        let mid = redact_all(&ring.push(&input).unwrap());
        assert!(!mid.contains('A') && !mid.contains("BEGIN") && !mid.contains("[redacted:"));
        assert_eq!(
            format!("{mid}{}", redact_all(&ring.finish().unwrap())),
            redact(&input).unwrap().text
        );
        let closed = format!(
            "-----BEGIN RSA PRIVATE KEY-----\n{}\n-----END RSA PRIVATE KEY-----\n",
            "S".repeat(800)
        );
        assert_input(&closed, None);
        let mut got = String::new();
        let mut ring = Ring::new();
        for (index, ch) in closed.char_indices() {
            let rendered = redact_all(&ring.push(&closed[index..index + ch.len_utf8()]).unwrap());
            assert!(!rendered.contains("SSS"), "{rendered}");
            got.push_str(&rendered);
        }
        got.push_str(&redact_all(&ring.finish().unwrap()));
        assert_eq!(got, redact(&closed).unwrap().text);
    }

    #[test]
    fn a_token_past_the_hold_stays_one_placeholder() {
        let samples = [
            format!("ghp_{} end", "a".repeat(800)),
            format!("github_pat_{} end", "_".repeat(800)),
            format!("xoxb-{} end", "a".repeat(800)),
            format!("Bearer {} next", "b".repeat(800)),
            format!(
                "eyJ{}.eyJ{}.{} tail",
                "a".repeat(300),
                "b".repeat(300),
                "c".repeat(200)
            ),
            format!("eyJ{}.eyJb.sig tail", "a".repeat(800)),
            format!("sk-{} end", "a".repeat(800)),
            format!("password: {} end", "a".repeat(800)),
        ];
        for sample in &samples {
            assert!(sample.len() > Ring::new().bound(), "{sample}");
            assert!(
                redact(sample).unwrap().text.contains("[redacted:"),
                "{sample}"
            );
            assert_input(sample, None);
        }
    }

    #[test]
    fn a_long_jwt_prefix_is_redacted_before_it_can_leak() {
        let input = format!("eyJ{} done", "a".repeat(800));
        assert_eq!(redact(&input).unwrap().text, input);
        for parts in [vec![input.as_str()], chars_of(&input)] {
            let mut ring = Ring::new();
            let mut got = String::new();
            for part in &parts {
                let rendered = redact_all(&ring.push(part).unwrap());
                assert!(
                    !rendered.contains("eyJ") && !rendered.contains("aaa"),
                    "{rendered}"
                );
                got.push_str(&rendered);
            }
            got.push_str(&redact_all(&ring.finish().unwrap()));
            assert!(
                got.contains("[redacted:jwt]") && got.contains("done"),
                "{got}"
            );
            assert!(!got.contains("eyJ"), "{got}");
        }
        assert_input(&format!("eyJ{} done", "a".repeat(40)), None);
    }

    #[test]
    fn a_wide_match_streams_like_the_whole_text() {
        let spaces = "\u{3000}".repeat(16);
        let password = format!("password{spaces}is{spaces}{}", "\u{1F600}".repeat(128));
        assert_eq!(redact(&password).unwrap().text, "[redacted:password]");
        assert_input(&password, None);
        let email = format!("{}@{}.{}", "a".repeat(64), "b".repeat(255), "c".repeat(24));
        assert_eq!(redact(&email).unwrap().text, "[redacted:email]");
        assert!(email.len() <= Ring::new().bound());
        let key = format!("sk-{}", "a".repeat(256));
        assert_eq!(redact(&key).unwrap().text, "[redacted:api_key]");
        let passwort = format!("passwort{spaces}is{spaces}{}", "\u{1F600}".repeat(128));
        assert_eq!(
            RuleSet::swiss().redact(&passwort).unwrap().text,
            "[redacted:password]"
        );
        assert_input_with(&passwort, RuleSet::swiss(), None);
    }

    #[test]
    fn a_match_on_the_cut_is_not_split() {
        let input = "xx a@b.ch yy";
        let cut = input.find("a@b.ch").unwrap();
        let mut ring = Ring::new();
        let first = redact_all(&ring.push(&input[..cut]).unwrap());
        assert!(!first.contains('@') && !first.contains("[redacted:"));
        assert_eq!(
            format!("{first}{}", render(&mut ring, &[&input[cut..]])),
            redact(input).unwrap().text
        );
    }

    fn chars_of(input: &str) -> Vec<&str> {
        let mut out = Vec::new();
        let mut rest = input;
        while let Some(ch) = rest.chars().next() {
            let len = ch.len_utf8();
            out.push(&rest[..len]);
            rest = &rest[len..];
        }
        out
    }
}
