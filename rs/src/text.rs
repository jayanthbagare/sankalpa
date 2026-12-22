//! What was said: finding the wake word in a transcript, and deciding which
//! Freefall mode a spoken request runs in.

use regex::Regex;
use unicode_normalization::UnicodeNormalization;

use crate::config::Config;

pub const CANCEL_WORDS: [&str; 8] =
    ["cancel", "never mind", "nevermind", "stop", "abort", "dismiss", "nothing", "forget it"];

/// Lower case, no accents, no punctuation but apostrophes, single spaces.
pub fn normalize(text: &str) -> String {
    let plain: String = text
        .nfkd()
        .filter(|c| !unicode_normalization::char::is_combining_mark(*c))
        .flat_map(char::to_lowercase)
        .map(|c| if c.is_alphanumeric() || c == '_' || c == '\'' || c.is_whitespace() { c } else { ' ' })
        .collect();
    plain.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub struct Rules {
    keyword: Regex,
    keyword_at_start: Regex,
    fuzzy_keyword: String,
    leading_marks: Regex,
    filler: Regex,
    question: Regex,
    answer_on_screen: Regex,
    action: Regex,
    draw: Regex,
}

const POLITE: &str = r"^(?:(?:can|could|would|will)\s+you\s+(?:please\s+|just\s+)?|please\s+|just\s+)?";
const LEADING_FILLER: [&str; 10] = ["hey", "ok", "okay", "oh", "um", "uh", "yo", "hi", "hello", "please"];

fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0usize; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

fn strip_possessive(word: &str) -> &str {
    word.strip_suffix("'s").unwrap_or(word)
}

fn is_fuzzy_wake(cand: &str, target: &str) -> bool {
    let t_len = target.chars().count();
    let c_len = cand.chars().count();
    if t_len < 6 || c_len < 5 {
        return false;
    }
    let Some(t0) = target.chars().next() else { return false };
    let Some(c0) = cand.chars().next() else { return false };
    let soft_s = t0 == 's'
        && (cand.starts_with("sh")
            || c0 == 'z'
            || cand.starts_with("ci")
            || cand.starts_with("ce")
            || cand.starts_with("cy"));
    if t0 != c0 && !soft_s {
        return false;
    }
    let max_dist = if t_len >= 7 { 2 } else { 1 };
    levenshtein(cand, target) <= max_dist
}

fn fuzzy_wake_end(raw: &str, target: &str) -> Option<usize> {
    if target.chars().count() < 6 {
        return None;
    }
    let mut spans: Vec<(usize, String)> = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in raw.char_indices() {
        let is_word = ch.is_alphanumeric() || ch == '\'' || ch == '_' || unicode_normalization::char::is_combining_mark(ch);
        if is_word {
            start.get_or_insert(idx);
        } else if let Some(s) = start.take() {
            let norm = normalize(&raw[s..idx]);
            if !norm.is_empty() {
                spans.push((idx, norm));
            }
        }
    }
    if let Some(s) = start {
        let norm = normalize(&raw[s..]);
        if !norm.is_empty() {
            spans.push((raw.len(), norm));
        }
    }
    let mut idx = 0;
    while idx < spans.len() && LEADING_FILLER.contains(&spans[idx].1.as_str()) {
        idx += 1;
    }
    let first = spans.get(idx)?;
    if is_fuzzy_wake(strip_possessive(&first.1), target) {
        return Some(first.0);
    }
    if let Some(second) = spans.get(idx + 1) {
        let joined = format!("{}{}", first.1, strip_possessive(&second.1));
        if is_fuzzy_wake(&joined, target) {
            return Some(second.0);
        }
    }
    None
}

impl Rules {
    pub fn new(cfg: &Config) -> Rules {
        let mut terms: Vec<String> = std::iter::once(&cfg.keyword)
            .chain(&cfg.aliases)
            .map(|t| normalize(t))
            .filter(|t| !t.is_empty())
            .collect();
        terms.sort_by_key(|t| std::cmp::Reverse(t.chars().count()));
        terms.dedup();
        let pattern = terms.iter().map(|t| regex::escape(t).replace(' ', r"[\s\-]+")).collect::<Vec<_>>().join("|");
        let re = |p: &str| Regex::new(&format!("(?i){p}")).expect("a rule's pattern");
        Rules {
            keyword: re(&format!(r"\b(?:{pattern})\b")),
            keyword_at_start: re(&format!(r"^(?:{pattern})\b")),
            fuzzy_keyword: normalize(&cfg.keyword),
            leading_marks: re(r"^[\s,.:;!\-–—?]+"),
            filler: re(r"^(?:(?:hey|ok|okay|oh|um|uh|yo|hi|hello|please)\s+)+"),
            question: re(concat!(
                r"^(?:what|who|where|when|why|how|which|whose|is|are|was|were|do|does|did|have|has|had|",
                r"can\s+you\s+(?:see|tell|read|explain|describe|summarize|check|answer|say|show|identify|confirm|find\s+out)|",
                r"could\s+you\s+(?:see|tell|read|explain|describe|summarize|check|answer|say|show|identify|confirm)|",
                r"tell\s+me|explain|describe|summarize|read\b|answer\b|say\b)\b"
            )),
            answer_on_screen: re(concat!(
                r"\b(?:answer|tell\s+me|write\b.*\bon\s+(?:the\s+)?screen|show\b.*\bon\s+(?:the\s+)?screen|",
                r"display\b.*\bon\s+(?:the\s+)?screen)\b"
            )),
            // A request to do something on the computer, however politely
            // it is put: "open Firefox", "can you click the Save button?".
            action: re(&format!(
                "{POLITE}{}",
                concat!(
                    r"(?:open|launch|start|run|click|double[\s-]?click|right[\s-]?click|press|hit|tap|type|enter|",
                    r"scroll|close|quit|exit|switch|go\s+(?:to|back|forward)|navigate|select|pick|choose|drag|move|",
                    r"minimi[sz]e|maximi[sz]e|focus|copy|paste|cut|delete|remove|save|search|play|pause|resume|",
                    r"create|make|new|send|reply|download|upload|refresh|reload|zoom|resize|toggle|turn|mute|unmute|",
                    r"undo|redo|rename|drive)\b"
                )
            )),
            // A request to draw on the screen or to show where something is.
            draw: re(&format!(
                "{POLITE}{}",
                concat!(
                    r"(?:draw|highlight|mark|circle|outline|underline|annotate|box|point\s+(?:to|at|out)|show\s+me)\b",
                    r"|\bbounding\s+box\b|\bdraw\s+(?:a|an|the)\b"
                )
            )),
        }
    }

    /// The wake word in `raw`: Some(the request after it), which is empty
    /// when only the wake word was said (even several times).
    pub fn wake_command(&self, raw: &str) -> Option<String> {
        let cleaned = raw.trim();
        let norm = normalize(cleaned);
        let mut rest = if let Some(found) = self.keyword.find(&norm) {
            match self.keyword.find(cleaned) {
                Some(m) => cleaned[m.end()..].to_string(),
                None => norm[found.end()..].to_string(),
            }
        } else if let Some(end) = fuzzy_wake_end(cleaned, &self.fuzzy_keyword) {
            cleaned[end..].to_string()
        } else {
            return None;
        };
        loop {
            let before = rest.clone();
            if let Some(after) = rest.strip_prefix("'s").or_else(|| rest.strip_prefix("’s")) {
                if after.chars().next().is_none_or(|c| !c.is_alphanumeric()) {
                    rest = after.to_string();
                }
            }
            rest = self.leading_marks.replace(&rest, "").trim().to_string();
            rest = self.filler.replace(&rest, "").trim().to_string();
            rest = self.leading_marks.replace(&rest, "").trim().to_string();
            if let Some(again) = self.keyword_at_start.find(&rest) {
                rest = rest[again.end()..].to_string();
            } else if let Some(end) = fuzzy_wake_end(&rest, &self.fuzzy_keyword) {
                rest = rest[end..].to_string();
            }
            if rest == before {
                return Some(rest);
            }
        }
    }

    pub fn is_question(&self, text: &str) -> bool {
        let s = text.trim();
        !s.is_empty() && (s.contains('?') || self.question.is_match(s) || self.answer_on_screen.is_match(s))
    }

    /// The Freefall mode a spoken request runs in. A request to show an
    /// answer or to draw, and a plain question, are answered in guide mode
    /// (nothing is touched). A request to act runs in `action_mode`, even
    /// phrased as a question ("can you open ...?"). The rest: `freefall_mode`.
    pub fn mode(&self, cfg: &Config, text: &str) -> String {
        let base = if cfg.freefall_mode.is_empty() { "dry-run" } else { cfg.freefall_mode.as_str() };
        let s = text.trim();
        let guide = base == "guide"
            || (cfg.auto_guide_questions && self.answer_on_screen.is_match(s))
            || self.draw.is_match(s);
        if guide {
            "guide".into()
        } else if self.action.is_match(s) {
            if cfg.action_mode.is_empty() { base.into() } else { cfg.action_mode.clone() }
        } else if cfg.auto_guide_questions && self.is_question(s) {
            "guide".into()
        } else {
            base.into()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_is_normalised() {
        assert_eq!(normalize("  Hey, SAṄKALPA!  Open—Firefox… it's 3pm "), "hey sankalpa open firefox it's 3pm");
        assert_eq!(normalize("café"), "cafe");
    }

    #[test]
    fn the_wake_word_is_found_and_stripped() {
        let rules = Rules::new(&Config::default());
        assert_eq!(rules.wake_command("Sankalpa."), Some(String::new()));
        assert_eq!(rules.wake_command("Sankalpa, Sankalpa."), Some(String::new()));
        assert_eq!(rules.wake_command("Hey Sankalpa, please open Firefox."), Some("open Firefox.".into()));
        assert_eq!(rules.wake_command("San Kalpa: what time is it?"), Some("what time is it?".into()));
        assert_eq!(rules.wake_command("sun-kalpa ok um scroll down"), Some("scroll down".into()));
        assert_eq!(rules.wake_command("open Firefox"), None);
        assert_eq!(rules.wake_command(""), None);
    }

    #[test]
    fn fuzzy_wake_word_matches_slight_variants_without_false_positives() {
        let rules = Rules::new(&Config::default());
        assert_eq!(
            rules.wake_command("Saankalpa. Can you draw a box around the room?"),
            Some("Can you draw a box around the room?".into())
        );
        assert_eq!(rules.wake_command("Synkalpa, open Firefox."), Some("open Firefox.".into()));
        assert_eq!(rules.wake_command("Hey Sankalbo!"), Some(String::new()));
        assert_eq!(rules.wake_command("San kalbo, what time is it?"), Some("what time is it?".into()));
        assert_eq!(rules.wake_command("Sankalpa's open Chrome"), Some("open Chrome".into()));
        assert_eq!(rules.wake_command("Saankalpa, Sankalbo."), Some(String::new()));
        for non_wake in [
            "simple test",
            "sample code",
            "cancel that",
            "center window",
            "circle button",
            "sandal shop",
            "please open Firefox",
            "hello simple world",
        ] {
            assert_eq!(rules.wake_command(non_wake), None, "{non_wake}");
        }
    }

    #[test]
    fn requests_go_to_the_right_mode() {
        let cfg = Config::default();
        let rules = Rules::new(&cfg);
        for (text, mode) in [
            ("open Firefox", "drive"),
            ("Can you open Firefox?", "drive"),
            ("please scroll down", "drive"),
            ("what time is it", "guide"),
            ("Is this email urgent?", "guide"),
            ("Draw the bounding box around the pen", "guide"),
            ("can you show me the save button", "guide"),
            ("show the answer on the screen", "guide"),
            ("the weather today", "dry-run"),
        ] {
            assert_eq!(rules.mode(&cfg, text), mode, "{text}");
        }
        let dry = Config { action_mode: "dry-run".into(), ..Config::default() };
        assert_eq!(rules.mode(&dry, "open Firefox"), "dry-run");
        let guide = Config { freefall_mode: "guide".into(), ..Config::default() };
        assert_eq!(rules.mode(&guide, "open Firefox"), "guide");
    }
}
