//! `config/listener.toml`: the wake word, the modes, the toast and the
//! microphone thresholds. A missing or broken file means the defaults.

use serde::Deserialize;

use crate::paths;

#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(default)]
pub struct Config {
    pub keyword: String,
    pub keyword_meaning: String,
    pub aliases: Vec<String>,
    pub whisper_model: String,
    /// Words Whisper is led to expect, as a short natural sentence
    /// ("{keyword}" is replaced by the wake word). Empty: the built-in one.
    pub whisper_initial_prompt: String,
    pub language: String,
    pub cpu_threads: i32,
    pub freefall_mode: String,
    /// Mode for spoken requests to do something ("open Firefox").
    pub action_mode: String,
    pub launch_in_terminal: bool,
    pub auto_guide_questions: bool,
    pub toast_enabled: bool,
    pub toast_duration_s: f64,
    pub toast_opacity: f64,
    pub overlay_duration_s: f64,
    pub armed_timeout_s: f64,
    pub min_rms: f64,
    pub speech_ratio: f64,
    pub silence_ms: u64,
    pub max_utterance_s: f64,
    pub cooldown_s: f64,
    pub play_chime: bool,
    pub notify: bool,
    /// Who confirms a tray count (`sankalpa count`): "optional" initials,
    /// "single" (initials needed) or "dual" (two people's, "AB/CD").
    pub count_signoff: String,
    pub speak_answers: bool,
    pub speech_rate: i32,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            keyword: "sankalpa".into(),
            keyword_meaning: "Conscious intention & resolve (सङ्कल्प)".into(),
            aliases: [
                "sankalpa", "sankalp", "sankulpa", "sankalpaa", "sankhalpa", "sankalpha", "san kalpa", "sun kalpa",
                "sang kalpa", "son kalpa",
            ]
            .map(String::from)
            .to_vec(),
            whisper_model: "base".into(),
            whisper_initial_prompt: String::new(),
            language: "en".into(),
            cpu_threads: 4,
            freefall_mode: "dry-run".into(),
            action_mode: "drive".into(),
            launch_in_terminal: true,
            auto_guide_questions: true,
            toast_enabled: true,
            toast_duration_s: 6.0,
            toast_opacity: 0.56,
            overlay_duration_s: 12.0,
            armed_timeout_s: 12.0,
            min_rms: 350.0,
            speech_ratio: 2.6,
            silence_ms: 900,
            max_utterance_s: 15.0,
            cooldown_s: 1.5,
            play_chime: true,
            notify: true,
            count_signoff: "optional".into(),
            speak_answers: true,
            speech_rate: 1,
        }
    }
}

impl Config {
    pub fn parse(text: &str) -> Result<Config, String> {
        let mut cfg: Config = toml::from_str(text).map_err(|err| err.to_string())?;
        let keyword = cfg.keyword.to_lowercase();
        if !keyword.is_empty() && !cfg.aliases.iter().any(|a| a.to_lowercase() == keyword) {
            cfg.aliases.insert(0, keyword);
        }
        Ok(cfg)
    }

    pub fn load() -> Config {
        let path = paths::listener_config();
        match std::fs::read_to_string(&path) {
            Ok(text) => Config::parse(&text).unwrap_or_else(|err| {
                eprintln!("warning: failed to parse {}: {err}; using defaults", path.display());
                Config::default()
            }),
            Err(_) => Config::default(),
        }
    }

    /// Whisper's initial prompt. A sentence, as speech is, works better than
    /// a bare list of keywords: a list leads the smaller models to drop the
    /// start of what was said. Kept short (Whisper reads ~220 tokens of it).
    /// The enrolled instruments' names, then the prompt. The prompt comes last:
    /// Whisper leans most on the nearest words, and with the names nearest it
    /// cuts the wake word short ("Saank, track the saw blade").
    pub fn whisper_prompt_with(&self, registry: &crate::instruments::Registry) -> String {
        let prompt = self.whisper_prompt();
        // Whisper reads some 220 tokens of it, about four letters each.
        match registry.sentence(700usize.saturating_sub(prompt.len())) {
            Some(names) => format!("{names} {prompt}"),
            None => prompt,
        }
    }

    pub fn whisper_prompt(&self) -> String {
        let title = self.title();
        let set = self.whisper_initial_prompt.split_whitespace().collect::<Vec<_>>().join(" ");
        if set.is_empty() {
            return format!("{title}. Hey {title}. Open, click, search, scroll, type, close, show, answer.");
        }
        let prompt = set.replace("{keyword}", &title);
        match prompt.char_indices().nth(400) {
            // Cut at the last sentence end (or word) before the limit.
            Some((cut, _)) => {
                let head = &prompt[..cut];
                let end = head.rfind(['.', '!', '?']).map(|i| i + 1).or_else(|| head.rfind(' ')).unwrap_or(cut);
                head[..end].trim().to_string()
            }
            None => prompt,
        }
    }

    /// The wake word as a title: "Sankalpa".
    pub fn title(&self) -> String {
        let mut chars = self.keyword.chars();
        match chars.next() {
            Some(first) => first.to_uppercase().chain(chars.flat_map(char::to_lowercase)).collect(),
            None => "Sankalpa".into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_overrides_defaults_and_other_keys_are_ignored() {
        let cfg = Config::parse("keyword = \"jarvis\"\ncooldown_s = 2\ntracker_confidence = 0.2\nsilence_ms = 700\n");
        let cfg = cfg.unwrap();
        assert_eq!((cfg.keyword.as_str(), cfg.cooldown_s, cfg.silence_ms), ("jarvis", 2.0, 700));
        assert_eq!(cfg.aliases[0], "jarvis", "the keyword is one of its own aliases");
        assert_eq!(cfg.title(), "Jarvis");
        assert_eq!(cfg.action_mode, "drive");
        assert!(Config::parse("keyword = [").is_err());
    }

    #[test]
    fn whisper_is_given_a_sentence() {
        let cfg = Config::parse("whisper_initial_prompt = \"\"\"{keyword}, track the Metzenbaum scissors\n  and the DeBakey forceps.\"\"\"\n").unwrap();
        assert_eq!(cfg.whisper_prompt(), "Sankalpa, track the Metzenbaum scissors and the DeBakey forceps.");
        // The enrolled instruments' names go before it: after it, Whisper cuts the wake word short.
        let registry = crate::instruments::Registry::parse(
            r#"{"instruments": {"a": {"canonical_name": "Drill bit, plain shank"}, "b": {"canonical_name": "Trocar"}}}"#,
        );
        let led = cfg.whisper_prompt_with(&registry);
        assert!(led.starts_with("Track the ") && led.contains("Drill bit plain shank") && led.ends_with("DeBakey forceps."), "{led}");
        assert_eq!(cfg.whisper_prompt_with(&Default::default()), cfg.whisper_prompt());
        // Unset: the built-in prompt, as before.
        assert!(Config::default().whisper_prompt().starts_with("Sankalpa. Hey Sankalpa."));
        // Too long: cut at a sentence end.
        let long = format!("{}Last words.", "Sankalpa, count the tray. ".repeat(20));
        let cfg = Config { whisper_initial_prompt: long, ..Config::default() };
        let prompt = cfg.whisper_prompt();
        assert!(prompt.len() <= 400 && prompt.ends_with("tray."), "{prompt}");
    }
}
