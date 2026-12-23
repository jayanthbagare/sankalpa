//! Enrolled instruments, as spoken: matching what Whisper heard ("Metsenbaum",
//! "the backy", "kosher") to an instrument in state/instruments/index.json
//! (src/instruments.py writes it), by its name or a spoken alias, so the
//! tracker gets an `instrument_id` and not a misheard word.

use serde_json::Value;

use crate::paths;

#[derive(Debug, Clone, PartialEq)]
pub struct Instrument {
    pub id: String,
    pub canonical_name: String,
    pub aliases: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Match {
    pub id: String,
    pub canonical_name: String,
    pub score: f64,
}

/// The instruments of state/instruments/index.json (none when there is no registry).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Registry {
    pub instruments: Vec<Instrument>,
    pub active_kit: String,
}

/// A name must score this much to be taken for an instrument.
const ACCEPT: f64 = 0.8;
/// Two instruments closer than this to the best: it is not known which; none is taken.
const AMBIGUOUS: f64 = 0.02;

impl Registry {
    /// The instruments' names as a request, for Whisper to expect them: a
    /// sentence, since a bare list makes it drop the start of what is said.
    /// None without instruments. As many as fit in `most` characters.
    pub fn sentence(&self, most: usize) -> Option<String> {
        let mut said = String::new();
        for inst in &self.instruments {
            let name = inst.canonical_name.replace(',', "");
            if said.len() + name.len() + 8 > most {
                break;
            }
            said += if said.is_empty() { "Track the " } else { ", the " };
            said += name.trim();
        }
        (!said.is_empty()).then(|| said + ".")
    }

    pub fn load() -> Registry {
        let path = paths::state_dir().join("instruments").join("index.json");
        std::fs::read_to_string(path).ok().map(|text| Registry::parse(&text)).unwrap_or_default()
    }

    pub fn parse(json: &str) -> Registry {
        let Ok(data) = serde_json::from_str::<Value>(json) else { return Registry::default() };
        let mut instruments: Vec<Instrument> = data["instruments"]
            .as_object()
            .map(|all| {
                all.iter()
                    .map(|(id, r)| Instrument {
                        id: id.clone(),
                        canonical_name: r["canonical_name"].as_str().unwrap_or(id).to_string(),
                        aliases: r["spoken_aliases"]
                            .as_array()
                            .map(|a| a.iter().filter_map(Value::as_str).map(String::from).collect())
                            .unwrap_or_default(),
                    })
                    .collect()
            })
            .unwrap_or_default();
        instruments.sort_by(|a, b| a.id.cmp(&b.id));
        Registry { instruments, active_kit: data["active_kit"].as_str().unwrap_or_default().to_string() }
    }

    /// The instrument a spoken name means, or None when none is close
    /// enough, or two are about as close (better no name than a wrong one).
    pub fn resolve(&self, said: &str) -> Option<Match> {
        let said_n = normalize(said);
        if said_n.is_empty() {
            return None;
        }
        // "the backy" is a DeBakey: its "the" is half the name, so the words
        // as said, articles kept, are tried too.
        let said_all = normalize_words(said);
        let mut scored: Vec<Match> = self
            .instruments
            .iter()
            .map(|inst| {
                let names = std::iter::once(inst.canonical_name.as_str())
                    .chain(inst.aliases.iter().map(String::as_str))
                    .chain(std::iter::once(inst.id.as_str()));
                let score = names
                    .map(|name| {
                        let name = normalize(&name.replace('_', " "));
                        similarity(&said_n, &name).max(similarity(&said_all, &name) - 0.02)
                    })
                    .fold(0.0, f64::max);
                Match { id: inst.id.clone(), canonical_name: inst.canonical_name.clone(), score }
            })
            .collect();
        scored.sort_by(|a, b| b.score.total_cmp(&a.score));
        let best = scored.first()?.clone();
        if best.score < ACCEPT {
            return None;
        }
        if scored.get(1).is_some_and(|second| best.score - second.score < AMBIGUOUS) {
            return None;
        }
        Some(best)
    }

    /// Names that are instruments become their ids; the rest stay names.
    /// "instruments", "the tray", "all instruments": the whole active kit ("*").
    pub fn split(&self, names: &[String]) -> (Vec<String>, Vec<String>) {
        let (mut words, mut ids) = (Vec::new(), Vec::new());
        for name in names {
            let n = normalize(name);
            let id = if matches!(n.as_str(), "instruments" | "all instruments" | "tray" | "kit" | "instrument tray") {
                Some("*".to_string())
            } else {
                self.resolve(name).map(|m| m.id)
            };
            match id {
                Some(id) if !ids.contains(&id) => ids.push(id),
                Some(_) => {}
                None => words.push(name.clone()),
            }
        }
        (words, ids)
    }
}

/// Lower case, ASCII letters and digits, no possessive or article.
pub fn normalize(text: &str) -> String {
    normalize_words(text)
        .split(' ')
        .filter(|w| !matches!(*w, "the" | "a" | "an" | "my" | "this" | "that"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Lower case, ASCII letters and digits, no possessive; every word kept, and
/// numbers as they are written on an instrument: "two point five millimetre",
/// "2.5mm" and "2.5 mm" are all "2 5 mm".
fn normalize_words(text: &str) -> String {
    let lower = text.to_lowercase().replace("'s ", " ").replace("’s ", " ");
    let lower = lower.strip_suffix("'s").or_else(|| lower.strip_suffix("’s")).unwrap_or(&lower).to_string();
    let cleaned: String = lower.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { ' ' }).collect();
    let mut words: Vec<String> = Vec::new();
    for word in cleaned.split_whitespace() {
        // "2" and "mm" are two words.
        let mut part = String::new();
        for c in word.chars() {
            if part.chars().next_back().is_some_and(|last| last.is_ascii_digit() != c.is_ascii_digit()) {
                words.push(std::mem::take(&mut part));
            }
            part.push(c);
        }
        words.push(part);
    }
    let words: Vec<String> = words.iter().map(|w| written(w).to_string()).collect();
    let digit = |w: Option<&String>| w.is_some_and(|w| w.chars().all(|c| c.is_ascii_digit()));
    let kept = words.iter().enumerate().filter(|(i, w)| {
        *w != "point" || !(*i > 0 && digit(words.get(i - 1)) && digit(words.get(i + 1)))
    });
    kept.map(|(_, w)| w.as_str()).collect::<Vec<_>>().join(" ")
}

/// A number or a unit said as a word, as it is written.
fn written(word: &str) -> &str {
    const DIGITS: [&str; 10] = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"];
    const WRITTEN: [&str; 10] = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"];
    match word {
        "millimeter" | "millimeters" | "millimetre" | "millimetres" | "mil" | "mils" => "mm",
        _ => DIGITS.iter().position(|d| *d == word).map_or(word, |n| WRITTEN[n]),
    }
}

/// Whether `said` is a shorter way to say `name`: two or more of its words,
/// in its order ("saw blade" for "Stryker saw blade 6113", "curved retractor"
/// for "Curved blade retractor"), or, less surely, in another ("2.5 mm drill
/// bit"). The score does not depend on the name's length, so that "drill bit"
/// fits both drills equally and is taken for neither (`AMBIGUOUS`).
fn shortened(said: &str, name: &str) -> f64 {
    let said: Vec<&str> = said.split_whitespace().collect();
    let name: Vec<&str> = name.split_whitespace().collect();
    if said.len() < 2 || said.len() > name.len() {
        return 0.0;
    }
    if let Some(score) = in_order(&said, &name) {
        return score;
    }
    let mut left = name.clone();
    let all = said.iter().all(|word| {
        let found = left.iter().position(|w| w == word).or_else(|| left.iter().position(|w| nearly(word, w)));
        found.map(|k| left.remove(k)).is_some()
    });
    if all { 0.85 } else { 0.0 }
}

/// One word misheard for another ("glenite" for "glenoid").
fn nearly(a: &str, b: &str) -> bool {
    a.len() >= 4 && b.len() >= 4 && (text_similarity(a, b) >= 0.75 || sound_similarity(a, b) >= 0.88)
}

fn in_order(said: &[&str], name: &[&str]) -> Option<f64> {
    let mut at = 0;
    let mut exact = true;
    for word in said {
        // The same word further on is better than one that sounds like it.
        let same = name[at..].iter().position(|w| w == word);
        let close = || name[at..].iter().position(|w| nearly(word, w));
        let step = same.or_else(close)?;
        exact &= same.is_some();
        at += step + 1;
    }
    Some(if exact { 0.9 } else { 0.85 })
}

/// A sound key, so spellings Whisper gives a name it does not know end up
/// alike: "Metzenbaum" / "Metsenbaum" (msnpm), "DeBakey" / "the backy"
/// (tpk), "Kocher" / "kosher" (kxr; "coker" is kkr, one sound off),
/// "Mixter" / "mixture" (mkstr). Voiced
/// and unvoiced pairs fold together, vowels after the first letter go.
pub fn phonetic(text: &str) -> String {
    let mut s: String = text.to_lowercase().chars().filter(char::is_ascii_lowercase).collect();
    for (from, to) in [
        ("x", "ks"),
        ("sch", "X"),
        ("sh", "X"),
        ("ch", "X"),
        ("ph", "f"),
        ("gh", "g"),
        ("ck", "k"),
        ("tz", "s"),
        ("ts", "s"),
        ("th", "t"),
        ("dh", "d"),
        ("wh", "w"),
        ("qu", "kw"),
    ] {
        s = s.replace(from, to);
    }
    let chars: Vec<char> = s.chars().collect();
    let mut key = String::new();
    // A sound repeated with a vowel between ("coker": k-k-r) stays two;
    // only a doubled letter ("tt") is one.
    let mut vowel_between = false;
    for (i, &c) in chars.iter().enumerate() {
        let next = chars.get(i + 1).copied();
        let folded = match c {
            'c' if matches!(next, Some('e' | 'i' | 'y')) => 's',
            'c' | 'q' | 'g' => 'k',
            'b' => 'p',
            'd' => 't',
            'v' => 'f',
            'z' => 's',
            'j' => 'X',
            'a' | 'e' | 'i' | 'o' | 'u' | 'y' | 'h' | 'w' if i > 0 => {
                vowel_between = true;
                continue;
            }
            'a' | 'e' | 'i' | 'o' | 'u' | 'y' => 'a',
            other => other,
        };
        if vowel_between || !key.ends_with(folded) {
            key.push(folded);
        }
        vowel_between = false;
    }
    key.to_lowercase()
}

pub fn levenshtein(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut prev = row[0];
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cur = row[j + 1];
            row[j + 1] = (prev + usize::from(ca != cb)).min(row[j] + 1).min(row[j + 1] + 1);
            prev = cur;
        }
    }
    row[b.len()]
}

fn text_similarity(a: &str, b: &str) -> f64 {
    let (a, b) = (a.replace(' ', ""), b.replace(' ', ""));
    let longest = a.chars().count().max(b.chars().count());
    if longest == 0 {
        return 0.0;
    }
    1.0 - levenshtein(&a, &b) as f64 / longest as f64
}

/// How alike two sound keys are: only keys of three or more sounds count
/// (a short one, like "pen" and "Péan", matches too much), one change
/// allowed up to five sounds, two beyond. Digits have no sound here: names
/// that differ in them ("drill", "drill 2 5") are not alike by it.
fn sound_similarity(a: &str, b: &str) -> f64 {
    let digits = |s: &str| s.chars().filter(char::is_ascii_digit).collect::<String>();
    if digits(a) != digits(b) {
        return 0.0;
    }
    let (ka, kb) = (phonetic(a), phonetic(b));
    if ka.len().min(kb.len()) < 3 {
        return 0.0;
    }
    let d = levenshtein(&ka, &kb);
    let allowed = if ka.len().max(kb.len()) > 5 { 2 } else { 1 };
    if d > allowed {
        0.0
    } else {
        0.92 - 0.04 * d as f64
    }
}

/// How well what was said (normalised) fits a name (normalised): 1 for the
/// same words; otherwise the best of the spelling, the sound, and the sound
/// of a distinctive word of the name ("Metzenbaum" for "Metzenbaum scissors"),
/// or some of its words in order (`shortened`).
pub fn similarity(said: &str, name: &str) -> f64 {
    if said.is_empty() || name.is_empty() {
        return 0.0;
    }
    if said == name {
        return 1.0;
    }
    let mut best = text_similarity(said, name).max(sound_similarity(said, name)).max(shortened(said, name));
    let name_words: Vec<&str> = name.split_whitespace().collect();
    if name_words.len() > 1 && !said.contains(' ') && said.len() >= 4 {
        for word in name_words.iter().filter(|w| w.len() >= 4) {
            // One word of a longer name must sound the same, or nearly so when
            // it is long: "Dribbit" (a drill bit) is no "Round-tipped flat retractor".
            let (ks, kw) = (phonetic(said), phonetic(word));
            let sound = if ks == kw || ks.len().min(kw.len()) >= 5 { sound_similarity(said, word) - 0.04 } else { 0.0 };
            let part = if *word == said { 0.9 } else { (text_similarity(said, word) - 0.08).max(sound) };
            best = best.max(part);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn registry() -> Registry {
        Registry::parse(
            r#"{"active_kit": "general_laparotomy", "instruments": {
                "metzenbaum_scissors": {"canonical_name": "Metzenbaum scissors", "spoken_aliases": ["metz", "fine scissors"]},
                "debakey_forceps": {"canonical_name": "DeBakey forceps", "spoken_aliases": ["debakey"]},
                "kocher_clamp": {"canonical_name": "Kocher clamp", "spoken_aliases": ["kocher"]},
                "mixter_clamp": {"canonical_name": "Mixter clamp", "spoken_aliases": ["mixter", "right angle"]},
                "mayo_scissors": {"canonical_name": "Mayo scissors", "spoken_aliases": ["mayo"]},
                "pean_clamp": {"canonical_name": "Pean clamp", "spoken_aliases": ["pean"]}
            }}"#,
        )
    }

    #[test]
    fn sound_keys() {
        assert_eq!(phonetic("Metzenbaum"), phonetic("Metsenbaum"));
        assert_eq!(phonetic("DeBakey"), phonetic("the backy"));
        assert_eq!(phonetic("Kocher"), phonetic("kosher"));
        assert_eq!(phonetic("Mixter"), phonetic("mixture"));
        assert_ne!(phonetic("Kocher"), phonetic("Mixter"));
        assert_eq!(levenshtein("kitten", "sitting"), 3);
    }

    #[test]
    fn whisper_spellings_find_the_instrument() {
        let r = registry();
        for (said, want) in [
            ("Metzenbaum scissors", "metzenbaum_scissors"),
            ("metz", "metzenbaum_scissors"),
            ("the Metz", "metzenbaum_scissors"),
            ("metsenbaum", "metzenbaum_scissors"),
            ("Metzenbaum", "metzenbaum_scissors"),
            ("metzenbomb", "metzenbaum_scissors"),
            ("fine scissors", "metzenbaum_scissors"),
            ("DeBakey", "debakey_forceps"),
            ("de bakey", "debakey_forceps"),
            ("the backy", "debakey_forceps"),
            ("debakey's forceps", "debakey_forceps"),
            ("De Bakey forceps", "debakey_forceps"),
            ("kocher", "kocher_clamp"),
            ("Kosher", "kocher_clamp"),
            ("coker", "kocher_clamp"),
            ("Kocher clamp", "kocher_clamp"),
            ("mixter", "mixter_clamp"),
            ("mixer", "mixter_clamp"),
            ("mixture", "mixter_clamp"),
            ("right angle", "mixter_clamp"),
            ("mayo", "mayo_scissors"),
            ("Pean", "pean_clamp"),
        ] {
            assert_eq!(r.resolve(said).map(|m| m.id), Some(want.to_string()), "{said}");
        }
    }

    /// The names of a real kit (tests/fake_trays/kit.json), said shorter, in
    /// another order, or as Whisper misheard them (tests/voice).
    #[test]
    fn long_names_are_found_by_some_of_their_words() {
        let kit: Value = serde_json::from_str(include_str!("../../tests/fake_trays/kit.json")).unwrap();
        let instruments = kit["instruments"].as_array().unwrap().iter();
        let instruments = instruments.map(|i| Instrument {
            id: i["id"].as_str().unwrap().into(),
            canonical_name: i["name"].as_str().unwrap().into(),
            aliases: vec![],
        });
        let r = Registry { instruments: instruments.collect(), active_kit: String::new() };
        for (said, want) in [
            ("saw blade", "saw_blade"),
            ("drill bit two point five", "drill_2_5"),
            ("the 2.5mm drill bit", "drill_2_5"),
            ("two point five millimetre drill bit", "drill_2_5"),
            ("plain shaing drill bit", "drill_plain"),
            ("Alice forceps", "allis"),
            ("trocar", "trocar"),
            ("curved retractor", "curved_retractor"),
            ("forked glenite retractor", "glenoid_forked"),
            ("Fort-Klenaid retractor", "glenoid_forked"),
            ("round tipped retractor", "round_retractor"),
            ("self retaining blade", "retractor_blade"),
            ("retractor blade", "retractor_blade"),
        ] {
            assert_eq!(r.resolve(said).map(|m| m.id), Some(want.to_string()), "{said}");
        }
        // Two drills, six retractors, tools of another kit: never a guess.
        for said in ["drill bit", "Dribbit", "drill", "retractor", "flat blade", "Kocher clamp", "clamp forceps", "Metzenbaum", "blue pen"] {
            assert_eq!(r.resolve(said), None, "{said}");
        }
        let sentence = r.sentence(700).unwrap();
        assert!(sentence.starts_with("Track the Stryker saw blade 6113-127-90, the Drill bit 2.5 mm quick coupling, the "), "{sentence}");
        assert!(r.sentence(80).unwrap().len() <= 80 && Registry::default().sentence(700).is_none());
    }

    #[test]
    fn other_words_are_not_instruments() {
        let r = registry();
        for said in ["pen", "coffee mug", "phone", "scissors", "clamp", "hand", "laptop", ""] {
            assert_eq!(r.resolve(said), None, "{said}");
        }
        assert_eq!(Registry::default().resolve("metz"), None);
        assert_eq!(Registry::parse("not json"), Registry::default());
    }

    #[test]
    fn names_split_into_words_and_instruments() {
        let r = registry();
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert_eq!(r.split(&s(&["metz", "pen", "kosher", "Metzenbaum"])), (s(&["pen"]), s(&["metzenbaum_scissors", "kocher_clamp"])));
        assert_eq!(r.split(&s(&["instruments"])), (s(&[]), s(&["*"])));
        assert_eq!(r.active_kit, "general_laparotomy");
    }
}
