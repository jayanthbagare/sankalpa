//! "Track the pen" / "stop tracking": understanding the request, and
//! talking to the tracker daemon (src/tracker.py: the detector and the
//! visual tracker, the part of Sankalpa that stays in Python).

use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::Duration;

use regex::Regex;
use serde_json::{json, Value};

use crate::count::Phase;
use crate::instruments::Registry;
use crate::paths;

/// The daemon's loopback port on Windows (a Unix socket elsewhere).
#[cfg_attr(unix, allow(dead_code))]
pub const WINDOWS_PORT: u16 = 47613;

#[derive(Debug, Clone, PartialEq)]
pub enum Request {
    Stop,
    Track(Vec<String>),
    /// "Clear focus", "remove focus", "show all", "reset view": nothing is
    /// singled out any more, said instead of clicking anything (sterile hands).
    ClearFocus,
    /// "Enroll new instrument (called X)": teach one from the camera.
    Enroll(Option<String>),
    /// "Correct number 3 to Metzenbaum": box 3 is that instrument; it learns from it.
    Correct(u32, String),
    /// "Count the tray": a verified count now.
    Snapshot,
    /// "Lock pre-op count", "verify post-op count", "recount": a tray count
    /// for the session (`sankalpa count`), confirmed by a person afterwards.
    Count(Phase),
    /// "Confirm number 3": the amber box #3 is what its tag guesses.
    Fix(u32),
    /// "Where is the Kocher?": in view, or where and when it was last seen.
    /// Only for an enrolled instrument (the listener checks the registry).
    Locate(String),
}

impl Request {
    /// The message for the tracker daemon, with no instruments known.
    #[cfg(test)]
    pub fn message(&self) -> Value {
        self.message_with(&Registry::default())
    }

    /// The message for the tracker daemon: spoken names that are enrolled
    /// instruments (by name or alias, fuzzily) go as their ids.
    pub fn message_with(&self, registry: &Registry) -> Value {
        match self {
            Request::Stop => json!({"cmd": "stop"}),
            Request::ClearFocus => json!({"cmd": "clear_focus"}),
            Request::Snapshot => json!({"cmd": "snapshot"}),
            Request::Count(phase) => json!({"cmd": "count", "phase": phase.word()}),
            Request::Fix(track) => json!({"cmd": "correct", "track_id": track, "accept_guess": true}),
            Request::Locate(name) => {
                let id = registry.resolve(name).map_or_else(|| name.clone(), |m| m.id);
                json!({"cmd": "locate", "instrument": id})
            }
            Request::Enroll(name) => json!({"cmd": "enroll", "name": name}),
            Request::Correct(track, name) => {
                let id = registry.resolve(name).map_or_else(|| name.clone(), |m| m.id);
                json!({"cmd": "correct", "track_id": track, "instrument": id})
            }
            Request::Track(names) => {
                let (words, ids) = registry.split(names);
                let mut message = json!({"cmd": "track", "names": words});
                if !ids.is_empty() {
                    message["instruments"] = json!(ids);
                }
                message
            }
        }
    }

    /// Whether the daemon is worth starting for it: stopping, clearing,
    /// counting or correcting what is not running needs nothing.
    pub fn starts_daemon(&self) -> bool {
        matches!(self, Request::Track(_) | Request::Enroll(_) | Request::Count(_))
    }
}

/// "three" -> 3 (Whisper writes small numbers either way).
fn number(word: &str) -> Option<u32> {
    const WORDS: [&str; 21] = [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
        "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
    ];
    let w = word.trim_start_matches('#').to_lowercase();
    w.parse().ok().or_else(|| WORDS.iter().position(|n| *n == w).map(|n| n as u32))
}

struct Rules {
    enroll: Regex,
    correct: Regex,
    snapshot: Regex,
    pre_count: Regex,
    post_count: Regex,
    recount: Regex,
    fix: Regex,
    locate: Regex,
    clear_focus: Regex,
    stop: Regex,
    at_start: Regex,
    verb: Regex,
    pronoun: Regex,
    not_follow: Regex,
    where_end: Regex,
    where_mid: Regex,
    article: Regex,
    not_a_thing: Regex,
    antecedent: Regex,
    clause_end: Regex,
    split: Regex,
    trailing_and: Regex,
}

const PLACE: &str = r"(?:live\s+)?(?:video\s+stream|video\s+feed|video|stream|screen|camera|webcam|picture|frame|window|display|feed|image)";
const VERB: &str = r"(track|tracking|follow|following|keep\s+(?:an?\s+)?(?:eye|track)\s+o[nf]|lock\s+on(?:\s*to)?)\b[\s,:]*";

fn rules() -> &'static Rules {
    static RULES: OnceLock<Rules> = OnceLock::new();
    RULES.get_or_init(|| {
        let re = |p: &str| Regex::new(&format!("(?i){p}")).expect("a tracking pattern");
        const POLITE: &str = r"^(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?|please\s+|ok(?:ay)?\s+|now\s+|just\s+|let's\s+)*";
        Rules {
            // "enroll new instrument", "enroll a new tool called Metzenbaum scissors",
            // "register the DeBakey forceps" (Whisper: "enrol", "in roll").
            enroll: re(&format!(
                r"{POLITE}(?:enroll?|in\s*roll|register|teach\s+(?:you\s+)?)\s+(?:a\s+|an\s+|the\s+)?(?:new\s+)?(?:(?:surgical\s+)?(?:instrument|tool)(?:\s+(?:called|named)\s+(?P<called>.+?))?|(?P<name>.+?))[\s.!]*$"
            )),
            // "correct number 3 to Metzenbaum", "relabel 3 as metz", "number three is a Kocher"
            // (without the verb an article is needed: "number one is fine" is not one).
            correct: re(&format!(
                r"{POLITE}(?:(?:correct|relabel|label|mark|call)\s+(?:box\s+|number\s+|#\s*)?(?P<n1>#?\w+)\s+(?:as|to|is)\s+(?:a\s+|an\s+|the\s+|actually\s+(?:a\s+|an\s+|the\s+)?)?|(?:(?:box|number)\s+#?\s*|#\s*)(?P<n2>\w+)\s+is\s+(?:actually\s+)?(?:a|an|the)\s+)(?P<what>.+?)[\s.!]*$"
            )),
            snapshot: re(&format!(
                r"{POLITE}(?:count\s+(?:the\s+)?(?:tray|instruments|kit)|(?:tray|instrument)\s+count|take\s+(?:a\s+)?(?:count|snapshot)|count\s+snapshot)(?:\s+please|\s+now)?[\s.!]*$"
            )),
            // "Lock pre-op count", "lock the pre-operative count", "take the opening
            // count" (Whisper: "pre op", "preop", "pre-op").
            pre_count: re(&format!(
                r"{POLITE}(?:lock|take|start|do|run|record)\s+(?:in\s+)?(?:the\s+|a\s+)?(?:pre[\s-]?op(?:erative)?|opening|initial|baseline)\s+(?:tray\s+)?count(?:\s+please|\s+now)?[\s.!]*$"
            )),
            // "Verify post-op count", "check the closing count", "do the final count".
            post_count: re(&format!(
                r"{POLITE}(?:verify|check|take|do|run|start|reconcile)\s+(?:the\s+|a\s+)?(?:post[\s-]?op(?:erative)?|closing|final)\s+(?:tray\s+)?count(?:\s+please|\s+now)?[\s.!]*$"
            )),
            recount: re(&format!(
                r"{POLITE}(?:re-?count|count\s+(?:it\s+|them\s+|the\s+tray\s+)?again|re-?do\s+(?:the\s+)?count)(?:\s+(?:the\s+)?(?:tray|instruments))?(?:\s+please|\s+now)?[\s.!]*$"
            )),
            // "Confirm number 3", "fix number 3", "accept box 4": the amber box is what its tag guesses.
            fix: re(&format!(r"{POLITE}(?:confirm|accept|fix)\s+(?:box\s+|number\s+|#\s*)(?P<n>#?\w+)(?:\s+please)?[\s.!]*$")),
            // "Where is the Kocher?" (Whisper: "whereas the"), "locate the metz".
            locate: re(&format!(
                r"{POLITE}(?:where(?:'s|\s+is|\s+are|as)\s+(?:the\s+|my\s+|our\s+)?(?P<w1>.+?)|locate\s+(?:the\s+)?(?P<w2>.+?))(?:\s+(?:gone|now))?[\s.!?]*$"
            )),
            // The whole request, so "show all my windows" still goes to Freefall.
            clear_focus: re(concat!(
                r"^(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?|please\s+|ok(?:ay)?\s+|now\s+|just\s+)*",
                r"(?:(?:clear|remove|drop|cancel|reset)\s+(?:the\s+|that\s+|this\s+)?focus",
                r"|show\s+(?:me\s+)?(?:it\s+)?all|show\s+everything",
                r"|reset\s+(?:the\s+)?(?:view|screen|display))",
                r"(?:\s+please|\s+now)?$"
            )),
            stop: re(concat!(
                r"^(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?|please\s+|just\s+)*",
                r"(?:stop|end|cancel|quit|no\s+more)\s+(?:the\s+)?(?:track(?:ing|er)?|follow(?:ing)?)\b",
                r"|^(?:un-?track|stop\s+it)\b"
            )),
            at_start: re(&format!(
                r"^(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?|please\s+|just\s+|now\s+|start\s+)*{VERB}"
            )),
            verb: re(&format!(r"\b{VERB}")),
            pronoun: re(r"^(?:it|them|that)\b"),
            not_follow: re(r"^(?:up|along|through|suit)\b"),
            // Where the thing is, said after its name: not part of the name.
            where_end: re(&format!(
                r"\s+(?:(?:that\s+is\s+|which\s+is\s+|that's\s+)?(?:in|on|from|inside|within|at)\s+(?:the|my|this|that)\s+{PLACE}\b.*|(?:for\s+me|please|right\s+now|now|really\s+fast|quickly|fast))\s*$"
            )),
            // "a blue pen and the video stream" is a misheard "in the video stream".
            where_mid: re(&format!(r"\s+(?:in|on|from|inside|within|at|and)\s+(?:the|my|this|that)\s+{PLACE}\b")),
            article: re(r"^(?:the|a|an|my|this|that|these|those|some|all\s+the|all|every|any)\s+"),
            not_a_thing: re(&format!(
                r"^(?:it|them|that|this|objects?|things?|{PLACE}|(?:draw|show|put|mark|box|highlight|outline|tell|make|give|keep|let|display|add|use|do|be|please)\b.*)$"
            )),
            // What "it" is, said earlier: "if there's a blue pen ...".
            antecedent: re(
                r"\b(?:there(?:'s|\s+is|\s+are)|(?:you\s+)?(?:can\s+)?see|find|spot|look\s+for|locate|around|on)\s+(.+)$",
            ),
            clause_end: re(
                r"\s*(?:,|\b(?:then|track|tracking|follow|draw|start|begin|show|put|mark|box|highlight|outline|keep|please|if\s+so)\b).*$",
            ),
            split: re(r"\s*(?:,|\band\b|\bplus\b|&)\s*"),
            trailing_and: re(r"\s+and\s*$"),
        }
    })
}

const MARKS: &[char] = &[' ', '.', ',', '!', '?'];

/// More words than this name nothing to look for: a sentence was misread.
/// An enrolled instrument's name may be longer ("drill bit 2.5 mm quick coupling").
const MOST_WORDS: usize = 4;

fn is_name(name: &str, registry: &Registry) -> bool {
    let n = name.split_whitespace().count();
    n <= MOST_WORDS || (n <= 10 && registry.resolve(name).is_some())
}

/// The things named in a phrase: "the red pen, my phone and a book".
fn names_in(rest: &str, registry: &Registry) -> Vec<String> {
    let r = rules();
    let mut rest = r.where_mid.replace_all(rest, "").trim_matches(MARKS).to_string();
    // "…on the screen, please" can stack: peel from the end until stable.
    loop {
        let peeled = r.where_end.replace(&rest, "").trim_matches(MARKS).to_string();
        if peeled == rest {
            break;
        }
        rest = peeled;
    }
    let mut names: Vec<String> = Vec::new();
    for part in r.split.split(&rest) {
        let mut name = part.trim_matches(MARKS).to_string();
        loop {
            let stripped = r.article.replace(&name, "").to_string();
            if stripped == name {
                break;
            }
            name = stripped;
        }
        let name = name.to_lowercase();
        // "... and draw a box around it" names nothing to look for.
        if name.is_empty() || r.not_a_thing.is_match(&name) || !is_name(&name, registry) {
            continue;
        }
        if !names.contains(&name) {
            names.push(name);
        }
    }
    names.truncate(8);
    names
}

/// The verb in `s`, used as a verb: (where it starts, where what follows it starts).
fn verb_at(s: &str) -> Option<(usize, usize)> {
    let r = rules();
    let follows = |verb: &str| verb.to_lowercase().starts_with("follow");
    if let Some(m) = r.at_start.captures(s) {
        let (verb, rest) = (m.get(1)?, &s[m.get(0)?.end()..]);
        if !(follows(verb.as_str()) && r.not_follow.is_match(rest)) {
            return Some((verb.start(), m.get(0)?.end()));
        }
    }
    // Anywhere in the sentence ("if there's a pen, track it"), but not the
    // noun ("the race track"), and "follow" only with it / them / that.
    for m in r.verb.captures_iter(s) {
        let (whole, verb) = (m.get(0)?, m.get(1)?);
        let before = s[..whole.start()].to_lowercase();
        let noun = ["the ", "a ", "race ", "sound ", "this ", "that "].iter().any(|w| before.ends_with(w));
        let rest = &s[whole.end()..];
        if noun || (follows(verb.as_str()) && !r.pronoun.is_match(rest)) {
            continue;
        }
        return Some((whole.start(), whole.end()));
    }
    None
}

/// A spoken tracking request. None when `text` is not about tracking, or
/// names nothing to track.
#[cfg(test)]
pub fn parse(text: &str) -> Option<Request> {
    parse_with(text, &Registry::default())
}

/// The same, with the enrolled instruments' names known.
pub fn parse_with(text: &str, registry: &Registry) -> Option<Request> {
    let trimmed = text.trim().trim_matches(['.', '!', '?']);
    let s = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
    if s.is_empty() {
        return None;
    }
    let r = rules();
    if r.clear_focus.is_match(&s) {
        return Some(Request::ClearFocus);
    }
    if r.snapshot.is_match(&s) {
        return Some(Request::Snapshot);
    }
    if r.pre_count.is_match(&s) {
        return Some(Request::Count(Phase::Pre));
    }
    if r.post_count.is_match(&s) {
        return Some(Request::Count(Phase::Post));
    }
    if r.recount.is_match(&s) {
        return Some(Request::Count(Phase::Recount));
    }
    if let Some(n) = r.fix.captures(&s).and_then(|m| number(m.name("n")?.as_str())) {
        return Some(Request::Fix(n));
    }
    if let Some(m) = r.locate.captures(&s) {
        let what = m.name("w1").or(m.name("w2")).map(|w| w.as_str().trim().trim_matches(MARKS).to_string()).unwrap_or_default();
        if !what.is_empty() && is_name(&what, registry) {
            return Some(Request::Locate(what));
        }
    }
    if let Some(m) = r.correct.captures(&s) {
        let n = m.name("n1").or(m.name("n2")).and_then(|n| number(n.as_str()));
        let what = m.name("what").map(|w| w.as_str().trim().to_string()).unwrap_or_default();
        if let (Some(n), false) = (n, what.is_empty()) {
            return Some(Request::Correct(n, what));
        }
    }
    if let Some(m) = r.enroll.captures(&s) {
        let name = m.name("called").or(m.name("name")).map(|n| n.as_str().trim().trim_matches(MARKS).to_string());
        return Some(Request::Enroll(name.filter(|n| !n.is_empty())));
    }
    if r.stop.is_match(&s) {
        return Some(Request::Stop);
    }
    let (_, rest_at) = verb_at(&s)?;
    let mut names = names_in(&s[rest_at..], registry);
    if names.is_empty() {
        // "track it": what it is was said before the verb.
        if let Some(before) = r.antecedent.captures(&s[..rest_at]) {
            let clause = r.clause_end.replace(&before[1], "").to_string();
            names = names_in(&r.trailing_and.replace(&clause, ""), registry);
        }
    }
    (!names.is_empty()).then_some(Request::Track(names))
}

/// One message to the daemon and its answer; None when no daemon listens.
/// One that listens but gives no answer (in time) is an error, not None: the
/// message may have been acted on, so it must not be sent again.
pub fn ask(message: &Value, timeout: Duration) -> Option<Value> {
    let line = message.to_string() + "\n";
    let mut reply = String::new();
    #[cfg(unix)]
    {
        let runtime = std::env::var_os("XDG_RUNTIME_DIR")?;
        let path = std::path::Path::new(&runtime).join("sankalpa-tracker.sock");
        let mut stream = std::os::unix::net::UnixStream::connect(path).ok()?;
        stream.set_read_timeout(Some(timeout)).ok()?;
        stream.write_all(line.as_bytes()).ok()?;
        let _ = BufReader::new(stream).read_line(&mut reply);
    }
    #[cfg(not(unix))]
    {
        let addr = std::net::SocketAddr::from(([127, 0, 0, 1], WINDOWS_PORT));
        let mut stream = std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(500)).ok()?;
        stream.set_read_timeout(Some(timeout)).ok()?;
        stream.write_all(line.as_bytes()).ok()?;
        let _ = BufReader::new(stream).read_line(&mut reply);
    }
    Some(serde_json::from_str(&reply).unwrap_or_else(|_| json!({"ok": false, "error": "the tracker gave no answer; see state/tracker.log"})))
}

/// Start the daemon and wait until it answers.
pub fn start_daemon() -> Result<(), String> {
    let python = paths::tracker_python();
    if !python.is_file() {
        return Err(format!("the tracker is not installed: {} is missing (see README)", python.display()));
    }
    let log = paths::open_log("tracker.log").map_err(|err| format!("state/tracker.log: {err}"))?;
    let mut cmd = Command::new(python);
    cmd.arg("-u").arg(paths::tracker_script()).arg("--daemon").stdin(Stdio::null());
    // The daemon shows its boxes with `sankalpa overlay`: this program.
    cmd.env("SANKALPA_BIN", paths::this_program());
    cmd.stdout(log.try_clone().map_err(|e| e.to_string())?).stderr(log);
    crate::proc::detach(&mut cmd);
    cmd.spawn().map_err(|err| format!("the tracker daemon did not start: {err}"))?;
    for _ in 0..300 {
        if ask(&json!({"cmd": "warm"}), Duration::from_secs(2)).is_some() {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    Err("the tracker daemon did not start; see state/tracker.log".into())
}

/// Whether a camera is being tracked now, its picture in a window on the screen.
pub fn camera_on() -> bool {
    ask(&json!({"cmd": "status"}), Duration::from_secs(3)).is_some_and(|s| s["camera"].as_bool() == Some(true))
}

/// The answer to `message` when no daemon runs. Stopping what does not run is
/// done; correcting, counting or finding something did not happen, and must
/// not be reported as if it had.
fn not_running(message: &Value) -> Value {
    match message["cmd"].as_str() {
        Some("correct" | "snapshot" | "locate" | "count_confirm") => {
            json!({"ok": false, "running": false, "error": "nothing is being tracked: the tracker is not running"})
        }
        _ => json!({"ok": true, "running": false}),
    }
}

/// Send `message`, starting the daemon first when `start` and none listens.
pub fn send(message: &Value, start: bool) -> Value {
    let long = Duration::from_secs(200);
    if let Some(reply) = ask(message, long) {
        return reply;
    }
    if !start {
        return not_running(message);
    }
    match start_daemon() {
        Ok(()) => ask(message, long).unwrap_or_else(|| json!({"ok": false, "error": "the tracker daemon gave no answer"})),
        Err(error) => json!({"ok": false, "error": error}),
    }
}

/// The track message for `sankalpa track [--source SRC] NAME...`: SRC is a
/// camera (/dev/video0), a stream URL or a video file, or "screen".
pub fn track_message(args: &[String], registry: &Registry) -> Value {
    let mut names = Vec::new();
    let (mut source, mut kit) = (None, None);
    let mut i = 0;
    while i < args.len() {
        match (args[i].as_str(), args.get(i + 1)) {
            ("--source", Some(v)) => source = Some(v.clone()),
            ("--kit", Some(v)) => kit = Some(v.clone()),
            _ => {
                names.push(args[i].clone());
                i += 1;
                continue;
            }
        }
        i += 2;
    }
    let mut message = Request::Track(names).message_with(registry);
    if let Some(source) = source {
        message["source"] = json!(source);
    }
    if let Some(kit) = kit {
        message["kit"] = json!(kit);
    }
    message
}

const USAGE: &str = "usage: sankalpa track [--source SRC] [--kit KIT] NAME... | --stop | --clear-focus | --snapshot
                      | --correct N INSTRUMENT | --reload | --status | --warm | --quit | --parse TEXT
  SRC: /dev/video0, a camera number, an rtsp:// URL or a video file (camera mode: nothing leaves the computer), or screen
  NAME: anything to look for, or an enrolled instrument by its name or a spoken alias; \"instruments\": the whole kit";

/// `sankalpa track [--source SRC] NAME... | --stop | --clear-focus | --status | --warm | --quit | --parse TEXT`.
pub fn main(args: &[String]) -> i32 {
    let reply = match args.first().map(String::as_str) {
        None | Some("-h" | "--help") => {
            println!("{USAGE}");
            return if args.is_empty() { 2 } else { 0 };
        }
        Some("--parse") => {
            println!("{:?}", parse_with(&args[1..].join(" "), &Registry::load()));
            return 0;
        }
        Some("--stop") => send(&json!({"cmd": "stop"}), false),
        Some("--clear-focus") => send(&json!({"cmd": "clear_focus"}), false),
        Some("--snapshot") => send(&json!({"cmd": "snapshot"}), false),
        Some("--reload") => send(&json!({"cmd": "reload"}), false),
        Some("--correct") => {
            let n = args.get(1).and_then(|n| number(n));
            let what = args.get(2..).map(|w| w.join(" ")).unwrap_or_default();
            let (Some(n), false) = (n, what.trim().is_empty()) else {
                eprintln!("{USAGE}");
                return 2;
            };
            send(&Request::Correct(n, what).message_with(&Registry::load()), false)
        }
        Some("--status") => send(&json!({"cmd": "status"}), false),
        Some("--quit") => send(&json!({"cmd": "quit"}), false),
        Some("--warm") => send(&json!({"cmd": "warm"}), true),
        Some(_) => {
            let message = track_message(args, &Registry::load());
            let none = |key: &str| message[key].as_array().is_none_or(Vec::is_empty);
            if none("names") && none("instruments") && message.get("kit").is_none() {
                eprintln!("{USAGE}");
                return 2;
            }
            send(&message, true)
        }
    };
    println!("{reply}");
    if reply["ok"].as_bool() == Some(true) {
        0
    } else {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn track(names: &[&str]) -> Option<Request> {
        Some(Request::Track(names.iter().map(|n| n.to_string()).collect()))
    }

    #[test]
    fn nothing_is_said_to_be_done_without_a_daemon() {
        for request in [Request::Fix(3), Request::Correct(3, "metz".into()), Request::Snapshot, Request::Locate("metz".into())] {
            let reply = not_running(&request.message());
            assert!(reply["ok"] == false && reply["error"].is_string(), "{request:?}: {reply}");
        }
        assert_eq!(not_running(&Request::Stop.message())["ok"], true);
        assert_eq!(not_running(&json!({"cmd": "status"}))["ok"], true);
    }

    #[test]
    fn requests() {
        let cases = [
            ("track the pen", track(&["pen"])),
            ("Can you track the pen in the video stream on the screen?", track(&["pen"])),
            ("follow my hand and the coffee mug", track(&["hand", "coffee mug"])),
            ("track the red pen, the phone and a book really fast", track(&["red pen", "phone", "book"])),
            ("Track the pen and the video stream and draw a bounding box around it.", track(&["pen"])),
            ("If there's a blue pen in the video stream, track it.", track(&["blue pen"])),
            (
                "If there's a blue pen and the video stream draw a bounding box around it and start tracking it.",
                track(&["blue pen"]),
            ),
            ("Do you see the cup? If so follow it", track(&["cup"])),
            ("draw a box around the pen and keep tracking it", track(&["pen"])),
            ("find my phone and the mug and track them", track(&["phone", "mug"])),
            ("keep an eye on the cat on the screen please", track(&["cat"])),
            ("draw a bounding box around the pen", None),
            ("what is this track called", None),
            ("follow up on the email", None),
            ("open Firefox and follow the first link", None),
            ("stop tracking", Some(Request::Stop)),
            ("please stop the tracker", Some(Request::Stop)),
            ("open Firefox", None),
            ("track it", None),
            ("what is on the race track", None),
            ("", None),
        ];
        for (text, want) in cases {
            assert_eq!(parse(text), want, "{text}");
        }
    }

    #[test]
    fn hands_free_clear_focus() {
        for said in [
            "clear focus",
            "Clear focus.",
            "remove focus",
            "remove the focus please",
            "show all",
            "Show all!",
            "show me all",
            "show everything",
            "reset view",
            "reset the view",
            "please clear the focus",
            "could you reset the view",
            "okay show all",
        ] {
            assert_eq!(parse(said), Some(Request::ClearFocus), "{said}");
        }
        // Not a whole request to clear the focus: these go on as before.
        for (said, want) in [
            ("show all my windows", None),
            ("show all open tabs in Firefox", None),
            ("reset the view in Blender to the front", None),
            ("focus on the pen", None),
            ("track the pen and show all", track(&["pen"])),
            ("stop tracking", Some(Request::Stop)),
        ] {
            assert_eq!(parse(said), want, "{said}");
        }
    }

    #[test]
    fn requests_become_daemon_messages() {
        assert_eq!(Request::ClearFocus.message(), json!({"cmd": "clear_focus"}));
        assert_eq!(Request::Stop.message(), json!({"cmd": "stop"}));
        assert_eq!(Request::Track(vec!["pen".into()]).message(), json!({"cmd": "track", "names": ["pen"]}));
        // Clearing or stopping never starts a daemon that is not running.
        assert!(!Request::ClearFocus.starts_daemon() && !Request::Stop.starts_daemon());
        assert!(Request::Track(vec![]).starts_daemon());
    }

    fn surgical() -> Registry {
        Registry::parse(
            r#"{"active_kit": "general_laparotomy", "instruments": {
                "metzenbaum_scissors": {"canonical_name": "Metzenbaum scissors", "spoken_aliases": ["metz"]},
                "kocher_clamp": {"canonical_name": "Kocher clamp", "spoken_aliases": ["kocher"]}}}"#,
        )
    }

    #[test]
    fn long_instrument_names_are_heard_whole() {
        let r = Registry::parse(
            r#"{"instruments": {"d": {"canonical_name": "Drill bit 2.5 mm, quick coupling"}, "t": {"canonical_name": "Trocar with loop handle"}}}"#,
        );
        let ids = |text: &str| parse_with(text, &r).map(|q| q.message_with(&r));
        assert_eq!(ids("track the drill bit 2.5 mm quick coupling").unwrap()["instruments"], json!(["d"]));
        assert_eq!(ids("track the drill bit 2.5 mm, quick coupling").unwrap()["instruments"], json!(["d"]));
        assert_eq!(ids("track the 2.5mm drill bit and the trocar").unwrap()["instruments"], json!(["d", "t"]));
        assert_eq!(ids("where is the drill bit two point five millimetres").unwrap()["instrument"], "d");
        assert_eq!(ids("whereas the trocar with loop handle").unwrap()["instrument"], "t");
        // As long, and no instrument: a misread sentence still names nothing.
        assert_eq!(ids("track the thing I told you about yesterday"), None);
    }

    #[test]
    fn spoken_instruments_go_as_their_ids() {
        let r = surgical();
        assert_eq!(
            parse("track the metsenbaum and the pen").unwrap().message_with(&r),
            json!({"cmd": "track", "names": ["pen"], "instruments": ["metzenbaum_scissors"]})
        );
        assert_eq!(
            parse("track the kosher").unwrap().message_with(&r),
            json!({"cmd": "track", "names": [], "instruments": ["kocher_clamp"]})
        );
        assert_eq!(parse("track the instruments").unwrap().message_with(&r)["instruments"], json!(["*"]));
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert_eq!(
            track_message(&s(&["--kit", "general_laparotomy", "metz"]), &r),
            json!({"cmd": "track", "names": [], "instruments": ["metzenbaum_scissors"], "kit": "general_laparotomy"})
        );
    }

    #[test]
    fn enrolment_corrections_and_counts_by_voice() {
        for (said, want) in [
            ("enroll new instrument", Request::Enroll(None)),
            ("Enrol a new instrument.", Request::Enroll(None)),
            ("in roll new instrument", Request::Enroll(None)),
            ("please enroll a new tool called Metzenbaum scissors", Request::Enroll(Some("Metzenbaum scissors".into()))),
            ("enroll new surgical instrument named DeBakey forceps", Request::Enroll(Some("DeBakey forceps".into()))),
            ("register the Kocher clamp", Request::Enroll(Some("Kocher clamp".into()))),
            ("correct number 3 to Metzenbaum", Request::Correct(3, "Metzenbaum".into())),
            ("relabel three as the metz", Request::Correct(3, "metz".into())),
            ("number 12 is actually a Kocher", Request::Correct(12, "Kocher".into())),
            ("box #4 is the DeBakey", Request::Correct(4, "DeBakey".into())),
            ("count the tray", Request::Snapshot),
            ("tray count please", Request::Snapshot),
            ("take a snapshot", Request::Snapshot),
        ] {
            assert_eq!(parse(said), Some(want), "{said}");
        }
        for said in ["correct the spelling in this email", "number one is fine", "count to ten", "registered mail"] {
            assert!(!matches!(parse(said), Some(Request::Correct(..) | Request::Snapshot | Request::Enroll(_))), "{said}");
        }
        let r = surgical();
        assert_eq!(
            Request::Correct(3, "metsenbaum".into()).message_with(&r),
            json!({"cmd": "correct", "track_id": 3, "instrument": "metzenbaum_scissors"})
        );
        assert_eq!(Request::Enroll(None).message(), json!({"cmd": "enroll", "name": null}));
        assert!(Request::Enroll(None).starts_daemon() && !Request::Snapshot.starts_daemon());
    }

    #[test]
    fn tray_counts_by_voice() {
        for (said, want) in [
            ("lock pre-op count", Request::Count(Phase::Pre)),
            ("Lock pre op count.", Request::Count(Phase::Pre)),
            ("lock the preop count please", Request::Count(Phase::Pre)),
            ("take the pre-operative count", Request::Count(Phase::Pre)),
            ("please lock the opening count", Request::Count(Phase::Pre)),
            ("verify post-op count", Request::Count(Phase::Post)),
            ("Verify post op count!", Request::Count(Phase::Post)),
            ("check the closing count", Request::Count(Phase::Post)),
            ("do the final tray count now", Request::Count(Phase::Post)),
            ("recount", Request::Count(Phase::Recount)),
            ("Re-count.", Request::Count(Phase::Recount)),
            ("count the tray again", Request::Count(Phase::Recount)),
            ("recount the instruments please", Request::Count(Phase::Recount)),
            ("confirm number 3", Request::Fix(3)),
            ("accept box four", Request::Fix(4)),
            ("fix number 3", Request::Fix(3)),
            ("where is the Kocher?", Request::Locate("Kocher".into())),
            ("where's the metz", Request::Locate("metz".into())),
            ("locate the DeBakey forceps", Request::Locate("DeBakey forceps".into())),
            // Unchanged: the plain snapshot, and a correction.
            ("count the tray", Request::Snapshot),
            ("correct number 3 to Kocher", Request::Correct(3, "Kocher".into())),
        ] {
            assert_eq!(parse(said), Some(want), "{said}");
        }
        for said in ["lock the screen", "verify my email", "count to ten", "confirm the meeting", "post a count on slack"] {
            assert!(!matches!(parse(said), Some(Request::Count(_) | Request::Fix(_))), "{said}");
        }
        let r = surgical();
        assert_eq!(Request::Count(Phase::Pre).message(), json!({"cmd": "count", "phase": "pre"}));
        assert_eq!(Request::Count(Phase::Recount).message(), json!({"cmd": "count", "phase": "recount"}));
        assert_eq!(Request::Fix(3).message(), json!({"cmd": "correct", "track_id": 3, "accept_guess": true}));
        assert_eq!(parse("where is the kosher").unwrap().message_with(&r), json!({"cmd": "locate", "instrument": "kocher_clamp"}));
        assert!(Request::Count(Phase::Post).starts_daemon() && !Request::Fix(1).starts_daemon());
        assert!(!Request::Locate("x".into()).starts_daemon());
    }

    #[test]
    fn a_camera_source_goes_with_the_request() {
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert_eq!(
            track_message(&s(&["--source", "/dev/video0", "scalpel", "forceps"]), &Registry::default()),
            json!({"cmd": "track", "names": ["scalpel", "forceps"], "source": "/dev/video0"})
        );
        assert_eq!(track_message(&s(&["pen"]), &Registry::default()), json!({"cmd": "track", "names": ["pen"]}));
        assert_eq!(track_message(&s(&["--source", "rtsp://cam/1"]), &Registry::default()), json!({"cmd": "track", "names": [], "source": "rtsp://cam/1"}));
    }
}
