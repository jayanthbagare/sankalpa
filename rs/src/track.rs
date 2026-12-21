//! "Track the pen" / "stop tracking": understanding the request, and
//! talking to the tracker daemon (src/tracker.py: the detector and the
//! visual tracker, the part of Sankalpa that stays in Python).

use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::Duration;

use regex::Regex;
use serde_json::{json, Value};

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
}

impl Request {
    /// The message for the tracker daemon.
    pub fn message(&self) -> Value {
        match self {
            Request::Stop => json!({"cmd": "stop"}),
            Request::ClearFocus => json!({"cmd": "clear_focus"}),
            Request::Track(names) => json!({"cmd": "track", "names": names}),
        }
    }

    /// Whether the daemon is worth starting for it: stopping or clearing
    /// what is not running needs nothing.
    pub fn starts_daemon(&self) -> bool {
        matches!(self, Request::Track(_))
    }
}

struct Rules {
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
const VERB: &str = r"(track|tracking|follow|following|keep\s+(?:an?\s+)?(?:eye|track)\s+o[nf]|lock\s+on(?:to)?)\b[\s,:]*";

fn rules() -> &'static Rules {
    static RULES: OnceLock<Rules> = OnceLock::new();
    RULES.get_or_init(|| {
        let re = |p: &str| Regex::new(&format!("(?i){p}")).expect("a tracking pattern");
        Rules {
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

/// The things named in a phrase: "the red pen, my phone and a book".
fn names_in(rest: &str) -> Vec<String> {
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
        if name.is_empty() || r.not_a_thing.is_match(&name) || name.split_whitespace().count() > 4 {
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
pub fn parse(text: &str) -> Option<Request> {
    let trimmed = text.trim().trim_matches(['.', '!', '?']);
    let s = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
    if s.is_empty() {
        return None;
    }
    let r = rules();
    if r.clear_focus.is_match(&s) {
        return Some(Request::ClearFocus);
    }
    if r.stop.is_match(&s) {
        return Some(Request::Stop);
    }
    let (_, rest_at) = verb_at(&s)?;
    let mut names = names_in(&s[rest_at..]);
    if names.is_empty() {
        // "track it": what it is was said before the verb.
        if let Some(before) = r.antecedent.captures(&s[..rest_at]) {
            let clause = r.clause_end.replace(&before[1], "").to_string();
            names = names_in(&r.trailing_and.replace(&clause, ""));
        }
    }
    (!names.is_empty()).then_some(Request::Track(names))
}

/// One message to the daemon and its answer; None when no daemon listens.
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
        BufReader::new(stream).read_line(&mut reply).ok()?;
    }
    #[cfg(not(unix))]
    {
        let addr = std::net::SocketAddr::from(([127, 0, 0, 1], WINDOWS_PORT));
        let mut stream = std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(500)).ok()?;
        stream.set_read_timeout(Some(timeout)).ok()?;
        stream.write_all(line.as_bytes()).ok()?;
        BufReader::new(stream).read_line(&mut reply).ok()?;
    }
    serde_json::from_str(&reply).ok()
}

/// Start the daemon and wait until it answers.
pub fn start_daemon() -> Result<(), String> {
    let python = paths::tracker_python();
    if !python.is_file() {
        return Err(format!("the tracker is not installed: {} is missing (see README)", python.display()));
    }
    let dir = paths::state_dir();
    let _ = std::fs::create_dir_all(&dir);
    let log = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("tracker.log"));
    let log = log.map_err(|err| format!("state/tracker.log: {err}"))?;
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

/// Send `message`, starting the daemon first when `start` and none listens.
pub fn send(message: &Value, start: bool) -> Value {
    let long = Duration::from_secs(200);
    if let Some(reply) = ask(message, long) {
        return reply;
    }
    if !start {
        return json!({"ok": true, "running": false});
    }
    match start_daemon() {
        Ok(()) => ask(message, long).unwrap_or_else(|| json!({"ok": false, "error": "the tracker daemon gave no answer"})),
        Err(error) => json!({"ok": false, "error": error}),
    }
}

/// The track message for `sankalpa track [--source SRC] NAME...`: SRC is a
/// camera (/dev/video0), a stream URL or a video file, or "screen".
pub fn track_message(args: &[String]) -> Value {
    let mut names = Vec::new();
    let mut source = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--source" && i + 1 < args.len() {
            source = Some(args[i + 1].clone());
            i += 2;
            continue;
        }
        names.push(args[i].clone());
        i += 1;
    }
    let mut message = json!({"cmd": "track", "names": names});
    if let Some(source) = source {
        message["source"] = json!(source);
    }
    message
}

const USAGE: &str = "usage: sankalpa track [--source SRC] NAME... | --stop | --clear-focus | --status | --warm | --quit | --parse TEXT
  SRC: /dev/video0, a camera number, an rtsp:// URL or a video file (camera mode: nothing leaves the computer), or screen";

/// `sankalpa track [--source SRC] NAME... | --stop | --clear-focus | --status | --warm | --quit | --parse TEXT`.
pub fn main(args: &[String]) -> i32 {
    let reply = match args.first().map(String::as_str) {
        None | Some("-h" | "--help") => {
            println!("{USAGE}");
            return if args.is_empty() { 2 } else { 0 };
        }
        Some("--parse") => {
            println!("{:?}", parse(&args[1..].join(" ")));
            return 0;
        }
        Some("--stop") => send(&Request::Stop.message(), false),
        Some("--clear-focus") => send(&Request::ClearFocus.message(), false),
        Some("--status") => send(&json!({"cmd": "status"}), false),
        Some("--quit") => send(&json!({"cmd": "quit"}), false),
        Some("--warm") => send(&json!({"cmd": "warm"}), true),
        Some(_) => {
            let message = track_message(args);
            if message["names"].as_array().is_none_or(Vec::is_empty) {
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

    #[test]
    fn a_camera_source_goes_with_the_request() {
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert_eq!(
            track_message(&s(&["--source", "/dev/video0", "scalpel", "forceps"])),
            json!({"cmd": "track", "names": ["scalpel", "forceps"], "source": "/dev/video0"})
        );
        assert_eq!(track_message(&s(&["pen"])), json!({"cmd": "track", "names": ["pen"]}));
        assert_eq!(track_message(&s(&["--source", "rtsp://cam/1"])), json!({"cmd": "track", "names": [], "source": "rtsp://cam/1"}));
    }
}
