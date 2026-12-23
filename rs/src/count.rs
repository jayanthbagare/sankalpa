//! `sankalpa count`: the pre-operative and post-operative tray counts.
//!
//! An assistive count verification aid used alongside the mandatory manual
//! count, never instead of it. The tracker daemon takes each count (only with
//! the tray clear of hands, verified tool by tool, piles flagged) and keeps
//! the session in state/counts/<session_id>.json (src/counts.py); this asks a
//! person to confirm it with `sankalpa confirm` before anything is locked or
//! reconciled, and reads the sessions back for `--show` and `--list`.

use std::collections::BTreeMap;
use std::process::{Command, Stdio};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::config::Config;
use crate::{paths, sound, track};

pub const ASSIST: &str = "Assistive count verification aid only: it does not replace the mandatory manual count. \
                          If it disagrees with the manual count, the manual count and your discrepancy procedure win.";

pub const USAGE: &str = "usage: sankalpa count --phase pre|post [--session ID] [--kit KIT] [--source SRC]
                      [--manual N] [--initials AB/CD] [--note TEXT] [--override-overlap] [--no-confirm]
       sankalpa count --recount [--session ID] [--manual N]
       sankalpa count --fix N [INSTRUMENT]      name an amber item (no name: its best guess)
       sankalpa count --show [ID] | --list
  An assistive cross-check beside the mandatory manual count, never instead of it.
  --manual N: your own count of the tray's instruments, made before this one; a difference blocks the lock.
  The pre-op count is also compared with the kit's expected counts; a difference needs a recount or a --note.
  Hands out of the tray first. Nothing is locked or reconciled until you confirm it.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Pre,
    Post,
    /// The same phase again, for the current session.
    Recount,
}

impl Phase {
    pub fn parse(word: &str) -> Option<Phase> {
        match word.trim().to_lowercase().as_str() {
            "pre" | "pre-op" | "preop" => Some(Phase::Pre),
            "post" | "post-op" | "postop" => Some(Phase::Post),
            "recount" => Some(Phase::Recount),
            _ => None,
        }
    }

    pub fn word(self) -> &'static str {
        match self {
            Phase::Pre => "pre",
            Phase::Post => "post",
            Phase::Recount => "recount",
        }
    }
}

/// Who signs a count off (`count_signoff` in config/listener.toml).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignOff {
    /// Initials may be typed.
    Optional,
    /// One person's initials are needed.
    Single,
    /// Two people's initials are needed ("AB/CD").
    Dual,
}

impl SignOff {
    pub fn parse(word: &str) -> Option<SignOff> {
        match word.trim().to_lowercase().as_str() {
            "" | "optional" | "none" => Some(SignOff::Optional),
            "single" | "one" => Some(SignOff::Single),
            "dual" | "two" | "double" => Some(SignOff::Dual),
            _ => None,
        }
    }

    pub fn word(self) -> &'static str {
        match self {
            SignOff::Optional => "optional",
            SignOff::Single => "single",
            SignOff::Dual => "dual",
        }
    }
}

/// Typed initials, tidied ("ab / cd" -> "AB/CD"), or why they will not do.
pub fn parse_initials(text: &str, rule: SignOff) -> Result<String, String> {
    let groups: Vec<String> = text
        .split(|c: char| c == '/' || c == ',' || c == '&' || c == '+' || c.is_whitespace())
        .map(|g| g.trim_matches('.').replace('.', ""))
        .filter(|g| !g.is_empty() && !g.eq_ignore_ascii_case("and"))
        .map(|g| g.to_uppercase())
        .collect();
    if let Some(bad) = groups.iter().find(|g| !(1..=4).contains(&g.chars().count()) || !g.chars().all(char::is_alphabetic)) {
        return Err(format!("{bad:?} is not initials (1-4 letters each)"));
    }
    match rule {
        SignOff::Single if groups.is_empty() => Err("initials are needed".into()),
        SignOff::Dual if groups.len() < 2 => Err("two people's initials are needed, e.g. AB/CD".into()),
        SignOff::Dual if groups.iter().all(|g| *g == groups[0]) => Err("the two initials must be two different people".into()),
        _ if groups.len() > 3 => Err("at most three people's initials".into()),
        _ => Ok(groups.join("/")),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CountArgs {
    pub phase: Phase,
    pub session: Option<String>,
    pub kit: Option<String>,
    pub source: Option<String>,
    pub initials: Option<String>,
    pub note: Option<String>,
    /// The staff's own count of the instruments on the tray.
    pub manual: Option<u32>,
    pub override_overlap: bool,
    /// Ask a person to confirm afterwards (`--no-confirm`: count and show only).
    pub confirm: bool,
    /// Started by voice: results as notifications, not only on the terminal.
    pub voice: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum CountCommand {
    Count(CountArgs),
    /// Name the amber item #N (None: confirm the best guess its tag shows).
    Fix(u32, Option<String>),
    Show(Option<String>),
    List,
}

pub fn parse(args: &[String]) -> Result<CountCommand, String> {
    match args.first().map(String::as_str) {
        Some("--list") => return Ok(CountCommand::List),
        Some("--show") => return Ok(CountCommand::Show(args.get(1).cloned())),
        Some("--fix") => {
            let n = args.get(1).and_then(|n| n.trim_start_matches('#').parse().ok()).ok_or("--fix needs a box number")?;
            let name = args.get(2..).map(|w| w.join(" ")).filter(|w| !w.trim().is_empty());
            return Ok(CountCommand::Fix(n, name));
        }
        _ => {}
    }
    let mut out = CountArgs {
        phase: Phase::Pre,
        session: None,
        kit: None,
        source: None,
        initials: None,
        note: None,
        manual: None,
        override_overlap: false,
        confirm: true,
        voice: false,
    };
    let mut phase = None;
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--recount" => phase = Some(Phase::Recount),
            "--override-overlap" => out.override_overlap = true,
            "--no-confirm" => out.confirm = false,
            "--voice" => out.voice = true,
            _ => {
                let value = args.get(i + 1).ok_or_else(|| format!("{flag} needs a value"))?.trim().to_string();
                match flag {
                    "--phase" => phase = Some(Phase::parse(&value).ok_or(format!("--phase {value}: pre or post"))?),
                    "--session" => out.session = Some(value),
                    "--kit" => out.kit = Some(value),
                    "--source" => out.source = Some(value),
                    "--initials" => out.initials = Some(value),
                    "--manual" => out.manual = Some(value.parse().map_err(|_| format!("--manual {value}: a whole number of instruments"))?),
                    "--note" => out.note = Some(value).filter(|n| !n.is_empty()),
                    other => return Err(format!("unknown option {other}")),
                }
                i += 2;
                continue;
            }
        }
        i += 1;
    }
    out.phase = phase.ok_or("--phase pre|post (or --recount) is needed")?;
    Ok(CountCommand::Count(out))
}

impl CountArgs {
    /// The tracker daemon's `count` message.
    pub fn message(&self) -> Value {
        let mut m = json!({"cmd": "count", "phase": self.phase.word()});
        for (key, value) in [("session", &self.session), ("kit", &self.kit), ("source", &self.source), ("note", &self.note)] {
            if let Some(value) = value {
                m[key] = json!(value);
            }
        }
        if let Some(manual) = self.manual {
            m["manual"] = json!(manual);
        }
        if self.override_overlap {
            m["override_overlap"] = json!(true);
        }
        m
    }
}

/// The daemon's `count_confirm` message: sent only after a person confirmed.
/// `seen` is the checksum of the count they were shown (the count reply's):
/// the daemon refuses when the count is another one by now.
pub fn confirm_message(session: &str, phase: &str, initials: &str, seen: &str, note: Option<&str>, override_overlap: bool) -> Value {
    let mut m = json!({"cmd": "count_confirm", "session": session, "phase": phase, "initials": initials, "seen": seen});
    if let Some(note) = note {
        m["note"] = json!(note);
    }
    if override_overlap {
        m["override_overlap"] = json!(true);
    }
    m
}

// ------------------------------------------------------------------ the session file (src/counts.py)

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Status {
    Open,
    PreLocked,
    Discrepancy,
    Reconciled,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Shape {
    pub area: f64,
    pub solidity: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Item {
    pub track_id: u64,
    pub instrument_id: Option<String>,
    #[serde(default)]
    pub detector_id: Option<String>,
    pub name: String,
    pub status: String,
    #[serde(default)]
    pub best_guess: Option<String>,
    #[serde(default)]
    pub best_guess_name: Option<String>,
    #[serde(default)]
    pub score: Option<f64>,
    #[serde(default)]
    pub margin: Option<f64>,
    #[serde(default)]
    pub reason: String,
    #[serde(rename = "box")]
    pub bbox: Vec<f64>,
    #[serde(default)]
    pub tray_zone: String,
    #[serde(default)]
    pub shape: Option<Shape>,
    #[serde(default)]
    pub overlap: bool,
    #[serde(default)]
    pub overlap_reason: Option<String>,
    #[serde(default)]
    pub thumbnail: Option<String>,
    /// Named by staff during the count: "voice", "tap" or "cli".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corrected: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Capture {
    pub captured_at: String,
    #[serde(default)]
    pub image: Option<String>,
    #[serde(default)]
    pub image_annotated: Option<String>,
    #[serde(default)]
    pub frame: Vec<f64>,
    #[serde(default)]
    pub items: Vec<Item>,
    #[serde(default)]
    pub counts: BTreeMap<String, u32>,
    #[serde(default)]
    pub total: u32,
    #[serde(default)]
    pub unverified: u32,
    #[serde(default)]
    pub overlaps: u32,
    /// The kit list this pre-op count was compared with (null: no number set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected: Option<BTreeMap<String, Option<u32>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_diff: Option<ExpectedDiff>,
    /// The staff's own count, when they gave it.
    #[serde(default)]
    pub manual_total: Option<u32>,
    #[serde(default)]
    pub confirmed_at: Option<String>,
}

/// The pre-op count against the kit's expected counts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpectedDiff {
    pub short: BTreeMap<String, u32>,
    pub over: BTreeMap<String, u32>,
    #[serde(default)]
    pub unset: Vec<String>,
}

impl Capture {
    fn manual_line(&self) -> Option<String> {
        let n = self.manual_total?;
        Some(format!("  manual count {n}: {}", if n == self.total { "agrees" } else { "DISAGREES" }))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Diff {
    pub matched: BTreeMap<String, u32>,
    pub missing: BTreeMap<String, u32>,
    pub extra: BTreeMap<String, u32>,
    pub unverified: u32,
    pub overlaps: u32,
    pub pre_total: u32,
    pub post_total: u32,
    pub balanced: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Attempt {
    pub attempt: u32,
    #[serde(flatten)]
    pub capture: Capture,
    pub diff: Diff,
    #[serde(default)]
    pub resolution_notes: Vec<Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignOffRecord {
    pub phase: String,
    pub confirmed_at: String,
    #[serde(default)]
    pub initials: Option<String>,
    #[serde(default)]
    pub attempt: Option<u32>,
    #[serde(default)]
    pub override_overlap: bool,
    #[serde(default)]
    pub note: Option<String>,
    #[serde(default)]
    pub statement: String,
    /// The checksum of the count that was signed (src/counts.py capture_digest).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture_sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Seen {
    pub timestamp: f64,
    #[serde(default)]
    pub time: String,
    pub tray_zone: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Session {
    pub session_id: String,
    pub kit_name: String,
    pub status: Status,
    pub created_at: String,
    pub updated_at: String,
    #[serde(default)]
    pub note: String,
    #[serde(default)]
    pub pre_op: Option<Capture>,
    #[serde(default)]
    pub post_op_attempts: Vec<Attempt>,
    #[serde(default)]
    pub sign_offs: Vec<SignOffRecord>,
    #[serde(default)]
    pub last_seen: BTreeMap<String, Seen>,
}

impl Session {
    pub fn parse(text: &str) -> Result<Session, String> {
        serde_json::from_str(text).map_err(|e| e.to_string())
    }

    /// The session, said plainly (`sankalpa count --show`).
    pub fn describe(&self) -> String {
        let mut out = vec![
            format!("{} · kit {} · {:?}", self.session_id, self.kit_name, self.status),
            format!("  {ASSIST}"),
        ];
        if let Some(pre) = &self.pre_op {
            let state = if pre.confirmed_at.is_some() { "locked" } else { "not confirmed" };
            out.push(format!("pre-op {} ({state}): {} seen, {} unverified", pre.captured_at, pre.total, pre.unverified));
            out.extend(pre.counts.iter().map(|(id, n)| format!("  {n} × {id}")));
            if let Some(d) = &pre.expected_diff {
                out.extend(d.short.iter().map(|(id, n)| format!("  SHORT of kit list {n} × {id}")));
                out.extend(d.over.iter().map(|(id, n)| format!("  OVER kit list {n} × {id}")));
                out.extend(d.unset.iter().map(|id| format!("  {id}: no expected count, not checked")));
            }
            out.extend(pre.manual_line());
        }
        for a in &self.post_op_attempts {
            let d = &a.diff;
            let head = if d.balanced { "matches pre-op".to_string() } else { "DISCREPANCY".to_string() };
            out.push(format!("post-op scan {} {}: {head} ({} seen / {} at pre-op)", a.attempt, a.capture.captured_at, d.post_total, d.pre_total));
            out.extend(d.missing.iter().map(|(id, n)| format!("  MISSING {n} × {id}")));
            out.extend(d.extra.iter().map(|(id, n)| format!("  EXTRA {n} × {id}")));
            out.extend(a.capture.manual_line());
            if d.unverified > 0 {
                out.push(format!("  {} UNVERIFIED", d.unverified));
            }
            if d.overlaps > 0 {
                out.push(format!("  {} OVERLAPPING", d.overlaps));
            }
            out.extend(a.resolution_notes.iter().map(|n| {
                let by = n["initials"].as_str().filter(|i| !i.is_empty()).map(|i| format!(" ({i})")).unwrap_or_default();
                match n["kind"].as_str() {
                    Some("correction") => format!(
                        "  #{} confirmed as {} by {}{by}",
                        n["track_id"],
                        n["to"].as_str().unwrap_or("?"),
                        n["source"].as_str().unwrap_or("staff")
                    ),
                    _ => format!("  note{by}: {}", n["text"].as_str().map(str::to_string).unwrap_or_else(|| n.to_string())),
                }
            }));
        }
        for s in &self.sign_offs {
            let who = s.initials.as_deref().unwrap_or("no initials");
            let extra = if s.override_overlap { " (overlap overridden)" } else { "" };
            let why = s.note.as_deref().map(|n| format!(": {n}")).unwrap_or_default();
            out.push(format!("signed off {} at {} by {who}{extra}{why}", s.phase, s.confirmed_at));
        }
        out.join("\n")
    }
}

fn counts_dir() -> std::path::PathBuf {
    paths::state_dir().join("counts")
}

fn sessions() -> Vec<Session> {
    let mut found: Vec<Session> = std::fs::read_dir(counts_dir())
        .map(|dir| {
            dir.filter_map(Result::ok)
                .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
                .filter_map(|e| Session::parse(&std::fs::read_to_string(e.path()).ok()?).ok())
                .collect()
        })
        .unwrap_or_default();
    found.sort_by(|a, b| (&a.created_at, &a.session_id).cmp(&(&b.created_at, &b.session_id)));
    found
}

// ------------------------------------------------------------------ the human gate

/// The question for `sankalpa confirm`: the count, what still needs a look,
/// and the reminder that the manual count rules.
pub fn question(reply: &Value, phase: &str) -> String {
    let lines: Vec<&str> = reply["summary"].as_array().map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
    let ask = if phase == "pre" {
        "Lock this as the pre-op count? Confirm only if it agrees with your manual count."
    } else {
        "Reconcile this session? Confirm only if your manual count agrees, or the discrepancy was resolved by your procedure."
    };
    format!("{}\n\n{ask}\n\n{ASSIST}", lines.join("\n"))
}

fn say(args: &CountArgs, cfg: &Config, title: &str, body: &str, error: bool) {
    if args.voice {
        sound::notify(cfg, &format!("{} · {title}", cfg.title()), body, error);
    }
    if error {
        eprintln!("{title}: {body}");
    } else {
        println!("{title}{}{body}", if body.is_empty() { "" } else { ": " });
    }
}

/// `sankalpa confirm`, asked of a person: Some(initials typed, maybe "") when
/// they confirmed, None when they did not (or did not answer in time).
fn ask_person(title: &str, question: &str, initials: Option<SignOff>) -> Option<String> {
    let mut cmd = Command::new(paths::this_program());
    cmd.args(["confirm", "--title", title, "--allow", "Confirm", "--deny", "Not yet"]);
    if let Some(rule) = initials {
        cmd.args(["--initials", rule.word()]);
    }
    cmd.arg(question).arg("120").stdin(Stdio::null()).stderr(Stdio::inherit());
    let out = cmd.output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn run_count(args: &CountArgs) -> i32 {
    let cfg = Config::load();
    // A misspelt rule is an error, never fewer initials than were asked for.
    let Some(rule) = SignOff::parse(&cfg.count_signoff) else {
        say(args, &cfg, "Count not taken", &format!("count_signoff = {:?} in config/listener.toml: optional, single or dual", cfg.count_signoff), true);
        return 2;
    };
    // Initials given on the command line are checked before anything is counted.
    let given = match args.initials.as_deref().map(|i| parse_initials(i, rule)) {
        Some(Err(error)) => {
            say(args, &cfg, "Initials", &error, true);
            return 2;
        }
        Some(Ok(i)) => Some(i),
        None => None,
    };
    if args.confirm && given.is_none() && rule != SignOff::Optional && cfg!(windows) {
        say(args, &cfg, "Initials", "this count needs initials: pass --initials (the Windows dialog has no field)", true);
        return 2;
    }
    if args.voice {
        sound::notify(&cfg, &format!("{} · Counting the tray", cfg.title()), "Hands out of the tray: assistive count, the manual count rules", false);
    }
    let reply = track::send(&args.message(), true);
    if reply["ok"].as_bool() != Some(true) {
        say(args, &cfg, "Count not taken", reply["error"].as_str().unwrap_or("see state/tracker.log"), true);
        return 1;
    }
    let session = reply["session_id"].as_str().unwrap_or_default().to_string();
    let phase = reply["phase"].as_str().unwrap_or(args.phase.word()).to_string();
    let lines: Vec<&str> = reply["summary"].as_array().map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
    println!("session {session} ({})", reply["status"].as_str().unwrap_or("?"));
    for line in &lines {
        println!("{line}");
    }
    println!("{ASSIST}");
    let blockers: Vec<&str> = reply["blockers"].as_array().map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
    let heading = lines.first().copied().unwrap_or("Counted");
    if !blockers.is_empty() {
        say(args, &cfg, heading, &format!("not ready to confirm: {}", blockers.join("; ")), true);
        return 3;
    }
    if args.voice {
        sound::notify(&cfg, &format!("{} · {heading}", cfg.title()), "Confirm on the workstation once your manual count agrees", false);
    }
    if !args.confirm {
        println!("not confirmed (--no-confirm): nothing was locked");
        return 0;
    }
    let title = if phase == "pre" { "CONFIRM PRE-OP COUNT" } else { "CONFIRM POST-OP RECONCILIATION" };
    let ask_initials = if given.is_some() { None } else { Some(rule) };
    let Some(typed) = ask_person(title, &question(&reply, &phase), ask_initials) else {
        say(args, &cfg, "Not confirmed", "nothing was locked or reconciled", false);
        return 1;
    };
    let initials = match given {
        Some(i) => i,
        None => match parse_initials(&typed, rule) {
            Ok(i) => i,
            Err(error) => {
                say(args, &cfg, "Not confirmed", &error, true);
                return 1;
            }
        },
    };
    let done = track::send(&confirm_message(&session, &phase, &initials, reply["seen"].as_str().unwrap_or_default(), args.note.as_deref(), args.override_overlap), true);
    if done["ok"].as_bool() != Some(true) {
        say(args, &cfg, "Not confirmed", done["error"].as_str().unwrap_or("see state/tracker.log"), true);
        return 1;
    }
    let what = if phase == "pre" { "Pre-op count locked" } else { "Post-op count reconciled" };
    say(args, &cfg, what, &format!("{session} ({})", done["status"].as_str().unwrap_or("?")), false);
    0
}

pub fn main(args: &[String]) -> i32 {
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help") {
        println!("{USAGE}");
        return if args.is_empty() { 2 } else { 0 };
    }
    let command = match parse(args) {
        Ok(command) => command,
        Err(error) => {
            eprintln!("error: {error}\n{USAGE}");
            return 2;
        }
    };
    match command {
        CountCommand::Count(a) => run_count(&a),
        CountCommand::Fix(n, name) => {
            let mut m = json!({"cmd": "correct", "track_id": n, "source": "cli"});
            match name {
                Some(name) => m["instrument"] = track::Request::Correct(n, name).message_with(&crate::instruments::Registry::load())["instrument"].clone(),
                None => m["accept_guess"] = json!(true),
            }
            let reply = track::send(&m, false);
            println!("{}", serde_json::to_string_pretty(&reply).unwrap_or_default());
            i32::from(reply["ok"].as_bool() != Some(true))
        }
        CountCommand::Show(id) => {
            let all = sessions();
            let found = match &id {
                Some(id) => all.iter().find(|s| &s.session_id == id),
                None => all.last(),
            };
            match found {
                Some(s) => {
                    println!("{}", s.describe());
                    0
                }
                None => {
                    eprintln!("no count session{} in {}", id.map(|i| format!(" {i}")).unwrap_or_default(), counts_dir().display());
                    1
                }
            }
        }
        CountCommand::List => {
            for s in sessions() {
                println!("{}  {:<12}  {}", s.session_id, format!("{:?}", s.status), s.kit_name);
            }
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn count_arguments() {
        let Ok(CountCommand::Count(a)) = parse(&s(&["--phase", "pre", "--kit", "general_laparotomy", "--source", "/dev/video0"])) else {
            panic!()
        };
        assert_eq!((a.phase, a.kit.as_deref(), a.confirm, a.override_overlap), (Phase::Pre, Some("general_laparotomy"), true, false));
        assert_eq!(a.message(), json!({"cmd": "count", "phase": "pre", "kit": "general_laparotomy", "source": "/dev/video0"}));
        let Ok(CountCommand::Count(a)) = parse(&s(&[
            "--phase", "post", "--session", "20261221-093000-general_laparotomy", "--initials", "ab/cd", "--note", "Kocher sent with specimen",
            "--override-overlap", "--no-confirm", "--voice",
        ])) else {
            panic!()
        };
        assert_eq!((a.phase, a.confirm, a.voice, a.initials.as_deref()), (Phase::Post, false, true, Some("ab/cd")));
        assert_eq!(
            a.message(),
            json!({"cmd": "count", "phase": "post", "session": "20261221-093000-general_laparotomy",
                   "note": "Kocher sent with specimen", "override_overlap": true})
        );
        let Ok(CountCommand::Count(a)) = parse(&s(&["--phase", "pre", "--manual", "12"])) else { panic!() };
        assert_eq!(a.message(), json!({"cmd": "count", "phase": "pre", "manual": 12}));
        let Ok(CountCommand::Count(a)) = parse(&s(&["--recount"])) else { panic!() };
        assert_eq!(a.message(), json!({"cmd": "count", "phase": "recount"}));
        assert_eq!(parse(&s(&["--phase", "post-op"])).map(|c| matches!(c, CountCommand::Count(CountArgs { phase: Phase::Post, .. }))), Ok(true));
        assert_eq!(parse(&s(&["--fix", "#3"])), Ok(CountCommand::Fix(3, None)));
        assert_eq!(parse(&s(&["--fix", "3", "kocher", "clamp"])), Ok(CountCommand::Fix(3, Some("kocher clamp".into()))));
        assert_eq!(parse(&s(&["--show"])), Ok(CountCommand::Show(None)));
        assert_eq!(parse(&s(&["--list"])), Ok(CountCommand::List));
    }

    #[test]
    fn bad_count_arguments_are_said() {
        for (args, error) in [
            (&["--kit", "x"][..], "--phase pre|post"),
            (&["--phase", "during"][..], "pre or post"),
            (&["--phase"][..], "needs a value"),
            (&["--phase", "pre", "--colour", "red"][..], "unknown option --colour"),
            (&["--phase", "pre", "--manual", "ten"][..], "whole number"),
            (&["--phase", "pre", "--manual", "-1"][..], "whole number"),
            (&["--fix"][..], "box number"),
            (&["--fix", "three"][..], "box number"),
        ] {
            let got = parse(&s(args));
            assert!(got.as_ref().is_err_and(|e| e.contains(error)), "{args:?}: {got:?}");
        }
    }

    #[test]
    fn the_confirmation_is_its_own_message() {
        assert_eq!(
            confirm_message("S1", "pre", "AB/CD", "c0", None, false),
            json!({"cmd": "count_confirm", "session": "S1", "phase": "pre", "initials": "AB/CD", "seen": "c0"})
        );
        assert_eq!(
            confirm_message("S1", "post", "", "c1", Some("found under drape"), true),
            json!({"cmd": "count_confirm", "session": "S1", "phase": "post", "initials": "", "seen": "c1", "note": "found under drape", "override_overlap": true})
        );
        let reply = json!({"summary": ["PRE-OP: 3 items seen (general_laparotomy)", "  2 × Kocher clamp"]});
        let q = question(&reply, "pre");
        assert!(q.starts_with("PRE-OP: 3 items seen"), "{q}");
        assert!(q.contains("agrees with your manual count") && q.ends_with(ASSIST), "{q}");
    }

    #[test]
    fn initials() {
        assert_eq!(parse_initials("ab / cd", SignOff::Dual), Ok("AB/CD".into()));
        assert_eq!(parse_initials("A.B. and C.D.", SignOff::Dual), Ok("AB/CD".into()));
        assert_eq!(parse_initials("", SignOff::Optional), Ok(String::new()));
        assert_eq!(parse_initials("jb", SignOff::Single), Ok("JB".into()));
        assert!(parse_initials("", SignOff::Single).is_err());
        assert!(parse_initials("AB", SignOff::Dual).unwrap_err().contains("two people"));
        assert!(parse_initials("AB/ab", SignOff::Dual).unwrap_err().contains("different"));
        assert!(parse_initials("A1", SignOff::Single).is_err());
        assert!(parse_initials("ABCDEF", SignOff::Single).is_err());
        assert_eq!((SignOff::parse("dual"), SignOff::parse(""), SignOff::parse("maybe")), (Some(SignOff::Dual), Some(SignOff::Optional), None));
    }

    /// tests/fixtures/count_session.json is written by src/counts.py the way
    /// the daemon writes sessions (tests/test_tracker.py checks its keys).
    const FIXTURE: &str = include_str!("../../tests/fixtures/count_session.json");

    #[test]
    fn session_json_reads_and_writes_back() {
        let session = Session::parse(FIXTURE).expect("the fixture is a session");
        assert_eq!(session.status, Status::Discrepancy);
        assert_eq!(session.kit_name, "general_laparotomy");
        let pre = session.pre_op.as_ref().unwrap();
        assert_eq!((pre.total, pre.counts["kocher_clamp"], pre.items[0].bbox.len()), (3, 2, 4));
        assert!(pre.confirmed_at.is_some());
        assert_eq!(pre.expected_diff.as_ref().unwrap().short, BTreeMap::from([("kocher_clamp".to_string(), 1)]));
        assert_eq!((pre.expected.as_ref().unwrap()["kocher_clamp"], pre.manual_total), (Some(3), Some(3)));
        let post = &session.post_op_attempts[0];
        assert_eq!((post.attempt, post.diff.balanced), (1, false));
        assert_eq!(post.diff.missing, BTreeMap::from([("kocher_clamp".to_string(), 1)]));
        assert_eq!((post.diff.unverified, post.diff.overlaps), (1, 1));
        let pile = post.capture.items.iter().find(|i| i.overlap).unwrap();
        assert_eq!((pile.status.as_str(), pile.instrument_id.as_ref(), pile.best_guess.as_deref()), ("UNVERIFIED", None, Some("kocher_clamp")));
        assert_eq!(session.sign_offs[0].initials.as_deref(), Some("AB/CD"));
        assert_eq!(session.last_seen["kocher_clamp"].tray_zone, "centre of the tray");
        // Written back, the same session, with the same field names.
        let json = serde_json::to_value(&session).unwrap();
        assert_eq!(json["status"], "DISCREPANCY");
        assert!(json["post_op_attempts"][0].get("diff").is_some() && json["post_op_attempts"][0].get("items").is_some());
        assert!(json["pre_op"]["items"][0].get("box").is_some());
        let again = Session::parse(&json.to_string()).unwrap();
        assert_eq!(again, session);
        // A session from before the kit-list check still reads.
        let mut old = json.clone();
        for key in ["expected", "expected_diff", "manual_total"] {
            old["pre_op"].as_object_mut().unwrap().remove(key);
        }
        assert_eq!(Session::parse(&old.to_string()).unwrap().pre_op.unwrap().expected_diff, None);
        // Every status the daemon writes.
        for (word, status) in [("OPEN", Status::Open), ("PRE_LOCKED", Status::PreLocked), ("RECONCILED", Status::Reconciled)] {
            assert_eq!(serde_json::to_value(status).unwrap(), json!(word));
        }
        let text = session.describe();
        assert!(text.contains("MISSING 1 × kocher_clamp") && text.contains("signed off pre") && text.contains("SHORT of kit list 1 × kocher_clamp") && text.contains(ASSIST), "{text}");
    }
}
