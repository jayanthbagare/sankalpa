//! `sankalpa run --mode MODE --text TEXT`: one request, start to end.
//!
//! 1. The local Freefall brain is started detached when none listens, and
//!    left running so the next request reuses it (no start-up cost).
//! 2. The client talks to the brain through a loopback proxy that holds the
//!    brain's first answer back for 0.7 s, so that the first screen frame is
//!    a real one (PipeWire delivers it a moment after the share starts).
//! 3. The client's output is passed on, `say:` answers go to a toast, and
//!    the whole run is recorded in the request history.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use regex::Regex;

use crate::config::Config;
use crate::history::{self, Record};
use crate::{focus, paths};

pub const BRAIN_HOST: &str = "127.0.0.1";
pub const BRAIN_PORT: u16 = 8765;
const FIRST_FRAME_WARMUP: Duration = Duration::from_millis(700);
/// Drive tasks take several model turns; the client's default is 30 s.
const DRIVE_SECONDS: &str = "180";
/// Looking closer (inspect) and then drawing takes two model turns.
const GUIDE_SECONDS: &str = "75";

const GUIDE_HINT: &str = "\n\n(You can draw on this screen and the user sees it at once. When asked to draw, box, mark, \
outline, circle, highlight or show where something is, you must draw it: a bounding box is highlight X Y W H with the \
top-left corner and the size in screenshot pixels, tight around the thing itself. Do not also put a point on something \
you boxed: it covers it. Never say you drew something without a highlight, circle, arrow or point line. If the thing is \
not visible, say so and draw nothing. You cannot follow a moving thing yourself, but this computer can: if asked to \
track or follow something, box it once and tell the user to say \"Sankalpa, track the <thing>\" for a box that follows \
it.)";

const DRIVE_RULES: &str = "A web page: open \"https://...\" puts it in a new tab of the browser, which is all that \
\"open X in a tab\" needs; do not type addresses yourself. Keys and typed text go to the focused window, and that is \
often NOT the window you mean: before any key or text, click once inside the window it is for (a click focuses the \
window).";

/// What the model is told about this computer in drive mode.
pub fn drive_hint(focus: &str) -> String {
    let computer = if paths::IS_WINDOWS {
        "About this computer: Windows. To open an app, a folder or a web page, write open \"Name\" (open \"Notepad\", \
         open \"Downloads\", open \"https://example.com\"); it needs no keys. If open reports open_not_found, press the \
         win key, type the name and press Return."
    } else {
        "About this computer: Linux with the Hyprland window manager, Omarchy. To open an app, a home folder or a web \
         page, write open \"Name\" (open \"Firefox\", open \"Downloads\", open \"https://example.com\"); it needs no \
         keys. If open reports open_not_found, press super+space for the app launcher, type the name and press Return. \
         Pressing super alone does nothing here. Windows are tiled; there is no taskbar and there are no desktop icons."
    };
    format!("\n\n({computer} {DRIVE_RULES}{focus})")
}

/// `--mode` and `--text` of a command line (the last of each).
pub fn parse_meta(args: &[String]) -> (String, String) {
    let (mut mode, mut text) = ("dry-run".to_string(), String::new());
    let mut i = 0;
    while i < args.len() {
        match (args[i].as_str(), args.get(i + 1)) {
            ("--mode", Some(value)) => (mode, i) = (value.clone(), i + 2),
            ("--text", Some(value)) => (text, i) = (value.clone(), i + 2),
            _ => i += 1,
        }
    }
    (mode, text)
}

/// What the client and its hooks are, so that the command can be built and
/// tested without a file system.
#[derive(Debug, Clone)]
pub struct Programs {
    pub fork_client: Option<PathBuf>,
    pub appimage: PathBuf,
    /// This program, for `overlay` and `confirm`.
    pub sankalpa: PathBuf,
    pub use_fork_always: bool,
}

impl Programs {
    pub fn real() -> Programs {
        let fork = paths::fork_client();
        Programs {
            fork_client: fork.is_file().then_some(fork),
            appimage: paths::freefall_appimage(),
            sankalpa: paths::this_program(),
            use_fork_always: paths::IS_WINDOWS || std::env::var("SANKALPA_CLIENT").as_deref() == Ok("fork"),
        }
    }

    fn hook(&self, command: &str) -> String {
        serde_json::json!([self.sankalpa.to_string_lossy(), command]).to_string()
    }
}

/// The Freefall client's command line for this run. Drive mode and drawing
/// exist only in the fork's client; it asks before the first frame unless
/// told `--yes`, and the user asked for this run.
pub fn client_command(
    programs: &Programs,
    mode: &str,
    args: &[String],
    brain_url: &str,
    focus: &str,
) -> Result<Vec<String>, String> {
    let wants_fork = programs.use_fork_always || mode == "drive" || mode == "guide";
    let Some(fork) = programs.fork_client.as_ref().filter(|_| wants_fork) else {
        if wants_fork && (mode == "drive" || programs.use_fork_always) {
            return Err(format!(
                "the Freefall client is not built: {} (see README: cargo build --release in freefall/clients)",
                paths::fork_client().display()
            ));
        }
        let mut cmd = vec![programs.appimage.to_string_lossy().into_owned(), "client".into(), "--brain".into()];
        cmd.push(brain_url.into());
        cmd.extend(args.iter().cloned());
        return Ok(cmd);
    };
    let mut args = args.to_vec();
    let text_at = args.iter().position(|a| a == "--text").map(|i| i + 1).filter(|i| *i < args.len());
    let mut extra: Vec<String> = vec!["--yes".into(), "--draw-command".into(), programs.hook("overlay")];
    if mode == "guide" {
        if let Some(i) = text_at {
            args[i].push_str(GUIDE_HINT);
            extra.extend(["--seconds".into(), GUIDE_SECONDS.into()]);
        }
    }
    if mode == "drive" {
        // The brain asks before every Space, Return and typed text, because
        // a full-screen client cannot tell it which field has the focus.
        // That one question is answered yes; a send, a delete, a payment or
        // anything it scores as risky still shows the Allow / Deny dialog.
        extra.extend(["--allow-drive", "--approve-unknown-focus", "--seconds", DRIVE_SECONDS].map(String::from));
        extra.extend(["--confirm-command".into(), programs.hook("confirm")]);
        if let Some(i) = text_at {
            args[i].push_str(&drive_hint(focus));
        }
    }
    let mut cmd = vec![fork.to_string_lossy().into_owned(), "--brain".into(), brain_url.into()];
    cmd.extend(extra);
    cmd.extend(args);
    Ok(cmd)
}

/// The brain for this run: the fork's when it is installed, else the one in
/// the Freefall AppImage.
pub fn brain_command() -> Vec<String> {
    let python = paths::brain_python();
    if python.is_file() && std::env::var("SANKALPA_BRAIN").as_deref() != Ok("appimage") {
        let start = "import sys; from freefall.cli import main; sys.argv[0] = \"freefall-brain\"; sys.exit(main())";
        return [python.to_string_lossy().as_ref(), "-c", start, "serve", "--host", BRAIN_HOST]
            .map(String::from)
            .to_vec();
    }
    vec![paths::freefall_appimage().to_string_lossy().into_owned(), "brain".into()]
}

/// The detached brain's start-up notes: read back for the request record,
/// since a reused brain's notes are not printed again.
fn brain_log_path() -> PathBuf {
    paths::state_dir().join("brain.log")
}

/// Start the brain detached (its own process group, output to brain.log) so
/// it keeps listening after this run ends and the next request reuses it:
/// starting a fresh brain for every request costs a second or more.
fn start_brain() -> std::io::Result<()> {
    let log = paths::open_log("brain.log")?;
    let cmd = brain_command();
    let mut command = Command::new(&cmd[0]);
    command
        .args(&cmd[1..])
        .stdin(Stdio::null())
        .stdout(Stdio::from(log.try_clone()?))
        .stderr(Stdio::from(log));
    crate::proc::detach(&mut command);
    command.spawn().map(|_| ())
}

/// The model the running brain chose, from the last `(provider=...)`
/// start-up line in brain.log, for the record of a run that reused it.
fn model_from_log() -> Option<String> {
    let text = std::fs::read_to_string(brain_log_path()).ok()?;
    Regex::new(r"\(provider=([^\s)]+)").ok()?.captures_iter(&text).last().map(|m| m[1].to_string())
}

pub fn port_open(port: u16) -> bool {
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    TcpStream::connect_timeout(&addr, Duration::from_millis(300)).is_ok()
}

/// What one line of output means for the record.
#[derive(Debug, PartialEq)]
pub enum Noted {
    Session(String),
    Model(String),
    Say(String),
    Command(String),
    Error(String),
}

pub struct Patterns {
    session: Regex,
    provider: Regex,
    command: Regex,
}

impl Default for Patterns {
    fn default() -> Self {
        Patterns {
            session: Regex::new(r"\bsession\s+(s_[0-9a-f]+)\b").unwrap(),
            provider: Regex::new(r"\(provider=([^\s)]+)").unwrap(),
            command: Regex::new(r"^c_\d+\b").unwrap(),
        }
    }
}

impl Patterns {
    pub fn read(&self, line: &str, is_stderr: bool) -> Vec<Noted> {
        let s = line.trim();
        let mut out = Vec::new();
        if s.is_empty() {
            return out;
        }
        if let Some(m) = self.session.captures(s) {
            out.push(Noted::Session(m[1].to_string()));
        }
        if let Some(m) = self.provider.captures(s) {
            out.push(Noted::Model(m[1].to_string()));
        }
        if let Some(body) = s.strip_prefix("say:") {
            if !body.trim().is_empty() {
                out.push(Noted::Say(body.trim().to_string()));
            }
        } else if self.command.is_match(s) {
            out.push(Noted::Command(s.to_string()));
        } else if s.starts_with("stopped:")
            || s.starts_with("error:")
            || (s.contains("task ") && s.contains("error:"))
            || (is_stderr && s.to_lowercase().starts_with("error"))
        {
            out.push(Noted::Error(s.to_string()));
        }
        out
    }
}

struct Run {
    record: Record,
    output: String,
    started: Instant,
    patterns: Patterns,
    toast: Option<(String, f64, f64)>,
}

impl Run {
    fn flush(&mut self, status: &str) {
        self.record.status = Some(status.to_string());
        self.record.duration_s = (self.started.elapsed().as_secs_f64() * 100.0).round() / 100.0;
        self.record.full_output = if self.output.chars().count() > history::MAX_OUTPUT_CHARS {
            let cut: String = self.output.chars().take(history::MAX_OUTPUT_CHARS).collect();
            cut + "\n... [truncated]"
        } else {
            self.output.clone()
        };
        history::save(&self.record);
    }

    fn line(&mut self, line: &str, is_stderr: bool) {
        self.output.push_str(line);
        let noted = self.patterns.read(line, is_stderr);
        let mut dirty = false;
        for note in noted {
            match note {
                Noted::Session(id) if self.record.session_id.is_empty() => self.record.session_id = id,
                Noted::Model(name) if self.record.model.is_empty() => self.record.model = name,
                Noted::Say(text) => {
                    self.record.answers.push(text);
                    if let Some((title, duration, opacity)) = &self.toast {
                        if show_toast(title, *duration, *opacity, &self.record.answers.join("\n")) {
                            self.record.toast_shown = true;
                        }
                    }
                }
                Noted::Command(c) => self.record.commands.push(c),
                Noted::Error(e) => self.record.errors.push(e),
                _ => continue,
            }
            dirty = true;
        }
        if dirty {
            self.flush("running");
        }
    }
}

/// The answer as a toast (this program's `toast` command, left running).
pub fn show_toast(title: &str, duration: f64, opacity: f64, text: &str) -> bool {
    if text.trim().is_empty() {
        return false;
    }
    let mut cmd = Command::new(paths::this_program());
    cmd.args(["toast", "--title", title, "--duration", &duration.to_string(), "--opacity", &opacity.to_string()])
        .arg(text.trim())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    crate::proc::detach(&mut cmd);
    match cmd.spawn() {
        Ok(_) => true,
        Err(err) => {
            eprintln!("warning: failed to show the toast: {err}");
            false
        }
    }
}

/// Copy `from` to `to` until either ends; `hold_first` delays the first chunk.
fn pipe(mut from: TcpStream, mut to: TcpStream, hold_first: Duration) {
    let mut buf = [0u8; 65536];
    let mut first = true;
    loop {
        match from.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if first && !hold_first.is_zero() {
                    std::thread::sleep(hold_first);
                }
                first = false;
                if to.write_all(&buf[..n]).is_err() {
                    break;
                }
            }
        }
    }
    let _ = to.shutdown(Shutdown::Both);
    let _ = from.shutdown(Shutdown::Both);
}

/// The proxy in front of the brain; returns its port.
fn start_proxy() -> std::io::Result<u16> {
    let listener = TcpListener::bind((BRAIN_HOST, 0))?;
    let port = listener.local_addr()?.port();
    std::thread::spawn(move || {
        for client in listener.incoming().flatten() {
            let Ok(brain) = TcpStream::connect((BRAIN_HOST, BRAIN_PORT)) else { continue };
            let (Ok(client2), Ok(brain2)) = (client.try_clone(), brain.try_clone()) else { continue };
            std::thread::spawn(move || pipe(client, brain, Duration::ZERO));
            std::thread::spawn(move || pipe(brain2, client2, FIRST_FRAME_WARMUP));
        }
    });
    Ok(port)
}

fn pump(stream: impl Read + Send + 'static, run: Arc<Mutex<Run>>, is_stderr: bool, record: bool) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut reader = BufReader::new(stream);
        let mut raw = Vec::new();
        loop {
            raw.clear();
            match reader.read_until(b'\n', &mut raw) {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
            let line = String::from_utf8_lossy(&raw);
            if is_stderr {
                eprint!("{line}");
            } else {
                print!("{line}");
                let _ = std::io::stdout().flush();
            }
            if record {
                run.lock().unwrap().line(&line, is_stderr);
            }
        }
    })
}

fn spawn(cmd: &[String]) -> std::io::Result<Child> {
    let mut command = Command::new(&cmd[0]);
    command.args(&cmd[1..]).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    crate::proc::no_window(&mut command);
    command.spawn()
}

pub fn main(args: &[String]) -> i32 {
    let (mode, request) = parse_meta(args);
    let cfg = Config::load();
    let env = |k: &str| std::env::var(k).unwrap_or_default();
    let run = Arc::new(Mutex::new(Run {
        record: Record {
            run_id: format!("{}-{}", chrono::Utc::now().timestamp_millis(), std::process::id()),
            timestamp: history::now_iso(),
            source: Some(env("SANKALPA_SOURCE")).filter(|s| !s.is_empty()).unwrap_or_else(|| "cli".into()),
            raw_transcript: env("SANKALPA_RAW_TRANSCRIPT"),
            request,
            mode: mode.clone(),
            headless: env("SANKALPA_HEADLESS") == "1",
            ..Record::default()
        },
        output: String::new(),
        started: Instant::now(),
        patterns: Patterns::default(),
        toast: cfg.toast_enabled.then(|| (cfg.title(), cfg.toast_duration_s, cfg.toast_opacity)),
    }));
    // Recorded at once, so that a run cut short is in the log too.
    run.lock().unwrap().flush("running");

    let stopped: Arc<Mutex<Option<&'static str>>> = Arc::new(Mutex::new(None));
    let client: Arc<Mutex<Option<Child>>> = Arc::new(Mutex::new(None));
    let asked = Arc::new(AtomicBool::new(false));
    crate::proc::on_stop({
        let (stopped, client, asked) = (stopped.clone(), client.clone(), asked.clone());
        move |why| {
            stopped.lock().unwrap().get_or_insert(why);
            asked.store(true, Ordering::SeqCst);
            if let Some(child) = client.lock().unwrap().as_mut() {
                let _ = child.kill();
            }
        }
    });

    let code = (|| -> Result<i32, String> {
        // Every mode sends pictures of the screen to the model in the cloud,
        // and in camera mode the tray is on the screen (the camera window).
        if crate::track::camera_on() {
            return Err("the camera is on, and a request like this sends a picture of the screen, with the tray in it, \
                        to the cloud model: say \"clear focus\" first"
                .into());
        }
        if crate::vision::is_bridge_alive() {
            return Err("object detection is on, and a request like this sends a picture of the screen, with its camera \
                        window in it, to the cloud model: say \"stop object detection\" first"
                .into());
        }
        if !port_open(BRAIN_PORT) {
            // The brain is started detached and left running, so the next
            // request reuses it instead of paying its start-up again.
            start_brain().map_err(|err| format!("the Freefall brain did not start: {err}"))?;
            let mut up = false;
            for _ in 0..100 {
                if port_open(BRAIN_PORT) {
                    up = true;
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            if !up {
                return Err(format!("Freefall brain did not start in time (see {})", brain_log_path().display()));
            }
        }
        // A reused brain does not print its start-up notes again; keep which
        // model it chose in this run's record from its log.
        {
            let mut run = run.lock().unwrap();
            if run.record.model.is_empty() {
                if let Some(model) = model_from_log() {
                    run.record.model = model;
                    run.flush("running");
                }
            }
        }
        let port = start_proxy().map_err(|err| format!("the proxy did not start: {err}"))?;
        let sentinel = crate::proc::share_sentinel();
        if let Some(path) = &sentinel {
            let _ = std::fs::write(path, "");
        }
        let url = format!("ws://{BRAIN_HOST}:{port}/v1/session");
        let focus = if mode == "drive" { focus::note() } else { String::new() };
        let cmd = client_command(&Programs::real(), &mode, args, &url, &focus)?;
        let result = (|| -> Result<i32, String> {
            if asked.load(Ordering::SeqCst) {
                return Ok(130);
            }
            let mut child = spawn(&cmd).map_err(|err| format!("{} did not start: {err}", cmd[0]))?;
            let out = pump(child.stdout.take().unwrap(), run.clone(), false, true);
            let err = pump(child.stderr.take().unwrap(), run.clone(), true, true);
            *client.lock().unwrap() = Some(child);
            let _ = (out.join(), err.join());
            let status = client.lock().unwrap().as_mut().map(|c| c.wait());
            Ok(match status {
                Some(Ok(status)) => status.code().unwrap_or(1),
                _ => 1,
            })
        })();
        if let Some(path) = &sentinel {
            let _ = std::fs::remove_file(path);
        }
        result
    })();

    // The brain is left running (detached) so the next request reuses it.
    let mut run = run.lock().unwrap();
    let code = match code {
        Ok(code) => code,
        Err(msg) => {
            let line = format!("error: {msg}\n");
            eprint!("{line}");
            run.line(&line, true);
            1
        }
    };
    run.record.exit_code = Some(code);
    let status = stopped.lock().unwrap().unwrap_or(if code == 0 { "ok" } else { "failed" });
    run.flush(status);
    code
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    fn programs(fork: bool) -> Programs {
        Programs {
            fork_client: fork.then(|| PathBuf::from("/p/freefall-linux")),
            appimage: PathBuf::from("/a/freefall"),
            sankalpa: PathBuf::from("/p/sankalpa"),
            use_fork_always: false,
        }
    }

    #[test]
    fn mode_and_text_are_read_from_the_arguments() {
        assert_eq!(parse_meta(&s(&["--mode", "guide", "--text", "hi"])), ("guide".into(), "hi".into()));
        assert_eq!(parse_meta(&s(&["--text"])), ("dry-run".into(), String::new()));
    }

    #[test]
    fn drive_consents_auto_answers_focus_and_tells_the_model_about_the_computer() {
        let cmd = client_command(&programs(true), "drive", &s(&["--mode", "drive", "--text", "open Firefox"]), "ws://b", " F.");
        let cmd = cmd.unwrap();
        assert_eq!(&cmd[..3], &s(&["/p/freefall-linux", "--brain", "ws://b"])[..]);
        for flag in ["--yes", "--allow-drive", "--approve-unknown-focus", "--confirm-command", "--draw-command"] {
            assert!(cmd.iter().any(|a| a == flag), "{flag} in {cmd:?}");
        }
        assert!(cmd.contains(&r#"["/p/sankalpa","confirm"]"#.to_string()), "{cmd:?}");
        let text = cmd.last().unwrap();
        assert!(text.starts_with("open Firefox\n\n(About this computer") && text.ends_with(" F.)"), "{text}");
    }

    #[test]
    fn guide_can_draw_and_other_modes_use_the_stock_client() {
        let cmd = client_command(&programs(true), "guide", &s(&["--mode", "guide", "--text", "where?"]), "ws://b", "");
        let cmd = cmd.unwrap();
        assert!(cmd.contains(&"--draw-command".to_string()) && !cmd.contains(&"--allow-drive".to_string()));
        assert!(cmd.last().unwrap().contains("You can draw on this screen"));
        let dry = client_command(&programs(true), "dry-run", &s(&["--text", "x"]), "ws://b", "").unwrap();
        assert_eq!(dry, s(&["/a/freefall", "client", "--brain", "ws://b", "--text", "x"]));
        // Guide without the fork still answers, through the stock client.
        let guide = client_command(&programs(false), "guide", &s(&["--text", "x"]), "ws://b", "").unwrap();
        assert_eq!(guide[0], "/a/freefall");
        assert!(client_command(&programs(false), "drive", &s(&["--text", "x"]), "ws://b", "").is_err());
    }

    #[test]
    fn output_lines_are_read_for_the_record() {
        let p = Patterns::default();
        assert_eq!(p.read("session s_0de56f with freefall/0.2\n", false), [Noted::Session("s_0de56f".into())]);
        assert_eq!(
            p.read("brain listening (provider=openai-compatible:x/y decider=local)", false),
            [Noted::Model("openai-compatible:x/y".into())]
        );
        assert_eq!(p.read("say: It is 3 pm. ", false), [Noted::Say("It is 3 pm.".into())]);
        assert_eq!(p.read("c_000000000001 ok=true ", false), [Noted::Command("c_000000000001 ok=true".into())]);
        assert_eq!(p.read("stopped: you took over", false), [Noted::Error("stopped: you took over".into())]);
        assert_eq!(p.read("Error loading x", true), [Noted::Error("Error loading x".into())]);
        assert_eq!(p.read("Error loading x", false), []);
        assert_eq!(p.read("  line: say \"x\"", false), []);
    }
}
