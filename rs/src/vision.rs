//! Thin bridge between Sankalpa and its integrated `object-detection/` component (`src/vision_bridge.py`).
//!
//! Keeps all of Sankalpa's native tracking, enrollment, and Freefall features intact
//! while letting voice commands start/stop `object-detection/` and route webcam
//! holding/focus/count queries over loopback TCP (`127.0.0.1:47614` or `SANKALPA_VISION_PORT`).

use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use regex::Regex;
use serde_json::{json, Value};

use crate::instruments::Registry;
use crate::{paths, track};

pub const DEFAULT_PORT: u16 = 47614;

pub fn port() -> u16 {
    std::env::var("SANKALPA_VISION_PORT")
        .ok()
        .and_then(|v| v.parse::<u16>().ok())
        .filter(|p| *p > 0)
        .unwrap_or(DEFAULT_PORT)
}

#[derive(Debug, Clone, PartialEq)]
pub enum Request {
    Start,
    Stop,
    ClearFocus,
    Ask(String),
}

struct Rules {
    explicit_screen: Regex,
    explicit_webcam: Regex,
    non_vision_camera: Regex,
    start_cmd: Regex,
    stop_cmd: Regex,
    clear_focus: Regex,
    focus_cmd: Regex,
    holding_or_hand: Regex,
    webcam_query: Regex,
    lock_on: Regex,
    tray: Regex,
}

fn rules() -> &'static Rules {
    static RULES: OnceLock<Rules> = OnceLock::new();
    RULES.get_or_init(|| {
        let re = |p: &str| Regex::new(&format!("(?i){p}")).expect("a vision routing regex");
        Rules {
            explicit_screen: re(
                r"\b(?:on\s+(?:the\s+|my\s+|this\s+)?(?:screen|display|monitor|desktop|window)|screen|display|monitor|desktop|taskbar|start\s+button|browser|terminal|notepad|calculator|tab|app|file|folder)\b",
            ),
            explicit_webcam: re(r"\b(?:webcam|camera|object\s+detection|object\s+detector)\b"),
            non_vision_camera: re(
                r"\b(?:camera|webcam)\s+(?:app|settings?|roll|folder|permissions?|privacy|drivers?)\b",
            ),
            start_cmd: re(
                r"^(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?|please\s+)?(?:start|open|launch|enable|turn\s+on)\s+(?:the\s+|my\s+)?(?:live\s+)?(?:webcam|camera|object\s+detect(?:ion|or)|pen\s+detect(?:ion|or))(?:\s+(?:object\s+)?detect(?:ion|or)|\s+feed|\s+view)?\b",
            ),
            stop_cmd: re(
                r"^(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?|please\s+|just\s+)?(?:stop|close|quit|exit|disable|turn\s+off|end)\s+(?:the\s+|my\s+)?(?:live\s+)?(?:webcam|camera|object\s+detect(?:ion|or)|pen\s+detect(?:ion|or))(?:\s+(?:object\s+)?detect(?:ion|or)|\s+feed|\s+view)?\b",
            ),
            clear_focus: re(
                r"^(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?|please\s+|just\s+|now\s+)*(?:clear\s+(?:the\s+)?focus|remove\s+(?:the\s+)?focus|reset\s+(?:the\s+)?focus|turn\s+off\s+(?:the\s+)?focus|disable\s+(?:the\s+)?focus|stop\s+focusing|unfocus|exit\s+focus|cancel\s+focus|no\s+focus|normal\s+mode|show\s+all(?:\s+(?:colors?|objects?|items?|things?|everything))?|show\s+everything)(?:\s+please|\s+now)?$",
            ),
            focus_cmd: re(
                r"^(?:(?:please|just|now)\s+)?(?:focus(?:\s+on)?|only\s+(?:focus(?:\s+on)?|show|highlight|detect|track)|track\s+only|show\s+only|highlight\s+only|lock\s+on(?:\s+to)?)\s+.+$",
            ),
            holding_or_hand: re(
                r"\b(?:am\s+i\s+holding|what\s+am\s+i\s+holding|holding\s+(?:a|an|the|any|some|\w+)|in\s+my\s+hand|is\s+my\s+hand|are\s+my\s+hands|hands?\s+visible)\b",
            ),
            webcam_query: re(
                r"\b(?:is\s+there\s+(?:a|an|the|any)\s+\w+|are\s+there\s+(?:any|\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+\w+|how\s+many\s+\w+(?:\s+(?:are\s+there|can\s+you\s+see|do\s+you\s+see))?|what\s+(?:all\s+)?(?:objects?|things?|items?|colors?)\s+(?:are\s+visible|(?:can|do)\s+you\s+see)|(?:what|which)\s+colors?\b|color\s+of\b|what\s+color\s+is\s+(?:the|this|my)\s+\w+|what(?:'s|\s+is)\s+in\s+front\s+of\s+(?:you|the\s+(?:camera|webcam)))\b",
            ),
            lock_on: re(r"^(?:(?:please|just|now)\s+)?(?:focus|lock)\s+on(?:\s*to)?\s+(?P<what>.+)$"),
            tray: re(
                r"\b(?:tray|kit|(?:surgical\s+)?instruments?|clamps?|forceps|scissors|retractors?|scalpels?|h(?:a)?emostats?|sponges?|swabs?|needles?|sutures?)\b",
            ),
        }
    })
}

/// What already runs, looked up only when the decision needs it.
pub struct Running {
    pub bridge: fn() -> bool,
    pub tray_camera: fn() -> bool,
}

impl Running {
    pub fn now() -> Running {
        Running { bridge: is_bridge_alive, tray_camera: track::camera_on }
    }
}

/// Where a spoken request goes.
#[derive(Debug, PartialEq)]
pub enum Target {
    Tracker(track::Request),
    Vision(Request),
    Freefall,
}

/// Whether `text` is about the tray or an enrolled instrument. Those are never
/// answered by `object-detection/`: it does not know the instruments, and its
/// spoken "three clamps" would pass for a count that nobody verified.
fn about_tray(text: &str, registry: &Registry) -> bool {
    if rules().tray.is_match(text) {
        return true;
    }
    let words: Vec<&str> = text.split_whitespace().map(|w| w.trim_matches(|c: char| !c.is_alphanumeric())).collect();
    (1..=3).any(|n| {
        words.windows(n).any(|w| {
            let name = w.join(" ");
            registry.resolve(&name).is_some() || name.strip_suffix('s').is_some_and(|one| registry.resolve(one).is_some())
        })
    })
}

/// The one place that decides where a request goes (the listener, `route`, `listen --file`).
pub fn decide(text: &str, registry: &Registry, running: &Running) -> Target {
    let cleaned = text.trim().trim_matches(['.', '!', '?']).trim();
    let r = rules();
    // "Where is the save button?" is not about an instrument: Freefall's.
    let tracked = track::parse_with(cleaned, registry)
        .filter(|request| !matches!(request, track::Request::Locate(name) if registry.resolve(name).is_none()));

    if about_tray(cleaned, registry) {
        if let Some(request) = tracked {
            return Target::Tracker(request);
        }
        // "Focus on the Kocher" is following it.
        let what = r.lock_on.captures(cleaned).and_then(|m| registry.resolve(&m["what"]));
        return what.map_or(Target::Freefall, |m| Target::Tracker(track::Request::Track(vec![m.canonical_name])));
    }

    let request = parse(cleaned);
    match request {
        Some(Request::Start) => return Target::Vision(Request::Start),
        // "Stop the camera" may mean the tracker's: never say it is off while it is on.
        Some(Request::Stop) => {
            let tray = !(running.bridge)() && r.explicit_webcam_only(cleaned) && (running.tray_camera)();
            return if tray { Target::Tracker(track::Request::Stop) } else { Target::Vision(Request::Stop) };
        }
        _ => {}
    }
    // Clearing the focus is also how the tray camera is switched off: that comes first.
    if matches!(request, Some(Request::ClearFocus)) {
        return if (running.bridge)() && !(running.tray_camera)() {
            Target::Vision(Request::ClearFocus)
        } else {
            tracked.map_or(Target::Freefall, Target::Tracker)
        };
    }
    let Some(Request::Ask(question)) = request else {
        return tracked.map_or(Target::Freefall, Target::Tracker);
    };
    // "Lock on to the pen" is the tracker's too: object-detection only when it runs.
    let focus = r.focus_cmd.is_match(cleaned);
    if let Some(request) = tracked {
        return if focus && (running.bridge)() { Target::Vision(Request::Ask(question)) } else { Target::Tracker(request) };
    }
    // A camera is switched on only for a request that is plainly about it:
    // "how many emails do I have" is not.
    let may_start = r.holding_or_hand.is_match(cleaned)
        || r.lock_on.is_match(cleaned)
        || (r.explicit_webcam.is_match(cleaned) && r.webcam_query.is_match(cleaned));
    if may_start || (running.bridge)() {
        Target::Vision(Request::Ask(question))
    } else {
        Target::Freefall
    }
}

impl Rules {
    fn explicit_webcam_only(&self, text: &str) -> bool {
        let text = text.to_lowercase();
        self.explicit_webcam.is_match(&text) && (text.contains("camera") || text.contains("webcam"))
    }
}

/// Lightweight check whether the `object-detection/` bridge is currently listening.
pub fn is_bridge_alive() -> bool {
    ask(&json!({"cmd": "ping"}), Duration::from_millis(200)).is_some()
}

/// Parse requests meant for `object-detection/`; returns None for all normal Sankalpa tasks.
pub fn parse(text: &str) -> Option<Request> {
    let cleaned = text.trim().trim_matches(['.', '!', '?']).trim();
    if cleaned.is_empty() {
        return None;
    }
    let r = rules();
    if !r.non_vision_camera.is_match(cleaned) {
        if r.start_cmd.is_match(cleaned) {
            return Some(Request::Start);
        }
        if r.stop_cmd.is_match(cleaned) {
            return Some(Request::Stop);
        }
    }
    if r.clear_focus.is_match(cleaned) {
        return Some(Request::ClearFocus);
    }
    // Keep desktop/screen requests on Freefall unless webcam/camera is mentioned.
    if r.explicit_screen.is_match(cleaned) && !r.explicit_webcam.is_match(cleaned) {
        return None;
    }
    if r.focus_cmd.is_match(cleaned) {
        return Some(Request::Ask(cleaned.to_string()));
    }
    if r.non_vision_camera.is_match(cleaned) {
        return None;
    }
    if r.holding_or_hand.is_match(cleaned) || r.webcam_query.is_match(cleaned) || r.explicit_webcam.is_match(cleaned) {
        return Some(Request::Ask(cleaned.to_string()));
    }
    None
}

pub fn ask_port(port: u16, message: &Value, timeout: Duration) -> Option<Value> {
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(350)).ok()?;
    let _ = stream.set_read_timeout(Some(timeout));
    let line = message.to_string() + "\n";
    stream.write_all(line.as_bytes()).ok()?;
    let mut reply = String::new();
    BufReader::new(stream).read_line(&mut reply).ok()?;
    serde_json::from_str(&reply).ok()
}

pub fn ask(message: &Value, timeout: Duration) -> Option<Value> {
    ask_port(port(), message, timeout)
}

pub fn start_app() -> Result<(), String> {
    if is_bridge_alive() {
        return Ok(());
    }
    if track::camera_on() {
        return Err("the tray camera is on: say \"clear focus\" first".into());
    }
    let dir = paths::vision_dir().ok_or_else(|| {
        "object-detection folder not found inside Sankalpa (expected object-detection/main.py or SANKALPA_VISION_DIR)"
            .to_string()
    })?;
    let python = paths::vision_python(&dir);
    // One at a time, and never a second copy beside one that is still loading.
    static STARTED: Mutex<Option<Child>> = Mutex::new(None);
    let mut started = STARTED.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if is_bridge_alive() {
        return Ok(());
    }
    let loading = started.as_mut().is_some_and(|child| matches!(child.try_wait(), Ok(None)));
    if !loading {
        *started = Some(spawn_app(&dir, &python)?);
    }

    let deadline = Instant::now() + Duration::from_secs(30);
    while Instant::now() < deadline {
        if ask(&json!({"cmd": "ping"}), Duration::from_millis(400)).is_some_and(|r| r["ok"].as_bool() == Some(true)) {
            return Ok(());
        }
        if let Some(status) = started.as_mut().and_then(|child| child.try_wait().ok().flatten()) {
            *started = None;
            return Err(format!("object detection stopped while starting ({status}); see state/vision-bridge.log"));
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    Err("object detection is still loading (the first start downloads its models); try again shortly".into())
}

fn spawn_app(dir: &Path, python: &Path) -> Result<Child, String> {
    let log = paths::open_log("vision-bridge.log").map_err(|err| format!("state/vision-bridge.log: {err}"))?;
    let mut cmd = Command::new(python);
    cmd.current_dir(dir)
        .arg(dir.join("main.py"))
        .args(["--bridge-port", &port().to_string()])
        .stdin(Stdio::null())
        .stdout(log.try_clone().map_err(|e| e.to_string())?)
        .stderr(log);
    crate::proc::detach(&mut cmd);
    cmd.spawn().map_err(|err| format!("failed to launch object-detection ({}): {err}", python.display()))
}

pub fn dispatch(request: &Request, auto_start: bool) -> Value {
    match request {
        Request::Start => match start_app() {
            Ok(()) => json!({"ok": true, "answer": "Object detection is now running."}),
            Err(error) => json!({"ok": false, "error": error}),
        },
        Request::Stop => match ask(&json!({"cmd": "quit"}), Duration::from_secs(3)) {
            Some(reply) => json!({
                "ok": reply["ok"].as_bool().unwrap_or(true),
                "answer": "Stopped object detection."
            }),
            None => json!({"ok": true, "answer": "Object detection is already stopped."}),
        },
        Request::ClearFocus => {
            if let Some(reply) = ask(&json!({"cmd": "clear_focus"}), Duration::from_secs(4)) {
                return reply;
            }
            json!({"ok": false, "error": "Object detection is not running yet."})
        }
        Request::Ask(text) => {
            let msg = json!({"cmd": "ask", "text": text, "speak": false, "force_speak": false});
            if let Some(reply) = ask(&msg, Duration::from_secs(6)) {
                return reply;
            }
            if auto_start {
                if let Err(err) = start_app() {
                    return json!({"ok": false, "error": err});
                }
                for _ in 0..40 {
                    if let Some(state) = ask(&json!({"cmd": "ping"}), Duration::from_millis(400)) {
                        if state["camera_ready"].as_bool() == Some(true) {
                            break;
                        }
                    }
                    std::thread::sleep(Duration::from_millis(250));
                }
                if let Some(reply) = ask(&msg, Duration::from_secs(6)) {
                    return reply;
                }
            }
            json!({"ok": false, "error": "Object detection is not running. Say start object detection first."})
        }
    }
}

pub fn main(args: &[String]) -> i32 {
    let reply = match args.first().map(String::as_str) {
        None | Some("-h" | "--help") => {
            println!("usage: sankalpa vision TEXT... | --status | --start | --stop | --clear-focus | --parse TEXT");
            return if args.is_empty() { 2 } else { 0 };
        }
        Some("--parse") => {
            println!("{:?}", parse(&args[1..].join(" ")));
            return 0;
        }
        Some("--status") => ask(&json!({"cmd": "status"}), Duration::from_secs(2))
            .unwrap_or_else(|| json!({"ok": true, "running": false})),
        Some("--start") => dispatch(&Request::Start, true),
        Some("--stop") => dispatch(&Request::Stop, false),
        Some("--clear-focus") => dispatch(&Request::ClearFocus, false),
        Some(_) => dispatch(&Request::Ask(args.join(" ")), false),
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
    use std::net::TcpListener;

    #[test]
    fn routes_object_detection_without_touching_screen_or_desktop_tasks() {
        assert_eq!(parse("start object detection"), Some(Request::Start));
        assert_eq!(parse("Open my camera"), Some(Request::Start));
        assert_eq!(parse("open webcam"), Some(Request::Start));
        assert_eq!(parse("stop object detection"), Some(Request::Stop));
        assert_eq!(parse("close my camera"), Some(Request::Stop));
        assert_eq!(parse("clear focus"), Some(Request::ClearFocus));
        assert_eq!(parse("remove the focus"), Some(Request::ClearFocus));
        assert_eq!(parse("focus on black pen"), Some(Request::Ask("focus on black pen".into())));
        assert_eq!(parse("lock on to black pen"), Some(Request::Ask("lock on to black pen".into())));
        assert_eq!(parse("Am I holding a pen?"), Some(Request::Ask("Am I holding a pen".into())));
        assert_eq!(parse("How many pens can you see?"), Some(Request::Ask("How many pens can you see".into())));
        assert_eq!(parse("What colors do you see?"), Some(Request::Ask("What colors do you see".into())));

        // Original Sankalpa features stay on Freefall untouched.
        assert_eq!(parse("open camera settings"), None);
        assert_eq!(parse("what is on my screen?"), None);
        assert_eq!(parse("Draw a box around the Start button"), None);
        assert_eq!(parse("Open Notepad and type hello"), None);
        assert_eq!(parse("What time does the clock show?"), None);
    }

    const OFF: Running = Running { bridge: || false, tray_camera: || false };
    const BRIDGE: Running = Running { bridge: || true, tray_camera: || false };
    const TRAY: Running = Running { bridge: || false, tray_camera: || true };
    const BOTH: Running = Running { bridge: || true, tray_camera: || true };

    fn asks(text: &str, running: &Running) -> bool {
        matches!(decide(text, &Registry::default(), running), Target::Vision(Request::Ask(_)))
    }

    #[test]
    fn the_tray_is_never_answered_by_object_detection() {
        let registry = Registry::parse(
            r#"{"active_kit": "k", "instruments": {"kocher_clamp": {"canonical_name": "Kocher clamp", "spoken_aliases": ["kocher"]}}}"#,
        );
        for said in ["how many kochers are there", "how many clamps can you see", "am I holding a Kocher", "are there any instruments"] {
            assert_eq!(decide(said, &registry, &BRIDGE), Target::Freefall, "{said}");
        }
        for said in ["lock pre-op count", "verify post-op count", "recount", "count the tray", "where is the Kocher?"] {
            assert!(matches!(decide(said, &registry, &BRIDGE), Target::Tracker(_)), "{said}");
        }
        assert_eq!(
            decide("focus on the Kocher", &registry, &BRIDGE),
            Target::Tracker(track::Request::Track(vec!["Kocher clamp".into()]))
        );
        assert_eq!(decide("where is the save button?", &registry, &OFF), Target::Freefall);
    }

    #[test]
    fn a_camera_is_only_switched_on_when_asked_for() {
        for said in ["how many emails do I have", "is there a meeting today", "search for a camera", "show only unread mail"] {
            assert!(!asks(said, &OFF), "{said}");
        }
        for said in ["am I holding a pen?", "focus on black pen", "what is in front of the camera?"] {
            assert!(asks(said, &OFF), "{said}");
        }
        assert!(asks("how many pens can you see?", &BRIDGE));
        assert_eq!(decide("focus on the browser", &Registry::default(), &OFF), Target::Freefall);
    }

    #[test]
    fn focus_and_stop_reach_the_one_that_runs() {
        let none = Registry::default();
        let go = |said: &str, running: &Running| decide(said, &none, running);
        assert_eq!(go("clear focus", &OFF), Target::Tracker(track::Request::ClearFocus));
        assert_eq!(go("clear focus", &BRIDGE), Target::Vision(Request::ClearFocus));
        assert_eq!(go("clear focus", &BOTH), Target::Tracker(track::Request::ClearFocus));
        assert_eq!(go("show all my windows", &BRIDGE), Target::Freefall);
        assert_eq!(go("stop the camera", &TRAY), Target::Tracker(track::Request::Stop));
        assert_eq!(go("stop the camera", &BRIDGE), Target::Vision(Request::Stop));
        assert_eq!(go("stop object detection", &TRAY), Target::Vision(Request::Stop));
        assert_eq!(go("lock on to the pen", &OFF), Target::Tracker(track::Request::Track(vec!["pen".into()])));
        assert!(asks("lock on to the pen", &BRIDGE));
        assert_eq!(go("start object detection", &OFF), Target::Vision(Request::Start));
    }

    #[test]
    fn ask_port_roundtrips_json() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            if let Ok((mut conn, _)) = listener.accept() {
                let mut req = String::new();
                let mut reader = BufReader::new(conn.try_clone().unwrap());
                let _ = reader.read_line(&mut req);
                let _ = conn.write_all(b"{\"ok\":true,\"answer\":\"Yes, you are holding a black pen.\"}\n");
            }
        });
        let reply = ask_port(port, &json!({"cmd": "ask", "text": "Am I holding a pen?"}), Duration::from_secs(2)).unwrap();
        assert_eq!(reply["answer"], "Yes, you are holding a black pen.");
    }
}
