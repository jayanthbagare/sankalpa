//! Thin bridge between Sankalpa and its integrated `object-detection/` component (`src/vision_bridge.py`).
//!
//! Keeps all of Sankalpa's native tracking, enrollment, and Freefall features intact
//! while letting voice commands start/stop `object-detection/` and route webcam
//! holding/focus/count queries over loopback TCP (`127.0.0.1:47614` or `SANKALPA_VISION_PORT`).

use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use regex::Regex;
use serde_json::{json, Value};

use crate::paths;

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
                r"\b(?:clear\s+(?:the\s+)?focus|remove\s+(?:the\s+)?focus|reset\s+(?:the\s+)?focus|turn\s+off\s+(?:the\s+)?focus|disable\s+(?:the\s+)?focus|stop\s+focusing|unfocus|exit\s+focus|cancel\s+focus|no\s+focus|normal\s+mode|show\s+all(?:\s+(?:colors?|objects?|items?|things?|everything))?|show\s+everything)\b",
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
        }
    })
}

/// True when `text` is an explicit `object-detection/` lifecycle or focus-lock command
/// that must run before screen `track` heuristics intercept phrases like `lock on to ...`.
pub fn is_explicit_vision_command(text: &str) -> bool {
    let cleaned = text.trim().trim_matches(['.', '!', '?']).trim();
    if cleaned.is_empty() {
        return false;
    }
    let r = rules();
    if !r.non_vision_camera.is_match(cleaned) && (r.start_cmd.is_match(cleaned) || r.stop_cmd.is_match(cleaned)) {
        return true;
    }
    r.focus_cmd.is_match(cleaned)
}

/// True when `text` asks to clear/exit focus (routed to `vision` only if active;
/// otherwise native `track::Request::ClearFocus` handles it).
pub fn is_clear_focus(text: &str) -> bool {
    let cleaned = text.trim().trim_matches(['.', '!', '?']).trim();
    !cleaned.is_empty() && rules().clear_focus.is_match(cleaned)
}

/// True when `text` is an explicit vision command or clear-focus request.
#[cfg_attr(not(test), allow(dead_code))]
pub fn is_priority_command(text: &str) -> bool {
    is_explicit_vision_command(text) || is_clear_focus(text)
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
    if r.focus_cmd.is_match(cleaned) {
        return Some(Request::Ask(cleaned.to_string()));
    }
    // Keep desktop/screen questions on Freefall unless webcam/camera is mentioned.
    if r.explicit_screen.is_match(cleaned) && !r.explicit_webcam.is_match(cleaned) {
        return None;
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
    let dir = paths::vision_dir().ok_or_else(|| {
        "object-detection folder not found inside Sankalpa (expected object-detection/main.py or SANKALPA_VISION_DIR)"
            .to_string()
    })?;
    let python = paths::vision_python(&dir);
    let log_dir = paths::state_dir();
    let _ = std::fs::create_dir_all(&log_dir);
    let log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_dir.join("vision-bridge.log"))
        .map_err(|err| format!("state/vision-bridge.log: {err}"))?;

    let mut cmd = Command::new(&python);
    cmd.current_dir(&dir)
        .arg(dir.join("main.py"))
        .args(["--bridge-port", &port().to_string()])
        .stdin(Stdio::null())
        .stdout(log.try_clone().map_err(|e| e.to_string())?)
        .stderr(log);
    crate::proc::detach(&mut cmd);
    cmd.spawn()
        .map_err(|err| format!("failed to launch object-detection ({}): {err}", python.display()))?;

    let deadline = Instant::now() + Duration::from_secs(30);
    while Instant::now() < deadline {
        if let Some(reply) = ask(&json!({"cmd": "ping"}), Duration::from_millis(400)) {
            if reply["ok"].as_bool() == Some(true) {
                return Ok(());
            }
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    Err("object-detection did not open its bridge in time; check state/vision-bridge.log".into())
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
        assert!(is_explicit_vision_command("lock on to black pen"));
        assert!(!is_explicit_vision_command("clear focus"));
        assert!(is_clear_focus("clear focus"));
        assert!(is_priority_command("lock on to black pen"));
        assert!(!is_priority_command("track the pen"));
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
