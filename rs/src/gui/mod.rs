//! What Sankalpa shows on screen: the answer toast, the Allow / Deny
//! question and the drawing overlay. What to show is decided here, the same
//! on every OS; `linux` (GTK layer-shell) and `windows` (Win32) only draw.

use serde_json::Value;

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
pub use linux::{confirm, overlay, toast};

#[cfg(windows)]
mod windows;
#[cfg(windows)]
pub use windows::{confirm, overlay, toast};

/// The overlay's ink: orange, as Freefall draws on the Mac.
pub const INK: (f64, f64, f64) = (1.0, 0.45, 0.05);
/// Tracking boxes go away when no new set came for this long.
pub const TRACKS_STALE_S: f64 = 2.0;

#[derive(Debug, Clone, PartialEq)]
pub struct TrackBox {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    pub label: String,
    /// Another name scored nearly as high on this box: a person should look.
    pub verify: bool,
    pub candidates: Vec<String>,
    /// A hand is on it.
    pub held: bool,
    /// Seen in this very frame; false for a box kept a moment for looks only.
    pub fresh: bool,
    /// An enrolled instrument's track number ("correct number 3 to ...").
    pub id: Option<u64>,
    /// The look-alike verifier's word on it: "VERIFIED", "UNVERIFIED" or "".
    pub status: String,
}

impl TrackBox {
    /// The name tag: the name, and what to check.
    pub fn tag(&self) -> String {
        let mut tag = match self.id {
            Some(id) => format!("#{id} {}", self.label),
            None => self.label.clone(),
        };
        if self.status == "UNVERIFIED" {
            tag += " · UNVERIFIED";
            if !self.candidates.is_empty() {
                tag += &format!(" ({})", self.candidates.join(" / "));
            }
        } else if self.verify {
            tag += " · VERIFY";
            if !self.candidates.is_empty() {
                tag += &format!(" ({})", self.candidates.join(" / "));
            }
        }
        if self.held {
            tag += " · HELD";
        }
        tag
    }
}

/// The tracker's tally, sent with its boxes.
#[derive(Debug, Clone, PartialEq)]
pub struct Hud {
    /// Things counted (seen steadily, never a lingering box).
    pub count: u64,
    pub verify: u64,
    pub unverified: u64,
    /// The enrolment's next step, while one runs.
    pub enroll: String,
    /// None when hands are not watched.
    pub tray_clear: Option<bool>,
}

impl Hud {
    /// The HUD line (src/tracker.py's `hud_text` says it the same way).
    pub fn text(&self) -> String {
        let mut parts = vec![format!("{} OBJECT{}", self.count, if self.count == 1 { "" } else { "S" })];
        if self.verify > 0 {
            parts.push(format!("{} TO VERIFY", self.verify));
        }
        if self.unverified > 0 {
            parts.push(format!("{} UNVERIFIED", self.unverified));
        }
        match self.tray_clear {
            Some(true) => parts.push("TRAY CLEAR".into()),
            Some(false) => parts.push("HANDS IN FRAME".into()),
            None => {}
        }
        if !self.enroll.is_empty() {
            parts.push(self.enroll.clone());
        }
        parts.join("  |  ")
    }
}

/// One line of the overlay's input, in global screen points.
#[derive(Debug, Clone, PartialEq)]
pub enum Drawing {
    Rect { x: f64, y: f64, w: f64, h: f64 },
    Circle { x: f64, y: f64, r: f64 },
    Arrow { x1: f64, y1: f64, x2: f64, y2: f64 },
    Point { x: f64, y: f64, label: String },
    Clear,
    /// The live tracker's boxes, and its tally when it sends one: each set replaces the last.
    Tracks(Vec<TrackBox>, Option<Hud>),
}

fn number(d: &Value, key: &str) -> Option<f64> {
    d.get(key)?.as_f64().filter(|v| v.is_finite())
}

fn label(d: &Value, most: usize) -> String {
    d.get("label").and_then(Value::as_str).map(|s| s.trim().chars().take(most).collect()).unwrap_or_default()
}

impl Drawing {
    /// A drawing from a JSON line; None for anything that is not one.
    pub fn parse(line: &str) -> Option<Drawing> {
        let d: Value = serde_json::from_str(line).ok()?;
        let n = |key: &str| number(&d, key);
        Some(match d.get("shape")?.as_str()? {
            "clear" => Drawing::Clear,
            "rect" => Drawing::Rect { x: n("x")?, y: n("y")?, w: n("w")?, h: n("h")? },
            "circle" => Drawing::Circle { x: n("x")?, y: n("y")?, r: n("r")? },
            "arrow" => Drawing::Arrow { x1: n("x1")?, y1: n("y1")?, x2: n("x2")?, y2: n("y2")? },
            "point" => Drawing::Point { x: n("x")?, y: n("y")?, label: label(&d, 80) },
            "tracks" => {
                let mut boxes = Vec::new();
                for b in d.get("boxes").and_then(Value::as_array).map(Vec::as_slice).unwrap_or_default() {
                    boxes.push(TrackBox {
                        x: number(b, "x")?,
                        y: number(b, "y")?,
                        w: number(b, "w")?,
                        h: number(b, "h")?,
                        label: label(b, 40),
                        verify: b.get("verify").and_then(Value::as_bool).unwrap_or(false),
                        candidates: b
                            .get("candidates")
                            .and_then(Value::as_array)
                            .map(|c| c.iter().filter_map(Value::as_str).take(3).map(|s| s.chars().take(30).collect()).collect())
                            .unwrap_or_default(),
                        held: b.get("held").and_then(Value::as_str) == Some("HELD"),
                        fresh: b.get("fresh").and_then(Value::as_bool).unwrap_or(true),
                        id: b.get("id").and_then(Value::as_u64),
                        status: b.get("status").and_then(Value::as_str).unwrap_or_default().chars().take(12).collect(),
                    });
                }
                boxes.truncate(16);
                let hud = d.get("hud").filter(|h| h.is_object()).map(|h| Hud {
                    count: h.get("count").and_then(Value::as_u64).unwrap_or(0),
                    verify: h.get("verify").and_then(Value::as_u64).unwrap_or(0),
                    unverified: h.get("unverified").and_then(Value::as_u64).unwrap_or(0),
                    enroll: h.get("enroll").and_then(Value::as_str).unwrap_or_default().chars().take(120).collect(),
                    tray_clear: h.get("tray_clear").and_then(Value::as_bool),
                });
                Drawing::Tracks(boxes, hud)
            }
            _ => return None,
        })
    }
}

/// The toast's letter size: a short answer is shown large.
pub fn font_px(text: &str) -> i32 {
    match text.trim().chars().count() {
        0..=16 => 72,
        17..=40 => 48,
        41..=100 => 34,
        101..=220 => 26,
        _ => 21,
    }
}

/// How long a toast stays: longer answers get more reading time.
pub fn toast_seconds(text: &str, base: f64) -> f64 {
    let extra = ((text.chars().count() as f64 - 90.0) / 45.0).max(0.0);
    (base.max(3.0) + extra).min(12.0)
}

/// `--title T --duration S --opacity O TEXT...` of the toast command.
pub fn toast_args(args: &[String], default_title: &str, base: f64, default_opacity: f64) -> (String, f64, f64, String) {
    let (mut title, mut duration, mut opacity) = (default_title.to_string(), None, default_opacity);
    let mut words = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let value = args.get(i + 1);
        match (args[i].as_str(), value) {
            ("--title", Some(v)) => title = v.clone(),
            ("--duration", Some(v)) => duration = v.parse().ok(),
            ("--opacity", Some(v)) => opacity = v.parse().unwrap_or(default_opacity),
            _ => {
                words.push(args[i].clone());
                i += 1;
                continue;
            }
        }
        i += 2;
    }
    let text = words.join(" ").trim().to_string();
    let seconds = duration.unwrap_or_else(|| toast_seconds(&text, base));
    (title, seconds, opacity, text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drawings_are_read_and_junk_is_not() {
        assert_eq!(
            Drawing::parse(r#"{"shape":"rect","x":1,"y":2,"w":3,"h":4}"#),
            Some(Drawing::Rect { x: 1.0, y: 2.0, w: 3.0, h: 4.0 })
        );
        assert_eq!(
            Drawing::parse(r#"{"shape":"point","x":1,"y":2,"label":" Save "}"#),
            Some(Drawing::Point { x: 1.0, y: 2.0, label: "Save".into() })
        );
        assert_eq!(Drawing::parse(r#"{"shape":"clear"}"#), Some(Drawing::Clear));
        let pen = TrackBox {
            x: 1.0,
            y: 2.0,
            w: 3.0,
            h: 4.0,
            label: "pen".into(),
            verify: false,
            candidates: vec![],
            held: false,
            fresh: true,
            id: None,
            status: String::new(),
        };
        let tracks = Drawing::parse(r#"{"shape":"tracks","boxes":[{"x":1,"y":2,"w":3,"h":4,"label":"pen"}]}"#);
        assert_eq!(tracks, Some(Drawing::Tracks(vec![pen.clone()], None)));
        assert_eq!(Drawing::parse(r#"{"shape":"tracks"}"#), Some(Drawing::Tracks(vec![], None)));
        // The tracker's newer fields: VERIFY, HELD, a box kept for looks, the HUD.
        let line = r#"{"shape":"tracks","boxes":[{"x":1,"y":2,"w":3,"h":4,"label":"pen","verify":true,"candidates":["pencil"],"held":"HELD","fresh":false}],"hud":{"count":1,"fresh":0,"verify":1,"tray_clear":false}}"#;
        let Some(Drawing::Tracks(boxes, Some(hud))) = Drawing::parse(line) else { panic!("{line}") };
        let want = TrackBox { verify: true, candidates: vec!["pencil".into()], held: true, fresh: false, ..pen };
        assert_eq!(boxes, vec![want]);
        assert_eq!(boxes[0].tag(), "pen · VERIFY (pencil) · HELD");
        assert_eq!(hud.text(), "1 OBJECT  |  1 TO VERIFY  |  HANDS IN FRAME");
        let hud = Hud { count: 3, verify: 0, unverified: 0, enroll: String::new(), tray_clear: Some(true) };
        assert_eq!(hud.text(), "3 OBJECTS  |  TRAY CLEAR");
        // An enrolled instrument the verifier is not sure of, and an enrolment under way.
        let line = r#"{"shape":"tracks","boxes":[{"x":1,"y":2,"w":3,"h":4,"label":"DeBakey forceps","id":7,"status":"UNVERIFIED","verify":true,"candidates":["Adson forceps?"]}],"hud":{"count":1,"unverified":1,"enroll":"View 2/4 taken","tray_clear":true}}"#;
        let Some(Drawing::Tracks(boxes, Some(hud))) = Drawing::parse(line) else { panic!("{line}") };
        assert_eq!(boxes[0].tag(), "#7 DeBakey forceps · UNVERIFIED (Adson forceps?)");
        assert_eq!(hud.text(), "1 OBJECT  |  1 UNVERIFIED  |  TRAY CLEAR  |  View 2/4 taken");
        for junk in ["", "junk", "[]", r#"{"shape":"rect","x":1}"#, r#"{"shape":"star"}"#, r#"{"shape":"circle","x":"a","y":1,"r":2}"#] {
            assert_eq!(Drawing::parse(junk), None, "{junk}");
        }
    }

    #[test]
    fn short_answers_are_large_and_long_ones_stay_longer() {
        assert_eq!((font_px("3 pm"), font_px(&"x".repeat(60)), font_px(&"x".repeat(500))), (72, 34, 21));
        assert_eq!(toast_seconds("hi", 6.0), 6.0);
        assert_eq!(toast_seconds(&"x".repeat(180), 6.0), 8.0);
        assert_eq!(toast_seconds(&"x".repeat(5000), 6.0), 12.0);
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert_eq!(
            toast_args(&s(&["--title", "T", "--duration", "4", "It", "is", "3 pm"]), "Sankalpa", 6.0, 0.56),
            ("T".into(), 4.0, 0.56, "It is 3 pm".into())
        );
        assert_eq!(toast_args(&s(&["hello"]), "Sankalpa", 6.0, 0.56), ("Sankalpa".into(), 6.0, 0.56, "hello".into()));
    }
}
