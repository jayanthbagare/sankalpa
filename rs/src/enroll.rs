//! `sankalpa enroll`: teach the tracker a new instrument from the camera,
//! by showing it 3-5 times (src/tracker.py runs the steps and the HUD; this
//! sends the request and follows it), and look after the instrument library.

use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::instruments::Registry;
use crate::track;

pub const USAGE: &str = "usage: sankalpa enroll --name NAME [--alias A1,A2] [--expected N] [--kit KIT] [--length-mm MM]
                       [--shots 3-5] [--source /dev/video0] [--no-wait]
       sankalpa enroll --list | --use-kit KIT | --reload | --status | --cancel
  Place the instrument alone on the mat, hands away: a view is taken when it is still.
  Turn or flip it between views. Then it is tested: say \"Sankalpa, track NAME\".";

#[derive(Debug, Clone, PartialEq)]
pub struct EnrollArgs {
    pub name: String,
    pub aliases: Vec<String>,
    pub expected: u32,
    pub kit: Option<String>,
    pub length_mm: Option<f64>,
    pub shots: Option<u32>,
    pub source: Option<String>,
    pub wait: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    Enroll(EnrollArgs),
    List,
    UseKit(String),
    Reload,
    Status,
    Cancel,
}

/// The command line, or what is wrong with it.
pub fn parse(args: &[String]) -> Result<Command, String> {
    match args.first().map(String::as_str) {
        Some("--list") => return Ok(Command::List),
        Some("--reload") => return Ok(Command::Reload),
        Some("--status") => return Ok(Command::Status),
        Some("--cancel") => return Ok(Command::Cancel),
        Some("--use-kit") => {
            return args.get(1).filter(|k| !k.starts_with("--")).map(|k| Command::UseKit(k.clone())).ok_or("--use-kit needs a kit".into())
        }
        _ => {}
    }
    let mut out = EnrollArgs {
        name: String::new(),
        aliases: Vec::new(),
        expected: 1,
        kit: None,
        length_mm: None,
        shots: None,
        source: None,
        wait: true,
    };
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        if flag == "--no-wait" {
            out.wait = false;
            i += 1;
            continue;
        }
        let value = args.get(i + 1).ok_or_else(|| format!("{flag} needs a value"))?;
        match flag {
            "--name" => out.name = value.trim().to_string(),
            "--alias" | "--aliases" => {
                out.aliases.extend(value.split(',').map(str::trim).filter(|a| !a.is_empty()).map(String::from));
            }
            "--expected" => out.expected = value.parse().map_err(|_| format!("--expected {value}: not a count"))?,
            "--kit" => out.kit = Some(value.trim().to_string()),
            "--length-mm" => {
                let mm: f64 = value.parse().map_err(|_| format!("--length-mm {value}: not a length"))?;
                if !(mm.is_finite() && mm > 0.0) {
                    return Err(format!("--length-mm {value}: not a length"));
                }
                out.length_mm = Some(mm);
            }
            "--shots" => {
                let n: u32 = value.parse().map_err(|_| format!("--shots {value}: not a number"))?;
                if !(3..=5).contains(&n) {
                    return Err("--shots: 3 to 5 views".into());
                }
                out.shots = Some(n);
            }
            "--source" => out.source = Some(value.clone()),
            other => return Err(format!("unknown option {other}")),
        }
        i += 2;
    }
    if out.name.is_empty() {
        return Err("--name is needed".into());
    }
    Ok(Command::Enroll(out))
}

impl EnrollArgs {
    pub fn message(&self) -> Value {
        let mut m = json!({"cmd": "enroll", "name": self.name, "aliases": self.aliases, "expected": self.expected});
        for (key, value) in [
            ("kit", self.kit.as_ref().map(|v| json!(v))),
            ("length_mm", self.length_mm.map(|v| json!(v))),
            ("shots", self.shots.map(|v| json!(v))),
            ("source", self.source.as_ref().map(|v| json!(v))),
        ] {
            if let Some(value) = value {
                m[key] = value;
            }
        }
        m
    }
}

fn print(reply: &Value) -> i32 {
    println!("{}", serde_json::to_string_pretty(reply).unwrap_or_default());
    i32::from(reply["ok"].as_bool() != Some(true))
}

/// Print the enrolment's steps as the tracker reports them, until it is
/// saved and under test (or fails, or is left).
fn follow() -> i32 {
    let started = Instant::now();
    let mut said = String::new();
    while started.elapsed() < Duration::from_secs(600) {
        let status = track::send(&json!({"cmd": "status"}), false);
        let Some(enroll) = status.get("enroll").filter(|e| e.is_object()) else {
            println!("the enrolment ended");
            return 1;
        };
        let line = format!(
            "[{}/{}] {}",
            enroll["views"].as_u64().unwrap_or(0),
            enroll["of"].as_u64().unwrap_or(0),
            enroll["message"].as_str().unwrap_or_default()
        );
        if line != said {
            println!("{line}");
            said = line;
        }
        match enroll["phase"].as_str() {
            Some("test") => {
                println!("enrolled. Live test running: say \"Sankalpa, track {}\"", enroll["name"].as_str().unwrap_or("it"));
                return 0;
            }
            Some("failed") => return 1,
            _ => {}
        }
        std::thread::sleep(Duration::from_millis(400));
    }
    1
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
        Command::List => {
            let reply = track::send(&json!({"cmd": "kit"}), false);
            if reply.get("instruments").is_some() {
                return print(&reply);
            }
            // No daemon: the registry on disk.
            let registry = Registry::load();
            println!("active kit: {}", registry.active_kit);
            for inst in &registry.instruments {
                println!("  {} ({}): {}", inst.canonical_name, inst.id, inst.aliases.join(", "));
            }
            0
        }
        Command::UseKit(kit) => print(&track::send(&json!({"cmd": "kit", "use": kit}), true)),
        Command::Reload => print(&track::send(&json!({"cmd": "reload"}), false)),
        Command::Status => print(&track::send(&json!({"cmd": "status"}), false)["enroll"]),
        Command::Cancel => print(&track::send(&json!({"cmd": "stop"}), false)),
        Command::Enroll(e) => {
            let reply = track::send(&e.message(), true);
            if reply["ok"].as_bool() != Some(true) || !e.wait {
                return print(&reply);
            }
            println!("enrolling {} ({}): {}", e.name, e.kit.as_deref().unwrap_or("active kit"), reply["enrolling"]["message"].as_str().unwrap_or(""));
            follow()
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
    fn enroll_arguments() {
        let got = parse(&s(&["--name", "Metzenbaum scissors", "--alias", "metz, metzenbaum,fine scissors", "--expected", "2", "--kit", "general_laparotomy"]));
        let Ok(Command::Enroll(e)) = got else { panic!("{got:?}") };
        assert_eq!(e.name, "Metzenbaum scissors");
        assert_eq!(e.aliases, s(&["metz", "metzenbaum", "fine scissors"]));
        assert_eq!((e.expected, e.kit.as_deref(), e.wait), (2, Some("general_laparotomy"), true));
        assert_eq!(
            e.message(),
            json!({"cmd": "enroll", "name": "Metzenbaum scissors", "aliases": ["metz", "metzenbaum", "fine scissors"],
                   "expected": 2, "kit": "general_laparotomy"})
        );
        let got = parse(&s(&["--name", "fork", "--length-mm", "190", "--shots", "5", "--source", "/dev/video0", "--alias", "a", "--alias", "b", "--no-wait"]));
        let Ok(Command::Enroll(e)) = got else { panic!("{got:?}") };
        assert_eq!((e.length_mm, e.shots, e.source.as_deref(), e.aliases.len(), e.wait), (Some(190.0), Some(5), Some("/dev/video0"), 2, false));
        assert_eq!(e.message()["source"], "/dev/video0");
        assert_eq!(e.message()["expected"], 1);
    }

    #[test]
    fn bad_enroll_arguments_are_said() {
        for (args, error) in [
            (&["--alias", "x"][..], "--name is needed"),
            (&["--name"][..], "--name needs a value"),
            (&["--name", "x", "--expected", "two"][..], "not a count"),
            (&["--name", "x", "--shots", "2"][..], "3 to 5"),
            (&["--name", "x", "--shots", "6"][..], "3 to 5"),
            (&["--name", "x", "--length-mm", "-4"][..], "not a length"),
            (&["--name", "x", "--color", "red"][..], "unknown option --color"),
            (&["--use-kit"][..], "needs a kit"),
        ] {
            let got = parse(&s(args));
            assert!(got.as_ref().is_err_and(|e| e.contains(error)), "{args:?}: {got:?}");
        }
    }

    #[test]
    fn library_commands() {
        assert_eq!(parse(&s(&["--list"])), Ok(Command::List));
        assert_eq!(parse(&s(&["--use-kit", "demo_utensils"])), Ok(Command::UseKit("demo_utensils".into())));
        assert_eq!(parse(&s(&["--reload"])), Ok(Command::Reload));
        assert_eq!(parse(&s(&["--cancel"])), Ok(Command::Cancel));
    }
}
