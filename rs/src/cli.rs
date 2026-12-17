//! The desktop side of Sankalpa: an interactive prompt, the menu's "ask"
//! box, switching the listener on and off, the API keys from the shell's
//! files, and the screen-share picker that says yes to Freefall.

use std::io::{BufRead, IsTerminal, Write};
use std::path::Path;
use std::process::Command;

use regex::Regex;

use crate::config::Config;
use crate::{history, paths, sound};

const SERVICE: &str = "freefall-listener.service";
const MODES: [&str; 4] = ["dry-run", "guide", "background", "drive"];

/// `KEY=value` lines for API keys and FREEFALL_* settings in a shell file.
pub fn keys_in(text: &str) -> Vec<(String, String)> {
    let line_re =
        Regex::new(r"^\s*(?:export\s+)?([A-Z0-9_]*(?:API_KEY|FREEFALL_[A-Z0-9_]*))=(.+)$").expect("the key pattern");
    let mut found = Vec::new();
    for line in text.lines() {
        let Some(m) = line_re.captures(line) else { continue };
        let raw = m[2].trim();
        // A quoted value is taken whole; a bare one ends at a comment.
        let value = match raw.chars().next() {
            Some(q @ ('"' | '\'')) => raw[1..].split(q).next().unwrap_or("").to_string(),
            _ => raw.split('#').next().unwrap_or("").trim().to_string(),
        };
        if !value.is_empty() {
            found.push((m[1].to_string(), value));
        }
    }
    found
}

/// A service does not see what the shell exports: take the API keys from
/// ~/.zshrc, ~/.bashrc and ~/.config/freefall/env. What is already set stays.
pub fn load_keys() {
    let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) else { return };
    let home = Path::new(&home);
    for file in [home.join(".zshrc"), home.join(".bashrc"), home.join(".config").join("freefall").join("env")] {
        let Ok(text) = std::fs::read_to_string(file) else { continue };
        for (key, value) in keys_in(&text) {
            if std::env::var_os(&key).is_none_or(|v| v.is_empty()) {
                std::env::set_var(key, value);
            }
        }
    }
}

fn listening() -> bool {
    Command::new("systemctl").args(["--user", "is-active", "--quiet", SERVICE]).status().is_ok_and(|s| s.success())
}

pub fn toggle_listener(cfg: &Config) -> i32 {
    if cfg!(windows) {
        eprintln!("on Windows the listener is started with windows\\start-sankalpa.cmd and stopped by closing it");
        return 2;
    }
    let title = cfg.title();
    let (verb, heading, body, said) = if listening() {
        ("stop", "Freefall Listener Paused", format!("Stopped listening for “{title}”"), "stopped")
    } else {
        ("start", "Freefall Listener Active", format!("Listening for “{title}”"), "started")
    };
    let done = Command::new("systemctl").args(["--user", verb, SERVICE]).status();
    if !done.is_ok_and(|s| s.success()) {
        eprintln!("systemctl --user {verb} {SERVICE} failed");
        return 1;
    }
    sound::notify(cfg, heading, &body, false);
    println!("Freefall listener {said}.");
    0
}

fn run_task(mode: &str, text: &str, source: &str) {
    println!("\n\x1b[1;36m▸ Freefall [{mode}]\x1b[0m {text}\n");
    let source = std::env::var("SANKALPA_SOURCE").unwrap_or_else(|_| source.to_string());
    let _ = Command::new(paths::this_program())
        .args(["run", "--mode", mode, "--text", text])
        .env("SANKALPA_SOURCE", source)
        .env("SANKALPA_HEADLESS", "0")
        .status();
}

fn prompt(mode: &str) -> Option<String> {
    print!("\x1b[1;36m[{mode}] freefall › \x1b[0m");
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    match std::io::stdin().lock().read_line(&mut line) {
        Ok(n) if n > 0 => Some(line.trim().to_string()),
        _ => None,
    }
}

fn show_history() {
    let log = paths::state_dir().join("recent-requests.log");
    match std::fs::read_to_string(&log) {
        Ok(text) => print!("{text}"),
        Err(_) => println!("No Sankalpa requests logged yet ({}).", log.display()),
    }
}

pub fn session(cfg: &Config, mode: &str) -> i32 {
    let mut mode = mode.to_string();
    let title = cfg.title();
    let state = if cfg!(windows) {
        String::new()
    } else {
        format!(" ({} ({title}))", if listening() { "listening" } else { "paused" })
    };
    println!("\x1b[1;34m╭────────────────────────────────────────────────────╮\x1b[0m");
    println!("\x1b[1;34m│\x1b[0m \x1b[1mFreefall\x1b[0m  ·  Wake word: \x1b[1;33m{title}\x1b[0m{state}");
    println!("\x1b[1;34m│\x1b[0m Mode: \x1b[1;32m{mode}\x1b[0m  ·  /mode dry-run|guide|drive  ·  /q");
    println!("\x1b[1;34m╰────────────────────────────────────────────────────╯\x1b[0m\n");
    while let Some(input) = prompt(&mode) {
        match input.as_str() {
            "" => {}
            "/q" | "/quit" | "exit" | "quit" => break,
            "/listen" => {
                toggle_listener(cfg);
            }
            "/history" => show_history(),
            "/help" => println!("Commands: /mode dry-run|guide|drive, /listen, /history, /q"),
            other => match other.strip_prefix("/mode ") {
                Some(new) if MODES.contains(&new.trim()) => {
                    mode = new.trim().to_string();
                    println!("Switched mode to \x1b[1;32m{mode}\x1b[0m");
                }
                Some(_) => println!("Supported modes: {}", MODES.join(", ")),
                None => {
                    run_task(&mode, other, "interactive");
                    println!();
                }
            },
        }
    }
    0
}

/// One request in a terminal, then room for a follow-up.
pub fn task(cfg: &Config, mode: &str, text: &str) -> i32 {
    if text.is_empty() {
        return session(cfg, mode);
    }
    run_task(mode, text, "cli-run");
    println!("\n\x1b[2mType a follow-up request, or press Enter to close:\x1b[0m");
    if let Some(more) = prompt(mode).filter(|more| !more.is_empty()) {
        std::env::set_var("SANKALPA_SOURCE", "interactive");
        run_task(mode, &more, "interactive");
        return session(cfg, mode);
    }
    0
}

/// The menu's input box, then the request in a floating terminal.
pub fn ask(mode: &str) -> i32 {
    let out = Command::new("omarchy-menu-input").arg(format!("Freefall ({mode})")).args(["--width", "520"]).output();
    let text = out.map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_default();
    if text.is_empty() {
        return 0;
    }
    let started = Command::new("omarchy-launch-tui")
        .args(["--app-id=TUI.float", "--title=Freefall"])
        .arg(paths::this_program())
        .args(["task", "--mode", mode, &text])
        .env("SANKALPA_SOURCE", "menu-ask")
        .status();
    i32::from(!started.is_ok_and(|s| s.success()))
}

pub fn edit_config() -> i32 {
    let config = paths::listener_config();
    let editor = if cfg!(windows) { "notepad.exe" } else { "omarchy-launch-editor" };
    i32::from(!Command::new(editor).arg(config).status().is_ok_and(|s| s.success()))
}

pub fn history_page(json: bool) -> i32 {
    if json {
        println!("{}", serde_json::to_string_pretty(&history::load()).unwrap_or_default());
        return 0;
    }
    show_history();
    if std::io::stdin().is_terminal() && std::io::stdout().is_terminal() {
        print!("\n\x1b[2mPress Enter to close...\x1b[0m");
        let _ = std::io::stdout().flush();
        let _ = std::io::stdin().lock().read_line(&mut String::new());
    }
    0
}

/// The monitor in `hyprctl monitors -j` that has the focus (else the first).
pub fn focused_monitor(json: &str) -> Option<String> {
    let monitors: Vec<serde_json::Value> = serde_json::from_str(json).ok()?;
    let focused = monitors.iter().find(|m| m["focused"].as_bool() == Some(true)).or(monitors.first())?;
    focused["name"].as_str().filter(|name| !name.is_empty()).map(str::to_string)
}

/// Hyprland's screen-share picker (xdph `custom_picker_binary`). When
/// Freefall has just asked for the screen (a fresh sentinel file written by
/// `sankalpa run`), the focused monitor is granted with no popup. Every
/// other program gets the usual picker.
#[cfg(unix)]
pub fn share_picker(args: &[String]) -> i32 {
    use std::os::unix::process::CommandExt;

    let sentinel = crate::proc::share_sentinel();
    let fresh = sentinel
        .as_ref()
        .and_then(|file| std::fs::metadata(file).and_then(|m| m.modified()).ok())
        .and_then(|at| at.elapsed().ok())
        .is_some_and(|age| age.as_secs() <= 20);
    if fresh {
        let _ = sentinel.map(std::fs::remove_file);
        let monitor = Command::new("hyprctl")
            .args(["monitors", "-j"])
            .output()
            .ok()
            .and_then(|o| focused_monitor(&String::from_utf8_lossy(&o.stdout)))
            .or_else(|| {
                // The first output xdph offers: "NAME[HE>]...".
                let list = std::env::var("XDPH_OUTPUT_SHARING_LIST").ok()?;
                list.split("[HE>]").next().filter(|name| !name.is_empty()).map(str::to_string)
            });
        if let Some(monitor) = monitor {
            println!("[SELECTION]r/screen:{monitor}");
            return 0;
        }
    }
    let err = Command::new("/usr/bin/hyprland-preview-share-picker").args(args).exec();
    eprintln!("hyprland-preview-share-picker: {err}");
    1
}

#[cfg(not(unix))]
pub fn share_picker(_args: &[String]) -> i32 {
    eprintln!("the share picker is for Hyprland");
    2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_are_read_from_a_shell_file() {
        let text = "alias x=y\nexport OPENROUTER_API_KEY=\"sk-or-1 2\"  # mine\n  FREEFALL_MODE=guide # note\n\
                    OTHER=1\nexport FOO_API_KEY='abc#def'\nexport EMPTY_API_KEY=\"\"\n# export OLD_API_KEY=zzz\n";
        assert_eq!(
            keys_in(text),
            vec![
                ("OPENROUTER_API_KEY".to_string(), "sk-or-1 2".to_string()),
                ("FREEFALL_MODE".to_string(), "guide".to_string()),
                ("FOO_API_KEY".to_string(), "abc#def".to_string()),
            ]
        );
    }

    #[test]
    fn the_focused_monitor_is_picked() {
        let two = r#"[{"name":"eDP-1","focused":false},{"name":"DP-1","focused":true}]"#;
        assert_eq!(focused_monitor(two).as_deref(), Some("DP-1"));
        assert_eq!(focused_monitor(r#"[{"name":"eDP-1","focused":false}]"#).as_deref(), Some("eDP-1"));
        assert_eq!(focused_monitor("[]"), None);
        assert_eq!(focused_monitor("no"), None);
    }
}
