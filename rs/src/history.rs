//! The last five requests, for debugging: `state/recent-requests.json` and
//! the same as text in `state/recent-requests.log`.

use std::io::Write;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::paths;

pub const MAX_HISTORY: usize = 5;
pub const MAX_OUTPUT_CHARS: usize = 16000;

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Record {
    pub run_id: String,
    pub status: Option<String>,
    pub timestamp: String,
    pub source: String,
    pub raw_transcript: String,
    pub request: String,
    pub mode: String,
    pub headless: bool,
    pub duration_s: f64,
    pub exit_code: Option<i32>,
    pub session_id: String,
    pub model: String,
    pub toast_shown: bool,
    pub answers: Vec<String>,
    pub commands: Vec<String>,
    pub errors: Vec<String>,
    pub full_output: String,
}

pub fn now_iso() -> String {
    chrono::Local::now().format("%Y-%m-%dT%H:%M:%S%:z").to_string()
}

fn text(entry: &Value, key: &str) -> String {
    match entry.get(key) {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    }
}

fn list(entry: &Value, key: &str) -> Vec<String> {
    entry
        .get(key)
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
        .unwrap_or_default()
}

/// The history as text, newest first.
pub fn format_log(entries: &[Value]) -> String {
    if entries.is_empty() {
        return "No Sankalpa requests recorded yet.\n".into();
    }
    let mut blocks = Vec::new();
    for (i, e) in entries.iter().enumerate() {
        let mut lines = vec![
            format!("===== Request {} of {} =====", i + 1, entries.len()),
            format!("Time:           {}", text(e, "timestamp")),
            format!("Status:         {}", text(e, "status")),
            format!("Source:         {}", text(e, "source")),
            format!("Mode:           {}", text(e, "mode")),
            format!("Request:        {}", text(e, "request")),
        ];
        let raw = text(e, "raw_transcript");
        if !raw.is_empty() && raw != text(e, "request") {
            lines.push(format!("Heard:          {raw}"));
        }
        lines.push(format!("Duration:       {} s", text(e, "duration_s")));
        lines.push(format!("Exit code:      {}", text(e, "exit_code")));
        for (label, key) in [("Model:          ", "model"), ("Session:        ", "session_id")] {
            let value = text(e, key);
            if !value.is_empty() {
                lines.push(format!("{label}{value}"));
            }
        }
        lines.push(format!("Toast shown:    {}", text(e, "toast_shown")));
        for (title, key) in [("Answers (say):", "answers"), ("Commands:", "commands"), ("Errors:", "errors")] {
            let items = list(e, key);
            if !items.is_empty() {
                lines.push(title.into());
                lines.extend(items.iter().map(|item| format!("  - {item}")));
            }
        }
        let full = text(e, "full_output");
        if !full.trim_end().is_empty() {
            lines.push("--- Full Output ---".into());
            lines.push(full.trim_end().to_string());
        }
        blocks.push(lines.join("\n"));
    }
    blocks.join("\n\n") + "\n"
}

/// `record` first, then the others (a record with the same run id is
/// replaced), at most [`MAX_HISTORY`].
pub fn merged(record: &Record, existing: Vec<Value>) -> Vec<Value> {
    let mut all = vec![serde_json::to_value(record).unwrap_or(Value::Null)];
    all.extend(
        existing
            .into_iter()
            .filter(|e| e.get("run_id").and_then(Value::as_str) != Some(record.run_id.as_str())),
    );
    all.truncate(MAX_HISTORY);
    all
}

pub fn load() -> Vec<Value> {
    std::fs::read_to_string(paths::state_dir().join("recent-requests.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<Vec<Value>>(&text).ok())
        .unwrap_or_default()
}

/// Write the history with `record` in it. A failure is a warning: a run
/// never stops because its log could not be written.
pub fn save(record: &Record) {
    let result = (|| -> std::io::Result<()> {
        let dir = paths::private_state_dir()?;
        let all = merged(record, load());
        let json = serde_json::to_string_pretty(&all).unwrap_or_else(|_| "[]".into()) + "\n";
        for (name, body) in [("recent-requests.json", json), ("recent-requests.log", format_log(&all))] {
            let tmp = dir.join(format!("{name}.tmp"));
            paths::private_file().write(true).truncate(true).open(&tmp)?.write_all(body.as_bytes())?;
            std::fs::rename(&tmp, dir.join(name))?;
        }
        Ok(())
    })();
    if let Err(err) = result {
        eprintln!("warning: failed to write request history: {err}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(id: &str) -> Record {
        Record {
            run_id: id.into(),
            status: Some("ok".into()),
            request: "open Firefox".into(),
            mode: "drive".into(),
            answers: vec!["done".into()],
            ..Record::default()
        }
    }

    #[test]
    fn the_newest_is_first_a_rerun_replaces_itself_and_five_are_kept() {
        let mut all = Vec::new();
        for id in ["a", "b", "c", "d", "e", "f"] {
            all = merged(&record(id), all);
        }
        let ids: Vec<_> = all.iter().map(|e| e["run_id"].as_str().unwrap().to_string()).collect();
        assert_eq!(ids, ["f", "e", "d", "c", "b"]);
        let again = merged(&record("d"), all);
        let ids: Vec<_> = again.iter().map(|e| e["run_id"].as_str().unwrap().to_string()).collect();
        assert_eq!(ids, ["d", "f", "e", "c", "b"]);
    }

    #[test]
    fn the_log_names_what_was_asked_and_answered() {
        let all = merged(&record("a"), Vec::new());
        let log = format_log(&all);
        assert!(log.contains("===== Request 1 of 1 ====="), "{log}");
        assert!(log.contains("Request:        open Firefox") && log.contains("  - done"), "{log}");
        assert_eq!(format_log(&[]), "No Sankalpa requests recorded yet.\n");
    }
}
