//! Which window has the keyboard, for the model: keys and typed text go
//! there, whatever window the model has in mind.


/// A sentence for the drive hint, or nothing when it cannot be told.
pub fn note() -> String {
    #[cfg(windows)]
    {
        let title: String = crate::win::foreground_title().replace('"', "").chars().take(60).collect();
        if title.is_empty() {
            String::new()
        } else {
            format!(" Right now the keyboard is in the window titled \"{title}\".")
        }
    }
    #[cfg(not(windows))]
    {
        let out = std::process::Command::new("hyprctl").args(["activewindow", "-j"]).output();
        let Ok(out) = out else { return String::new() };
        from_hyprland(&String::from_utf8_lossy(&out.stdout))
    }
}

/// From `hyprctl activewindow -j`.
pub fn from_hyprland(json: &str) -> String {
    let Ok(window) = serde_json::from_str::<serde_json::Value>(json) else { return String::new() };
    let name: String = window["class"].as_str().unwrap_or_default().replace('"', "").chars().take(40).collect();
    if name.is_empty() {
        return String::new();
    }
    let side = if window["at"][0].as_i64().unwrap_or(0) < 1000 { "left" } else { "right" };
    format!(" Right now the keyboard is in the {name} window at the {side} of the screen.")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_focused_window_is_named_with_its_side() {
        let note = from_hyprland(r#"{"class":"firefox","at":[1280,30]}"#);
        assert_eq!(note, " Right now the keyboard is in the firefox window at the right of the screen.");
        assert_eq!(from_hyprland("{}"), "");
        assert_eq!(from_hyprland("not json"), "");
    }
}
