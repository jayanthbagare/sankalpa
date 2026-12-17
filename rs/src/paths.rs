//! Where things are: the project folder (config, state, models, the Freefall
//! fork) and the programs Sankalpa starts.

use std::path::{Path, PathBuf};

pub const IS_WINDOWS: bool = cfg!(windows);

/// The project folder: `SANKALPA_HOME`, else the nearest folder above the
/// program (or the working directory) that holds `config/listener.toml`.
pub fn project_dir() -> PathBuf {
    if let Some(home) = std::env::var_os("SANKALPA_HOME").filter(|h| !h.is_empty()) {
        return PathBuf::from(home);
    }
    let starts = [
        std::env::current_exe().ok().and_then(|p| p.canonicalize().ok()),
        std::env::current_dir().ok(),
    ];
    for start in starts.into_iter().flatten() {
        if let Some(found) = start.ancestors().find(|d| is_project(d)) {
            return found.to_path_buf();
        }
    }
    std::env::current_dir().unwrap_or_default()
}

fn is_project(dir: &Path) -> bool {
    dir.join("config").join("listener.toml").is_file()
}

pub fn listener_config() -> PathBuf {
    project_dir().join("config").join("listener.toml")
}

pub fn state_dir() -> PathBuf {
    project_dir().join("state")
}

/// The interpreter of a Python virtualenv.
pub fn venv_python(venv: &Path) -> PathBuf {
    if IS_WINDOWS {
        venv.join("Scripts").join("python.exe")
    } else {
        venv.join("bin").join("python")
    }
}

/// The fork's Freefall client for this OS.
pub fn fork_client() -> PathBuf {
    let name = if IS_WINDOWS { "freefall-windows.exe" } else { "freefall-linux" };
    project_dir().join("freefall").join("clients").join("target").join("release").join(name)
}

/// The Python of the fork's brain (Freefall's own, upstream Python).
pub fn brain_python() -> PathBuf {
    venv_python(&project_dir().join("freefall").join(".venv"))
}

/// The Python of the tracker daemon (ultralytics and OpenCV).
pub fn tracker_python() -> PathBuf {
    venv_python(&project_dir().join(".venv-track"))
}

pub fn tracker_script() -> PathBuf {
    project_dir().join("src").join("tracker.py")
}

/// This program, for starting one of its own commands (`toast`, `overlay`).
pub fn this_program() -> PathBuf {
    std::env::current_exe().unwrap_or_else(|_| PathBuf::from("sankalpa"))
}

/// The Freefall AppImage: the fallback client and brain on Linux.
pub fn freefall_appimage() -> PathBuf {
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
    home.join(".local").join("bin").join("freefall")
}
