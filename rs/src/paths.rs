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

/// `state/`, made when missing and only for its owner: it holds what was
/// said, what was answered, and the tray counts with their pictures.
pub fn private_state_dir() -> std::io::Result<PathBuf> {
    let dir = state_dir();
    std::fs::create_dir_all(&dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(dir)
}

/// How a file in `state/` is opened for writing: readable by its owner only.
pub fn private_file() -> std::fs::OpenOptions {
    let mut options = std::fs::OpenOptions::new();
    options.create(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options
}

const LOG_LIMIT: u64 = 5 * 1024 * 1024;

/// A program's log in `state/`, to append to. A large one is put aside first
/// (`NAME.old`, replacing the one before), so logs do not grow for ever.
pub fn open_log(name: &str) -> std::io::Result<std::fs::File> {
    let path = private_state_dir()?.join(name);
    if std::fs::metadata(&path).is_ok_and(|m| m.len() > LOG_LIMIT) {
        std::fs::rename(&path, path.with_file_name(format!("{name}.old")))?;
    }
    private_file().append(true).open(path)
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
