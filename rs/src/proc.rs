//! Starting and stopping other programs, the same way on Linux and Windows.

use std::path::PathBuf;
use std::process::{Child, Command};

/// The child outlives this program (a toast, the tracker daemon).
pub fn detach(cmd: &mut Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
        cmd.creation_flags(0x0000_0008 | 0x0000_0200);
    }
}

/// A console program that must not flash a console window (Windows).
pub fn no_window(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let _ = cmd;
}

/// Ask a child to end, and make sure it has.
pub fn terminate(child: &mut Child) {
    #[cfg(unix)]
    {
        let _ = Command::new("kill").arg(child.id().to_string()).status();
        for _ in 0..30 {
            if let Ok(Some(_)) = child.try_wait() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

/// Call `stop` (once per signal) when this program is told to end: Ctrl+C,
/// a terminate request, or its terminal closing.
pub fn on_stop(stop: impl Fn(&'static str) + Send + 'static) {
    #[cfg(unix)]
    {
        use signal_hook::consts::{SIGHUP, SIGINT, SIGTERM};
        if let Ok(mut signals) = signal_hook::iterator::Signals::new([SIGINT, SIGTERM, SIGHUP]) {
            std::thread::spawn(move || {
                for signal in signals.forever() {
                    stop(match signal {
                        SIGINT => "interrupted",
                        SIGTERM => "terminated",
                        _ => "closed",
                    });
                }
            });
        }
    }
    #[cfg(windows)]
    {
        let _ = ctrlc::set_handler(move || stop("interrupted"));
    }
}

/// Hyprland's share picker grants the whole screen without asking while
/// this file exists (bin/freefall-share-picker). Windows asks nothing.
pub fn share_sentinel() -> Option<PathBuf> {
    if cfg!(windows) {
        return None;
    }
    let runtime = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from)?;
    Some(runtime.join("freefall-autoshare"))
}
