# Sankalpa on Windows

**Status: ported, not yet run on a Windows machine.** The Windows code was written on Linux. The Rust client
type-checks for Windows (`cargo check --target x86_64-pc-windows-msvc`) and its logic tests pass; the Python parts
that are shared with Linux are tested there. Nothing here has been started on Windows yet: expect to fix small things
on the first run, and please send back the output of the steps under "First run" below.

## What you get

Say "Sankalpa", then a request:

| Request | What happens |
| :--- | :--- |
| A question ("what does this error mean?") | The model looks at the screen and answers in a toast. |
| "Draw a box around …", "show me where …" | Boxes, arrows and labels drawn over the screen. |
| "Open Notepad", "click Save", "type hello" | Drive mode: the real pointer and keyboard. Touch the mouse or keyboard, or press Esc twice, and it stops. A send, a delete or a payment asks first (Yes / No box). |
| "Track the pen", "stop tracking" | A box that follows the thing on screen. |

## Install

Needs Windows 10 (2004 or later) or 11, [Python 3.12](https://www.python.org/downloads/) with the `py` launcher, Git,
and [Rust](https://rustup.rs) with the Visual Studio C++ build tools (rustup offers to install them).

```powershell
git clone --recurse-submodules https://github.com/jayanthbagare/sankalpa C:\sankalpa
cd C:\sankalpa
powershell -ExecutionPolicy Bypass -File windows\install.ps1
setx OPENROUTER_API_KEY "sk-or-..."     # your own OpenRouter key; then open a new terminal
```

Clone to a short path (`C:\sankalpa`): the Rust build fails with `LNK1104` when paths pass 260 characters.

## First run

Do these in order, each in a terminal in `C:\sankalpa`; stop at the first one that fails and send its output.

1. `windows\sankalpa-run.cmd guide "What time does the clock show?"` — an answer in a toast at the bottom right.
   Windows draws a yellow border while the screen is shared.
2. `windows\sankalpa-run.cmd guide "Draw a box around the Start button"` — an orange box on it for 12 seconds.
3. `windows\sankalpa-run.cmd drive "Open Notepad and type hello"` — Notepad opens and the text appears. Move the
   mouse during a run: it must stop.
4. `windows\sankalpa-track.cmd person` with a person in a video on screen — a box follows them;
   `windows\sankalpa-track.cmd --status`, then `--stop`. Log: `state\tracker.log`.
5. `windows\start-sankalpa.cmd`, then say "Sankalpa" and, after the chime, "what is on my screen?".

Every request is recorded in `state\recent-requests.log` (the last five, with the model's lines and errors).

## What differs from Linux

| Part | Linux (Hyprland) | Windows |
| :--- | :--- | :--- |
| Client | `freefall-linux`: Wayland virtual pointer and keyboard, evdev takeover | `freefall-windows`: `SendInput`, low-level hooks (upstream), plus this fork's `--confirm-command`, `--draw-command` and `open "Name"` (Start menu shortcuts, folders, web links) |
| Microphone | `pw-record` | `sounddevice` (`src/win/mic.py`) |
| Screen capture for tracking | `grim` | `mss` |
| Overlay | GTK layer-shell (`bin/sankalpa-overlay`) | tkinter, click-through, hidden from screen capture (`src/win/overlay.py`) |
| Toasts, Yes / No | GTK (`bin/sankalpa-toast`, `bin/sankalpa-confirm`) | tkinter toast, a system message box (`src/win/toast.py`, `confirm.py`) |
| Tracker daemon | Unix socket | loopback port 47613 |
| Tracker search | window by window | the screen's quarters, then the whole screen (primary monitor only) |
| Start at login | systemd user service | not set up: run `windows\start-sankalpa.cmd` |

Settings are the same files: `config\listener.toml` (wake word, modes, tracker) and
`%USERPROFILE%\.config\freefall\config.toml` (the model; copied from `config\config.toml` by the installer).

## Known gaps

- The Omarchy menu, the launcher entry and the terminal chat (`freefall-cli`) are Linux only.
- Esc twice may not reach Freefall while a window running as administrator has the focus.
- Tracking sees the primary monitor only.
