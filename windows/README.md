# Sankalpa on Windows

**Status: written on Linux, not yet run on a Windows machine.** Sankalpa is one Rust program (`rs/`, `sankalpa.exe`)
plus the Freefall client (`freefall-windows.exe`), Freefall's brain (Python) and the tracker daemon (Python:
ultralytics and OpenCV). The Windows code of both Rust programs type-checks for Windows
(`cargo check --target x86_64-pc-windows-msvc`), except the speech-to-text library (whisper.cpp), which only builds on
Windows itself; the logic shared with Linux is tested there. Nothing here has been started on Windows yet: expect to
fix small things on the first run, and please send back the output of the steps under "First run" below.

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
[Rust](https://rustup.rs) with the Visual Studio C++ build tools (rustup offers to install them), and CMake and LLVM
(`winget install Kitware.CMake LLVM.LLVM`; they build the speech-to-text library).

```powershell
git clone --recurse-submodules https://github.com/jayanthbagare/sankalpa C:\sankalpa
cd C:\sankalpa
powershell -ExecutionPolicy Bypass -File windows\install.ps1
setx OPENROUTER_API_KEY "sk-or-..."     # your own OpenRouter key; then open a new terminal
```

Clone to a short path (`C:\sankalpa`): the Rust build fails with `LNK1104` when paths pass 260 characters.

## First run

Do these in order, each in a terminal in `C:\sankalpa`; stop at the first one that fails and send its output.

0. `windows\sankalpa.cmd overlay --demo` — a box, a circle, an arrow and a label over the screen for 12 seconds;
   `windows\sankalpa.cmd toast "hello"` — a card at the bottom right. (No model, no microphone.)
1. `windows\sankalpa.cmd run --mode guide --text "What time does the clock show?"` — an answer in a toast at the bottom right.
   Windows draws a yellow border while the screen is shared.
2. `windows\sankalpa.cmd run --mode guide --text "Draw a box around the Start button"` — an orange box on it for 12 seconds.
3. `windows\sankalpa.cmd run --mode drive --text "Open Notepad and type hello"` — Notepad opens and the text appears. Move the
   mouse during a run: it must stop.
4. `windows\sankalpa.cmd track person` with a person in a video on screen — a box follows them;
   `windows\sankalpa.cmd track --status`, then `track --stop`. Log: `state\tracker.log`.
5. `windows\start-sankalpa.cmd`, then say "Sankalpa" and, after the chime, "what is on my screen?".

Every request is recorded in `state\recent-requests.log` (the last five, with the model's lines and errors).

## What differs from Linux

| Part | Linux (Hyprland) | Windows |
| :--- | :--- | :--- |
| Client | `freefall-linux`: Wayland virtual pointer and keyboard, evdev takeover | `freefall-windows`: `SendInput`, low-level hooks (upstream), plus this fork's `--confirm-command`, `--draw-command` and `open "Name"` (Start menu shortcuts, folders, web links) |
| Microphone | `pw-record` | the default input device (WASAPI, through `cpal`) |
| Screen capture for tracking | `grim` | `mss` |
| Overlay (`sankalpa overlay`) | GTK layer-shell | a Win32 layered window: click-through, hidden from screen capture |
| Toasts, Yes / No (`sankalpa toast`, `sankalpa confirm`) | GTK | a Win32 window, a system message box |
| Tracker daemon | Unix socket | loopback port 47613 |
| Tracker search | window by window | the screen's quarters, then the whole screen (primary monitor only) |
| Start at login | systemd user service | not set up: run `windows\start-sankalpa.cmd` |

Settings are the same files: `config\listener.toml` (wake word, modes, tracker) and
`%USERPROFILE%\.config\freefall\config.toml` (the model; copied from `config\config.toml` by the installer).

## Known gaps

- The Omarchy menu and the launcher entry are Linux only (`windows\sankalpa.cmd session` gives the typed prompt).
- Esc twice may not reach Freefall while a window running as administrator has the focus.
- Tracking sees the primary monitor only.
