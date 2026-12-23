# Sankalpa on Windows

**Status: builds and passes its unit tests on Windows, but nobody has used it there yet.** Sankalpa is one Rust program (`rs/`, `sankalpa.exe`)
plus the Freefall client (`freefall-windows.exe`), Freefall's brain (Python) and the tracker daemon (Python:
ultralytics and OpenCV). Every push builds `sankalpa.exe`, speech to text included, and runs its unit tests on a
Windows machine at GitHub (`.github/workflows/tests.yml`). The microphone, the windows it draws, the installer and the
Freefall client have not been tried: expect to fix small things on the first run, and please send back the output of
the steps under "First run" below.

## What you get

Say "Sankalpa", then a request:

| Request | What happens |
| :--- | :--- |
| A question ("what does this error mean?") | The model looks at the screen and answers in a toast. |
| "Draw a box around …", "show me where …" | Boxes, arrows and labels drawn over the screen. |
| "Open Notepad", "click Save", "type hello" | Drive mode: the real pointer and keyboard. Touch the mouse or keyboard, or press Esc twice, and it stops. A send, a delete or a payment asks first (Yes / No box). |
| "Track the pen", "stop tracking" | A box that follows the thing on screen. |
| "Track the trocar", "where is the Kocher?", "lock pre-op count" | With a camera (`tracker_source` in `config\listener.toml`, `0` for the first one) and instruments taught to it: boxes the instrument, counts the tray. See the [clinical guide](../docs/clinical-guide.md). |
| "Start object detection", "Am I holding a pen?", "Focus on black pen" | Launches `object-detection\` in vision mode and answers webcam/holding queries aloud via Sankalpa's female TTS voice (`SANKALPA_VISION_PORT` default `47614`). |

## Install

About 30 minutes, most of it downloads and compiling. You need Windows 10 (version 2004 or later) or Windows 11,
64-bit, about 8 GB of free disk space, a microphone, and an [OpenRouter](https://openrouter.ai) API key of your own.

### 1. Tools

In PowerShell (winget comes with Windows 10 and 11):

```powershell
winget install Git.Git
winget install Python.Python.3.12
winget install Rustlang.Rustup
winget install Microsoft.VisualStudio.2022.BuildTools --override "--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
winget install Kitware.CMake
winget install LLVM.LLVM
```

Then **close PowerShell and open a new one**, so the new programs are on `PATH`, and check:

```powershell
git --version; py -3.12 --version; cargo --version; cmake --version
```

| Tool | Why |
| :--- | :--- |
| Git | fetches Sankalpa and the Freefall fork (a submodule) |
| Python 3.12 (with the `py` launcher) | Freefall's brain and the tracker daemon |
| Rust + Visual Studio C++ build tools | builds `sankalpa.exe` and `freefall-windows.exe` |
| CMake, LLVM | build the speech-to-text library (whisper.cpp) inside `sankalpa.exe` |

### 2. Get the code

```powershell
git clone --recurse-submodules https://github.com/jayanthbagare/sankalpa C:\sankalpa
cd C:\sankalpa
```

Clone to a short path such as `C:\sankalpa`: the Rust build fails with `LNK1104` when paths pass 260 characters.
The two files in `bin\` are links for Linux; ignore them.

### 3. Build and set up

```powershell
powershell -ExecutionPolicy Bypass -File windows\install.ps1
```

It checks the tools, creates the Python environments (`.venv-track` for the tracker, `object-detection\.venv` for webcam object detection, `freefall\.venv` for the brain),
builds the two programs (`C:\ft` Cargo build directory into `target\release\`), and copies `config\config.toml` to `%USERPROFILE%\.config\freefall\config.toml` (the model
settings; an existing file is kept). It is safe to run again at any time.

To use the `object-detection\` component locally, place optional custom weights (`writing_tools_best.pt`) in `object-detection\models\`; `yolov8m-worldv2.pt` and `hand_landmarker.task` download automatically into `object-detection\models\` on first launch if internet access is available.

### 4. Your API key

```powershell
setx OPENROUTER_API_KEY "sk-or-..."
```

*(Optional: to use Google Gemini directly instead of OpenRouter, uncomment the Gemini provider in `config\config.toml` / `%USERPROFILE%\.config\freefall\config.toml` and run `setx GEMINI_API_KEY "..."`.)*

Then open a new terminal again (`setx` does not change the one you are in).

### 5. Microphone

Settings → Privacy & security → Microphone: switch on "Let desktop apps access your microphone". Sankalpa listens to
the default input device.

### 6. Start

```powershell
cd C:\sankalpa
windows\start-sankalpa.cmd
```

The first start downloads the speech model (150 MB) into `models\`. When it prints `listening for keyword "Sankalpa"`,
say "Sankalpa", wait for the chime, and say a request. Close the window or press Ctrl+C to stop. Before relying on
the voice, go through "First run" below once.

### If something fails

| What you see | What to do |
| :--- | :--- |
| `py`, `cargo`, `cmake` "is not installed or not on PATH" | Open a new terminal after installing; `py -0` lists the Pythons the launcher sees. |
| `Unable to find libclang` while building | `$env:LIBCLANG_PATH = "C:\Program Files\LLVM\bin"`, then run the installer again. |
| `link.exe not found`, `LNK1104`, or a missing Windows SDK | The Visual Studio build tools line above did not finish (rerun it), or the path is too long (clone to `C:\sankalpa`). |
| `running scripts is disabled on this system` | Use the full command from step 3, with `-ExecutionPolicy Bypass`. |
| `git clone` says the repository is not found, or the `freefall` folder is empty | Check the address in step 2; then `git submodule update --init --recursive` in `C:\sankalpa`. |
| A run ends with an HTTP 401 or 402 error | The key is missing or out of credit: `echo $env:OPENROUTER_API_KEY` in a new terminal. |
| It never reacts to "Sankalpa" | Check step 5 and the default input device; lower `min_rms` in `config\listener.toml` if your microphone is quiet. |
| Anything else | Send the terminal output and `state\recent-requests.log` (and `state\tracker.log` for tracking). |

To update later: `git pull --recurse-submodules`, then run the installer again.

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
