# Sankalpa (सङ्कल्प) — Freefall Voice & Omarchy Integration

All Sankalpa / Freefall scripts, configs, desktop entries, systemd service, and debug logs live in this single folder (`~/Projects/sankalpa`), with symlinks wired into the standard XDG / Omarchy / Hyprland / systemd locations so edits here take effect immediately.

> **Windows:** see [`windows/README.md`](windows/README.md) (ported, not yet run on a Windows machine).

## Directory Layout

| Path | Symlinked From | Purpose |
| :--- | :--- | :--- |
| `src/listener.py` | — | Always-on PipeWire + local `faster-whisper` (`base`, int8) wake-word daemon |
| `src/run_freefall.py` | — | Auto-share sentinel, 0.7 s PipeWire first-frame warmup proxy, answer toast trigger, and last-5 request logger |
| `bin/freefall-cli` | `~/.local/bin/freefall-cli` | CLI / TUI / menu entrypoint (`--ask`, `--run`, `--headless`, `--toggle-listener`, `--history`, `--edit-config`) |
| `bin/freefall-listener` | `~/.local/bin/freefall-listener` | Entrypoint running `src/listener.py` inside `.venv` |
| `bin/freefall-share-picker` | `~/.local/bin/freefall-share-picker` | Smart Hyprland ScreenCast picker wrapper (auto-grants full focused monitor for Freefall, passes all other apps to `hyprland-preview-share-picker`) |
| `bin/sankalpa-toast` | `~/.local/bin/sankalpa-toast` | Translucent GTK4 + `gtk4-layer-shell` overlay toast styled from `omarchy-theme-color` |
| `config/config.toml` | `~/.config/freefall/config.toml` | Freefall provider config (`anthropic/claude-haiku-5.5` via OpenRouter `openai-compatible`), drive mode allowed |
| `config/listener.toml` | `~/.config/freefall/listener.toml` | Wake keyword (`sankalpa`), aliases, mode, VAD tuning, and toast settings |
| `config/omarchy-menu.jsonc` | `~/.config/omarchy/extensions/omarchy-menu.jsonc` | Omarchy Menu (`Super + Alt + Space`) **Freefall** submenu |
| `config/xdph.conf` | `~/.config/hypr/xdph.conf` | Configures `xdg-desktop-portal-hyprland` `custom_picker_binary` |
| `desktop/freefall.desktop` | `~/.local/share/applications/freefall.desktop` | App Launcher (`Super + Space`) entry |
| `desktop/freefall.svg` | `~/.local/share/icons/hicolor/scalable/apps/freefall.svg` | App icon |
| `systemd/freefall-listener.service` | `~/.config/systemd/user/freefall-listener.service` | User systemd service (enabled on `graphical-session.target`) |
| `src/tracker.py` | — | Live object tracker: a daemon with a local open-vocabulary detector (see Live tracking) |
| `bin/sankalpa-track` | — | Tracker command line (`pen`, `--stop`, `--status`, `--warm`, `--quit`) |
| `bin/sankalpa-overlay` | — | Click-through overlay for the model's drawings and the tracker's boxes |
| `bin/sankalpa-confirm` | — | Allow / Deny dialog for Freefall's safety questions in drive mode |
| `freefall/` | — | Git submodule: the Sankalpa fork of Freefall (client and brain) |
| `tests/` | — | `test_tracker.py` (unit tests), `01-pointer-move.sh` (manual pointer test) |
| `state/` | `~/.local/state/freefall` | Rolling last-5 request logs (`recent-requests.log` and `recent-requests.json`) |
| `.venv/` | — | Isolated Python 3.12 virtualenv (`faster-whisper`, `numpy`) |
| `.venv-track/`, `models/` | — | The tracker's virtualenv (`torch`, `ultralytics`) and its downloaded models; not in git |

> Note: One global shortcut line (`Super + Shift + Escape` → `freefall:freefall-stop`) remains in `~/.config/hypr/bindings.lua` alongside your other personal Hyprland overrides.

## Drive mode, drawing and the Freefall fork

`freefall/` is a git submodule: the Sankalpa fork of Freefall (branch `sankalpa-drive`). Sankalpa runs the fork's
Linux client and the fork's brain; the Freefall AppImage is only the fallback.

| Spoken request | Mode | What happens |
| :--- | :--- | :--- |
| "open Firefox", "click Save", "type hello" | `drive` | The real pointer and keyboard, through Hyprland's virtual pointer and keyboard. Touch the mouse or keyboard, or press Esc twice, and it stops. |
| "draw a box around…", "show me where…" | `guide` | Boxes, circles, arrows and labels on a click-through overlay (`bin/sankalpa-overlay`). Nothing is touched. |
| A question | `guide` | The answer in a toast. |
| "track the pen", "stop tracking" | local tracker | Boxes that follow what you name. No cloud model is asked (see Live tracking). |

`.venv/bin/python src/listener.py --test-route "open Firefox"` prints where a request would go.

- `action_mode` in `config/listener.toml` is `drive`; set it to `dry-run` to plan without touching anything.
- Freefall's safety check asks before a send, a delete, a payment or anything it scores as risky: `bin/sankalpa-confirm`
  shows Allow / Deny (Enter / Esc). The "which field has the focus?" question is answered yes automatically.
- Reading your own mouse and keyboard needs the `input` group.
- Keys and typed text go to the focused window. The model is told which window has the keyboard and to click inside
  the one it means first; web pages are opened with `open "https://…"`, not by typing the address.

### The model

`provider` in `config/config.toml` picks the model that decides each step, through OpenRouter (`OPENROUTER_API_KEY`).
It is `anthropic/claude-haiku-5.5`: about 2 s a step, where `google/gemini-4-hydrogen` took about 9.5 s. A model has to
answer in screenshot pixels: `google/gemini-3.5-flash-lite` is faster still but answers in 0–1000 coordinates, so its
clicks and boxes land in the wrong place. A change takes effect at the next request.

Build after cloning (`git clone --recurse-submodules`):

```bash
cargo build --release --features pipewire -p freefall-linux --manifest-path freefall/clients/Cargo.toml
uv venv --python 3.12 freefall/.venv && uv pip install --python freefall/.venv/bin/python -e freefall
```

### Live tracking

"Sankalpa, track the pen" (or "follow my hand and the mug") puts boxes on what you name and keeps them on it as it
moves; "Sankalpa, stop tracking" ends it. This does not go to Freefall's model: `src/tracker.py` keeps an
open-vocabulary detector (YOLOE) loaded in a daemon, grabs the screen with `grim` and draws through
`bin/sankalpa-overlay`. A request starts in about half a second; boxes update four to six
times a second on a laptop CPU. While nothing is found it searches each window in turn, then the whole screen; once
found it watches only the area around the thing. It holds about 1.2 GB of memory and stops by itself after
`tracker_timeout_s` (5 minutes).

The request can be said many ways: "track the pen", "if there's a blue pen in the video, track it", "draw a box around
the cup and keep tracking it". Only the thing's name is kept.

The detector does not know every thing (a thin pen on a desk, a logo). When it finds nothing for `tracker_ask_after_s`
(1.5 s), the model in `config/config.toml` is asked where the thing is in one screenshot (2–4 s), and a small visual
tracker (OpenCV's ViT tracker, about 30 updates a second) follows that spot. The model is asked again every
`tracker_recheck_s` (6 s) to tighten the box, to find the thing again, or to say it is gone. With
`tracker_ask_model = false` no screenshot leaves the computer, and only things the detector knows are found. By hand: `bin/sankalpa-track pen`, `--stop`, `--status`, `--quit`;
`state/tracker.log` records every two seconds what it found and how sure it was; settings are the `tracker_*` keys in `config/listener.toml`.

```bash
uv venv --python 3.12 .venv-track
uv pip install --python .venv-track/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-track/bin/python ultralytics
bin/sankalpa-track --warm    # the first run downloads the models (about 600 MB) into models/
python3 tests/test_tracker.py
```

Manual input tests, without a model: `tests/01-pointer-move.sh` (logs in `state/tests/`), and
`freefall/clients/target/release/freefall-linux input-test --help`.

## Useful Debugging Commands

```bash
# View the last 5 Sankalpa requests (readable or JSON)
cat ~/Projects/sankalpa/state/recent-requests.log
cat ~/Projects/sankalpa/state/recent-requests.json

# What the tracker is doing, and what it found
bin/sankalpa-track --status; tail -f state/tracker.log

# Type or click without a model (drive-mode input test; goes to the focused window)
freefall/clients/target/release/freefall-linux input-test type "hello"

# Watch live wake-word detections and voice transcripts
journalctl --user -u freefall-listener.service -f

# Reload config after editing config/listener.toml
systemctl --user reload freefall-listener.service

# Restart listener after editing src/listener.py
systemctl --user restart freefall-listener.service

# Test wake-word extraction without touching the mic
freefall-listener --test-match "Sankalpa, what is on my screen?"

# Test the translucent overlay toast directly
sankalpa-toast --duration 3 "YES"

# Refresh Omarchy Menu after editing config/omarchy-menu.jsonc
omarchy menu refresh

# Restart Hyprland portal after editing config/xdph.conf
systemctl --user restart xdg-desktop-portal-hyprland.service
```
