# Sankalpa (सङ्कल्प) — Freefall Voice & Omarchy Integration

All Sankalpa / Freefall scripts, configs, desktop entries, systemd service, and debug logs live in this single folder (`~/Projects/sankalpa`), with symlinks wired into the standard XDG / Omarchy / Hyprland / systemd locations so edits here take effect immediately.

## Directory Layout

| Path | Symlinked From | Purpose |
| :--- | :--- | :--- |
| `src/listener.py` | — | Always-on PipeWire + local `faster-whisper` (`base`, int8) wake-word daemon |
| `src/run_freefall.py` | — | Auto-share sentinel, 0.7 s PipeWire first-frame warmup proxy, answer toast trigger, and last-5 request logger |
| `bin/freefall-cli` | `~/.local/bin/freefall-cli` | CLI / TUI / menu entrypoint (`--ask`, `--run`, `--headless`, `--toggle-listener`, `--history`, `--edit-config`) |
| `bin/freefall-listener` | `~/.local/bin/freefall-listener` | Entrypoint running `src/listener.py` inside `.venv` |
| `bin/freefall-share-picker` | `~/.local/bin/freefall-share-picker` | Smart Hyprland ScreenCast picker wrapper (auto-grants full focused monitor for Freefall, passes all other apps to `hyprland-preview-share-picker`) |
| `bin/sankalpa-toast` | `~/.local/bin/sankalpa-toast` | Translucent GTK4 + `gtk4-layer-shell` overlay toast styled from `omarchy-theme-color` |
| `config/config.toml` | `~/.config/freefall/config.toml` | Freefall provider config (`google/gemini-4-hydrogen` via OpenRouter `openai-compatible`) |
| `config/listener.toml` | `~/.config/freefall/listener.toml` | Wake keyword (`sankalpa`), aliases, mode, VAD tuning, and toast settings |
| `config/omarchy-menu.jsonc` | `~/.config/omarchy/extensions/omarchy-menu.jsonc` | Omarchy Menu (`Super + Alt + Space`) **Freefall** submenu |
| `config/xdph.conf` | `~/.config/hypr/xdph.conf` | Configures `xdg-desktop-portal-hyprland` `custom_picker_binary` |
| `desktop/freefall.desktop` | `~/.local/share/applications/freefall.desktop` | App Launcher (`Super + Space`) entry |
| `desktop/freefall.svg` | `~/.local/share/icons/hicolor/scalable/apps/freefall.svg` | App icon |
| `systemd/freefall-listener.service` | `~/.config/systemd/user/freefall-listener.service` | User systemd service (enabled on `graphical-session.target`) |
| `state/` | `~/.local/state/freefall` | Rolling last-5 request logs (`recent-requests.log` and `recent-requests.json`) |
| `.venv/` | — | Isolated Python 3.12 virtualenv (`faster-whisper`, `numpy`) |

> Note: One global shortcut line (`Super + Shift + Escape` → `freefall:freefall-stop`) remains in `~/.config/hypr/bindings.lua` alongside your other personal Hyprland overrides.

## Drive mode, drawing and the Freefall fork

`freefall/` is a git submodule: the Sankalpa fork of Freefall (branch `sankalpa-drive`). Sankalpa runs the fork's
Linux client and the fork's brain; the Freefall AppImage is only the fallback.

| Spoken request | Mode | What happens |
| :--- | :--- | :--- |
| "open Firefox", "click Save", "type hello" | `drive` | The real pointer and keyboard, through Hyprland's virtual pointer and keyboard. Touch the mouse or keyboard, or press Esc twice, and it stops. |
| "draw a box around…", "show me where…" | `guide` | Boxes, circles, arrows and labels on a click-through overlay (`bin/sankalpa-overlay`). Nothing is touched. |
| A question | `guide` | The answer in a toast. |

- `action_mode` in `config/listener.toml` is `drive`; set it to `dry-run` to plan without touching anything.
- Freefall's safety check asks before a send, a delete, a payment or anything it scores as risky: `bin/sankalpa-confirm`
  shows Allow / Deny (Enter / Esc). The "which field has the focus?" question is answered yes automatically.
- Reading your own mouse and keyboard needs the `input` group.

Build after cloning (`git clone --recurse-submodules`):

```bash
cargo build --release --features pipewire -p freefall-linux --manifest-path freefall/clients/Cargo.toml
uv venv --python 3.12 freefall/.venv && uv pip install --python freefall/.venv/bin/python -e freefall
```

Manual input tests, without a model: `tests/01-pointer-move.sh` (logs in `state/tests/`), and
`freefall/clients/target/release/freefall-linux input-test --help`.

## Useful Debugging Commands

```bash
# View the last 5 Sankalpa requests (readable or JSON)
cat ~/Projects/sankalpa/state/recent-requests.log
cat ~/Projects/sankalpa/state/recent-requests.json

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
