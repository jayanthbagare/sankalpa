# Sankalpa (सङ्कल्प) — Freefall Voice & Omarchy Integration

All Sankalpa / Freefall scripts, configs, desktop entries, systemd service, and debug logs live in this single folder (`~/Projects/sankalpa`), with symlinks wired into the standard XDG / Omarchy / Hyprland / systemd locations so edits here take effect immediately.

> **Windows:** see [`windows/README.md`](windows/README.md) (it builds and passes its unit tests on Windows; nobody has used it there yet).
>
> **Clinical teams:** the step-by-step guide to teaching instruments, counting a tray and the voice commands is
> [`docs/clinical-guide.md`](docs/clinical-guide.md). Sankalpa is an investigational prototype, not a medical device: it
> never replaces the standard surgical count.

## Directory Layout

| Path | Symlinked From | Purpose |
| :--- | :--- | :--- |
| `rs/` | — | Sankalpa itself, in Rust: one program, `sankalpa` (see Commands). Wake-word listener (whisper.cpp), request launcher, toast, Allow / Deny dialog, drawing overlay, tracker client, menu helpers |
| `bin/sankalpa` | `~/.local/bin/sankalpa` | Link to `rs/target/release/sankalpa` |
| `bin/freefall-share-picker` | `~/.local/bin/freefall-share-picker` | The same program under the name Hyprland's portal calls: grants Freefall the focused monitor with no popup, passes every other app to `hyprland-preview-share-picker` |
| `config/config.toml` | `~/.config/freefall/config.toml` | Freefall provider config (`anthropic/claude-haiku-5.5` via OpenRouter `openai-compatible`), drive mode allowed |
| `config/listener.toml` | `~/.config/freefall/listener.toml` | Wake keyword (`sankalpa`), aliases, mode, VAD tuning, and toast settings |
| `config/omarchy-menu.jsonc` | `~/.config/omarchy/extensions/omarchy-menu.jsonc` | Omarchy Menu (`Super + Alt + Space`) **Freefall** submenu |
| `config/xdph.conf` | `~/.config/hypr/xdph.conf` | Configures `xdg-desktop-portal-hyprland` `custom_picker_binary` |
| `desktop/freefall.desktop` | `~/.local/share/applications/freefall.desktop` | App Launcher (`Super + Space`) entry |
| `desktop/freefall.svg` | `~/.local/share/icons/hicolor/scalable/apps/freefall.svg` | App icon |
| `systemd/freefall-listener.service` | `~/.config/systemd/user/freefall-listener.service` | User systemd service (enabled on `graphical-session.target`) |
| `src/tracker.py` | — | The tracker daemon, in Python: a local open-vocabulary detector (ultralytics) and a visual tracker (OpenCV); see Live tracking. It uses the four files below |
| `src/closer.py` | — | The close look at one picture that counts, enrolment and named instruments use: finds nearly every outline, then picks one for each tool |
| `src/pointing.py` | — | The boxes of an instrument asked for by name, and how they follow the picture |
| `src/counts.py` | — | Pre-op and post-op count sessions: the diff, the sign-offs, where each instrument was last seen |
| `src/instruments.py` | — | Instruments taught by showing: the registry, the look-alike verifier (DINOv2), tip crops, ArUco scale |
| `state/instruments/` | — | The instrument library: `index.json` (names, spoken aliases, expected counts, kits) and a folder per instrument (reference crops, embeddings). Back it up; not in git |
| `state/counts/` | — | Count sessions, one JSON file each, with their pictures. Never deleted by Sankalpa; not in git |
| `models/tray_profile.npz`, `.json` | — | The active kit's visual prompts for the detector, and which class is which instrument (rebuilt from `state/instruments/`) |
| `docs/clinical-guide.md` | — | The guide for clinical teams: setup, enrollment, counting, corrections, voice commands, troubleshooting |
| `object-detection/` | — | Integrated webcam/video object-detection & hand-holding vision app (`main.py`, `src/vision_bridge.py` TCP server on `127.0.0.1:47614`); launched automatically or standalone |
| `docs/presentation/` | — | The demo presentation for the clinical team: slides, clips and a PDF ([how to open](docs/presentation/README.md)) |
| `game/` | — | Scrub nurse practice: a 3D browser game, separate from the rest ([how to](game/README.md)) |
| `windows/` | — | Installer, launchers and guide for Windows |
| `freefall/` | — | Git submodule: the Sankalpa fork of Freefall (client and brain) |
| `tests/` | — | `test_tracker.py` (the daemon's unit tests), `fake_trays/` (fake pre-op and post-op tray videos and a marked run of the count on them, [how to](tests/fake_trays/README.md)), `voice/` (spoken requests, [how to](tests/voice/README.md)), `soak.sh` (every part over and over for hours), `01-pointer-move.sh` (manual pointer test); see Tests |
| `.github/workflows/tests.yml` | — | Every automatic test, on every push |
| `state/` | `~/.local/state/freefall` | Rolling last-5 request logs (`recent-requests.log` and `recent-requests.json`), and the logs of the brain, the tracker and object detection |
| `.venv-track/`, `models/` | — | The tracker's virtualenv (`torch`, `ultralytics`), its downloaded models and the speech model (`ggml-base.bin`); not in git |

> Note: One global shortcut line (`Super + Shift + Escape` → `freefall:freefall-stop`) remains in `~/.config/hypr/bindings.lua` alongside your other personal Hyprland overrides.

## Commands

Everything but the tracker daemon, `object-detection/` and Freefall's own brain is Rust. Build it once (needs `cmake`, `clang`, GTK 4 and
`gtk4-layer-shell`); the first start downloads the speech model (150 MB) into `models/`:

```bash
cargo build --release --manifest-path rs/Cargo.toml
```

| Command | What it does |
| :--- | :--- |
| `sankalpa listen` | The wake-word listener (the systemd service). `listen --file X.wav` prints what it would hear in a 16 kHz mono recording, and where that would go, with the instrument it means |
| `sankalpa run --mode dry-run\|guide\|drive --text "…"` | One request, start to end: brain, client, toast, and the entry in `state/recent-requests.log` |
| `sankalpa session`, `task TEXT`, `ask` | A typed prompt in the terminal; one typed request; the Omarchy menu's input box |
| `sankalpa track [--source SRC] [--kit KIT] NAME… \| --stop \| --clear-focus \| --snapshot \| --correct N NAME \| --reload \| --status \| --warm \| --quit` | The tracker (starts the daemon when needed). NAME is anything to look for, or an enrolled instrument by name or alias; `instruments` is the whole active kit. SRC: a camera, stream or video file |
| `sankalpa enroll --name NAME [--alias A,B] [--expected N] [--kit KIT] [--length-mm MM] [--shots 3-5] [--source SRC]` | Teach an instrument from the camera (follows the steps until it is saved and under test). `--list`, `--use-kit KIT`, `--reload`, `--status`, `--cancel` |
| `sankalpa count --phase pre\|post \| --recount [--kit KIT] [--source SRC] [--session ID] [--manual N] [--initials AB/CD] [--note TEXT] [--override-overlap] [--no-confirm]` | Pre-op / post-op tray count sessions in `state/counts/`: a stabilised snapshot (hands out), Tier-B check of every item, overlap warning, pre/post diff with ghost thumbnails of what is missing. Never final until a person confirms it in the `confirm` dialog. `--fix N [NAME]`, `--show [ID]`, `--list`. An assistive cross-check beside the mandatory manual count |
| `sankalpa vision TEXT… \| --status \| --start \| --stop \| --clear-focus \| --parse TEXT` | Control or query the integrated `object-detection/` webcam/holding bridge over TCP (`127.0.0.1:47614`) |
| `sankalpa route "…"` | Where a spoken request would go (tracker, `vision`, `drive`, `guide`, …) |
| `sankalpa history [--json]` | The last five requests |
| `sankalpa toast "…"`, `confirm [--title T] [--initials optional\|single\|dual] QUESTION SECONDS`, `overlay [--demo]`, `speak TEXT` | The answer toast, the Allow / Deny dialog, the drawing overlay (JSON drawings on standard input), an answer spoken aloud |
| `sankalpa toggle-listener`, `edit-config` | Switch the service on or off; open `config/listener.toml` |
| `sankalpa share-picker` | Hyprland's screen-share picker (run as `bin/freefall-share-picker`) |

API keys are taken from the environment, else from `~/.zshrc`, `~/.bashrc` and `~/.config/freefall/env`.

## Drive mode, drawing and the Freefall fork

`freefall/` is a git submodule: the Sankalpa fork of Freefall (branch `sankalpa-drive`). Sankalpa runs the fork's
Linux client and the fork's brain; the Freefall AppImage is only the fallback. The brain is started with the first
request and then keeps running (detached, its notes in `state/brain.log`), so later requests do not pay its start-up
again.

| Spoken request | Mode | What happens |
| :--- | :--- | :--- |
| "open Firefox", "click Save", "type hello" | `drive` | The real pointer and keyboard, through Hyprland's virtual pointer and keyboard. Touch the mouse or keyboard, or press Esc twice, and it stops. |
| "draw a box around…", "show me where…" | `guide` | Boxes, circles, arrows and labels on a click-through overlay (`sankalpa overlay`). Nothing is touched. |
| A question | `guide` | The answer in a toast. |
| "track the pen", "stop tracking" | local tracker | Boxes that follow what you name. Found on this computer; for something on the screen it does not know, one screenshot goes to the model unless `tracker_ask_model = false`. Never in camera mode (see Live tracking). |

`sankalpa route "open Firefox"` prints where a request would go.

- `action_mode` in `config/listener.toml` is `drive`; set it to `dry-run` to plan without touching anything.
- Freefall's safety check asks before a send, a delete, a payment or anything it scores as risky: `sankalpa confirm`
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
moves; "Sankalpa, stop tracking" ends it. This does not go through Freefall: `src/tracker.py` keeps an
open-vocabulary detector (YOLOE) loaded in a daemon, grabs the screen with `grim` and draws through
`sankalpa overlay`. A request starts in about half a second; boxes update four to six
times a second on a laptop CPU. While nothing is found it searches each window in turn, then the whole screen; once
found it watches only the area around the thing. It holds about 1.2 GB of memory and stops by itself after
`tracker_timeout_s` (5 minutes).

The request can be said many ways: "track the pen", "if there's a blue pen in the video, track it", "draw a box around
the cup and keep tracking it". Only the thing's name is kept.

The detector does not know every thing (a thin pen on a desk, a logo). When it finds nothing for `tracker_ask_after_s`
(1.5 s), the model in `config/config.toml` is asked where the thing is in one screenshot (2–4 s), and a small visual
tracker (OpenCV's ViT tracker, about 30 updates a second) follows that spot. The model is asked again every
`tracker_recheck_s` (6 s) to tighten the box, to find the thing again, or to say it is gone; while it keeps answering
that the thing is not there, the wait doubles with each empty answer (up to 16x), so an absent thing does not cost a
request every few seconds. With `tracker_ask_model = false` no screenshot leaves the computer, and only things the
detector knows are found. By hand: `sankalpa track pen`, `track --stop`, `--status`, `--quit`; `state/tracker.log`
records every two seconds what it found and how sure it was; settings are the `tracker_*` keys in
`config/listener.toml`.

**Counting.** One physical thing is one object: when the detector gives one box several names ("blue pen", "blue
pencil"), the best-scoring name wins (`tracker_dedup_iou`), and a runner-up within `tracker_ambiguity_margin` tags the
box VERIFY in amber instead of counting it twice. The HUD (top left) shows how many things are counted: only things
seen steadily over the last `tracker_consensus_window_s`, from fresh detections only, so a one-frame dropout keeps the
count and a stray flash or a box lingering on empty background never adds to it. The detector also looks for hands:
a thing under a hand is HELD (debounced, so it does not flicker), and the HUD reads TRAY CLEAR once no hand has been in
view for `tracker_tray_clear_s`, HANDS IN FRAME otherwise. `sankalpa track --status` gives the same as JSON:
`count`, `fresh_count`, `stable_objects` (each with `is_fresh`, `frames_since_seen`, `ambiguous_candidates`, `held`),
`hands` and `tray_clear`.

**Camera mode.** `sankalpa track --source /dev/video0 scalpel forceps` (or a camera number, an `rtsp://` URL or a video
file; `tracker_source` sets the default) tracks in a camera picture instead of the screen, shown with the same boxes and
HUD in a local viewer window. In camera mode the model is never asked, whatever `tracker_ask_model` says: no frame
leaves the computer. The camera is released when tracking stops.

**Hands-free.** "Sankalpa, clear focus" (or "remove focus", "show all", "reset view") ends tracking, starts the count
over and clears every drawing on the screen; nothing needs a click. By hand: `sankalpa track --clear-focus`.

**Instruments, taught by showing.** No dataset and no training: an instrument is enrolled from 3–5 camera views in
under half a minute, and kept in `state/instruments/` (an editable `index.json`: name, spoken aliases, how many the tray
holds, expected length, kits; a folder per instrument with its reference crops and embeddings).

```bash
sankalpa enroll --name "Metzenbaum scissors" --alias "metz,metzenbaum,fine scissors" --expected 2 \
    --kit general_laparotomy --source /dev/video0
```

or "Sankalpa, enroll new instrument called Metzenbaum scissors". Lay it alone on the mat and take your hands away: when
it holds still a view is taken (a toast says so). Turn or flip it, hands away again, until the views are done. Its
views' YOLOE visual-prompt embeddings (at the live detector size) are averaged and saved with the kit in
`models/tray_profile.npz` (and `tray_profile.json`, which object is which instrument), and the running tracker picks
it up at once. Then test it: put it among other tools and say "Sankalpa, track the Metzenbaum".

Look-alikes (brushed-steel forceps that differ in the tips) are checked by a second stage: frozen DINOv2 features of
the whole masked instrument and of its tip (cut along the mask's long axis, so turning it does not matter), plus its
length when an ArUco marker (`tracker_aruco_marker_mm`) lies on the mat. It runs only on instruments that have
settled, and on "Sankalpa, count the tray" (`sankalpa track --snapshot`: the tally of the quick live view against the
kit's expected counts; the pre-op and post-op counts look more closely and find far more). Below
`tracker_verify_floor`, or too close to the runner-up (`tracker_verify_margin`), a box is marked UNVERIFIED in amber,
never named wrong. Each instrument box carries a number: "Sankalpa, correct number 3 to Metzenbaum" (or `sankalpa
track --correct 3 metz`) names it, and adds that view to the instrument so the check learns the room's light and
glare.

Spoken names are matched to instruments by sound and spelling, so Whisper's "Metsenbaum", "the backy" (DeBakey) or
"kosher" (Kocher) still find the instrument. Kits: `sankalpa enroll --list`, `--use-kit general_laparotomy`;
`sankalpa track instruments` tracks the whole active kit.

**An instrument by name.** In camera mode, "Sankalpa, track the trocar" or "where is the Allis?" boxes the instrument in
the picture. The quick live view misses most of a real tray, so this takes the close look a count takes (`src/pointing.py`,
`src/closer.py`) and compares every outline with the whole kit, so that a look-alike does not pass for it. Blue is
recognised; amber may be the one, so a person checks; "not seen" does not mean it is not there. Between two looks
(`tracker_point_every_s`) the box follows its piece of the picture. A look took 8 to 24 s in tests on 4 processor cores
without a graphics card. Saying a name during a count does the same, and keeps the count's boxes.

A name can be said short, or in another order: "saw blade", "curved retractor", "2.5 mm drill bit". One that fits two
instruments equally ("drill bit") is taken for neither. The enrolled names are given to Whisper to expect, before
`whisper_initial_prompt`.

**Tray counts, pre-op and post-op.** "Sankalpa, lock pre-op count", "verify post-op count" and "recount" (or `sankalpa
count --phase pre|post|--recount`) take a stabilised snapshot of the active kit: refused while a hand is in the tray
("Hands detected — clear tray to count"); watched over `tracker_count_window_s` (1.5–2 s), then its last picture
looked at again, larger and with a lower bar than the live boxes (`src/closer.py`); every outline checked by the
Tier-B verifier, which settles which of them are the tools; each mask's area and solidity compared with the
instrument's enrolled single-tool shape, so a pile gets a red "OVERLAPPING TOOLS — PLEASE SEPARATE" box and blocks
confirmation until it is separated or overridden (`--override-overlap`, recorded). A session is one JSON file in
`state/counts/<id>.json` (status `OPEN` → `PRE_LOCKED` → `DISCREPANCY`/`RECONCILED`: the pre-op tray picture, counts,
boxes and a thumbnail of every item; each post-op attempt with its diff and resolution notes; sign-offs with optional
initials), its pictures beside it. A post-op scan colours boxes matched (green), extra (magenta), unverified (amber)
and overlapping (red), and shows a MISSING vs PRE-OP panel with each missing tool's own pre-op thumbnail. Saying a
missing tool's name boxes it if the close look finds it, and otherwise says "not seen" and, if it was seen before,
where and when. Nothing is locked or reconciled by Sankalpa: `sankalpa count` asks a person with `sankalpa confirm`
(initials per `count_signoff`: `optional`, `single` or `dual`), and a discrepancy needs a resolution note to be
confirmed. The pre-op count is also compared with the kit's expected counts (`default_tray_count`), so a tool the
camera misses at both counts does not pass as a match, and with the staff's own number when given (`--manual N`): a
difference blocks the lock until a recount or a `--note`. Tapping an amber box in the camera window (or "fix number
3") accepts its best guess, teaches the verifier, and re-evaluates the diff without counting again. It is an assistive
count verification aid beside the mandatory manual count, never instead of it; see `docs/clinical-guide.md` (6.5).

Spoken (after the wake word) | Goes to
:--- | :---
"track the pen", "track the metz and the Kocher", "track the instruments" | `track` (instrument names resolved to ids)
"where is the Kocher?", "locate the metz" | `locate` (only for an enrolled instrument; anything else is a question)
"stop tracking"; "clear focus", "remove focus", "show all", "reset view" | `stop`; `clear_focus`
"enroll new instrument (called X)", "register the X" | `enroll` (with `tracker_source` as the camera)
"count the tray", "tray count", "take a snapshot" | `snapshot`
"lock pre-op count", "verify post-op count", "recount" | `count` (`phase`)
"fix number 3", "confirm number 3", "accept box 3" | `correct` with `accept_guess`
"correct number 3 to X", "relabel 3 as X", "number three is a X" | `correct`

`sankalpa route "…"` shows where a sentence would go, and which instrument a name resolves to.

The tracker daemon's socket protocol (one JSON object per line, `$XDG_RUNTIME_DIR/sankalpa-tracker.sock`): `track`
(`names`, `instruments`, `source`, `kit`), `stop`, `clear_focus`, `enroll` (`name`, `aliases`, `expected`, `kit`,
`length_mm`, `shots`, `source`), `correct` (`track_id`, `instrument` or `accept_guess`), `snapshot`, `count` (`phase`,
`session`, `kit`, `source`, `manual`), `count_confirm`, `locate` (`instrument`), `reload`, `kit` (`use`), `status`,
`warm`, `quit`. `status` gives `count`, `fresh_count`, `stable_objects` (with `instrument_id` and `verification`),
`tray_clear`, `kit` and `enroll` (the enrollment's phase, views and next step).

```bash
uv venv --python 3.12 .venv-track
uv pip install --python .venv-track/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-track/bin/python ultralytics
bin/sankalpa track --warm    # the first run downloads the models (about 600 MB) into models/
                             # the verifier's DINOv2 (85 MB) goes to ~/.cache/torch/hub at its first use
```

## Integrated Object Detection (`object-detection/`)

Sankalpa includes a modular real-time object-detection and hand-holding application in [`object-detection/`](object-detection/README.md) (`YOLO-World` + optional fine-tuned custom YOLO checkpoints + `MediaPipe Hands` + CIELAB/HSV color classification). Sankalpa handles all wake-word speech recognition and female SAPI5 / Linux TTS answers (`speak_answers = true`), while `object-detection/` runs vision-only and exposes a loopback JSON TCP bridge (`127.0.0.1:47614`, configurable via `SANKALPA_VISION_PORT` or `SANKALPA_VISION_DIR`).

1. **Dependencies:** Run `windows\install.ps1` (creates `object-detection\.venv`) or install manually:
   ```powershell
   cd object-detection
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Model weights (`object-detection/models/`, excluded from Git):**
   - `yolov8m-worldv2.pt` (downloaded automatically on first run into `object-detection/models/`, or placed manually there).
   - `writing_tools_best.pt` (optional fine-tuned `pen` / `pencil` / `marker` checkpoint in `object-detection/models/` for hybrid mode; without it, `auto` falls back cleanly to `YOLO-World`).
   - `hand_landmarker.task` (downloaded automatically into `object-detection/models/` when MediaPipe Tasks API is used on Python 3.12+).
3. **Run standalone:**
   ```powershell
   cd object-detection
   .\.venv\Scripts\python.exe main.py            # Live webcam
   .\.venv\Scripts\python.exe main.py --upload   # Pick a local video file
   ```
4. **Run complete Sankalpa with voice + vision:** Launch `windows\start-sankalpa.cmd` (or `sankalpa listen`), then say *"Sankalpa, open object detection"*, *"Sankalpa, am I holding a black pen?"*, *"Sankalpa, focus on black pen"*, *"Sankalpa, clear focus"*, or *"Sankalpa, close object detection"*. When the vision bridge is not running, *"clear focus"* continues routing to Sankalpa's native tracker cleanly.

## Tests

Every push to any branch runs all of these on GitHub (`.github/workflows/tests.yml`), and a pull request shows the result
of its branch's last commit. If several commits are pushed together, the tests run on the newest.

| Test | What it checks | Run it here |
| :--- | :--- | :--- |
| `rust-linux`, `rust-windows` | The Rust program's unit tests on both systems | `cargo test --manifest-path rs/Cargo.toml` |
| `tracker` | The daemon's unit tests and the fake tray maker's, without a model | `.venv-track/bin/python tests/test_tracker.py`, `… tests/test_fake_trays.py` |
| `object-detection` | That component's own tests | `cd object-detection && python -m pytest` |
| `voice` | 32 spoken requests in 5 voices, through the real listener ([how to](tests/voice/README.md)) | `python tests/voice/run_voice.py` |
| `fake-trays` | Counts, boxes for named instruments, and spoken requests through to boxes, on the [fake tray videos](tests/fake_trays/README.md) with the real models | `tests/fake_trays/run_counts.py`, `run_pointing.py` |
| `game` | The scrub nurse game's content, and six whole games played in Chrome | `cd game && npm ci && npm test && npm run test:play` |

Run the tracker's tests with `.venv-track`: a Python without numpy and OpenCV skips the ones that need them.

Not run automatically, since they need this desktop, a microphone or a paid model: `tests/01-pointer-move.sh` (the real
pointer; logs in `state/tests/`), `tests/soak.sh` (three hours of everything; `--report` sums it up) and
`freefall/clients/target/release/freefall-linux input-test --help`. No test uses real instruments, blood or staff voices.

## Useful Debugging Commands

```bash
# View the last 5 Sankalpa requests (readable or JSON)
cat ~/Projects/sankalpa/state/recent-requests.log
cat ~/Projects/sankalpa/state/recent-requests.json

# What the tracker is doing, and what it found
sankalpa track --status; tail -f state/tracker.log

# The instrument library, a count now, and which instrument a spoken name means
sankalpa enroll --list; sankalpa track --snapshot; sankalpa route "track the metsenbaum"

# Tray count sessions: the list, the latest in full, and where "verify post-op count" goes
sankalpa count --list; sankalpa count --show; sankalpa route "verify post-op count"

# Type or click without a model (drive-mode input test; goes to the focused window)
freefall/clients/target/release/freefall-linux input-test type "hello"

# Watch live wake-word detections and voice transcripts
journalctl --user -u freefall-listener.service -f

# Reload config after editing config/listener.toml
systemctl --user reload freefall-listener.service

# Restart the listener after rebuilding rs/
systemctl --user restart freefall-listener.service

# What the listener hears in a recording (16 kHz mono WAV), without the mic
sankalpa listen --file recording.wav

# Test the translucent overlay toast directly
sankalpa toast --duration 3 "YES"

# Refresh Omarchy Menu after editing config/omarchy-menu.jsonc
omarchy menu refresh

# Restart Hyprland portal after editing config/xdph.conf
systemctl --user restart xdg-desktop-portal-hyprland.service
```

## Contributors

- Jayanth Bagare ([@jayanthbagare](https://github.com/jayanthbagare)): design, direction and testing.
- Claude (Anthropic's AI model, working through Claude Code): the Rust program in `rs/`, the tracker daemon, the
  drive-mode, drawing and Windows changes in the Freefall fork, and this documentation.

Sankalpa is built on [Freefall](https://github.com/walidboulanouar/freefall) by Walid Boulanouar.
