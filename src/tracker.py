#!/usr/bin/env python3
"""Sankalpa's live object tracker: boxes that follow what you name on screen.

    sankalpa track pen                 track "pen" (starts this daemon if needed)
    sankalpa track pen "coffee mug"    several things at once
    sankalpa track --stop | --status | --warm | --quit

This file is the daemon only (`tracker.py --daemon`): the part of Sankalpa
that needs ultralytics and OpenCV. The `sankalpa` program (rs/) understands
the spoken request, starts the daemon and talks to it over a socket, one
JSON message per line.

Everything runs on this computer, but for the one question below, which
`tracker_ask_model = false` switches off. A daemon keeps an
open-vocabulary detector (YOLOE, text prompted) loaded, so a new request only
has to encode its words. While tracking it loops:

    grab the screen (grim) -> detect -> send the boxes to `sankalpa overlay`

Once something is found it grabs only a window around it, which is faster
and sees small things better; when it is lost it looks at the whole screen
again. Settings are in config/listener.toml (`tracker_*`).

The detector does not know every thing (a thin pen on a desk, say). When it
finds nothing for `tracker_ask_after_s` seconds, Sankalpa's own model (the
one in config/config.toml) is asked once where the thing is, in a screenshot,
and a small visual tracker (OpenCV's ViT tracker) follows that spot from then
on, many times a second. The model is asked again every `tracker_recheck_s`
seconds to put the box right or to say the thing is gone; while it keeps
finding nothing the wait doubles each time (up to 16x), so an absent thing
does not cost a request every few seconds. `tracker_ask_model
= false` keeps every screenshot on this computer.

Counting: one box is one object whatever names it got (`dedup`, a near
tie is marked VERIFY); what is counted (`Consensus.stable_objects`, the
HUD) is built from fresh detections only, over a short window, so a
one-frame dropout or a stray flash does not change it. Hands are watched
too: HELD (debounced) and TRAY CLEAR (no hand for `tracker_tray_clear_s`).

Camera mode (`--source /dev/video0`, a URL or a video file; `tracker_source`)
reads frames from a camera instead of the screen and shows them in a local
viewer with the same `tracks` message; the model is never asked there.

Instruments are taught by showing (src/instruments.py, `sankalpa enroll`):
3-5 views' visual-prompt embeddings are averaged and bound next to the text
prompts (models/tray_profile.npz); a frozen DINOv2 verifier checks settled
look-alikes by their whole shape, their tip and their length, and says
UNVERIFIED rather than guess.

An instrument asked for by name in camera mode is found by the count's
close look, compared with the whole kit (src/closer.py, src/pointing.py).

Tray counts (src/counts.py, `sankalpa count`): an assistive cross-check
beside the mandatory manual count, never instead of it. "Lock pre-op count"
and "verify post-op count" take a count only while the tray is clear of
hands, over a 1.5-2 s window, verify every settled mask (Tier B), flag piles
of tools, and keep the tray picture and a thumbnail of each tool in
state/counts/<session_id>/. A closing scan is diffed against the opening
count (matched green, extra magenta, unverified amber, a pile red), with
ghost thumbnails of what is missing. Nothing is locked or reconciled until a
person confirms it (`sankalpa confirm`, `count_confirm`).

The parts that need no model (the search window, box smoothing, the ask
back-off, the PPM reader, dedup, consensus, debouncing, the tray state)
are pure functions, tested in tests/test_tracker.py.
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

IS_WINDOWS = os.name == "nt"
PROJECT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_DIR / "config" / "listener.toml"
MODELS_DIR = PROJECT_DIR / "models"
# Windows has no Unix sockets in Python: the daemon listens on this loopback port.
WINDOWS_PORT = 47613
LOG_PATH = PROJECT_DIR / "state" / "tracker.log"


def socket_path() -> Path:
    runtime = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    return Path(runtime) / "sankalpa-tracker.sock"


def client_socket() -> socket.socket:
    """Connected to a running daemon, or OSError."""
    if IS_WINDOWS:
        s = socket.socket(socket.AF_INET)
        s.connect(("127.0.0.1", WINDOWS_PORT))
    else:
        s = socket.socket(socket.AF_UNIX)
        s.connect(str(socket_path()))
    return s


def hidden() -> dict:
    """Popen arguments for a console program that must not flash a window."""
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if IS_WINDOWS else {}


def overlay_command() -> list[str]:
    """`sankalpa overlay`: the program that started this daemon names itself."""
    program = os.environ.get("SANKALPA_BIN")
    if not program:
        name = "sankalpa.exe" if IS_WINDOWS else "sankalpa"
        program = str(PROJECT_DIR / "rs" / "target" / "release" / name)
    return [program, "overlay"]


def toast(title: str, text: str, seconds: float = 3.0) -> None:
    """`sankalpa toast`: the enrolment's confirmations, seen without looking at a terminal."""
    program = overlay_command()[0]
    if not Path(program).is_file():
        return
    try:
        subprocess.Popen([program, "toast", "--title", title, "--duration", str(seconds), text],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **hidden())
    except OSError:
        pass


def grab_screen(region: Box):
    """The screen region as a BGR image (numpy), in the screen's own pixels.

    Always at full resolution: a plain grab is a fast buffer copy (~50 ms),
    while asking grim to scale (`-s`) makes the compositor re-render every
    frame (hundreds of ms). Searching a smaller picture is done by giving the
    detector a smaller `imgsz`, not by scaling the grab."""
    import numpy as np

    x, y, w, h = (int(round(v)) for v in region)
    if IS_WINDOWS:
        import mss

        with mss.mss() as sct:
            shot = sct.grab({"left": x, "top": y, "width": w, "height": h})
        return np.ascontiguousarray(np.frombuffer(shot.bgra, dtype=np.uint8).reshape(shot.height, shot.width, 4)[:, :, :3])
    out = subprocess.run(["grim", "-t", "ppm", "-g", f"{x},{y} {w}x{h}", "-"], capture_output=True, timeout=5).stdout
    width, height, rgb = parse_ppm(out)
    return np.frombuffer(rgb, dtype=np.uint8).reshape(height, width, 3)[:, :, ::-1]  # the detector wants BGR


@dataclass
class Settings:
    model: str = "yoloe-11s-seg.pt"
    confidence: float = 0.2
    # Detector input size while following something, and while searching the
    # whole screen for it. Bigger sees smaller things but costs about the
    # square of the size in CPU, so the screen search stays small (640).
    follow_size: int = 480
    search_size: int = 640
    window_size: int = 640
    # Stop by itself after this long, and leave the daemon after this long idle.
    timeout_s: float = 300.0
    idle_exit_s: float = 1800.0
    max_boxes: int = 6
    # The same while enrolled instruments are tracked: a whole tray. A count
    # with more things in view than this is refused, never cut short.
    count_max_boxes: int = 60
    # Ask the model in config/config.toml when the detector finds nothing.
    ask_model: bool = True
    ask_after_s: float = 1.5
    recheck_s: float = 6.0
    # Where frames come from: "" is the screen (grim / mss); a camera
    # (/dev/video0, or 0), an RTSP / HTTP URL or a video file is "camera
    # mode": shown in a local viewer, and no frame ever leaves the computer.
    source: str = ""
    # One physical thing is one object: boxes of different names that
    # overlap this much are the same thing (class-agnostic NMS). A name
    # suppressed within `ambiguity_margin` of the winner's score is kept as an
    # ambiguous candidate, and the box is marked VERIFY.
    dedup_iou: float = 0.5
    ambiguity_margin: float = 0.08
    # A thing counts (stable_objects) once it was seen in at least
    # `consensus_min_ratio` of the frames of the last `consensus_window_s`,
    # and stops counting after `consensus_max_gap` frames unseen.
    consensus_window_s: float = 1.5
    consensus_min_ratio: float = 0.7
    consensus_max_gap: int = 2
    # Hands: also look for hands, to tell what is held and whether the tray is clear.
    watch_hands: bool = True
    hand_debounce_frames: int = 5
    hand_debounce_s: float = 0.3
    tray_clear_s: float = 1.0
    # Instruments taught by showing (src/instruments.py, `sankalpa enroll`).
    # Views taken per instrument (3-5), and what the detector is asked for
    # while one is being enrolled (any of these finds the instrument's mask).
    enroll_shots: int = 4
    enroll_prompts: str = "surgical instrument, scissors, forceps, clamp, tool, utensil"
    # Tier B: the look-alike verifier, on settled instruments only. A name
    # is VERIFIED when its score is at least `verify_floor` and beats the
    # runner-up by `verify_margin`; otherwise the box says UNVERIFIED.
    verifier: bool = True
    verify_floor: float = 0.6
    verify_margin: float = 0.04
    verify_w_full: float = 0.4
    verify_w_tip: float = 0.6
    verify_w_length: float = 0.15
    length_tolerance_mm: float = 20.0
    verify_every_s: float = 8.0
    # Side of an ArUco marker (DICT_4X4_50) on the mat, in mm, for lengths; 0: none.
    aruco_marker_mm: float = 0.0
    # Tray counts (src/counts.py): the tray is watched over this window
    # (1.5-2.0 s) and must stay clear of hands; then its last picture is
    # looked at again, larger and with a lower bar than the live loop's
    # (src/closer.py: `count_size`, `count_confidence`), every outline in it
    # is verified (waiting at most `count_verify_wait_s`), and a mask with
    # `overlap_area_ratio` times one tool's enrolled area (or a much less
    # solid outline) is a pile: OVERLAPPING TOOLS, and the count is not locked.
    count_window_s: float = 1.75
    count_verify_wait_s: float = 20.0
    count_size: int = 1280
    count_confidence: float = 0.03
    # An instrument asked for by name in camera mode is found by the same close
    # look (src/pointing.py), again after this many seconds.
    point_every_s: float = 5.0
    overlap_area_ratio: float = 1.6
    overlap_solidity_drop: float = 0.2


def load_settings(path: Path = CONFIG_PATH) -> Settings:
    s = Settings()
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return s
    except Exception as exc:
        # What the file says about sending screenshots is not known: none is sent.
        log(f"{path} cannot be read ({exc}): defaults, and the model is never asked")
        s.ask_model = False
        return s
    if not isinstance(data.get("tracker_ask_model", True), bool):
        log("tracker_ask_model is neither true nor false: the model is never asked")
        s.ask_model = False
    for key in s.__dataclass_fields__:
        value = data.get(f"tracker_{key}")
        kind = type(getattr(s, key))
        # A bool is an int to isinstance: only a bool setting takes one
        # (before, `tracker_ask_model = false` was skipped and the model asked).
        if isinstance(value, bool) != (kind is bool) or not isinstance(value, (kind, int) if kind is float else kind):
            continue
        setattr(s, key, kind(value))
    return s


def signoff_rule(path: Path = CONFIG_PATH) -> str:
    """`count_signoff`: "optional", "single" or "dual". ValueError when it
    cannot be told: a count is then not confirmed, rather than confirmed
    with fewer initials than the facility asks for."""
    try:
        word = tomllib.loads(path.read_text(encoding="utf-8")).get("count_signoff", "optional")
    except FileNotFoundError:
        return "optional"
    except (OSError, ValueError) as exc:
        raise ValueError(f"config/listener.toml cannot be read, so who must sign is not known: {exc}") from None
    # The same words rs/src/count.rs SignOff::parse takes.
    known = {"": "optional", "optional": "optional", "none": "optional", "single": "single", "one": "single",
             "dual": "dual", "two": "dual", "double": "dual"}
    rule = known.get(str(word).strip().lower())
    if rule is None:
        raise ValueError(f"count_signoff = {word!r} in config/listener.toml: optional, single or dual")
    return rule


def safe_source(source: str) -> str:
    """A video source as it may be logged and shown: a camera's address
    without its user name, password or access token."""
    return re.sub(r"(://[^?]*)\?.*$", r"\1", re.sub(r"://[^/]*@", "://", source or ""))


def fetch(url: str, path: Path, sha256: str) -> None:
    """Download a file whole, and only the very file expected."""
    import hashlib
    import urllib.request

    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise RuntimeError(f"{path.name}: the download is not the expected file")
    part = path.with_suffix(path.suffix + ".part")
    part.write_bytes(data)
    os.replace(part, path)


def lock_down(folder: Path) -> None:
    """state/ (tray pictures, initials, notes, transcripts, logs) for its
    owner only: what this process writes from now on, and what is there."""
    os.umask(0o077)
    if IS_WINDOWS:
        return  # the user profile's own access list
    folder.mkdir(parents=True, exist_ok=True)
    for root, _, files in os.walk(folder):
        for path in [root, *(os.path.join(root, f) for f in files)]:
            try:
                if not os.path.islink(path):
                    os.chmod(path, os.stat(path).st_mode & 0o700)
            except OSError as exc:
                log(f"permissions of {path}: {exc}")


# ------------------------------------------------------------------ pure parts

def parse_ppm(data: bytes) -> tuple[int, int, memoryview]:
    """A binary PPM (P6, 8 bits): width, height and the RGB bytes."""
    if data[:2] != b"P6":
        raise ValueError("not a PPM image")
    fields: list[int] = []
    i = 2
    while len(fields) < 3:
        while data[i : i + 1].isspace():
            i += 1
        if data[i : i + 1] == b"#":
            i = data.index(b"\n", i) + 1
            continue
        j = i
        while not data[j : j + 1].isspace():
            j += 1
        fields.append(int(data[i:j]))
        i = j
    width, height, maxval = fields
    if maxval != 255:
        raise ValueError("PPM is not 8 bits a channel")
    body = memoryview(data)[i + 1 :]
    if len(body) < width * height * 3:
        raise ValueError("PPM is cut short")
    return width, height, body[: width * height * 3]


Box = tuple[float, float, float, float]  # x, y, w, h in global screen points


def ask_interval(recheck_s: float, blank_asks: int) -> float:
    """Seconds to wait before asking the model again while nothing is found:
    doubles with each empty answer (up to 16x), so a thing that is not on
    screen is not asked about every few seconds, spending credit for nothing."""
    return recheck_s * 2 ** min(max(0, blank_asks), 4)


def search_window(boxes: list[Box], screen: Box, margin: float = 0.5, least: float = 480.0) -> Box:
    """The part of the screen to look at next: around everything being
    followed, with room to move (`margin` times its size on each side, at
    least `least` points square), clipped to the screen. No boxes: all of it."""
    sx, sy, sw, sh = screen
    if not boxes:
        return screen
    left = min(b[0] for b in boxes)
    top = min(b[1] for b in boxes)
    right = max(b[0] + b[2] for b in boxes)
    bottom = max(b[1] + b[3] for b in boxes)
    cx, cy = (left + right) / 2, (top + bottom) / 2
    w = min(sw, max(least, (right - left) * (1 + 2 * margin)))
    h = min(sh, max(least, (bottom - top) * (1 + 2 * margin)))
    x = min(max(sx, cx - w / 2), sx + sw - w)
    y = min(max(sy, cy - h / 2), sy + sh - h)
    return (float(round(x)), float(round(y)), float(round(w)), float(round(h)))


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def smooth(previous: list[tuple[str, Box]], current: list[tuple[str, Box]], keep: float = 0.35) -> list[tuple[str, Box]]:
    """Steady the boxes: one that overlaps the same thing's last box moves
    most of the way to its new place (`keep` of the old one stays), so the
    outline does not shiver; a jump or a new thing is taken as it is."""
    out: list[tuple[str, Box]] = []
    for label, box in current:
        best, overlap = None, 0.3
        for old_label, old in previous:
            if old_label == label and (o := iou(old, box)) > overlap:
                best, overlap = old, o
        if best is not None:
            box = tuple(keep * a + (1 - keep) * b for a, b in zip(best, box))  # type: ignore[assignment]
        out.append((label, box))
    return out


def overlay_message(tracks: list, hud: dict | None = None) -> str:
    """The overlay's `tracks` line. Each track is (label, box) or (label,
    box, extra): extra fields ("verify", "candidates", "held") and the `hud`
    are added only when present, so a plain set is the same line as ever and
    an older overlay reads the new one (it ignores fields it does not know)."""
    boxes = []
    for label, b, *extra in tracks:
        item = {"x": round(b[0], 1), "y": round(b[1], 1), "w": round(b[2], 1), "h": round(b[3], 1), "label": label}
        if extra and extra[0]:
            item.update(extra[0])
        boxes.append(item)
    message: dict = {"shape": "tracks", "boxes": boxes}
    if hud:
        message["hud"] = hud
    return json.dumps(message) + "\n"


# ------------------------------------------------------------------ counting

HAND = "hand"


@dataclass
class Detection:
    """One box the detector found in one frame."""

    label: str
    box: Box
    score: float
    # Other names suppressed onto this box whose score was close to its own.
    candidates: list[str] | None = None
    # An enrolled instrument's id when the box came from its visual prompt.
    instrument_id: str | None = None
    # The segmentation outline, in the same points as `box` (None: no mask).
    polygon: object = None
    # The close look's outline it was made from (src/closer.py), if any.
    look: object = None


def _nested(a: Box, b: Box, least: float = 0.9) -> bool:
    """One box (nearly) inside the other: a thin thing's part found again
    inside its whole box, which IoU alone lets through (it can be < 0.5)."""
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    smaller = min(a[2] * a[3], b[2] * b[3])
    return smaller > 0 and ix * iy / smaller >= least


def dedup(found: list[Detection], iou_threshold: float = 0.5, margin: float = 0.08) -> list[Detection]:
    """Class-agnostic NMS: one physical box is one object, whatever names
    the detector gave it ("brown pen" and "brown pencil" on one pen). The
    best-scoring name wins; a suppressed name scoring within `margin` of it
    is kept in `candidates`, for the HUD to show VERIFY instead of a second
    object."""
    kept: list[Detection] = []
    for d in sorted(found, key=lambda d: -d.score):
        winner = next(
            (k for k in kept if iou(k.box, d.box) >= iou_threshold or (k.label == d.label and _nested(k.box, d.box))),
            None,
        )
        if winner is None:
            kept.append(Detection(d.label, d.box, d.score, None, d.instrument_id, d.polygon))
        elif d.label != winner.label and winner.score - d.score <= margin + 1e-9:
            winner.candidates = winner.candidates or []
            if d.label not in winner.candidates:
                winner.candidates.append(d.label)
    return kept


class Debounce:
    """A state that changes only once the new value has held for `frames`
    frames in a row, or for `seconds` (and at least two frames): one odd
    frame does not flip it."""

    def __init__(self, value, frames: int = 5, seconds: float = 0.3):
        self.value = value
        self.frames, self.seconds = max(1, frames), seconds
        self._pending = value
        self._count = 0
        self._since = 0.0

    def update(self, raw, now: float):
        if raw == self.value:
            self._pending, self._count = raw, 0
            return self.value
        if raw != self._pending:
            self._pending, self._count, self._since = raw, 0, now
        self._count += 1
        if self._count >= self.frames or (self._count >= 2 and now - self._since >= self.seconds):
            self.value, self._count = raw, 0
        return self.value


class TrayClear:
    """True only once no hand has been seen for `hold_s` seconds in a row;
    any hand makes it false at once."""

    def __init__(self, hold_s: float = 1.0):
        self.hold_s = hold_s
        self.clear_since: float | None = None
        self.value = False

    def update(self, hands: int, now: float) -> bool:
        if hands:
            self.clear_since = None
        elif self.clear_since is None:
            self.clear_since = now
        self.value = self.clear_since is not None and now - self.clear_since >= self.hold_s
        return self.value


def _inside(box: Box, region: Box | None) -> bool:
    if region is None:
        return True
    cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
    return region[0] <= cx <= region[0] + region[2] and region[1] <= cy <= region[1] + region[3]


def _overlaps(hand: Box, thing: Box, least: float = 0.15) -> bool:
    """A hand on a thing: it covers at least `least` of the thing's box."""
    ix = max(0.0, min(hand[0] + hand[2], thing[0] + thing[2]) - max(hand[0], thing[0]))
    iy = max(0.0, min(hand[1] + hand[3], thing[1] + thing[3]) - max(hand[1], thing[1]))
    area = thing[2] * thing[3]
    return area > 0 and ix * iy / area >= least


class Consensus:
    """Objects followed across frames by overlap, whatever their name, so
    counting does not jump with every frame.

    Only fresh detections go in (never a box kept on screen for looks). A
    track is in `stable_objects` when it was seen in at least `min_ratio` of
    the frames it was looked for during the last `window_s` seconds, has
    been around that long (`min_ratio * window_s`), and was last seen at
    most `max_gap` frames ago: a thin thing that drops out for a frame stays
    counted, a stray flash never is, and a thing taken away stops counting
    within a few frames."""

    def __init__(self, window_s: float = 1.5, min_ratio: float = 0.7, max_gap: int = 2, match_iou: float = 0.3,
                 held_frames: int = 5, held_s: float = 0.3):
        self.window_s, self.min_ratio, self.max_gap, self.match_iou = window_s, min_ratio, max_gap, match_iou
        self.held_frames, self.held_s = held_frames, held_s
        self.tracks: list[dict] = []
        self._next_id = 1
        self._now = 0.0

    def reset(self) -> None:
        self.tracks = []

    def update(self, now: float, found: list[Detection], region: Box | None = None, hands: list[Box] | None = None) -> list[int]:
        """Take in one frame: `found` (deduplicated, fresh), the part of the
        picture that was looked at (`region`; a track outside it is neither
        seen nor missed) and the hands in it (None: hands are not watched).
        Returns each detection's track id."""
        ids = [0] * len(found)
        # Pair each detection with the track it overlaps most (one each).
        pairs = sorted(
            ((iou(t["box"], d.box), ti, di) for ti, t in enumerate(self.tracks) for di, d in enumerate(found)),
            reverse=True,
        )
        used_t: set[int] = set()
        used_d: set[int] = set()
        for overlap, ti, di in pairs:
            if overlap < self.match_iou or ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            t, d = self.tracks[ti], found[di]
            t.update(box=d.box, score=d.score, candidates=list(d.candidates or []), frames_since_seen=0, last_seen=now,
                     instrument=d.instrument_id)
            t["frames"].append((now, d.label))
            ids[di] = t["id"]
        for ti, t in enumerate(self.tracks):
            if ti not in used_t and _inside(t["box"], region):
                t["frames_since_seen"] += 1
                t["frames"].append((now, None))
        for di, d in enumerate(found):
            if di not in used_d:
                self.tracks.append({
                    "id": self._next_id, "box": d.box, "score": d.score, "candidates": list(d.candidates or []),
                    "first_seen": now, "last_seen": now, "frames_since_seen": 0, "frames": [(now, d.label)],
                    "instrument": d.instrument_id,
                    "held": Debounce("UNKNOWN", self.held_frames, self.held_s),
                })
                ids[di] = self._next_id
                self._next_id += 1
        cutoff = now - self.window_s
        for t in self.tracks:
            t["frames"] = [f for f in t["frames"] if f[0] >= cutoff]
            raw = "HELD" if any(_overlaps(h, t["box"]) for h in hands or []) else "UNKNOWN"
            if hands is not None:
                t["held"].update(raw, now)
        # Gone: not seen once in the whole window.
        self.tracks = [t for t in self.tracks if any(label for _, label in t["frames"])]
        self._now = now
        return ids

    def _view(self, t: dict) -> dict:
        labels = [label for _, label in t["frames"] if label]
        # The name it was given most often lately: a pen/pencil flicker does not rename it.
        label = max(set(labels), key=lambda n: (labels.count(n), n == labels[-1])) if labels else ""
        hits = len(labels)
        looked = len(t["frames"])
        return {
            "id": t["id"],
            "label": label,
            "box": t["box"],
            "score": round(t["score"], 3),
            "ambiguous_candidates": [c for c in t["candidates"] if c != label],
            "is_fresh": t["frames_since_seen"] == 0,
            "frames_since_seen": t["frames_since_seen"],
            "ratio": round(hits / looked, 3) if looked else 0.0,
            "held": t["held"].value,
            "instrument_id": t.get("instrument"),
        }

    def objects(self) -> list[dict]:
        return [self._view(t) for t in self.tracks]

    def is_stable(self, t: dict) -> bool:
        labels = sum(1 for _, label in t["frames"] if label)
        looked = len(t["frames"])
        old_enough = self._now - t["first_seen"] >= self.min_ratio * self.window_s - 1e-9
        return (
            looked > 0
            and labels / looked >= self.min_ratio
            and old_enough
            and t["frames_since_seen"] <= self.max_gap
        )

    def stable_objects(self) -> list[dict]:
        return [self._view(t) for t in self.tracks if self.is_stable(t)]


def fresh_count(objects: list[dict]) -> int:
    """How many things are in view right now: only boxes seen this very frame
    (`frames_since_seen == 0`). A box shown a little longer for looks never counts."""
    return sum(1 for o in objects if o.get("is_fresh") and o.get("frames_since_seen", 1) == 0)


# ------------------------------------------------------------------ frames from a camera or a file

def is_camera_source(source: str) -> bool:
    """Anything but the screen: a camera, a stream or a video file."""
    return bool(source and source.strip() and source.strip().lower() not in ("screen", "grim"))


def may_ask_model(settings: Settings, source: str) -> bool:
    """Whether a frame may be sent to the model at all. Never in camera
    mode, whatever the configuration says: a camera's frames stay here."""
    return settings.ask_model and not is_camera_source(source)


# Set while frames come from a camera: ask_model refuses, as a last guard.
LOCAL_ONLY = threading.Event()


def open_capture(source: str):
    """cv2.VideoCapture for /dev/videoN, a camera index, a URL or a file."""
    import cv2

    s = source.strip()
    if s.isdigit():
        cap = cv2.VideoCapture(int(s))
    elif m := re.fullmatch(r"/dev/video(\d+)", s):
        cap = cv2.VideoCapture(int(m.group(1)), cv2.CAP_V4L2)
    else:
        cap = cv2.VideoCapture(s)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video source {safe_source(source)!r}")
    return cap


class CameraLost(RuntimeError):
    """No new picture from the camera: nothing may be counted."""


class HandsInPicture(RuntimeError):
    """The close look found a hand on the tray that the live loop had missed."""


class CameraFeed:
    """The newest frame of a camera, stream or file, read on its own thread,
    so a slow detector never makes the picture lag (a stream is not left to
    buffer old frames). A file plays at its own rate and loops. A camera that
    stops giving pictures is an error after `STALE_S`, never its last picture
    again (a count would be taken of a tray that is no longer so), and it is
    opened again when it comes back."""

    STALE_S = 1.5

    def __init__(self, source: str):
        import cv2

        self.source = source
        self.cap = open_capture(source)
        self.is_file = Path(source).is_file()
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 0.0
        self.frame_s = 1.0 / fps if self.is_file and 1.0 <= fps <= 240.0 else 0.0
        self.frame = None
        self.frame_at = 0.0
        self.lock = threading.Lock()
        self.running = True
        self.got = threading.Event()
        self.reader = threading.Thread(target=self._read, name="camera", daemon=True)
        self.reader.start()
        if not self.got.wait(10):
            self.close()
            raise RuntimeError(f"no frame from {safe_source(source)!r}")

    def _read(self) -> None:
        """The reader's thread. Only it ever touches the capture: OpenCV hangs
        or crashes when one is released while another thread reads from it."""
        try:
            self._read_frames()
        finally:
            self.cap.release()

    def _read_frames(self) -> None:
        import cv2

        retried = time.monotonic()
        rewound = False
        while self.running:
            t0 = time.monotonic()
            ok, frame = self.cap.read()
            if not ok:
                if self.is_file and not rewound:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    rewound = True
                    continue
                time.sleep(0.05)
                if not self.is_file and self.stale() and t0 - retried > 2.0:
                    retried = t0
                    self.reopen()
                continue
            rewound = False
            with self.lock:
                self.frame, self.frame_at = frame, time.monotonic()
            self.got.set()
            if self.frame_s:
                time.sleep(max(0.0, self.frame_s - (time.monotonic() - t0)))

    def reopen(self) -> None:
        try:
            self.cap.release()
            self.cap = open_capture(self.source)
        except Exception:
            pass  # not back yet: read() goes on failing, and it is tried again

    def stale(self) -> bool:
        with self.lock:
            return time.monotonic() - self.frame_at > self.STALE_S

    def size(self) -> Box:
        with self.lock:
            h, w = self.frame.shape[:2]
        return (0.0, 0.0, float(w), float(h))

    def latest(self):
        with self.lock:
            return self.frame

    def grab(self, region: Box):
        if self.stale():
            raise CameraLost("the camera gives no new picture")
        frame = self.latest()
        x, y, w, h = (int(round(v)) for v in region)
        return frame[max(0, y) : y + h, max(0, x) : x + w]

    def close(self) -> None:
        """Ask the reader to stop and let go of the camera, and wait a moment
        so that the same camera can be opened again. A reader stuck in a dead
        stream lets go by itself when its read returns."""
        self.running = False
        self.reader.join(2.0)


AMBER = (0, 191, 255)  # BGR
ORANGE = (13, 115, 255)
GREEN = (90, 200, 60)
RED = (40, 40, 230)
MAGENTA = (200, 60, 220)
CYAN = (235, 210, 0)
# A count's boxes (src/counts.py item_roles): accounted for, an extra one,
# one to check by eye, a pile of tools.
ROLE_COLORS = {"matched": GREEN, "extra": MAGENTA, "unverified": AMBER, "overlap": RED}


def ascii_text(text: str) -> str:
    """OpenCV's own font has ASCII only."""
    text = text.replace("\u2014", "-").replace("\u00d7", "x").replace("\u00b7", "|")
    return text.encode("ascii", "replace").decode()


def ghost_panel(ghosts: list[dict], height: int, width: int = 260):
    """The discrepancy panel beside the picture: what is missing against the
    pre-op count, each with its thumbnail from the pre-op tray picture."""
    import cv2
    import numpy as np

    panel = np.full((max(height, 120), width, 3), 24, np.uint8)
    cv2.putText(panel, "MISSING vs PRE-OP", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2, cv2.LINE_AA)
    y = 44
    for g in ghosts:
        thumb = g.get("image")
        if thumb is not None and getattr(thumb, "size", 0):
            k = min((width - 20) / thumb.shape[1], 110 / thumb.shape[0])
            small = cv2.resize(thumb, (max(1, int(thumb.shape[1] * k)), max(1, int(thumb.shape[0] * k))))
            if y + small.shape[0] + 30 > panel.shape[0]:
                break
            # A ghost: the pre-op picture, faded, with a red edge.
            panel[y : y + small.shape[0], 10 : 10 + small.shape[1]] = (0.55 * small + 0.45 * 24).astype(np.uint8)
            cv2.rectangle(panel, (10, y), (10 + small.shape[1], y + small.shape[0]), RED, 1)
            y += small.shape[0] + 4
        if y + 24 > panel.shape[0]:
            break
        cv2.putText(panel, ascii_text(f"{g['n']} x {g['name']}"), (10, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (240, 240, 240), 1, cv2.LINE_AA)
        y += 30
    return panel[:height]


def draw_viewer(frame, message: dict, ghosts: list[dict] | None = None):
    """The camera viewer's picture: the frame with the same boxes, tags and
    HUD that `sankalpa overlay` draws on the screen, read from the same
    `tracks` message (its coordinates are the frame's pixels), and the
    missing instruments' ghost thumbnails beside it during a count."""
    import cv2
    import numpy as np

    image = frame.copy()
    for b in message.get("boxes", []):
        x, y, w, h = (int(round(b[k])) for k in ("x", "y", "w", "h"))
        color = ROLE_COLORS.get(b.get("role")) or (AMBER if b.get("verify") else ORANGE)
        if b.get("asked"):
            # Asked for by name: the box everyone is looking for.
            if b.get("status") != "UNVERIFIED":
                color = CYAN
            cv2.rectangle(image, (x - 6, y - 6), (x + w + 6, y + h + 6), color, 4)
        if b.get("fresh") is False:
            # Not seen in this very frame: a thin, dim outline. One kept a
            # moment for looks only says no more; one of a count (it has a
            # role) keeps its number and name, for a person to check.
            cv2.rectangle(image, (x, y), (x + w, y + h), tuple(c // 2 for c in color), 1)
            if not b.get("role"):
                continue
        else:
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 0, 0), 5)
            cv2.rectangle(image, (x, y), (x + w, y + h), color, 3)
        tag = b.get("label", "")
        if "id" in b:
            tag = f"#{b['id']} {tag}"
        if b.get("status") == "UNVERIFIED":
            tag += "  UNVERIFIED" + (f": {' / '.join(b['candidates'])}" if b.get("candidates") else "")
        elif b.get("verify"):
            tag += "  VERIFY: " + " / ".join(b.get("candidates", []))
        if b.get("held") == "HELD":
            tag += "  HELD"
        if b.get("role") == "extra":
            tag += "  EXTRA"
        if tag:
            tag = ascii_text(tag)
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            ty = y - 8 if y - th - 12 >= 0 else y + h + th + 8
            cv2.rectangle(image, (x, ty - th - 6), (x + tw + 10, ty + 6), color, -1)
            cv2.putText(image, tag, (x + 5, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (13, 13, 13), 2, cv2.LINE_AA)
    hud = message.get("hud")
    if hud:
        clear = hud.get("tray_clear")
        color = GREEN if clear else AMBER if clear is not None else ORANGE
        top = 12
        for k, text in enumerate(hud_lines(hud)):
            text = ascii_text(text)
            scale = 0.8 if k == 0 else 0.7
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
            edge = color if k == 0 else (AMBER if text == ascii_text(hud.get("notice", "")) else (240, 240, 240))
            cv2.rectangle(image, (12, top), (12 + tw + 20, top + th + 20), (20, 20, 20), -1)
            cv2.rectangle(image, (12, top), (12 + tw + 20, top + th + 20), edge, 2)
            cv2.putText(image, text, (22, top + 10 + th), cv2.FONT_HERSHEY_SIMPLEX, scale, (240, 240, 240), 2, cv2.LINE_AA)
            top += th + 26
    if ghosts:
        image = np.hstack([image, ghost_panel(ghosts, image.shape[0])])
    return image


def hud_text(hud: dict) -> str:
    """The HUD line: what is counted, and the tray state (rs/src/gui/mod.rs says it the same way)."""
    n = hud.get("count", 0)
    parts = [f"{n} OBJECT{'S' if n != 1 else ''}"]
    if hud.get("verify"):
        parts.append(f"{hud['verify']} TO VERIFY")
    if hud.get("unverified"):
        parts.append(f"{hud['unverified']} UNVERIFIED")
    clear = hud.get("tray_clear")
    if clear is not None:
        parts.append("TRAY CLEAR" if clear else "HANDS IN FRAME")
    if hud.get("enroll"):
        parts.append(str(hud["enroll"]))
    return "  |  ".join(parts)


def hud_lines(hud: dict) -> list[str]:
    """The HUD: the tally line, then a count's state and a passing notice
    ("Hands detected ..."), each on its own line (rs/src/gui/mod.rs: Hud::text)."""
    return [hud_text(hud)] + [str(hud[k]) for k in ("reconcile", "asked", "notice") if hud.get(k)]


# ------------------------------------------------------------------ instruments: enrolment (Tier A)

PROFILE_NPZ = MODELS_DIR / "tray_profile.npz"
PROFILE_MAP = MODELS_DIR / "tray_profile.json"  # class index -> instrument_id (YOLOE names them object0, ...)
FALLBACK_MODEL = "yoloe-11s-seg.pt"


def promptable_checkpoint(name: str) -> str:
    """A YOLOE checkpoint that takes text and visual prompts and gives masks:
    `*-seg.pt`. The prompt-free `*-seg-pf.pt` has a fixed vocabulary and
    cannot be taught, and a detect-only one has no masks for the verifier."""
    base = Path(name).name
    if base.endswith("-pf.pt") or not base.startswith("yoloe") or not base.endswith("-seg.pt"):
        return FALLBACK_MODEL
    return name


def instrument_label(instrument_id: str) -> str:
    """The detector's class name for an enrolled instrument."""
    return f"inst:{instrument_id}"


def shot_vpe(model, image, box_xyxy, imgsz: int):
    """One view's visual-prompt embedding (1, 1, D): the box drawn on the
    picture, through the same letterbox and `imgsz` as live detection, so
    the embedding matches what the detector will see."""
    import numpy as np
    import torch
    from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

    overrides = {"task": "segment", "mode": "predict", "imgsz": imgsz, "verbose": False, "save": False, "batch": 1}
    vp = YOLOEVPSegPredictor(overrides=overrides)
    vp.setup_model(model=model.model, verbose=False)
    vp.set_prompts({"bboxes": np.asarray([box_xyxy], np.float32), "cls": np.array([0])})
    with torch.inference_mode():
        return vp.get_vpe(image)


def enroll_instrument(model, shots: list, imgsz: int, embed=shot_vpe):
    """3-5 operator views of one instrument -> its embedding (D,): each
    view's visual prompt embedding at the live `imgsz`, L2-normalised and
    averaged (instruments.average_embeddings). `shots` are (image, box_xyxy)."""
    import instruments as ins
    import numpy as np

    if not 3 <= len(shots) <= 5:
        raise ValueError(f"enrolment takes 3-5 views, not {len(shots)}")
    vpes = []
    for image, box in shots:
        v = embed(model, image, box, imgsz)
        vpes.append(v.detach().cpu().float().numpy() if hasattr(v, "detach") else np.asarray(v, np.float32))
    return ins.average_embeddings(vpes)


def save_tray_profile(model, vpes: dict, order: list[str], kit: str, imgsz: int,
                      npz: Path | None = None, sidecar: Path | None = None) -> dict[str, str]:
    """Bind the kit's instruments to the detector and keep them: YOLOE's own
    save_prompt_embeddings (models/tray_profile.npz, tied to the checkpoint)
    and the class index -> instrument_id sidecar. The caller binds the live
    classes again afterwards."""
    import instruments as ins
    import torch

    npz, sidecar = npz or PROFILE_NPZ, sidecar or PROFILE_MAP
    emb, names, classes = ins.build_profile(vpes, order)
    device = next(model.model.parameters()).device
    model.set_classes(names, torch.from_numpy(emb).to(device))
    npz.parent.mkdir(parents=True, exist_ok=True)
    model.save_prompt_embeddings(npz)
    ins.write_sidecar(sidecar, classes, kit, imgsz, model._prompt_embedding_model())
    return classes


def load_tray_profile(model, npz: Path | None = None, sidecar: Path | None = None) -> tuple[dict, dict]:
    """The saved profile back: {instrument_id: embedding (D,) tensor} via
    YOLOE's load_prompt_embeddings (which checks it was made for this
    checkpoint), and the sidecar."""
    import instruments as ins

    npz, sidecar = npz or PROFILE_NPZ, sidecar or PROFILE_MAP
    side = ins.read_sidecar(sidecar)
    model.load_prompt_embeddings(npz)
    pe = model.model.pe.detach().float().cpu()
    return {side["classes"][str(k)]: pe[0, k] for k in range(pe.shape[1]) if str(k) in side["classes"]}, side


class EnrollFlow:
    """The steps of enrolling one instrument from the camera:

      1. one instrument alone on the mat, hands out (tray_clear), one clean
         mask, holding still for `settle_s`: a view is taken;
      2. the operator turns or flips it (a hand must come and go), and the
         next view is taken the same way, until `shots` views;
      3. saving (the tracker averages, saves and hot-reloads), then
      4. a live test: say its name among other tools and see the box lock on.

    `step` reads one frame and says "capture" when a view should be taken;
    the tracker calls `captured` with it. No model in here: it is tested."""

    def __init__(self, name: str, shots: int = 4, settle_s: float = 0.6):
        self.name = name
        self.shots = max(3, min(5, shots))
        self.settle_s = settle_s
        self.views: list = []
        self.phase = "waiting"
        self.need_touch = False
        self.message = f"Place the {name} alone on the mat and take your hands away"
        self._box = None
        self._since = 0.0
        self.started = time.monotonic()

    def step(self, now: float, objects: list[Detection], tray_clear: bool, hands: int) -> str | None:
        if self.phase != "waiting":
            return None
        n = len(self.views)
        if self.need_touch:
            if hands:
                self.need_touch = False
            self.message = f"View {n}/{self.shots} taken: turn or flip the {self.name}, then hands away"
            self._box = None
            return None
        if not tray_clear:
            self.message = f"Hands out of view for view {n + 1}/{self.shots}"
            self._box = None
            return None
        if len(objects) != 1:
            self.message = (f"No instrument seen: place the {self.name} on the mat" if not objects
                            else f"{len(objects)} things seen: leave only the {self.name} on the mat")
            self._box = None
            return None
        d = objects[0]
        if d.polygon is None or len(d.polygon) < 3:
            self.message = f"No clean outline of the {self.name} yet"
            return None
        if self._box is None or iou(self._box, d.box) < 0.9:
            self._box, self._since = d.box, now
            self.message = f"Hold still: view {n + 1}/{self.shots}"
            return None
        if now - self._since < self.settle_s:
            return None
        return "capture"

    def captured(self, view) -> None:
        self.views.append(view)
        self._box = None
        if len(self.views) >= self.shots:
            self.phase = "saving"
            self.message = f"Saving the {self.name}"
        else:
            self.need_touch = True
            self.message = f"View {len(self.views)}/{self.shots} taken: turn or flip the {self.name}, then hands away"

    def status(self) -> dict:
        return {"name": self.name, "phase": self.phase, "views": len(self.views), "of": self.shots, "message": self.message}


# ------------------------------------------------------------------ instruments: the look-alike verifier (Tier B)

def crop_for(image, region: Box, box: Box, polygon, margin: float = 0.15):
    """The picture around one detection and its mask, in the picture's
    pixels: (crop, mask, (x0, y0)). `box` and `polygon` are in points of
    `region`, which `image` shows."""
    import instruments as ins
    import numpy as np

    kx, ky = image.shape[1] / region[2], image.shape[0] / region[3]
    x, y, w, h = (box[0] - region[0]) * kx, (box[1] - region[1]) * ky, box[2] * kx, box[3] * ky
    x0, y0 = int(max(0, x - margin * w)), int(max(0, y - margin * h))
    x1, y1 = int(min(image.shape[1], x + w * (1 + margin))), int(min(image.shape[0], y + h * (1 + margin)))
    crop = np.ascontiguousarray(image[y0:y1, x0:x1])
    pts = (np.asarray(polygon, np.float32) - np.array([region[0], region[1]], np.float32)) * np.array([kx, ky], np.float32)
    return crop, ins.polygon_mask(pts, crop.shape[:2], (x0, y0)), (x0, y0)


class Verifier:
    """Tier B on its own thread: settled instruments and count snapshots
    are sent here, never the live loop's every frame. Each job's crop is
    cut along its principal axis (whole tool and tip), embedded with frozen
    DINOv2 and scored against the enrolled prototypes."""

    def __init__(self, registry, settings: Settings, embedder=None):
        import queue

        import instruments as ins

        self.registry = registry
        self.settings = settings
        self.embedder = embedder or ins.Dinov2Embedder()
        self.jobs: queue.Queue = queue.Queue(maxsize=4)
        self.results: dict[int, dict] = {}
        self.pending: set[int] = set()
        self.epoch = 0  # bumps when the track numbers start over
        self.banks: dict = {}
        self.expected: dict = {}
        self.lock = threading.Lock()
        self.reload()
        threading.Thread(target=self._work, name="verifier", daemon=True).start()

    def reload(self) -> None:
        with self.lock:
            self.banks, self.expected = {}, {}
            for instrument_id, record in self.registry.data["instruments"].items():
                bank = self.registry.bank(instrument_id)
                if bank is not None and len(bank["full"]):
                    self.banks[instrument_id] = bank
                    self.expected[instrument_id] = record.get("expected_length_mm")

    def start_over(self) -> None:
        """The track numbers begin again at 1: what was known of the old
        number 3 says nothing about the new one."""
        with self.lock:
            self.epoch += 1
            self.results, self.pending = {}, set()

    def forget(self, track_id: int) -> None:
        with self.lock:
            self.results.pop(track_id, None)

    def busy(self, track_id: int) -> bool:
        """Whether a job for that track would be refused now (so its crop need not be cut)."""
        with self.lock:
            return track_id in self.pending or self.jobs.full()

    def submit(self, job: dict) -> bool:
        """Queue a job; False when one for that track is waiting or the queue is full."""
        tid = job["track_id"]
        with self.lock:
            if tid in self.pending and job["kind"] == "verify":
                return False
            self.pending.add(tid)
            job["epoch"] = self.epoch
        try:
            self.jobs.put_nowait(job)
            return True
        except Exception:
            with self.lock:
                self.pending.discard(tid)
            return False

    def features(self, crop, mask, px_per_mm):
        import instruments as ins

        full = ins.full_crop(crop, mask)
        tip = ins.tip_crop(crop, mask)
        if full is None or tip is None:
            raise ValueError("the mask is empty")
        emb = self.embedder.embed([full, tip])
        return emb[0], emb[1], ins.length_mm(mask, px_per_mm), (full, tip)

    def run_job(self, job: dict) -> dict:
        import instruments as ins

        full, tip, length, crops = self.features(job["crop"], job["mask"], job.get("px_per_mm"))
        if job["kind"] == "learn":
            n = self.registry.append_prototype(job["instrument_id"], full, tip, source=job.get("source", "correction"), crops=crops)
            self.reload()
            return {"status": "VERIFIED", "instrument_id": job["instrument_id"], "best_guess": job["instrument_id"],
                    "score": 1.0, "margin": 1.0, "reason": f"taught by staff ({n} prototypes)", "length_mm": length}
        with self.lock:
            allowed = set(job.get("candidates") or self.banks)
            banks = {i: b for i, b in self.banks.items() if i in allowed}
            expected = dict(self.expected)
        s = self.settings
        scores = ins.score_candidates(full, tip, banks, length, expected, s.verify_w_full, s.verify_w_tip,
                                      s.verify_w_length, s.length_tolerance_mm)
        return {**ins.verdict(scores, s.verify_floor, s.verify_margin), "length_mm": None if length is None else round(length, 1),
                "scores": scores if job["kind"] == "look" else scores[:3]}

    def _work(self) -> None:
        while True:
            job = self.jobs.get()
            tid = job["track_id"]
            try:
                result = self.run_job(job)
            except Exception as exc:
                log(f"verifier: {type(exc).__name__}: {exc}")
                result = {"status": "UNVERIFIED", "instrument_id": None, "best_guess": None, "score": 0.0, "margin": 0.0,
                          "reason": f"{type(exc).__name__}: {exc}"}
            result.update(at=time.monotonic(), box=job.get("box"))
            job["result"] = result  # for who waits on `done`: an outline of the close look is no track
            with self.lock:
                if job.get("epoch", self.epoch) == self.epoch:
                    if tid >= 0:  # an enrolment's own views are no track
                        self.results[tid] = result
                    self.pending.discard(tid)
            done = job.get("done")
            if done is not None:
                done.set()


# ------------------------------------------------------------------ asking the model

VITTRACK_SHA256 = "2990f0b7cd44d92afa48cd97db6de7be113fc1d9594fddb74e2725c10478e91d"
VITTRACK_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/object_tracking_vittrack/object_tracking_vittrack_2023sep.onnx"
)
USER_FREEFALL_CONFIG = Path.home() / ".config" / "freefall" / "config.toml"
FREEFALL_CONFIG = PROJECT_DIR / "config" / "config.toml"
LOCATE_PROMPT = (
    "This is a screenshot, {w}x{h} pixels. Find each of these things in it: {names}. "
    "Look inside video and camera pictures on the screen too. Answer with JSON only, no other text: "
    '[{{"name": "<one of the names, as given>", "x": <left>, "y": <top>, "w": <width>, "h": <height>}}] '
    "in pixels of this image, each box tight around the whole thing itself. Leave out a thing that is not "
    "clearly visible; answer [] when none is. Orange frames with a name tag are drawn by a tracking tool: "
    "they are not the thing, and may be in the wrong place."
)
LOCATE_PROMPT_NORM1000 = (
    "This is a screenshot, {w}x{h} pixels. Find each of these things in it: {names}. "
    "Look inside video and camera pictures on the screen too. Answer with JSON only, no other text: "
    '[{{"name": "<one of the names, as given>", "x": <left 0..1000>, "y": <top 0..1000>, '
    '"w": <width 0..1000>, "h": <height 0..1000>}}] '
    "using a normalized 0-1000 coordinate grid (0=left/top edge, 1000=right/bottom edge), "
    "each box tight around the whole thing itself. Leave out a thing that is not clearly visible; "
    "answer [] when none is. Orange frames with a name tag are drawn by a tracking tool: "
    "they are not the thing, and may be in the wrong place."
)


def active_freefall_config(path: Path | None = None) -> Path:
    """Use explicit path, else user's ~/.config/freefall/config.toml if present, else project config."""
    if path is not None:
        return path
    return USER_FREEFALL_CONFIG if USER_FREEFALL_CONFIG.is_file() else FREEFALL_CONFIG


def model_endpoint(path: Path | None = None) -> tuple[str, str, str, str] | None:
    """(kind, url, model, key) of Sankalpa's model (`openai-compatible` or optional `gemini`)."""
    cfg_path = active_freefall_config(path)
    try:
        cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
        kind, _, model = str(cfg.get("provider", "")).partition(":")
        model = model.removeprefix("models/").strip()
        if not model:
            return None
        keys_cfg = cfg.get("keys", {})
        if kind == "openai-compatible":
            base = cfg.get("base_urls", {}).get(kind)
            key = os.environ.get(keys_cfg.get(kind, ""), "")
            if not (base and key):
                return None
            return "openai-compatible", base.rstrip("/") + "/chat/completions", model, key
        if kind in ("gemini", "google"):
            env_name = keys_cfg.get(kind) or keys_cfg.get("gemini")
            key = (
                os.environ.get(env_name, "")
                if env_name
                else (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "")
            )
            if not key:
                return None
            base = (cfg.get("base_urls", {}).get(kind) or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
            return "gemini", f"{base}/models/{model}:generateContent", model, key
        return None
    except Exception:
        return None


def parse_boxes(
    reply: str, names: list[str], width: int, height: int, norm1000: bool = False
) -> list[tuple[str, Box]]:
    """The model's answer as boxes inside the image; anything else is dropped."""
    m = re.search(r"\[.*\]", reply or "", re.DOTALL)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except ValueError:
        return []
    sx = (width / 1000.0) if norm1000 else 1.0
    sy = (height / 1000.0) if norm1000 else 1.0
    out: list[tuple[str, Box]] = []
    for item in items if isinstance(items, list) else []:
        try:
            name = str(item["name"]).strip().lower()
            x, y, w, h = (float(item[k]) for k in "xywh")
        except (KeyError, TypeError, ValueError):
            continue
        if name not in names:
            if len(names) != 1:
                continue
            name = names[0]
        x, y, w, h = x * sx, y * sy, w * sx, h * sy
        x, y = max(0.0, x), max(0.0, y)
        w, h = min(w, width - x), min(h, height - y)
        if w >= 3 and h >= 3:
            out.append((name, (x, y, w, h)))
    return out


def ask_model(jpeg: bytes, width: int, height: int, names: list[str], timeout: float = 20.0) -> list[tuple[str, Box]]:
    import base64
    import urllib.request

    if LOCAL_ONLY.is_set():
        raise RuntimeError("camera mode: no frame leaves this computer")
    endpoint = model_endpoint()
    if endpoint is None:
        raise RuntimeError("no OpenAI-compatible or Gemini model with a key in config/config.toml")
    kind, url, model, key = endpoint
    img_b64 = base64.b64encode(jpeg).decode()
    if kind == "gemini":
        prompt = LOCATE_PROMPT_NORM1000.format(w=width, h=height, names=", ".join(names))
        body = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}},
                        {"text": prompt},
                    ],
                }
            ],
            "generationConfig": {"maxOutputTokens": 1024, "temperature": 0.1},
        }
        req = urllib.request.Request(
            url, json.dumps(body).encode(), {"x-goog-api-key": key, "Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as response:
            data = json.load(response)
        parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        reply = "\n".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
        return parse_boxes(reply, names, width, height, norm1000=True)

    norm1000 = "gemini" in model.lower()
    prompt_tpl = LOCATE_PROMPT_NORM1000 if norm1000 else LOCATE_PROMPT
    body = {
        "model": model,
        "max_tokens": 1024,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_tpl.format(w=width, h=height, names=", ".join(names))},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64," + img_b64},
                    },
                ],
            }
        ],
    }
    req = urllib.request.Request(
        url, json.dumps(body).encode(), {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        reply = json.load(response)["choices"][0]["message"].get("content") or ""
    return parse_boxes(reply, names, width, height, norm1000=norm1000)


# ------------------------------------------------------------------ the daemon


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def visible_windows(screen: Box) -> list[Box]:
    """The windows on the workspace in view, largest first: searching one at
    a time shows the detector each at a higher resolution than the whole
    screen does."""
    if IS_WINDOWS:
        # The screen's four quarters stand in for the windows.
        x, y, w, h = screen
        return [(x + i * w / 2, y + j * h / 2, w / 2, h / 2) for j in (0, 1) for i in (0, 1)]
    try:
        run = lambda *a: json.loads(subprocess.run(["hyprctl", *a, "-j"], capture_output=True, text=True, timeout=3).stdout)
        workspace = run("activeworkspace")["id"]
        boxes = []
        for c in run("clients"):
            if c.get("workspace", {}).get("id") != workspace or c.get("hidden") or not c.get("mapped", True):
                continue
            x, y = max(screen[0], c["at"][0]), max(screen[1], c["at"][1])
            r = min(screen[0] + screen[2], c["at"][0] + c["size"][0])
            b = min(screen[1] + screen[3], c["at"][1] + c["size"][1])
            if r - x >= 200 and b - y >= 150:
                boxes.append((float(x), float(y), float(r - x), float(b - y)))
        return sorted(boxes, key=lambda w: -w[2] * w[3])[:6]
    except Exception:
        return []


def focused_monitor() -> tuple[str, Box]:
    if IS_WINDOWS:
        import ctypes

        try:  # physical pixels, as mss grabs and the overlay draws
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass
        import mss

        with mss.mss() as sct:
            m = sct.monitors[1]  # the primary monitor
        return "primary", (float(m["left"]), float(m["top"]), float(m["width"]), float(m["height"]))
    out = subprocess.run(["hyprctl", "monitors", "-j"], capture_output=True, text=True, timeout=3).stdout
    monitors = json.loads(out)
    m = next((m for m in monitors if m.get("focused")), monitors[0])
    scale = float(m.get("scale") or 1.0)
    return m["name"], (float(m["x"]), float(m["y"]), m["width"] / scale, m["height"] / scale)


class Tracker:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.lock = threading.RLock()
        self.model = None
        self.names: list[str] = []
        self.generation = 0  # bumps on every track / stop
        self.active = False
        self.started = 0.0
        self.last_use = time.monotonic()
        self.fps = 0.0
        self.found = 0
        self.overlay: subprocess.Popen | None = None
        self.ready = threading.Event()
        self.error = ""
        self.last_conf: list[float] = []
        # Where frames come from ("" the screen), and the open camera, if any.
        self.source = settings.source
        self.feed: CameraFeed | None = None
        self.classes: list[str] = []  # what the detector is asked for: the names, and "hand"
        self.consensus = self.new_consensus()
        self.tray = TrayClear(settings.tray_clear_s)
        self.snapshot: dict = {}  # the last frame's counts, for `status`
        self.viewer_message: dict = {}
        # Enrolled instruments: the registry, their bound embeddings, the verifier.
        self.registry = None
        self.verifier: Verifier | None = None
        self.profile: dict = {}  # instrument_id -> Tier A embedding (tensor)
        self.instruments: list[str] = []  # the instruments being tracked
        self.class_inst: list[str | None] = []  # per detector class: its instrument_id, if any
        self.flow: EnrollFlow | None = None
        self.enroll_request: dict = {}
        self.test_message = ""
        self.settle: dict[int, tuple[Box, float]] = {}  # track id -> (box, still since)
        self.track_last: dict[int, tuple[Box, object, str | None]] = {}  # track id -> (box, polygon, instrument)
        self.last_frame = None  # (image, region) of the newest frame
        self.scale: tuple[float, float | None] = (0.0, None)  # (when, px per mm)
        # Tray counts (src/counts.py): the sessions, the count being taken,
        # the count on screen (roles of its boxes, ghosts of what is missing),
        # where each instrument was last seen, a passing HUD notice.
        import counts as cs

        self.store = cs.SessionStore()
        self.aggregator: cs.Aggregator | None = None
        self.count_state: dict | None = None
        self.count_lock = threading.Lock()
        self.last_seen = cs.LastSeen()
        self.last_seen_of: str | None = None  # the session it belongs to
        # A session is read, changed and written by several threads (a tap, a
        # voice correction, a confirmation): one at a time.
        self.session_lock = threading.RLock()
        self.camera_lost = False
        self.notice: tuple[str, float] = ("", 0.0)
        self.norms: dict[str, dict | None] = {}
        self.count_looks: dict[int, dict] = {}  # the last count's outlines, by number
        self.count_untouched = False  # no hand has come to the tray since that count
        # What was asked for by name (src/pointing.py), and what the close look found.
        self.asked: list[str] = []
        self.asked_at = 0.0
        self.spots: list = []
        self.spots_said = ""  # "" until the first look for it is done
        self.spotting = False
        self.spotted_at = 0.0

    def new_consensus(self) -> Consensus:
        s = self.settings
        return Consensus(s.consensus_window_s, s.consensus_min_ratio, s.consensus_max_gap,
                         held_frames=s.hand_debounce_frames, held_s=s.hand_debounce_s)

    @property
    def camera(self) -> bool:
        return is_camera_source(self.source)

    def load(self) -> None:
        try:
            import torch
            from ultralytics import YOLOE
            from ultralytics.utils.events import events

            events.enabled = False  # ultralytics' own usage reports: nothing leaves this computer
            t0 = time.perf_counter()
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            os.chdir(MODELS_DIR)  # the text encoder is downloaded next to the model
            torch.set_num_threads(max(1, min(4, (os.cpu_count() or 4) // 2)))
            checkpoint = promptable_checkpoint(self.settings.model)
            if checkpoint != self.settings.model:
                log(f"{self.settings.model} cannot be taught instruments (it must be a promptable *-seg.pt): using {checkpoint}")
                self.settings.model = checkpoint
            self.model = YOLOE(str(MODELS_DIR / self.settings.model))
            # Load the text encoder now, not at the first request.
            self.model.get_text_pe(["object"])
            log(f"models ready in {time.perf_counter() - t0:.1f}s ({self.settings.model})")
            self.load_instruments()
        except Exception as exc:  # a missing package, no network for the first download
            self.error = f"{type(exc).__name__}: {exc}"
            log(f"model load failed: {self.error}")
        self.ready.set()

    # -- instruments

    def load_instruments(self) -> None:
        """The registry, the saved tray profile and the verifier's banks:
        at start and on `reload` (hot: no restart, the next frame uses them)."""
        import instruments as ins

        with self.lock:
            if self.registry is None:
                self.registry = ins.Registry()
            else:
                self.registry.reload()
            self.profile = {}
            self.norms = {}
            if PROFILE_NPZ.is_file() and PROFILE_MAP.is_file():
                try:
                    self.profile, side = load_tray_profile(self.model)
                    if side.get("imgsz") != self.settings.search_size:
                        log(f"the tray profile was made at imgsz {side.get('imgsz')}, live detection uses "
                            f"{self.settings.search_size}: enrol again or set tracker_search_size")
                except Exception as exc:
                    log(f"tray profile not loaded: {type(exc).__name__}: {exc}")
            # An instrument enrolled since (or in another kit): its own embedding.
            for instrument_id in self.registry.data["instruments"]:
                if instrument_id not in self.profile and (v := self.registry.vpe(instrument_id)) is not None:
                    import torch

                    self.profile[instrument_id] = torch.from_numpy(v)
            if self.settings.verifier and self.verifier is None:
                self.verifier = Verifier(self.registry, self.settings)
            elif self.verifier is not None:
                self.verifier.reload()
            self.model.predictor = None
            if self.active:
                self.bind(self.names, self.instruments)
        log(f"instruments: {len(self.profile)} bound, kit {self.registry.active_kit!r} "
            f"({len(self.registry.kit_instruments())} in it)")

    def rebuild_profile(self) -> None:
        """models/tray_profile.npz for the active kit, saved and read back."""
        vpes = {i: self.registry.vpe(i) for i in self.registry.kit_instruments()}
        vpes = {i: v for i, v in vpes.items() if v is not None}
        with self.lock:
            if vpes:
                save_tray_profile(self.model, vpes, list(vpes), self.registry.active_kit, self.settings.search_size)
            else:
                PROFILE_NPZ.unlink(missing_ok=True)
                PROFILE_MAP.unlink(missing_ok=True)
        self.load_instruments()

    def bind(self, names: list[str], instruments: list[str]) -> None:
        """Give the detector its classes: the spoken names and hands as text
        prompts, the instruments as their enrolled visual prompts."""
        import torch

        text = list(names)
        if self.settings.watch_hands and HAND not in text:
            text.append(HAND)
        parts, labels, owners = [], [], []
        if text:
            parts.append(self.model.get_text_pe(text))
            labels += text
            owners += [None] * len(text)
        for instrument_id in instruments:
            emb = self.profile.get(instrument_id)
            if emb is None:
                continue
            parts.append(emb.reshape(1, 1, -1).to(parts[0].dtype if parts else torch.float32))
            labels.append(instrument_label(instrument_id))
            owners.append(instrument_id)
        device = next(self.model.model.parameters()).device
        self.model.set_classes(labels, torch.cat([p.to(device) for p in parts], dim=1))
        self.model.predictor = None  # built again for the new classes
        self.classes, self.class_inst = labels, owners

    def canonical(self, instrument_id: str | None) -> str:
        record = self.registry.instrument(instrument_id) if (self.registry and instrument_id) else None
        return record["canonical_name"] if record else (instrument_id or "")

    def split_names(self, names: list[str], instruments: list[str]) -> tuple[list[str], list[str]]:
        """Names that are enrolled instruments (by name or alias) become
        instruments; "*" is the whole active kit."""
        out_names, out_ids = [], []
        for instrument_id in instruments:
            ids = self.registry.kit_instruments() if instrument_id == "*" else [instrument_id]
            out_ids += [i for i in ids if i not in out_ids]
        for name in names:
            found = self.registry.resolve(name) if self.registry else None
            if found:
                out_ids += [found] if found not in out_ids else []
            else:
                out_names.append(name)
        return out_names, out_ids

    # -- commands

    def track(self, names: list[str], source: str | None = None, instruments: list[str] | None = None, resolve: bool = True) -> dict:
        self.ready.wait(180)
        if self.model is None:
            return {"ok": False, "error": self.error or "the models are still loading"}
        t0 = time.perf_counter()
        singled = resolve and "*" not in (instruments or [])  # some instruments by name, not the kit
        if resolve:
            names, instruments = self.split_names(names, instruments or [])
        else:
            instruments = list(instruments or [])
        unknown = [i for i in instruments if i not in self.profile]
        if unknown:
            return {"ok": False, "error": f"not enrolled: {', '.join(unknown)} (sankalpa enroll)"}
        if not names and not instruments:
            return {"ok": False, "error": "nothing to track"}
        if self.flow is not None and self.flow.phase != "test":
            self.flow = None  # a new request ends an enrolment
        with self.lock:
            before = self.source
            if source is not None:
                self.source = source
            self.count_state = None  # its boxes' numbers mean nothing to the new tracking
            if self.camera:
                LOCAL_ONLY.set()  # before any frame of it is read
                try:
                    self.open_source()  # a camera that cannot be opened is said now
                except Exception as exc:
                    # What was tracked before has lost its camera to the attempt.
                    self.source = before
                    self.stop()
                    return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            self.bind(names, instruments)
            self.names = list(names)
            self.instruments = list(instruments)
            self.generation += 1
            self.active = True
            self.started = self.last_use = time.monotonic()
            self.point_at(instruments if singled and self.camera and not self.teaching else [])
        where = f"camera {safe_source(self.source)!r}, local only" if self.camera else "the screen"
        log(f"tracking {names + [instrument_label(i) for i in instruments]} in {where} (bound in {(time.perf_counter() - t0) * 1000:.0f} ms)")
        if self.flow is not None and self.flow.phase == "test":
            self.flow.message = f"TEST: is the box on the {self.flow.name}? Say \"clear focus\" when done"
        return {"ok": True, "tracking": names + [self.canonical(i) for i in instruments], "instruments": instruments,
                "source": safe_source(self.source) or "screen", "local_only": self.camera or not self.settings.ask_model}

    def enroll(self, request: dict) -> dict:
        """Start enrolling an instrument from the camera (`sankalpa enroll`)."""
        self.ready.wait(180)
        if self.model is None:
            return {"ok": False, "error": self.error or "the models are still loading"}
        source = request.get("source") or (self.source if self.camera else self.settings.source)
        if not is_camera_source(source or ""):
            return {"ok": False, "error": "enrolment needs a camera: --source /dev/video0 (or tracker_source)"}
        name = str(request.get("name") or "").strip()[:60]
        if not name:
            n = len(self.registry.data["instruments"]) + 1
            name = f"instrument {n}"
        shots = int(request.get("shots") or self.settings.enroll_shots)
        prompts = [p.strip() for p in self.settings.enroll_prompts.split(",") if p.strip()]
        reply = self.track(prompts, source, resolve=False)
        if not reply.get("ok"):
            return reply
        with self.lock:
            self.enroll_request = {
                "name": name,
                "aliases": [str(a).strip()[:60] for a in request.get("aliases") or [] if str(a).strip()][:12],
                "expected": None if request.get("expected") is None else max(0, int(request["expected"])),
                "kit": str(request.get("kit") or self.registry.active_kit),
                "length_mm": request.get("length_mm"),
            }
            self.flow = EnrollFlow(name, shots)
        log(f"enrolling {name!r} ({self.flow.shots} views) for kit {self.enroll_request['kit']!r}")
        toast(f"Enrolling {name}", self.flow.message)
        return {"ok": True, "enrolling": self.flow.status()}

    def capture_view(self, d: Detection) -> None:
        """Take one enrolment view from the newest frame."""
        image, region = self.last_frame
        box = d.box
        kx, ky = image.shape[1] / region[2], image.shape[0] / region[3]
        xyxy = [(box[0] - region[0]) * kx, (box[1] - region[1]) * ky, (box[0] + box[2] - region[0]) * kx, (box[1] + box[3] - region[1]) * ky]
        if d.look is not None:
            import closer

            crop, mask = closer.cut(image, d.look)
        else:
            crop, mask, _ = crop_for(image, region, box, d.polygon)
        self.flow.captured({"image": image.copy(), "box": xyxy, "crop": crop, "mask": mask})
        n = len(self.flow.views)
        log(f"enrolment view {n}/{self.flow.shots} of {self.flow.name!r} at {[round(v) for v in box]}")
        toast(f"View {n}/{self.flow.shots} taken", self.flow.message)

    def finish_enrolment(self) -> None:
        """Average the views' embeddings, save the instrument, rebuild and
        hot-reload the tray profile, then start the live test. Tier B's
        prototypes are made on the verifier's thread."""
        flow, req = self.flow, self.enroll_request
        try:
            with self.lock:
                vpe = enroll_instrument(self.model, [(v["image"], v["box"]) for v in flow.views], self.settings.search_size)
            record = self.registry.add_instrument(req["name"], req["aliases"], req["expected"], req["kit"], req["length_mm"])
            instrument_id = record["instrument_id"]
            self.registry.set_vpe(instrument_id, vpe)
            # One tool's usual outline, for telling a pile from one when counting.
            import counts as cs
            import instruments as ins

            self.registry.set_shape_norm(instrument_id, cs.shape_norm([ins.mask_shape(v["mask"]) for v in flow.views]))
            if req["kit"] == self.registry.active_kit:
                self.rebuild_profile()
            else:
                self.load_instruments()
            px_per_mm = self.px_per_mm(force=True)
            if self.verifier is not None:
                for k, v in enumerate(flow.views):
                    job = {"kind": "learn", "track_id": -1000 - k, "instrument_id": instrument_id, "crop": v["crop"],
                           "mask": v["mask"], "px_per_mm": px_per_mm, "source": "enroll"}
                    while not self.verifier.submit(job):
                        time.sleep(0.05)
            # The test: the whole kit, so it has to stand out among the others.
            kit = [i for i in self.registry.kit_instruments(req["kit"]) if i in self.profile]
            flow.phase = "test"
            flow.message = f"TEST: put the {record['canonical_name']} among other tools and say \"Sankalpa, track {record['canonical_name']}\""
            log(f"enrolled {instrument_id!r}: {len(flow.views)} views; testing among {kit}")
            toast(f"{record['canonical_name']} enrolled", flow.message)
            self.track([], None, kit or [instrument_id], resolve=False)
        except Exception as exc:
            flow.phase = "failed"
            flow.message = f"Enrolment failed: {type(exc).__name__}: {exc}"
            log(flow.message)
            toast("Enrolment failed", str(exc))

    def correct_label(self, track_id: int, instrument_id: str | None, accept_guess: bool = False, source: str = "voice") -> dict:
        """Staff say what a box really is: the box's live masked crop becomes
        another prototype of that instrument (so the verifier learns this
        room's light and glare), and the box is named so at once. With
        `accept_guess` (a tap on an amber box, "confirm number 3"), the name
        is the verifier's best guess, which the tag shows. During a count,
        the count's item is named too and the diff worked out again."""
        if self.registry is None or self.verifier is None:
            return {"ok": False, "error": "the verifier is off (tracker_verifier = false)"}
        track_id = int(track_id)
        if accept_guess or not instrument_id:
            state = self.count_state
            item = (state or {}).get("items", {}).get(track_id)
            guess = (item or {}).get("best_guess") or (self.verifier.results.get(track_id) or {}).get("best_guess")
            if not guess:
                return {"ok": False, "error": f"#{track_id} has no best guess to confirm: say \"correct number {track_id} to ...\""}
            instrument_id = guess
        resolved = instrument_id if self.registry.instrument(instrument_id) else self.registry.resolve(instrument_id)
        if not resolved:
            return {"ok": False, "error": f"no instrument {instrument_id!r}"}
        counted = self.count_looks.get(track_id) if track_id in (self.count_state or {}).get("items", {}) else None
        last = self.track_last.get(int(track_id))
        if counted is not None:
            # The very outline that was counted, not what lies there by now.
            crop, mask, box = counted["crop"], counted["mask"], counted["box"]
        elif last is None or self.last_frame is None or last[1] is None:
            return {"ok": False, "error": f"no box #{track_id} in view"}
        else:
            image, region = self.last_frame
            (crop, mask, _), box = crop_for(image, region, last[0], last[1]), last[0]
        job = {"kind": "learn", "track_id": int(track_id), "instrument_id": resolved, "crop": crop, "mask": mask,
               "px_per_mm": self.px_per_mm(), "box": box, "source": "correction"}
        if not self.verifier.submit(job):
            return {"ok": False, "error": "the verifier is busy; say it again"}
        log(f"correction ({source}): #{track_id} is {resolved!r}")
        reply = {"ok": True, "track_id": int(track_id), "instrument_id": resolved, "name": self.canonical(resolved)}
        reply.update(self.correct_count(track_id, resolved, source))
        return reply

    def correct_count(self, track_id: int, instrument_id: str, source: str) -> dict:
        """The count on screen, with one item named by staff: its counts and
        diff again, saved, without counting the tray again."""
        import counts as cs

        state = self.count_state
        if not state or track_id not in state["items"]:
            return {}
        with self.session_lock:
            try:
                session = self.store.load(state["session_id"])
            except (KeyError, ValueError):
                return {}
            if cs.apply_correction(session, state["phase"], track_id, instrument_id, self.canonical(instrument_id), source) is None:
                return {}
            self.store.save(session)
        self.set_count_state(session, state["phase"])
        return {"count": self.count_reply(session, state["phase"], {})}

    def count_snapshot(self, wait_s: float = 6.0) -> dict:
        """A count to rely on: every steady instrument verified now (Tier B),
        and the tally per instrument against the kit's expected counts."""
        if not self.active:
            return {"ok": False, "error": "nothing is being tracked"}
        if self.camera_lost:
            return {"ok": False, "error": "the camera gives no picture: nothing can be counted"}
        stable = list(self.snapshot.get("stable_objects", []))
        events, asked = [], time.monotonic()
        if self.verifier is not None and self.last_frame is not None:
            image, region = self.last_frame
            for o in stable:
                last = self.track_last.get(o["id"])
                if not o.get("instrument_id") or last is None or last[1] is None:
                    continue
                crop, mask, _ = crop_for(image, region, last[0], last[1])
                done = threading.Event()
                job = {"kind": "verify", "track_id": o["id"], "crop": crop, "mask": mask, "px_per_mm": self.px_per_mm(),
                       "box": last[0], "done": done, "candidates": self.rivals()}
                if self.submit_wait(job):
                    events.append(done)
            deadline = time.monotonic() + wait_s
            for e in events:
                e.wait(max(0.0, deadline - time.monotonic()))
        tally: dict[str, int] = {}
        objects = []
        for o in stable:
            v = self.verifier.results.get(o["id"]) if self.verifier else None
            if v and v["at"] < asked:
                v = None  # an earlier look, not this count's
            name = self.canonical(v["instrument_id"]) if v and v.get("instrument_id") else o["label"]
            status = v["status"] if v else ("UNVERIFIED" if o.get("instrument_id") else "")
            objects.append({**o, "name": name, "status": status, "verification": {k: v[k] for k in ("score", "margin", "reason", "best_guess") if k in v} if v else None})
            key = name if status != "UNVERIFIED" else "UNVERIFIED"
            tally[key] = tally.get(key, 0) + 1
        expected = {}
        if self.registry:
            for i in self.instruments:
                r = self.registry.instrument(i)
                if r:
                    expected[r["canonical_name"]] = r["default_tray_count"]
        return {"ok": True, "count": len(objects), "tally": tally, "expected": expected,
                "missing": {k: n - tally.get(k, 0) for k, n in expected.items() if tally.get(k, 0) < n},
                "unverified": tally.get("UNVERIFIED", 0), "tray_clear": self.snapshot.get("tray_clear"), "objects": objects}

    def submit_wait(self, job: dict, seconds: float = 3.0) -> bool:
        """Queue a verifier job, waiting for room: the queue is short, and a
        count never skips a tool."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            if self.verifier.submit(job):
                return True
            time.sleep(0.05)
        return False

    def px_per_mm(self, force: bool = False) -> float | None:
        """Scale from the ArUco marker on the mat, looked for at most every 5 s."""
        if not self.settings.aruco_marker_mm or self.last_frame is None:
            return None
        when, value = self.scale
        if force or time.monotonic() - when > 5.0:
            import instruments as ins

            try:
                value = ins.aruco_px_per_mm(self.last_frame[0], self.settings.aruco_marker_mm)
            except Exception as exc:
                log(f"aruco: {exc}")
                value = None
            self.scale = (time.monotonic(), value)
        return value

    def stop(self) -> dict:
        with self.lock:
            self.flow = None
            self.count_state = None
            if self.aggregator is not None:
                self.aggregator.fail("tracking stopped")
            was = self.active
            self.active = False
            self.point_at([])
            self.generation += 1
            self.last_use = time.monotonic()
        self.show([])
        if was:
            log("stopped")
        return {"ok": True, "tracking": []}

    def clear_focus(self) -> dict:
        """"Clear focus" / "show all" / "reset view", said: nothing is singled
        out any more. Tracking stops, the counts start over, and every drawing
        on the screen goes, so no one has to click anything."""
        reply = self.stop()
        self.send_overlay('{"shape": "clear"}\n')
        log("focus cleared")
        return {**reply, "focus": None}

    def status(self) -> dict:
        return {
            "ok": True,
            "ready": self.model is not None,
            "error": self.error,
            "tracking": self.names if self.active else [],
            "fps": round(self.fps, 1),
            "found": self.found,
            "source": safe_source(self.source) or "screen",
            "camera": self.active and self.camera,
            "camera_lost": self.camera_lost,
            "local_only": self.camera or not self.settings.ask_model,
            "kit": self.registry.active_kit if self.registry else None,
            "instruments": [self.canonical(i) for i in self.instruments] if self.active else [],
            "enroll": self.flow.status() if self.flow else None,
            "count_session": {k: self.count_state[k] for k in ("session_id", "phase", "status", "line")} if self.count_state else None,
            **(self.snapshot if self.active else {}),
        }

    # -- the loop

    def counted_unseen(self, tracks: list) -> list[tuple]:
        """What the close look counted and the live loop does not see: drawn
        where it was counted, marked not fresh, so it can be named or tapped.
        Only until a hand comes to the tray: then it may lie elsewhere."""
        state = self.count_state
        if not state or not self.count_untouched:
            return []
        shown = {rest[0].get("id") for _, _, *rest in tracks if rest and rest[0]}
        out = []
        for tid, it in state["items"].items():
            box = tuple(it["box"])
            if tid in shown or any(iou(box, b) >= 0.5 for _, b, *_ in tracks):
                continue
            extra = {"id": tid, "role": state["roles"].get(tid), "status": it["status"], "fresh": False}
            if it["status"] == "UNVERIFIED" and it.get("best_guess_name"):
                extra.update(verify=True, candidates=[it["best_guess_name"] + "?"])
            out.append((it["name"], box, extra))
        return out

    # -- an instrument asked for by name (src/pointing.py)

    def rivals(self) -> list[str]:
        """What an outline is compared with: the whole kit, whatever is
        tracked. Compared only with the one asked for, a look-alike passes for it."""
        kit = [i for i in self.registry.kit_instruments() if i in self.profile] if self.registry else []
        return list(dict.fromkeys([*self.instruments, *self.asked, *kit]))

    @property
    def teaching(self) -> bool:
        """An instrument is being shown (its trial afterwards is a request like any other)."""
        return self.flow is not None and self.flow.phase != "test"

    def point_at(self, instruments: list[str]) -> None:
        with self.lock:
            self.asked, self.asked_at = list(instruments), time.monotonic()
            self.spots, self.spots_said, self.spotted_at = [], "", 0.0

    def point(self, image, region: Box) -> None:
        """Every frame while something is asked for: its boxes follow the
        picture, and now and then another close look is taken, on its own
        thread. Not while a count is taken or an instrument taught."""
        import pointing

        if not self.asked:
            return
        pointing.follow(self.spots, image)
        busy = self.spotting or self.teaching or self.count_lock.locked()
        if busy or time.monotonic() - self.spotted_at < (self.settings.point_every_s if self.spots_said else 0.3):
            return
        self.spotting = True
        threading.Thread(target=self.spot, args=(image, region, self.asked_at), name="spot", daemon=True).start()

    def spot(self, image, region: Box, asked_at: float) -> None:
        import closer
        import pointing

        try:
            asked, kit, s = list(self.asked), self.rivals(), self.settings
            looks, hands = self.look_closer(image, kit)
            if hands:
                return  # the last boxes still follow what is seen of them
            looks = closer.distinct(looks)
            self.judge(image, looks, kit, number=-4000)
            chosen = closer.choose(looks, {i: self.norm_for(i) for i in kit}, s.verify_floor, s.verify_margin,
                                   use_size=not s.aruco_marker_mm, faint=s.count_confidence)
            spots = pointing.spots_from(image, chosen, asked, self.canonical)
            unnamed = sum(1 for k in chosen if (k.verdict or {}).get("status") != "VERIFIED")
            said = pointing.summary(asked, spots, unnamed, self.canonical)
            if self.last_frame is not None:
                pointing.follow(spots, self.last_frame[0])  # the picture went on meanwhile
            with self.lock:
                if asked_at != self.asked_at or not self.active:
                    return  # something else is asked for now
                changed = said != self.spots_said
                self.spots, self.spots_said = spots, said
            wall = time.time()
            for spot in spots:
                if spot.sure:
                    self.last_seen.update(spot.instrument_id, wall, spot.box, region)
            if changed:
                log(f"asked for: {said}")
        except Exception as exc:
            log(f"looking for what was asked: {type(exc).__name__}: {exc}")
        finally:
            self.spotted_at = time.monotonic()
            self.spotting = False

    def with_asked(self, tracks: list) -> list:
        """The boxes with those of what was asked for: a counted box keeps
        its number. Once the close look is done, a live box that claims to be
        what was asked for where the look saw something else is not drawn."""
        if not self.asked or not self.spots_said:
            return tracks
        names, singled = {self.canonical(i) for i in self.asked}, set(self.instruments) <= set(self.asked)
        spots = [s for s in self.spots if s.seen]
        out = []
        for label, box, *rest in tracks:
            extra = (rest[0] if rest else None) or {}
            if extra.get("role") or not (label in names or (singled and "id" in extra)):
                out.append((label, box, extra))
        for s in spots:
            extra = {"asked": True, "status": "VERIFIED" if s.sure else "UNVERIFIED"}
            if not s.sure:
                extra.update(verify=True, candidates=[s.name + "?"])
            at = max(range(len(out)), key=lambda k: iou(out[k][1], s.box), default=None)
            if at is not None and out[at][2].get("role") and iou(out[at][1], s.box) >= 0.5:
                label, box, counted = out[at]
                # What the count or a person has named it stands.
                if label == s.name or counted.get("status") == "UNVERIFIED":
                    out[at] = (label, box, {**counted, "asked": True})
            else:
                out.append((s.name if s.sure else "", s.box, extra))
        return out

    def show(self, tracks: list, hud: dict | None = None) -> None:
        tracks = self.with_asked(list(tracks) + self.counted_unseen(tracks))
        if hud and self.asked:
            hud = {**hud, "asked": self.spots_said or "LOOKING FOR: " + ", ".join(self.canonical(i) for i in self.asked)}
            if self.spots_said and set(self.instruments) <= set(self.asked) and not self.names:
                # The live loop's own tally misses most of these: say what is boxed.
                hud["count"] = sum(1 for s in self.spots if s.seen)
                hud["unverified"] = sum(1 for s in self.spots if s.seen and not s.sure)
                hud.pop("verify", None)
        line = overlay_message(tracks, hud)
        if self.camera:
            # The boxes are in the camera picture's pixels: the viewer draws them.
            self.viewer_message = json.loads(line)
            if hud and (hud.get("reconcile") or hud.get("notice")):
                # A count, or a notice, on the workstation's screen too: the
                # HUD and the missing instruments' panel, no boxes.
                self.send_overlay(overlay_message([], hud), start=True)
            return
        self.send_overlay(line, start=bool(tracks or hud))

    def send_overlay(self, line: str, start: bool = False) -> None:
        message = line.encode()
        for _ in range(2):
            if self.overlay is None or self.overlay.poll() is not None:
                if not start:
                    return
                self.overlay = subprocess.Popen(
                    overlay_command(), stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )
            try:
                self.overlay.stdin.write(message)
                self.overlay.stdin.flush()
                return
            except (BrokenPipeError, OSError):
                self.overlay = None

    def grab(self, region: Box):
        if self.feed is not None:
            return self.feed.grab(region)
        if self.camera:
            raise CameraLost("the camera is not open")  # never the screen in its place
        return grab_screen(region)

    def most_boxes(self) -> int:
        """How many things are followed at once: a few named ones, or a whole tray."""
        return max(self.settings.max_boxes, self.settings.count_max_boxes) if self.instruments else self.settings.max_boxes

    def detect(self, image, region: Box, size: int) -> list[Detection]:
        """Every box with its score, hands included. The detector's own NMS
        is per name, so one thing can come back under several names: room
        is left for those (max_det), and `dedup` makes them one."""
        with self.lock:
            classes = list(self.classes or self.names)
            owners = list(self.class_inst) or [None] * len(classes)
            # agnostic_nms=False: YOLOE's predict merges overlapping names by
            # default, and `dedup` needs them all to mark a near tie VERIFY.
            result = self.model.predict(
                image, imgsz=size, conf=self.settings.confidence, verbose=False, max_det=self.most_boxes() * 4,
                agnostic_nms=False,
            )[0]
        # Buffer pixels to global points (a HiDPI grab is larger than its region).
        kx = region[2] / image.shape[1]
        ky = region[3] / image.shape[0]
        found: list[Detection] = []
        confs = result.boxes.conf.tolist()
        self.last_conf = [round(c, 2) for c in confs]
        polygons = list(result.masks.xy) if result.masks is not None else []
        for k, ((x1, y1, x2, y2), cls, conf) in enumerate(zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), confs)):
            c = int(cls)
            owner = owners[c] if c < len(owners) else None
            label = self.canonical(owner) if owner else (classes[c] if c < len(classes) else "object")
            box = (region[0] + x1 * kx, region[1] + y1 * ky, (x2 - x1) * kx, (y2 - y1) * ky)
            polygon = None
            if k < len(polygons) and len(polygons[k]) >= 3:
                polygon = polygons[k] * [kx, ky] + [region[0], region[1]]
            found.append(Detection(label, box, float(conf), None, owner, polygon))
        return found

    def look_closer(self, image, kit: list[str] | None = None) -> tuple[list, int]:
        """One picture looked at large and with a low bar (src/closer.py):
        every outline that may be a tool, with several for one tool, and how
        many hands are in it. The plain words of `enroll_prompts` are asked
        for next to what is tracked: they outline what the enrolled
        instruments' own prompts miss. Outlines down to a third of
        `count_confidence` come back: `closer.choose` keeps such a faint one
        only when it is an enrolled tool beyond doubt. `kit`: look for these
        instruments, not only for what is tracked. The live loop waits
        meanwhile."""
        import closer

        s = self.settings
        with self.lock:
            names, instruments = self.names, self.instruments
            words = [p.strip() for p in s.enroll_prompts.split(",") if p.strip()]
            try:
                self.bind(list(dict.fromkeys([*names, *words])), instruments if kit is None else kit)
                classes, owners = list(self.classes), list(self.class_inst)
                result = self.model.predict(
                    image, imgsz=s.count_size, conf=s.count_confidence / 3, verbose=False,
                    max_det=max(s.max_boxes, s.count_max_boxes) * 6, agnostic_nms=False, retina_masks=True,
                )[0]
            finally:
                self.bind(names, instruments)
        hands, looks = 0, []
        confs, kinds = result.boxes.conf.tolist(), [int(c) for c in result.boxes.cls.tolist()]
        for k, (conf, c) in enumerate(zip(confs, kinds)):
            if classes[c] == HAND and HAND not in names:
                hands += conf >= s.confidence
            elif result.masks is not None:
                mask = result.masks.data[k].cpu().numpy() > 0.5
                looks += closer.looks_from(self.canonical(owners[c]) if owners[c] else classes[c], owners[c], conf, mask)
        return looks, hands

    def alone(self, image, region: Box) -> list[Detection]:
        """While enrolling: what lies on the mat, by the close look. It
        outlines what the live loop's bar misses, and it is the look a count
        measures a tool by, so one tool's usual size is measured alike."""
        import closer
        import numpy as np

        looks, hands = self.look_closer(image)
        look, things = closer.only_one(looks)
        if hands or look is None:
            return []
        import cv2

        kx, ky = region[2] / image.shape[1], region[3] / image.shape[0]
        contours, _ = cv2.findContours(look.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        biggest = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
        polygon = (biggest + np.array(look.at, np.float32)) * [kx, ky] + [region[0], region[1]]
        x, y, w, h = look.box
        d = Detection(look.label, (region[0] + x * kx, region[1] + y * ky, w * kx, h * ky), look.score, None, None, polygon)
        d.look = look
        return [d] * things

    def judge(self, image, looks: list, kit: list[str] | None = None, number: int = -2000) -> None:
        """Ask Tier B about every outline of the close look: which instrument
        of `kit` (what is tracked) it is. One it had no time for keeps no
        verdict: it can only ever be UNVERIFIED."""
        import closer

        if self.verifier is None or not self.verifier.banks:
            return
        deadline = time.monotonic() + self.settings.count_verify_wait_s
        waiting = []
        for k, look in enumerate(sorted(looks, key=lambda k: -k.score)):
            crop, mask = closer.cut(image, look)
            job = {"kind": "look", "track_id": number - k, "crop": crop, "mask": mask, "px_per_mm": self.px_per_mm(),
                   "box": look.box, "done": threading.Event(), "candidates": kit or self.instruments}
            if not self.submit_wait(job, max(0.0, deadline - time.monotonic())):
                break
            waiting.append((look, job))
        for look, job in waiting:
            if job["done"].wait(max(0.0, deadline - time.monotonic())):
                look.verdict, look.scores = job["result"], list(job["result"].get("scores") or [])

    def count(self, raw: list[Detection], region: Box, whole: bool) -> tuple[list[Detection], list[tuple], dict]:
        """One frame's detections -> (the objects, their overlay extras, the
        HUD). Counting reads only this frame's detections and the consensus
        built from earlier fresh ones; never a box kept on screen for looks."""
        s = self.settings
        now = time.monotonic()
        hands = [d.box for d in raw if d.label == HAND] if s.watch_hands else None
        if hands:
            self.count_untouched = False
        things = [d for d in raw if d.label != HAND or HAND in self.names]
        found = dedup(things, s.dedup_iou, s.ambiguity_margin)
        most = self.most_boxes()
        if self.aggregator is not None and (len(found) > most or len(raw) >= most * 4):
            self.aggregator.fail(f"more than {most} things in view: too many to count (tracker_count_max_boxes)")
        found = found[:most]
        ids = self.consensus.update(now, found, region=None if whole else region, hands=hands)
        views = {o["id"]: o for o in self.consensus.objects()}
        stable = self.consensus.stable_objects()
        stable_ids = {o["id"] for o in stable}
        for d, i in zip(found, ids):
            self.track_last[i] = (d.box, d.polygon, d.instrument_id)
        for gone in set(self.track_last) - set(views):
            self.track_last.pop(gone, None)
            self.settle.pop(gone, None)
            if self.verifier is not None:
                self.verifier.forget(gone)
        verdicts = self.verify_settled(now, found, ids, views, stable_ids)
        state = self.count_state
        roles = state["roles"] if state else {}
        extras = []
        for k, (d, i) in enumerate(zip(found, ids)):
            extra: dict = {}
            if d.candidates:
                extra.update(verify=True, candidates=d.candidates)
            if hands is not None and views.get(i, {}).get("held") == "HELD":
                extra["held"] = "HELD"
            if d.instrument_id:
                extra["id"] = i
                v = verdicts.get(i)
                if v is not None:
                    extra["status"] = v["status"]
                    if v["status"] == "VERIFIED" and v.get("instrument_id"):
                        d.label = self.canonical(v["instrument_id"])  # Tier B has the last word
                    elif v["status"] == "UNVERIFIED":
                        extra["verify"] = True
                        if v.get("best_guess"):
                            extra["candidates"] = [self.canonical(v["best_guess"]) + "?"]
            role = roles.get(i)
            if role:
                # The count on screen: accounted for, extra, to check, a pile.
                extra["role"] = role
                if role == "overlap":
                    import counts as cs

                    extra["label"] = cs.OVERLAP_MESSAGE
            extras.append(extra)
        if self.flow is not None and self.flow.phase == "waiting":
            things = [d for d in found if d.label != HAND]
            if self.tray.value and not hands and not self.flow.need_touch and self.last_frame is not None:
                things = self.alone(*self.last_frame) or things
            if self.flow.step(now, things, self.tray.value, len(hands or [])) == "capture":
                self.capture_view(things[0])
            if self.flow.phase == "saving":
                self.finish_enrolment()
        hud: dict = {"count": len(stable), "fresh": fresh_count(list(views.values()))}
        if self.flow is not None:
            hud["enroll"] = self.flow.message
        unverified = sum(1 for i in stable_ids if (verdicts.get(i) or {}).get("status") == "UNVERIFIED")
        if unverified:
            hud["unverified"] = unverified
        if any(o["ambiguous_candidates"] for o in stable):
            hud["verify"] = sum(1 for o in stable if o["ambiguous_candidates"])
        if hands is not None and whole:
            # Only a frame of the whole scene can say no hand is in it.
            self.tray.update(len(hands), now)
        if hands is not None:
            hud["tray_clear"] = self.tray.value
        if whole:
            # Where each instrument was last steady in view ("where is the Kocher?").
            wall = time.time()
            for o in stable:
                v = verdicts.get(o["id"]) or {}
                instrument = v.get("instrument_id") if v.get("status") == "VERIFIED" else None
                if instrument or o.get("instrument_id"):
                    self.last_seen.update(instrument or o["instrument_id"], wall, o["box"], region)
            if self.aggregator is not None:
                self.aggregator.feed(now, stable, self.tray.value if hands is not None else None,
                                     evidence=(self.last_frame, dict(self.track_last)))
        if self.aggregator is not None:
            hud["notice"] = "COUNTING: keep hands clear of the tray"
        elif self.notice[0] and now < self.notice[1]:
            hud["notice"] = self.notice[0]
        if state:
            hud["reconcile"] = state["line"]
            if state["ghosts"]:
                hud["missing"] = [{"name": g["name"], "n": g["n"], "thumb": g["thumb"]} for g in state["ghosts"]]
        self.snapshot = {
            "count": hud["count"],
            "fresh_count": hud["fresh"],
            "stable_objects": [
                {**o, "box": [round(v, 1) for v in o["box"]],
                 **({"verification": {k: verdicts[o["id"]].get(k) for k in ("status", "instrument_id", "best_guess", "score", "margin", "reason")}}
                    if o["id"] in verdicts else {})}
                for o in stable
            ],
            "hands": len(hands) if hands is not None else None,
            "tray_clear": self.tray.value if hands is not None else None,
        }
        return found, extras, hud

    def verify_settled(self, now: float, found: list[Detection], ids: list[int], views: dict, stable_ids: set) -> dict:
        """Send settled instruments to the verifier (Tier B), at most one job
        per track every `verify_every_s` or when it has moved; return the
        verdicts known so far. Never waits: the live loop keeps its pace."""
        if self.verifier is None or not self.verifier.banks or self.last_frame is None:
            return {}
        results = self.verifier.results
        counting = self.count_lock.locked()  # the count has its own tools checked first
        for d, i in zip(found, ids):
            if not d.instrument_id or d.polygon is None:
                continue
            box, since = self.settle.get(i, (None, now))
            if box is None or iou(box, d.box) < 0.9:
                self.settle[i] = (d.box, now)
                continue
            settled = now - since >= 0.5 and i in stable_ids and views.get(i, {}).get("held") != "HELD"
            if not settled:
                continue
            last = results.get(i)
            stale = last is None or now - last["at"] > self.settings.verify_every_s or (last.get("box") and iou(last["box"], d.box) < 0.85)
            if stale and not counting and not self.verifier.busy(i):
                image, region = self.last_frame
                crop, mask, _ = crop_for(image, region, d.box, d.polygon)
                self.verifier.submit({"kind": "verify", "track_id": i, "crop": crop, "mask": mask, "box": d.box,
                                      "px_per_mm": self.px_per_mm(), "candidates": self.rivals()})
        return {i: results[i] for i in ids if i in results}

    # -- camera mode

    def open_source(self) -> Box | None:
        """Open the camera for camera mode (closing one no longer wanted);
        the picture's size stands in for the screen. None: the screen."""
        if self.feed is not None and self.feed.source != self.source:
            self.close_feed()
        if not self.camera:
            LOCAL_ONLY.clear()
            return None
        LOCAL_ONLY.set()
        if self.feed is None:
            self.feed = CameraFeed(self.source)
            threading.Thread(target=self.view, args=(self.feed,), name="viewer", daemon=True).start()
            log(f"camera {safe_source(self.source)!r} open, {self.feed.size()[2]:.0f}x{self.feed.size()[3]:.0f}; nothing is sent anywhere")
        return self.feed.size()

    def close_feed(self) -> None:
        if self.feed is not None:
            self.feed.close()
            self.feed = None
            self.viewer_message = {}

    def view(self, feed: CameraFeed) -> None:
        """The camera viewer, on its own thread at the camera's pace (~30/s),
        however fast the detector goes: the newest frame with the newest boxes."""
        if not IS_WINDOWS:
            if not os.environ.get("DISPLAY"):
                # OpenCV's Qt draws through X only, and a Qt that cannot start
                # ends the whole process: count without a picture instead.
                log("no X display (DISPLAY) for the camera viewer: counting without a picture")
                return
            os.environ["QT_QPA_PLATFORM"] = "xcb"  # the only platform OpenCV's Qt has
        import cv2
        import numpy as np

        title = "Sankalpa camera"
        try:
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            # A tap (click) on an amber box confirms the name its tag shows.
            cv2.setMouseCallback(title, self.on_click)
            while feed.running and self.feed is feed:
                frame = feed.latest()
                if frame is not None:
                    if feed.stale():
                        frame = np.zeros_like(frame)  # not the last picture, as if it were live
                    ghosts = (self.count_state or {}).get("ghosts")
                    cv2.imshow(title, draw_viewer(frame, self.viewer_message or {}, ghosts))
                cv2.waitKey(30)
        except Exception as exc:
            log(f"viewer failed: {type(exc).__name__}: {exc}")
        finally:
            try:
                cv2.destroyWindow(title)
                cv2.waitKey(1)
            except Exception:
                pass

    def on_click(self, event, x, y, flags, param) -> None:
        """The viewer: a tap on an amber (UNVERIFIED) box that shows a best
        guess confirms it, as "confirm number N" does."""
        import cv2

        if event != cv2.EVENT_LBUTTONUP:
            return
        for b in (self.viewer_message or {}).get("boxes", []):
            amber = b.get("role") == "unverified" or b.get("status") == "UNVERIFIED"
            if amber and "id" in b and b["x"] <= x <= b["x"] + b["w"] and b["y"] <= y <= b["y"] + b["h"]:
                threading.Thread(target=self.tap_fix, args=(int(b["id"]),), daemon=True).start()
                return

    def tap_fix(self, track_id: int) -> None:
        reply = self.correct_label(track_id, None, accept_guess=True, source="tap")
        if reply.get("ok"):
            self.say(f"#{track_id} confirmed as {reply['name']}")
        else:
            self.say(reply.get("error", "not confirmed"))

    # -- tray counts (src/counts.py): an assistive cross-check beside the manual count

    def say(self, text: str, seconds: float = 5.0, toast_too: bool = True) -> None:
        """A notice on the HUD for a while (and a toast)."""
        self.notice = (text, time.monotonic() + seconds)
        if toast_too:
            toast("Sankalpa count", text, seconds)

    def names_map(self) -> dict[str, str]:
        return {i: r["canonical_name"] for i, r in self.registry.data["instruments"].items()} if self.registry else {}

    def norm_for(self, instrument_id: str | None) -> dict | None:
        """One tool's enrolled outline; for a tool not named, the largest of the kit's."""
        if instrument_id:
            if instrument_id not in self.norms:
                try:
                    self.norms[instrument_id] = self.registry.shape_norm(instrument_id)
                except Exception as exc:
                    log(f"shape norm of {instrument_id!r}: {exc}")
                    self.norms[instrument_id] = None
            return self.norms[instrument_id]
        known = [n for n in (self.norm_for(i) for i in self.instruments) if n]
        return max(known, key=lambda n: n["area"]) if known else None

    def ensure_kit_tracking(self, kit: str, source: str | None) -> str | None:
        """Track the whole kit from the camera (already, or now). Why not, or None."""
        if kit != self.registry.active_kit:
            try:
                self.registry.set_active_kit(kit)
            except KeyError as exc:
                return str(exc).strip("'\"")
            self.rebuild_profile()
        ids = [i for i in self.registry.kit_instruments(kit) if i in self.profile]
        if not ids:
            return f"no enrolled instrument in kit {kit!r} (sankalpa enroll)"
        src = source or (self.source if self.camera else self.settings.source)
        if not is_camera_source(src or ""):
            return "counting needs a camera: --source /dev/video0 (or tracker_source)"
        if self.active and self.camera and not self.names and set(self.instruments) == set(ids) and (not source or source == self.source):
            return None
        reply = self.track([], src, ids, resolve=False)
        return None if reply.get("ok") else reply.get("error", "tracking did not start")

    def count_phase(self, request: dict) -> dict:
        """`sankalpa count --phase pre|post`, "lock pre-op count", "verify
        post-op count", "recount": one count, recorded in its session and
        shown, but never locked or reconciled here (`count_confirm` does that,
        after a person confirms)."""
        import counts as cs

        phase = str(request.get("phase") or "pre")
        if phase not in ("pre", "post", "recount"):
            return {"ok": False, "error": f"phase {phase!r}: pre, post or recount"}
        manual = request.get("manual")
        if manual is not None and (type(manual) is not int or manual < 0):
            return {"ok": False, "error": "the manual count is a whole number of instruments"}
        self.ready.wait(180)
        if self.model is None or self.registry is None:
            return {"ok": False, "error": self.error or "the models are still loading"}
        if not self.settings.watch_hands:
            return {"ok": False, "error": cs.gate(None)}
        if not self.count_lock.acquire(blocking=False):
            return {"ok": False, "error": "a count is already being taken"}
        try:
            return self._count_phase(phase, request)
        finally:
            self.aggregator = None
            self.count_lock.release()

    def _count_phase(self, phase: str, request: dict) -> dict:
        import counts as cs

        asked = str(request.get("session") or "")
        session = None
        if asked:
            try:
                session = self.store.load(asked)
            except (KeyError, ValueError) as exc:
                return {"ok": False, "error": str(exc).strip("'\"")}
        elif self.count_state:
            try:
                session = self.store.load(self.count_state["session_id"])
            except (KeyError, ValueError):
                session = None
        if phase == "recount":
            if session is None or session["status"] == cs.RECONCILED:
                session = self.store.latest(statuses=(cs.OPEN, cs.PRE_LOCKED, cs.DISCREPANCY), max_age_s=cs.SESSION_MAX_AGE_S)
            if session is None:
                return {"ok": False, "error": "nothing to recount: say \"lock pre-op count\" first"}
            phase = "pre" if session["status"] == cs.OPEN else "post"
        kit = str(request.get("kit") or (session or {}).get("kit_name") or self.registry.active_kit)
        if phase == "pre":
            if session is not None and session["status"] != cs.OPEN:
                if asked:
                    return {"ok": False, "error": f"the pre-op count of {asked} is already {session['status']}"}
                session = None  # a locked or closed session stays as it is: this is a new one
            if session is None or session["kit_name"] != kit:
                session = self.store.latest(kit=kit, statuses=(cs.OPEN,), max_age_s=cs.SESSION_MAX_AGE_S)
        else:
            if session is None or session["status"] not in (cs.PRE_LOCKED, cs.DISCREPANCY):
                if asked:
                    why = "lock the pre-op count first" if session["status"] == cs.OPEN else "it is closed"
                    return {"ok": False, "error": f"session {asked} is {session['status']}: {why}"}
                which = {"kit": None if not request.get("kit") else kit, "statuses": (cs.PRE_LOCKED, cs.DISCREPANCY)}
                session = self.store.latest(**which, max_age_s=cs.SESSION_MAX_AGE_S)
                if session is None and (old := self.store.latest(**which)):
                    return {"ok": False, "error": f"no pre-op count was locked in the last 24 hours; the newest is {old['session_id']}, "
                                                  f"from {old['created_at']}. If it is this case's: --session {old['session_id']}"}
            if session is None:
                return {"ok": False, "error": "no locked pre-op count to compare with: say \"lock pre-op count\" first"}
            kit = session["kit_name"]
            try:
                cs.check_signed(session)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
        began = time.time()
        self.point_at([])  # the count has its own close look
        problem = self.ensure_kit_tracking(kit, request.get("source"))
        if problem:
            return {"ok": False, "error": problem}
        # The picture settles first: the consensus window and the tray-clear hold.
        s = self.settings
        settle = s.consensus_window_s + s.tray_clear_s + 0.5
        while self.active and time.monotonic() - self.started < settle:
            time.sleep(0.05)
        if not self.active:
            return {"ok": False, "error": "tracking stopped before the count was taken: count again"}
        if self.camera_lost:
            return {"ok": False, "error": "the camera gives no picture: check it and count again"}
        # No hand in view, but not for long enough yet (the first frames of a
        # slow computer come late): wait it out. A hand in view refuses at once.
        patience = time.monotonic() + s.tray_clear_s + 5.0
        while self.active and not self.tray.value and time.monotonic() < patience and not self.snapshot.get("hands"):
            time.sleep(0.05)
        reason = cs.gate(self.tray.value)
        if reason:
            self.say(reason)
            log(f"count refused: {reason}")
            return {"ok": False, "error": reason, "gate": "hands"}
        agg = cs.Aggregator(s.count_window_s)
        self.aggregator = agg
        finished = agg.done.wait(agg.window_s + 5.0)
        self.aggregator = None
        if not finished:
            return {"ok": False, "error": "no frames from the camera: see state/tracker.log" if self.active
                    else "tracking stopped before the count was taken: count again"}
        if agg.error:
            self.say(agg.error)
            log(f"count abandoned: {agg.error}")
            return {"ok": False, "error": agg.error, "gate": "hands" if agg.error == cs.HANDS_MESSAGE else None}
        # The very frame the count ended on, not one a hand may be in by now.
        (image, region), last = agg.evidence
        self.notice = ("COUNTING: looking closely", time.monotonic() + s.count_verify_wait_s)
        try:
            items = self.examine(agg.result, image, region, last)
        except HandsInPicture as exc:
            self.say(str(exc))
            return {"ok": False, "error": str(exc), "gate": "hands"}
        except Exception as exc:  # no count rather than a poorer one
            log(f"the close look failed: {type(exc).__name__}: {exc}")
            return {"ok": False, "error": f"the tray could not be counted: {exc}"}
        finally:
            self.notice = ("", 0.0)
        with self.session_lock:
            # Read again: it may have been corrected or confirmed during the count.
            session = self.store.new(kit) if session is None else self.store.load(session["session_id"])
            self.last_seen_in(session, began)
            try:
                capture = self.capture_media(session, phase, image, region, items)
                capture["manual_total"] = request.get("manual")
                if phase == "pre":
                    capture["expected"] = self.registry.expected_counts(kit)
                    cs.record_pre(session, capture)
                else:
                    cs.record_post(session, capture)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            session["last_seen"] = dict(self.last_seen.map)
            self.store.save(session)
            self.set_count_state(session, phase)
        reply = self.count_reply(session, phase, request)
        log(f"count {phase} of {session['session_id']}: {reply['summary']} blockers={reply['blockers']}")
        return reply

    def last_seen_in(self, session: dict, since: float) -> None:
        """Where things were last seen belongs to one session: another one
        starts from its own record and what this count saw (since `since`),
        never from the case before."""
        import counts as cs

        if self.last_seen_of != session["session_id"]:
            now = {i: s for i, s in dict(self.last_seen.map).items() if s["timestamp"] >= since}
            self.last_seen = cs.LastSeen({**(session.get("last_seen") or {}), **now})
            self.last_seen_of = session["session_id"]

    def examine(self, result: list[dict], image, region: Box, last: dict) -> list[dict]:
        """The tray's picture as count items: looked at closely, every
        outline verified (Tier B), one chosen for each tool, and that one
        checked against one tool's outline (a pile?). `result` is what the
        live loop held steady: its numbers are kept, and nothing it saw is
        left out."""
        import closer
        import counts as cs
        import numpy as np

        s = self.settings
        looks, hands = self.look_closer(image)
        if hands:
            raise HandsInPicture(cs.HANDS_MESSAGE)
        kx, ky = image.shape[1] / region[2], image.shape[0] / region[3]
        steady = []
        for r in result:
            seen = last.get(r["id"])
            polygon = seen[1] if seen else None
            if polygon is None:
                continue
            _, mask, (x0, y0) = crop_for(image, region, seen[0], polygon)
            full = np.zeros(image.shape[:2], np.uint8)
            full[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]] = mask
            steady += closer.looks_from(r.get("label") or "", r.get("instrument_id"), s.confidence, full)[:1]
        looks = closer.distinct(looks + steady)
        self.judge(image, looks)
        norms = {i: self.norm_for(i) for i in self.instruments}
        # A marker on the mat has measured the lengths already (score_candidates).
        chosen = closer.choose(looks, norms, s.verify_floor, s.verify_margin, use_size=not s.aruco_marker_mm,
                               faint=s.count_confidence)
        if len(chosen) > self.most_boxes():
            raise ValueError(f"more than {self.most_boxes()} things in view: too many to count (tracker_count_max_boxes)")
        boxes = [(k.box[0] / kx + region[0], k.box[1] / ky + region[1], k.box[2] / kx, k.box[3] / ky) for k in chosen]
        numbers = self.number(boxes, result, last)
        names = self.names_map()
        items, self.count_looks = [], {}
        heaped = closer.heap(chosen)
        for k, (look, box, tid) in enumerate(zip(chosen, boxes, numbers)):
            v = look.verdict or None
            instrument = v.get("instrument_id") if v and v.get("status") == "VERIFIED" else None
            # Something that looks like no tool at all (a swab) is UNVERIFIED,
            # not a pile: there is no one tool to measure it against.
            like = instrument or (v or {}).get("best_guess") or look.instrument_id if not v or v["score"] >= 0.4 else None
            pile = cs.overlap_suspected(look.shape, self.norm_for(like), s.overlap_area_ratio, s.overlap_solidity_drop) if like else None
            pile = pile or ("lies across another tool, or under one" if k in heaped else None)
            items.append(cs.make_item(tid, look.instrument_id, v, box, region, look.shape, pile, names))
            crop, mask = closer.cut(image, look)
            self.count_looks[tid] = {"crop": crop, "mask": mask, "box": box}
        self.count_untouched = True
        return items

    def number(self, boxes: list[Box], result: list[dict], last: dict) -> list[int]:
        """The number of each counted box: that of the live track lying
        there, so the box on screen and the count's item are one; else a new
        one, never used by another."""
        pairs = sorted(((iou(last[r["id"]][0] if r["id"] in last else tuple(r["box"]), b), k, r["id"])
                        for k, b in enumerate(boxes) for r in result), reverse=True)
        numbers: dict[int, int] = {}
        for overlap, k, tid in pairs:
            if overlap >= 0.5 and k not in numbers and tid not in numbers.values():
                numbers[k] = tid
        for k in range(len(boxes)):
            if k not in numbers:
                with self.lock:
                    numbers[k] = self.consensus._next_id
                    self.consensus._next_id += 1
        return [numbers[k] for k in range(len(boxes))]

    def capture_media(self, session: dict, phase: str, image, region: Box, items: list[dict]) -> dict:
        """The tray picture (as seen, and with the count's boxes drawn) and a
        thumbnail of every tool, in state/counts/<session_id>/."""
        import cv2

        import counts as cs

        folder = self.store.media(session["session_id"])
        folder.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%H%M%S")
        tag = f"pre-{stamp}" if phase == "pre" else f"post{len(session['post_op_attempts']) + 1}-{stamp}"
        rel = lambda p: p.relative_to(self.store.root).as_posix()  # noqa: E731

        def write(path: Path, picture) -> None:
            ok, data = cv2.imencode(".jpg", picture)
            if not ok:
                raise OSError(f"{path.name} could not be made")
            cs.write_private(path, data.tobytes())  # a full disk is an error, not a count without its pictures

        kx, ky = image.shape[1] / region[2], image.shape[0] / region[3]
        for k, it in enumerate(items):
            x, y, w, h = it["box"]
            x0, y0 = int(max(0, (x - region[0] - 0.12 * w) * kx)), int(max(0, (y - region[1] - 0.12 * h) * ky))
            x1 = int(min(image.shape[1], (x - region[0] + 1.12 * w) * kx))
            y1 = int(min(image.shape[0], (y - region[1] + 1.12 * h) * ky))
            crop = image[y0:y1, x0:x1]
            if crop.size:
                path = folder / f"{tag}-{k + 1:02d}-{it['instrument_id'] or 'unverified'}.jpg"
                write(path, crop)
                it["thumbnail"] = rel(path)
        tray = folder / f"{tag}-tray.jpg"
        write(tray, image)
        pre = session["pre_op"]["counts"] if phase == "post" else cs.tally(items)
        boxes = []
        for it, role in zip(items, cs.item_roles(pre, items)):
            x, y, w, h = it["box"]
            boxes.append({"x": (x - region[0]) * kx, "y": (y - region[1]) * ky, "w": w * kx, "h": h * ky, "id": it["track_id"],
                          "label": cs.OVERLAP_MESSAGE if role == "overlap" else it["name"], "role": role})
        drawn = folder / f"{tag}-tray-annotated.jpg"
        write(drawn, draw_viewer(image, {"boxes": boxes}))
        return {"captured_at": cs.now_iso(), "image": rel(tray), "image_annotated": rel(drawn),
                "frame": [round(v, 1) for v in region], "items": items}

    def set_count_state(self, session: dict, phase: str) -> None:
        """The count on screen: its boxes' roles, its line on the HUD, and
        the ghost thumbnails (from the pre-op picture) of what is missing."""
        import cv2

        import counts as cs

        capture = cs.current(session, phase)
        pre = session["pre_op"]["counts"] if phase == "post" else capture["counts"]
        roles = cs.item_roles(pre, capture["items"])
        ghosts = []
        if phase == "post":
            # One ghost for each missing tool: its own pre-op thumbnail, and where it lay.
            for instrument_id, n in capture["diff"]["missing"].items():
                refs = cs.missing_refs(session["pre_op"]["items"], capture["items"], instrument_id, n)
                for ref in refs or [{}]:
                    thumb = self.store.root / ref["thumbnail"] if ref.get("thumbnail") else None
                    where = f" (was {ref['tray_zone'].replace(' of the tray', '')})" if ref.get("tray_zone") else ""
                    ghosts.append({"name": self.canonical(instrument_id) + where, "n": 1 if ref else n,
                                   "thumb": str(thumb) if thumb else "", "image": cv2.imread(str(thumb)) if thumb else None})
        status = session["status"]
        if phase == "pre":
            line = f"PRE-OP COUNT {capture['total']}: " + ("LOCKED" if status != cs.OPEN else "awaiting confirmation")
            d = capture.get("expected_diff") or {}
            line += "".join(f" | {sum(d[k].values())} {word}" for k, word in (("short", "SHORT OF KIT LIST"), ("over", "OVER KIT LIST")) if d.get(k))
        else:
            d = capture["diff"]
            parts = [f"{n} MISSING" for n in [sum(d["missing"].values())] if n]
            parts += [f"{n} EXTRA" for n in [sum(d["extra"].values())] if n]
            parts += [f"{n} UNVERIFIED" for n in [d["unverified"]] if n]
            parts += [f"{n} PILED" for n in [d["overlaps"]] if n]
            line = f"POST-OP SCAN {capture['attempt']}: " + (" | ".join(parts) if parts else "MATCHES PRE-OP")
            if status == cs.RECONCILED:
                line += " | RECONCILED"
        if cs.manual_differs(capture):
            line += f" | MANUAL COUNT {capture['manual_total']} DISAGREES"
        line += "  (assistive: manual count rules)"
        with self.lock:
            self.count_state = {
                "session_id": session["session_id"], "phase": phase, "status": status, "line": line,
                "roles": {it["track_id"]: role for it, role in zip(capture["items"], roles)},
                "items": {it["track_id"]: it for it in capture["items"]},
                "ghosts": ghosts,
            }

    def count_reply(self, session: dict, phase: str, request: dict) -> dict:
        import counts as cs

        capture = cs.current(session, phase)
        names = self.names_map()
        blocked = cs.blockers(session, phase, str(request.get("note") or ""), bool(request.get("override_overlap")))
        reply = {
            "ok": True,
            "session_id": session["session_id"],
            "phase": phase,
            "status": session["status"],
            "kit": session["kit_name"],
            "summary": cs.summary_lines(session, phase, names),
            "counts": {names.get(i, i): n for i, n in capture["counts"].items()},
            "total": capture["total"],
            "unverified": capture["unverified"],
            "overlaps": capture["overlaps"],
            "manual_total": capture.get("manual_total"),
            "blockers": blocked,
            "can_confirm": not blocked,
            "note": cs.ASSIST_NOTE,
            "seen": cs.capture_digest(capture),  # comes back with the confirmation
        }
        if phase == "post":
            d = capture["diff"]
            reply["attempt"] = capture["attempt"]
            reply["diff"] = {k: ({names.get(i, i): n for i, n in v.items()} if isinstance(v, dict) else v) for k, v in d.items()}
            reply["missing"] = [{"name": g["name"], "n": g["n"], "thumbnail": g["thumb"]} for g in (self.count_state or {}).get("ghosts", [])]
        return reply

    def count_confirm(self, request: dict) -> dict:
        """A person confirmed the count (`sankalpa count` asked them with
        `sankalpa confirm`): the session is PRE_LOCKED or RECONCILED now,
        with their sign-off. Refused while anything blocks it."""
        import counts as cs

        phase = str(request.get("phase") or "")
        if phase not in ("pre", "post"):
            return {"ok": False, "error": "phase: pre or post"}
        note = str(request.get("note") or "")[:500]
        override = bool(request.get("override_overlap"))
        with self.session_lock:
            try:
                session = self.store.load(str(request.get("session") or ""))
            except (KeyError, ValueError) as exc:
                return {"ok": False, "error": str(exc).strip("'\"")}
            try:
                initials = cs.check_initials(str(request.get("initials") or ""), signoff_rule())
                sign = cs.confirm(session, phase, initials, note, override, seen=str(request.get("seen") or ""))
            except ValueError as exc:
                return {"ok": False, "error": str(exc), "blockers": cs.blockers(session, phase, note, override)}
            self.store.save(session)
            if self.count_state and self.count_state["session_id"] == session["session_id"]:
                self.set_count_state(session, phase)
        done = "Pre-op count locked" if phase == "pre" else "Post-op count reconciled"
        log(f"{done}: {session['session_id']} ({'signed with initials' if initials else 'no initials'}){' OVERLAP OVERRIDDEN' if sign['override_overlap'] else ''}")
        self.say(f"{done} ({session['session_id']})", toast_too=False)
        return {"ok": True, "session_id": session["session_id"], "status": session["status"], "sign_off": sign}

    def callout(self, instrument_ids: list[str]) -> dict:
        """A nurse calls an instrument by name: in view now, boxed in the
        picture, or where and when it was last seen."""
        if self.active and self.camera and not self.teaching and all(i in self.profile for i in instrument_ids):
            self.point_at(instrument_ids)
            asked_at, until = self.asked_at, time.monotonic() + self.settings.count_verify_wait_s
            while not self.spots_said and asked_at == self.asked_at and time.monotonic() < until:
                time.sleep(0.05)
            text = self.spots_said if asked_at == self.asked_at else ""
            if text:
                gone = [i for i in instrument_ids if not any(s.instrument_id == i for s in self.spots)]
                seen = [self.last_seen.callout(i, self.canonical(i), 0) for i in gone if i in self.last_seen.map]
                text = "; ".join([text, *seen])
                self.say(text, 8.0)
                log(f"callout: {text}")
                return {"ok": True, "message": text, "callouts": text.split("; "), "tracking": [self.canonical(i) for i in instrument_ids]}
        stable = self.snapshot.get("stable_objects", []) if self.active else []
        lines = []
        for instrument_id in instrument_ids:
            visible = sum(1 for o in stable if ((o.get("verification") or {}).get("instrument_id") or o.get("instrument_id")) == instrument_id)
            lines.append(self.last_seen.callout(instrument_id, self.canonical(instrument_id), visible))
        text = "; ".join(lines)
        self.say(text, 8.0)
        log(f"callout: {text}")
        return {"ok": True, "message": text, "callouts": lines, "tracking": [self.canonical(i) for i in instrument_ids]}

    def where_is(self, request: dict) -> dict:
        """"Where is the Kocher?"."""
        if self.registry is None:
            return {"ok": False, "error": "the instruments are still loading"}
        said = str(request.get("instrument") or request.get("name") or "")
        instrument_id = said if self.registry.instrument(said) else self.registry.resolve(said)
        if not instrument_id:
            return {"ok": False, "error": f"no instrument {said!r}"}
        return self.callout([instrument_id])

    # -- the model finds it, a visual tracker follows it

    def grab_jpeg(self, region: Box, scale: float = 1.0) -> tuple[bytes, int, int]:
        x, y, w, h = (int(round(v)) for v in region)
        if IS_WINDOWS:
            import cv2

            image = grab_screen(region)
            if scale != 1.0:
                size = (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale)))
                image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                raise RuntimeError("the screenshot could not be encoded")
            return data.tobytes(), image.shape[1], image.shape[0]
        cmd = ["grim", "-t", "jpeg", "-q", "80", "-g", f"{x},{y} {w}x{h}"]
        if scale != 1.0:
            cmd += ["-s", f"{scale:.4f}"]
        jpeg = subprocess.run([*cmd, "-"], capture_output=True, timeout=5).stdout
        if not jpeg:
            raise RuntimeError("grim gave no picture")
        return jpeg, max(1, round(w * scale)), max(1, round(h * scale))

    def locate(self, screen: Box, names: list[str]) -> list[tuple[str, Box]]:
        """Where the model sees the things on the whole screen (sent at a
        reduced size), in global points."""
        if not may_ask_model(self.settings, self.source):
            raise RuntimeError("asking the model is off here")
        scale = min(1.0, 1280.0 / screen[2])
        jpeg, w, h = self.grab_jpeg(screen, scale)
        return [
            (name, (screen[0] + b[0] / scale, screen[1] + b[1] / scale, b[2] / scale, b[3] / scale))
            for name, b in ask_model(jpeg, w, h, names)
        ]

    def look_closely(self, screen: Box, name: str, box: Box) -> Box | None:
        """The model's box for one thing in a full-size picture of the place
        it should be: tighter than `locate`'s. None: it is not there."""
        side = min(max(384.0, 3 * max(box[2], box[3])), 1024.0)
        close = search_window([box], screen, margin=0.0, least=side)
        jpeg, w, h = self.grab_jpeg(close)
        again = ask_model(jpeg, w, h, [name])
        if not again:
            return None
        b = again[0][1]
        return (close[0] + b[0] * close[2] / w, close[1] + b[1] * close[3] / h, b[2] * close[2] / w, b[3] * close[3] / h)

    def follow_visual(self, generation: int, screen: Box, seeds: list[tuple[str, Box]]) -> None:
        """Follow what the model found with a visual tracker, until it is
        lost, the request changes or the time is up."""
        import cv2
        import numpy as np

        net = MODELS_DIR / "vittrack.onnx"
        if not net.is_file():
            fetch(VITTRACK_URL, net, VITTRACK_SHA256)
        params = cv2.TrackerVit_Params()
        params.net = str(net)
        names = list(self.names)

        def start(name: str, box: Box) -> dict:
            region = search_window([box], screen, margin=1.5, least=320.0)
            image = np.ascontiguousarray(self.grab(region))
            kx, ky = image.shape[1] / region[2], image.shape[0] / region[3]
            tracker = cv2.TrackerVit_create(params)
            tracker.init(
                image,
                (
                    int((box[0] - region[0]) * kx),
                    int((box[1] - region[1]) * ky),
                    max(4, int(box[2] * kx)),
                    max(4, int(box[3] * ky)),
                ),
            )
            return {"name": name, "box": box, "region": region, "tracker": tracker, "misses": 0, "absent": 0, "score": 1.0}

        items = [start(name, box) for name, box in seeds]
        # The first box comes from a small picture of the whole screen: a
        # close look right away makes it tight.
        checked = time.monotonic() - self.settings.recheck_s
        answer: list = []  # the re-check thread's result, when it has one
        checking = False
        noted = 0.0

        def recheck(now: list[tuple[str, Box]]) -> None:
            try:
                seen = [(name, self.look_closely(screen, name, box)) for name, box in now]
                if len(now) < len(names) or any(box is None for _, box in seen):
                    # Something is not where it was: look at the whole screen.
                    seen = self.locate(screen, names)
                answer.append((seen, dict(now)))
            except Exception as exc:
                log(f"re-check failed: {type(exc).__name__}: {exc}")
                answer.append(None)

        while items and self.active and generation == self.generation:
            if time.monotonic() - self.started > self.settings.timeout_s:
                return
            t0 = time.perf_counter()
            for it in items:
                region = it["region"]
                image = np.ascontiguousarray(self.grab(region))
                ok, b = it["tracker"].update(image)
                it["score"] = float(it["tracker"].getTrackingScore())
                if not ok or it["score"] < 0.3:
                    it["misses"] += 1
                    continue
                it["misses"] = 0
                kx, ky = region[2] / image.shape[1], region[3] / image.shape[0]
                box = (region[0] + b[0] * kx, region[1] + b[1] * ky, b[2] * kx, b[3] * ky)
                it["box"] = box
                # Near the edge of what is being watched: watch around it anew.
                edge_x, edge_y = 0.15 * region[2], 0.15 * region[3]
                inside = (
                    box[0] - region[0] > edge_x or region[0] <= screen[0],
                    box[1] - region[1] > edge_y or region[1] <= screen[1],
                    region[0] + region[2] - box[0] - box[2] > edge_x or region[0] + region[2] >= screen[0] + screen[2],
                    region[1] + region[3] - box[1] - box[3] > edge_y or region[1] + region[3] >= screen[1] + screen[3],
                )
                if not all(inside):
                    it.update(start(it["name"], box))
            if answer:
                result, checking = answer.pop(), False
                checked = time.monotonic()
                if result is not None:
                    seen, pictured = dict(result[0]), result[1]
                    for it in list(items):
                        there = seen.pop(it["name"], None)
                        if there is None:
                            it["absent"] += 1
                            if it["absent"] >= 2:
                                log(f"the model no longer sees {it['name']!r}")
                                items.remove(it)
                            continue
                        it["absent"] = 0
                        # The answer is about a picture taken seconds ago, and
                        # the thing has moved since: what counts is how far
                        # the model's box was from the tracker's box then.
                        then = pictured.get(it["name"])
                        if it["misses"] or then is None:
                            log(f"the model found {it['name']!r} again at {[round(v) for v in there]}")
                            it.update(start(it["name"], there))
                        elif iou(then, there) < 0.6:
                            box = it["box"]
                            cx = box[0] + box[2] / 2 + (there[0] + there[2] / 2) - (then[0] + then[2] / 2)
                            cy = box[1] + box[3] / 2 + (there[1] + there[3] / 2) - (then[1] + then[3] / 2)
                            fixed = (cx - there[2] / 2, cy - there[3] / 2, there[2], there[3])
                            log(f"the model put {it['name']!r} right: {[round(v) for v in box]} -> {[round(v) for v in fixed]}")
                            it.update(start(it["name"], fixed))
                    for name, there in seen.items():  # something that came into view
                        items.append(start(name, there))
            elif not checking and time.monotonic() - checked > self.settings.recheck_s:
                checking = True
                now = [(it["name"], it["box"]) for it in items]
                threading.Thread(target=recheck, args=(now,), daemon=True).start()
            items = [it for it in items if it["misses"] < 10]
            # The frame is drawn a little outside the thing, so that the
            # visual tracker does not learn the frame itself.
            self.show([(it["name"], (it["box"][0] - 5, it["box"][1] - 5, it["box"][2] + 10, it["box"][3] + 10)) for it in items if not it["misses"]])
            self.found = len(items)
            dt = time.perf_counter() - t0
            self.fps = 0.8 * self.fps + 0.2 * (1.0 / dt)
            if time.monotonic() - noted > 2.0:
                noted = time.monotonic()
                state = [(it["name"], [round(v) for v in it["box"]], round(it["score"], 2)) for it in items]
                log(f"following by sight {self.fps:.1f}/s {state}")
            if dt < 0.03:
                time.sleep(0.03 - dt)
        if generation == self.generation and self.active:
            self.show([])
            log("lost by sight: searching again")

    def lose_camera(self) -> None:
        """The camera gives no new picture: nothing is in view any more, and
        a count being taken is given up."""
        self.camera_lost = True
        if self.aggregator is not None:
            self.aggregator.fail("the camera gave no new picture during the count: check it and count again")
        self.consensus.reset()
        self.tray = TrayClear(self.settings.tray_clear_s)
        self.snapshot = {}
        self.say("CAMERA LOST: check its cable; nothing is counted until it is back")
        self.show([], {"count": 0, "tray_clear": False, "notice": self.notice[0]})

    def run(self) -> None:
        self.load()
        tracks: list[tuple[str, Box]] = []
        misses = turn = 0
        noted = failed = 0.0
        windows: list[Box] = []
        generation = -1
        searching_since = asked = 0.0
        screen: Box = (0.0, 0.0, 1920.0, 1080.0)
        camera_screen: Box | None = None
        while True:
            if not self.active:
                tracks, misses = [], 0
                if self.feed is not None:
                    with self.lock:  # not one `track` has just opened
                        if not self.active:
                            self.close_feed()  # a camera is on only while something is tracked
                if time.monotonic() - self.last_use > self.settings.idle_exit_s:
                    log("idle: leaving")
                    os._exit(0)
                time.sleep(0.05)
                continue
            if generation != self.generation:
                generation = self.generation
                tracks, misses, turn, noted = [], 0, 0, 0.0
                searching_since, asked, blank_asks = time.monotonic(), 0.0, 0
                self.consensus = self.new_consensus()
                self.tray = TrayClear(self.settings.tray_clear_s)
                self.snapshot = {}
                self.track_last, self.settle = {}, {}
                self.camera_lost = False
                if self.verifier is not None:
                    self.verifier.start_over()
                try:
                    camera_screen = self.open_source()
                except Exception as exc:
                    log(f"camera failed: {type(exc).__name__}: {exc}")
                    self.error = str(exc)
                    self.stop()
                    continue
                if camera_screen is not None:
                    screen, windows = camera_screen, []
                else:
                    try:
                        _, screen = focused_monitor()
                    except Exception as exc:
                        log(f"hyprctl failed: {exc}")
                    windows = visible_windows(screen)
                ask_allowed = may_ask_model(self.settings, self.source)
                if self.camera and self.settings.ask_model:
                    log("camera mode: tracker_ask_model is ignored, no frame leaves this computer")
            if time.monotonic() - self.started > self.settings.timeout_s:
                log("time is up")
                self.stop()
                continue
            t0 = time.perf_counter()
            try:
                # Lost for a few frames: look at the whole screen again.
                following = bool(tracks) and misses < 4
                if camera_screen is not None:
                    # A camera picture is small: look at all of it every time,
                    # so hands anywhere in it are seen (TRAY CLEAR).
                    region = screen
                    # One size always, the one instruments are enrolled at.
                    size = self.settings.search_size
                elif following:
                    region, size = search_window([b for _, b in tracks], screen), self.settings.follow_size
                else:
                    # Searching: each window in turn, then the whole screen.
                    turn += 1
                    if turn % 20 == 0 and camera_screen is None:
                        windows = visible_windows(screen)
                    spots = [(w, self.settings.window_size) for w in windows] + [(screen, self.settings.search_size)]
                    region, size = spots[turn % len(spots)]
                image = self.grab(region)
                raw = self.detect(image, region, size)
                self.last_frame = (image, region)
                if camera_screen is not None and generation == self.generation:
                    self.point(image, region)
                if self.camera_lost:
                    self.camera_lost = False
                    self.say("The camera is back")
            except Exception as exc:
                if isinstance(exc, CameraLost) and not self.camera_lost:
                    self.lose_camera()
                    tracks = []
                if time.monotonic() - failed > 10.0:  # not three lines a second for as long as it lasts
                    failed = time.monotonic()
                    log(f"frame failed: {type(exc).__name__}: {exc}")
                time.sleep(0.3)
                continue
            if generation != self.generation:
                continue  # a new request came in meanwhile
            found, extras, hud = self.count(raw, region, whole=region == screen)
            if found:
                smoothed = smooth([(label, b) for label, b, *_ in tracks], [(d.label, d.box) for d in found])
                tracks = [(label, b, extra) for (label, b), extra in zip(smoothed, extras)]
                misses = 0
                blank_asks = 0  # the thing is on screen: no need to back off
                searching_since = time.monotonic()
                self.show(tracks, hud)
            else:
                misses += 1
                if misses >= 4:
                    tracks = []
                # For looks only, the last boxes stay a few frames, marked not
                # fresh (drawn faded); the HUD's count never includes them.
                self.show([(label, b, {**(rest[0] if rest else {}), "fresh": False}) for label, b, *rest in tracks], hud)
            self.found = len(found)
            dt = time.perf_counter() - t0
            self.fps = 0.8 * self.fps + 0.2 * (1.0 / dt) if self.fps else 1.0 / dt
            now = time.monotonic()
            if (
                not tracks
                and ask_allowed
                and self.names  # only instruments: the model knows nothing of them, no screenshot is sent
                and now - searching_since > self.settings.ask_after_s
                and now - asked > ask_interval(self.settings.recheck_s, blank_asks)
            ):
                # The detector does not know this thing: ask Sankalpa's model.
                try:
                    t1 = time.perf_counter()
                    seeds = self.locate(screen, list(self.names))
                    log(f"the model answered in {time.perf_counter() - t1:.1f}s: {[(n, [round(v) for v in b]) for n, b in seeds]}")
                    if seeds and generation == self.generation:
                        self.follow_visual(generation, screen, seeds)
                        searching_since = time.monotonic()
                        blank_asks = 0
                    else:
                        # An empty answer usually means the thing is not on
                        # screen: back off before spending another request.
                        blank_asks += 1
                        log(f"the model found nothing; next ask in {ask_interval(self.settings.recheck_s, blank_asks):.0f}s")
                except Exception as exc:
                    log(f"asking the model failed: {type(exc).__name__}: {exc}")
                    blank_asks += 1
                asked = time.monotonic()
            if time.monotonic() - noted > 2.0:
                noted = time.monotonic()
                where = "following" if following else "searching"
                boxes = [(d.label, [round(v) for v in d.box], *(d.candidates or [])) for d in found]
                log(
                    f"{where} {self.fps:.1f}/s region={[round(v) for v in region]} found={boxes} conf={self.last_conf}"
                    f" counted={hud.get('count')} tray_clear={hud.get('tray_clear')}"
                )


MAX_REQUEST = 64 * 1024  # bytes: a request is one short line
# Answered at once, whatever else is going on: a count or a loading model
# must not keep "stop" or a status waiting.
AT_ONCE = ("stop", "clear_focus", "status", "warm", "locate")


def answer(tracker: Tracker, request: dict) -> dict:
    """One command, done."""
    cmd = request.get("cmd")
    if cmd == "track":
        names = [str(n)[:60] for n in request.get("names", []) if str(n).strip()][:8]
        source = request.get("source")
        source = str(source).strip()[:500] if source is not None else None
        instruments = [str(i)[:80] for i in request.get("instruments", []) if str(i).strip()][:16]
        if tracker.count_state and tracker.active and not request.get("kit") and source is None:
            # During a count, naming an instrument of the kit is a
            # callout ("track the Kocher": where is it?), not a new search.
            spoken, ids = tracker.split_names(names, instruments)
            if not spoken and ids and "*" not in ids and set(ids) <= set(tracker.instruments):
                return tracker.callout(ids)
            tracker.count_state = None  # anything else ends the count on screen
        if request.get("kit"):
            tracker.ready.wait(180)
            tracker.registry.set_active_kit(str(request["kit"]))
            tracker.rebuild_profile()
            instruments = instruments or ["*"]
        return tracker.track(names, source, instruments)
    if cmd == "enroll":
        return tracker.enroll(request)
    if cmd == "correct":
        return tracker.correct_label(int(request.get("track_id", -1)), str(request.get("instrument") or ""),
                                     accept_guess=bool(request.get("accept_guess")),
                                     source=str(request.get("source") or "voice")[:12])
    if cmd == "count":
        return tracker.count_phase(request)
    if cmd == "count_confirm":
        return tracker.count_confirm(request)
    if cmd == "locate":
        tracker.ready.wait(180)
        return tracker.where_is(request)
    if cmd == "snapshot":
        return tracker.count_snapshot()
    if cmd == "reload":
        tracker.ready.wait(180)
        tracker.rebuild_profile()
        return {"ok": True, **tracker.registry.summary()}
    if cmd == "kit":
        tracker.ready.wait(180)
        if request.get("use"):
            tracker.registry.set_active_kit(str(request["use"]))
            tracker.rebuild_profile()
        return {"ok": True, **tracker.registry.summary()}
    if cmd == "stop":
        return tracker.stop()
    if cmd == "clear_focus":
        return tracker.clear_focus()
    if cmd == "status":
        return tracker.status()
    if cmd == "warm":
        return {"ok": True, "ready": tracker.model is not None}
    return {"ok": False, "error": f"unknown command {cmd!r}"}


def handle(conn: socket.socket, tracker: Tracker, work: threading.Lock, leave: threading.Event) -> None:
    """One client, on its own thread: one that says nothing holds up no one."""
    quitting = False
    with conn:
        try:
            conn.settimeout(10.0)
            with conn.makefile("rb") as lines:
                line = lines.readline(MAX_REQUEST + 1)
            if len(line) > MAX_REQUEST:
                raise ValueError("the request is too long")
            request = json.loads(line or b"{}")
            if not isinstance(request, dict):
                raise ValueError("a request is a JSON object")
            if request.get("cmd") == "quit":
                tracker.stop()
                reply, quitting = {"ok": True}, True
            elif request.get("cmd") in AT_ONCE:
                reply = answer(tracker, request)
            else:
                with work:  # the rest one after the other, as they come
                    tracker.last_use = time.monotonic()
                    reply = answer(tracker, request)
        except Exception as exc:
            reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        try:
            conn.sendall((json.dumps(reply) + "\n").encode())
        except OSError:
            pass  # the client gave up waiting (a model still loading): not a reason to leave
    if quitting:
        leave.set()


def serve(source: str | None = None) -> int:
    lock_down(LOG_PATH.parent)
    settings = load_settings()
    if source is not None:
        settings.source = source
    try:
        client_socket().close()
        print("the tracker daemon is already running", file=sys.stderr)
        return 0
    except OSError:
        pass
    path = None if IS_WINDOWS else socket_path()
    if path is not None:
        path.unlink(missing_ok=True)
    tracker = Tracker(settings)
    threading.Thread(target=tracker.run, name="track-loop", daemon=True).start()
    if path is None:
        server = socket.socket(socket.AF_INET)
        server.bind(("127.0.0.1", WINDOWS_PORT))
    else:
        server = socket.socket(socket.AF_UNIX)
        server.bind(str(path))
        os.chmod(path, 0o600)
    server.listen(8)
    server.settimeout(0.5)  # to notice "quit", said on a client's thread
    log(f"listening on {path or f'127.0.0.1:{WINDOWS_PORT}'}")
    work, leave = threading.Lock(), threading.Event()
    try:
        while not leave.is_set():
            try:
                conn, _ = server.accept()
            except TimeoutError:
                continue
            threading.Thread(target=handle, args=(conn, tracker, work, leave), name="client", daemon=True).start()
    finally:
        server.close()
        if path is not None:
            path.unlink(missing_ok=True)
        if tracker.overlay is not None:
            tracker.overlay.terminate()
    return 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["--daemon"]:
        # --source /dev/video0 | rtsp://... | a video file | screen
        source = argv[argv.index("--source") + 1] if "--source" in argv[:-1] else None
        return serve(source)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
