#!/usr/bin/env python3
"""Sankalpa's live object tracker: boxes that follow what you name on screen.

    sankalpa-track pen                 track "pen" (starts the daemon if needed)
    sankalpa-track "pen" "coffee mug"  several things at once
    sankalpa-track --stop              stop tracking (the daemon stays warm)
    sankalpa-track --status            what it is doing and how fast
    sankalpa-track --warm              start the daemon and load the models
    sankalpa-track --quit              stop the daemon

Everything runs on this computer; no screenshot leaves it. A daemon keeps an
open-vocabulary detector (YOLOE, text prompted) loaded, so a new request only
has to encode its words. While tracking it loops:

    grab the screen (grim) -> detect -> send the boxes to bin/sankalpa-overlay

Once something is found it grabs only a window around it, which is faster
and sees small things better; when it is lost it looks at the whole screen
again. Settings are in config/listener.toml (`tracker_*`).

The parts that need no model (parsing a request, the search window, box
smoothing, the PPM reader) are pure functions, tested in tests/test_tracker.py.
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

PROJECT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_DIR / "config" / "listener.toml"
MODELS_DIR = PROJECT_DIR / "models"
OVERLAY_BIN = PROJECT_DIR / "bin" / "sankalpa-overlay"
TRACK_PYTHON = PROJECT_DIR / ".venv-track" / "bin" / "python"
LOG_PATH = PROJECT_DIR / "state" / "tracker.log"


def socket_path() -> Path:
    runtime = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    return Path(runtime) / "sankalpa-tracker.sock"


@dataclass
class Settings:
    model: str = "yoloe-11s-seg.pt"
    confidence: float = 0.2
    # Detector input size while following something, and while searching the
    # whole screen for it (bigger sees smaller things and is slower).
    follow_size: int = 480
    search_size: int = 960
    window_size: int = 640
    # Stop by itself after this long, and leave the daemon after this long idle.
    timeout_s: float = 300.0
    idle_exit_s: float = 1800.0
    max_boxes: int = 6


def load_settings(path: Path = CONFIG_PATH) -> Settings:
    s = Settings()
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return s
    for key in s.__dataclass_fields__:
        value = data.get(f"tracker_{key}")
        kind = type(getattr(s, key))
        if isinstance(value, bool) or not isinstance(value, (kind, int) if kind is float else kind):
            continue
        setattr(s, key, kind(value))
    return s


# ------------------------------------------------------------------ pure parts

TRACK_RE = re.compile(
    r"^(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?|please\s+|just\s+|now\s+|start\s+)*"
    r"(?:track|tracking|follow|following|keep\s+(?:an?\s+)?(?:eye|track)\s+o[nf]|lock\s+on(?:to)?)\b[\s,:]*(.*)$",
    re.IGNORECASE,
)
STOP_RE = re.compile(
    r"^(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?|please\s+|just\s+)*"
    r"(?:stop|end|cancel|quit|no\s+more)\s+(?:the\s+)?(?:track(?:ing|er)?|follow(?:ing)?)\b"
    r"|^(?:un-?track|stop\s+it)\b",
    re.IGNORECASE,
)
# Where the thing is, said after its name: not part of the name.
WHERE_RE = re.compile(
    r"\s+(?:(?:that\s+is\s+|which\s+is\s+|that's\s+)?(?:in|on|from|inside|within|at)\s+(?:the|my|this|that)\s+"
    r"(?:video|stream|video\s+stream|screen|camera|webcam|picture|frame|window|display|feed|video\s+feed|image)\b.*"
    r"|(?:for\s+me|please|right\s+now|now|really\s+fast|quickly|fast))\s*$",
    re.IGNORECASE,
)
NOT_A_THING_RE = re.compile(
    r"^(?:it|them|that|this|objects?|things?"
    r"|(?:live\s+)?(?:video|stream|video\s+stream|video\s+feed|feed|screen|camera|webcam|picture|frame|window|display|image)"
    r"|(?:draw|show|put|mark|box|highlight|outline|tell|make|give|keep|let|display|add|use|do|be|please)\b.*)$",
    re.IGNORECASE,
)
ARTICLE_RE = re.compile(r"^(?:the|a|an|my|this|that|these|those|some|all\s+the|all|every|any)\s+", re.IGNORECASE)


def parse_request(text: str) -> tuple[str, list[str]] | None:
    """A spoken tracking request: ("stop", []) or ("track", [names]). None
    when `text` is not about tracking, or names nothing to track."""
    s = " ".join((text or "").strip().strip(".!?").split())
    if not s:
        return None
    if STOP_RE.search(s):
        return ("stop", [])
    m = TRACK_RE.match(s)
    if not m:
        return None
    rest = m.group(1).strip(" .,!?")
    # "…on the screen, please" can stack: peel from the end until stable.
    while True:
        peeled = WHERE_RE.sub("", rest).strip(" .,!?")
        if peeled == rest:
            break
        rest = peeled
    names: list[str] = []
    for part in re.split(r"\s*(?:,|\band\b|\bplus\b|&)\s*", rest):
        name = part.strip(" .,!?")
        while True:
            stripped = ARTICLE_RE.sub("", name)
            if stripped == name:
                break
            name = stripped
        name = name.lower()
        # "... and draw a box around it", "... and the video stream" (a misheard
        # "in the video stream") name nothing to look for.
        if NOT_A_THING_RE.match(name):
            continue
        if name and name not in names:
            names.append(name)
    return ("track", names[:8]) if names else None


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


def overlay_message(tracks: list[tuple[str, Box]]) -> str:
    boxes = [
        {"x": round(b[0], 1), "y": round(b[1], 1), "w": round(b[2], 1), "h": round(b[3], 1), "label": label}
        for label, b in tracks
    ]
    return json.dumps({"shape": "tracks", "boxes": boxes}) + "\n"


# ------------------------------------------------------------------ the daemon


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def visible_windows(screen: Box) -> list[Box]:
    """The windows on the workspace in view, largest first: searching one at
    a time shows the detector each at a higher resolution than the whole
    screen does."""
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
    out = subprocess.run(["hyprctl", "monitors", "-j"], capture_output=True, text=True, timeout=3).stdout
    monitors = json.loads(out)
    m = next((m for m in monitors if m.get("focused")), monitors[0])
    scale = float(m.get("scale") or 1.0)
    return m["name"], (float(m["x"]), float(m["y"]), m["width"] / scale, m["height"] / scale)


class Tracker:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.lock = threading.Lock()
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

    def load(self) -> None:
        try:
            import torch
            from ultralytics import YOLOE

            t0 = time.perf_counter()
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            os.chdir(MODELS_DIR)  # the text encoder is downloaded next to the model
            torch.set_num_threads(max(1, min(4, (os.cpu_count() or 4) // 2)))
            self.model = YOLOE(str(MODELS_DIR / self.settings.model))
            # Load the text encoder now, not at the first request.
            self.model.get_text_pe(["object"])
            log(f"models ready in {time.perf_counter() - t0:.1f}s ({self.settings.model})")
        except Exception as exc:  # a missing package, no network for the first download
            self.error = f"{type(exc).__name__}: {exc}"
            log(f"model load failed: {self.error}")
        self.ready.set()

    # -- commands

    def track(self, names: list[str]) -> dict:
        self.ready.wait(180)
        if self.model is None:
            return {"ok": False, "error": self.error or "the models are still loading"}
        t0 = time.perf_counter()
        with self.lock:
            self.model.set_classes(names, self.model.get_text_pe(names))
            self.model.predictor = None  # built again for the new classes
            self.names = list(names)
            self.generation += 1
            self.active = True
            self.started = self.last_use = time.monotonic()
        log(f"tracking {names} (words encoded in {(time.perf_counter() - t0) * 1000:.0f} ms)")
        return {"ok": True, "tracking": names}

    def stop(self) -> dict:
        with self.lock:
            was = self.active
            self.active = False
            self.generation += 1
            self.last_use = time.monotonic()
        self.show([])
        if was:
            log("stopped")
        return {"ok": True, "tracking": []}

    def status(self) -> dict:
        return {
            "ok": True,
            "ready": self.model is not None,
            "error": self.error,
            "tracking": self.names if self.active else [],
            "fps": round(self.fps, 1),
            "found": self.found,
        }

    # -- the loop

    def show(self, tracks: list[tuple[str, Box]]) -> None:
        message = overlay_message(tracks).encode()
        for _ in range(2):
            if self.overlay is None or self.overlay.poll() is not None:
                if not tracks:
                    return
                self.overlay = subprocess.Popen(
                    [str(OVERLAY_BIN)], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )
            try:
                self.overlay.stdin.write(message)
                self.overlay.stdin.flush()
                return
            except (BrokenPipeError, OSError):
                self.overlay = None

    def grab(self, region: Box):
        import numpy as np

        x, y, w, h = (int(round(v)) for v in region)
        out = subprocess.run(
            ["grim", "-t", "ppm", "-g", f"{x},{y} {w}x{h}", "-"], capture_output=True, timeout=5
        ).stdout
        width, height, rgb = parse_ppm(out)
        image = np.frombuffer(rgb, dtype=np.uint8).reshape(height, width, 3)
        return image[:, :, ::-1]  # the detector wants BGR

    def detect(self, image, region: Box, size: int) -> list[tuple[str, Box]]:
        with self.lock:
            names = list(self.names)
            result = self.model.predict(
                image, imgsz=size, conf=self.settings.confidence, verbose=False, max_det=self.settings.max_boxes
            )[0]
        # Buffer pixels to global points (a HiDPI grab is larger than its region).
        kx = region[2] / image.shape[1]
        ky = region[3] / image.shape[0]
        found: list[tuple[str, Box]] = []
        self.last_conf = [round(c, 2) for c in result.boxes.conf.tolist()]
        for (x1, y1, x2, y2), cls in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist()):
            label = names[int(cls)] if int(cls) < len(names) else "object"
            found.append((label, (region[0] + x1 * kx, region[1] + y1 * ky, (x2 - x1) * kx, (y2 - y1) * ky)))
        return found

    def run(self) -> None:
        self.load()
        tracks: list[tuple[str, Box]] = []
        misses = turn = 0
        noted = 0.0
        windows: list[Box] = []
        generation = -1
        screen: Box = (0.0, 0.0, 1920.0, 1080.0)
        while True:
            if not self.active:
                tracks, misses = [], 0
                if time.monotonic() - self.last_use > self.settings.idle_exit_s:
                    log("idle: leaving")
                    os._exit(0)
                time.sleep(0.05)
                continue
            if generation != self.generation:
                generation = self.generation
                tracks, misses, turn, noted = [], 0, 0, 0.0
                try:
                    _, screen = focused_monitor()
                except Exception as exc:
                    log(f"hyprctl failed: {exc}")
                windows = visible_windows(screen)
            if time.monotonic() - self.started > self.settings.timeout_s:
                log("time is up")
                self.stop()
                continue
            t0 = time.perf_counter()
            try:
                # Lost for a few frames: look at the whole screen again.
                following = bool(tracks) and misses < 4
                if following:
                    region, size = search_window([b for _, b in tracks], screen), self.settings.follow_size
                else:
                    # Searching: each window in turn, then the whole screen.
                    turn += 1
                    if turn % 20 == 0:
                        windows = visible_windows(screen)
                    spots = [(w, self.settings.window_size) for w in windows] + [(screen, self.settings.search_size)]
                    region, size = spots[turn % len(spots)]
                found = self.detect(self.grab(region), region, size)
            except Exception as exc:
                log(f"frame failed: {type(exc).__name__}: {exc}")
                time.sleep(0.3)
                continue
            if generation != self.generation:
                continue  # a new request came in meanwhile
            if found:
                tracks = smooth(tracks, found)
                misses = 0
                self.show(tracks)
            else:
                misses += 1
                if misses == 4:
                    tracks = []
                    self.show([])
            self.found = len(found)
            dt = time.perf_counter() - t0
            self.fps = 0.8 * self.fps + 0.2 * (1.0 / dt) if self.fps else 1.0 / dt
            if time.monotonic() - noted > 2.0:
                noted = time.monotonic()
                where = "following" if following else "searching"
                boxes = [(label, [round(v) for v in b]) for label, b in found]
                log(f"{where} {self.fps:.1f}/s region={[round(v) for v in region]} found={boxes} conf={self.last_conf}")


def serve() -> int:
    settings = load_settings()
    path = socket_path()
    probe = socket.socket(socket.AF_UNIX)
    try:
        probe.connect(str(path))
        print("the tracker daemon is already running", file=sys.stderr)
        return 0
    except OSError:
        path.unlink(missing_ok=True)
    finally:
        probe.close()
    tracker = Tracker(settings)
    threading.Thread(target=tracker.run, name="track-loop", daemon=True).start()
    server = socket.socket(socket.AF_UNIX)
    server.bind(str(path))
    os.chmod(path, 0o600)
    server.listen(4)
    log(f"listening on {path}")
    try:
        while True:
            conn, _ = server.accept()
            with conn:
                try:
                    request = json.loads(conn.makefile("r").readline() or "{}")
                    cmd = request.get("cmd")
                    if cmd == "track":
                        names = [str(n)[:60] for n in request.get("names", []) if str(n).strip()][:8]
                        reply = tracker.track(names) if names else {"ok": False, "error": "nothing to track"}
                    elif cmd == "stop":
                        reply = tracker.stop()
                    elif cmd == "status":
                        reply = tracker.status()
                    elif cmd == "warm":
                        reply = {"ok": True, "ready": tracker.model is not None}
                    elif cmd == "quit":
                        tracker.stop()
                        conn.sendall(b'{"ok": true}\n')
                        break
                    else:
                        reply = {"ok": False, "error": f"unknown command {cmd!r}"}
                except Exception as exc:
                    reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                conn.sendall((json.dumps(reply) + "\n").encode())
    finally:
        server.close()
        path.unlink(missing_ok=True)
        if tracker.overlay is not None:
            tracker.overlay.terminate()
    return 0


# ------------------------------------------------------------------ the client


def request(message: dict, timeout: float = 200.0) -> dict | None:
    s = socket.socket(socket.AF_UNIX)
    s.settimeout(timeout)
    try:
        s.connect(str(socket_path()))
        s.sendall((json.dumps(message) + "\n").encode())
        return json.loads(s.makefile("r").readline() or "{}")
    except OSError:
        return None
    finally:
        s.close()


def start_daemon() -> bool:
    if not TRACK_PYTHON.is_file():
        print(f"the tracker is not installed: {TRACK_PYTHON} is missing (see README)", file=sys.stderr)
        return False
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "ab") as logfile:
        subprocess.Popen(
            [str(TRACK_PYTHON), "-u", str(Path(__file__).resolve()), "--daemon"],
            stdin=subprocess.DEVNULL,
            stdout=logfile,
            stderr=logfile,
            start_new_session=True,
        )
    for _ in range(100):
        if socket_path().exists() and request({"cmd": "warm"}, timeout=2) is not None:
            return True
        time.sleep(0.1)
    return False


def main(argv: list[str]) -> int:
    if argv[:1] == ["--daemon"]:
        return serve()
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if argv else 2
    if argv[0] == "--parse":
        print(json.dumps(parse_request(" ".join(argv[1:]))))
        return 0
    simple = {"--stop": "stop", "--status": "status", "--quit": "quit"}
    if argv[0] in simple:
        reply = request({"cmd": simple[argv[0]]})
        print(json.dumps(reply if reply is not None else {"ok": True, "running": False}))
        return 0
    message = {"cmd": "warm"} if argv[0] == "--warm" else {"cmd": "track", "names": argv}
    reply = request(message)
    if reply is None:
        if not start_daemon():
            print('{"ok": false, "error": "the tracker daemon did not start; see state/tracker.log"}')
            return 1
        reply = request(message)
    print(json.dumps(reply))
    return 0 if reply and reply.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
