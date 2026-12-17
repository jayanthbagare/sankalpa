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

The detector does not know every thing (a thin pen on a desk, say). When it
finds nothing for `tracker_ask_after_s` seconds, Sankalpa's own model (the
one in config/config.toml) is asked once where the thing is, in a screenshot,
and a small visual tracker (OpenCV's ViT tracker) follows that spot from then
on, many times a second. The model is asked again every `tracker_recheck_s`
seconds to put the box right or to say the thing is gone. `tracker_ask_model
= false` keeps every screenshot on this computer.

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plat  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_DIR / "config" / "listener.toml"
MODELS_DIR = PROJECT_DIR / "models"
OVERLAY_BIN = PROJECT_DIR / "bin" / "sankalpa-overlay"
TRACK_VENV = PROJECT_DIR / ".venv-track"
TRACK_PYTHON = plat.venv_python(TRACK_VENV)
# Windows has no Unix sockets in Python: the daemon listens on this loopback port.
WINDOWS_PORT = 47613
LOG_PATH = PROJECT_DIR / "state" / "tracker.log"


def socket_path() -> Path:
    runtime = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    return Path(runtime) / "sankalpa-tracker.sock"


def client_socket() -> socket.socket:
    """Connected to the daemon, or OSError."""
    if plat.IS_WINDOWS:
        s = socket.socket(socket.AF_INET)
        s.connect(("127.0.0.1", WINDOWS_PORT))
    else:
        s = socket.socket(socket.AF_UNIX)
        s.connect(str(socket_path()))
    return s


def overlay_command() -> list[str]:
    return plat.win_script("overlay.py") if plat.IS_WINDOWS else [str(OVERLAY_BIN)]


def grab_screen(region: Box):
    """The screen region as a BGR image (numpy), in the screen's own pixels."""
    import numpy as np

    x, y, w, h = (int(round(v)) for v in region)
    if plat.IS_WINDOWS:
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
    # whole screen for it (bigger sees smaller things and is slower).
    follow_size: int = 480
    search_size: int = 960
    window_size: int = 640
    # Stop by itself after this long, and leave the daemon after this long idle.
    timeout_s: float = 300.0
    idle_exit_s: float = 1800.0
    max_boxes: int = 6
    # Ask the model in config/config.toml when the detector finds nothing.
    ask_model: bool = True
    ask_after_s: float = 1.5
    recheck_s: float = 6.0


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
    r"(?:track|tracking|follow(?:ing)?(?!\s+(?:up|along|through|suit)\b)|keep\s+(?:an?\s+)?(?:eye|track)\s+o[nf]"
    r"|lock\s+on(?:to)?)\b[\s,:]*(.*)$",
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


# The verb anywhere in the sentence ("if there's a pen, track it", "... and
# start tracking it"), but not the noun ("the race track").
VERB_RE = re.compile(
    r"(?<!\bthe )(?<!\ba )(?<!\brace )(?<!\bsound )(?<!\bthis )(?<!\bthat )"
    r"\b(?:track|tracking|follow(?:ing)?(?=\s+(?:it|them|that)\b)|keep\s+(?:an?\s+)?(?:eye|track)\s+o[nf]"
    r"|lock\s+on(?:to)?)\b[\s,:]*(.*)$",
    re.IGNORECASE,
)
# What "it" is, said earlier: "if there's a blue pen ...", "do you see the
# cup ...", "draw a box around the pen and ...".
ANTECEDENT_RE = re.compile(
    r"\b(?:there(?:'s|\s+is|\s+are)|(?:you\s+)?(?:can\s+)?see|find|spot|look\s+for|locate|around|on)\s+(.+)$",
    re.IGNORECASE,
)
CLAUSE_END_RE = re.compile(
    r"\s*(?:,|\b(?:then|track|tracking|follow|draw|start|begin|show|put|mark|box|highlight|outline|keep|please|if\s+so)\b).*$", re.IGNORECASE
)
# "a blue pen and the video stream" is a misheard "in the video stream".
WHERE_MID_RE = re.compile(
    r"\s+(?:in|on|from|inside|within|at|and)\s+(?:the|my|this|that)\s+"
    r"(?:live\s+)?(?:video\s+stream|video\s+feed|video|stream|screen|camera|webcam|picture|frame|window|display|feed|image)\b",
    re.IGNORECASE,
)


def names_in(rest: str) -> list[str]:
    """The things named in a phrase: "the red pen, my phone and a book"."""
    rest = WHERE_MID_RE.sub("", rest).strip(" .,!?")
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
        # "... and draw a box around it" names nothing to look for.
        if NOT_A_THING_RE.match(name) or len(name.split()) > 4:
            continue
        if name and name not in names:
            names.append(name)
    return names[:8]


def parse_request(text: str) -> tuple[str, list[str]] | None:
    """A spoken tracking request: ("stop", []) or ("track", [names]). None
    when `text` is not about tracking, or names nothing to track."""
    s = " ".join((text or "").strip().strip(".!?").split())
    if not s:
        return None
    if STOP_RE.search(s):
        return ("stop", [])
    m = TRACK_RE.match(s) or VERB_RE.search(s)
    if not m:
        return None
    names = names_in(m.group(1))
    if not names:
        # "track it": what it is was said before the verb.
        before = ANTECEDENT_RE.search(s[: m.start(1)])
        if before:
            names = names_in(re.sub(r"\s+and\s*$", "", CLAUSE_END_RE.sub("", before.group(1))))
    return ("track", names) if names else None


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


# ------------------------------------------------------------------ asking the model

VITTRACK_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/object_tracking_vittrack/object_tracking_vittrack_2023sep.onnx"
)
FREEFALL_CONFIG = PROJECT_DIR / "config" / "config.toml"
LOCATE_PROMPT = (
    "This is a screenshot, {w}x{h} pixels. Find each of these things in it: {names}. "
    "Look inside video and camera pictures on the screen too. Answer with JSON only, no other text: "
    '[{{"name": "<one of the names, as given>", "x": <left>, "y": <top>, "w": <width>, "h": <height>}}] '
    "in pixels of this image, each box tight around the whole thing itself. Leave out a thing that is not "
    "clearly visible; answer [] when none is. Orange frames with a name tag are drawn by a tracking tool: "
    "they are not the thing, and may be in the wrong place."
)


def model_endpoint(path: Path = FREEFALL_CONFIG) -> tuple[str, str, str] | None:
    """(url, model, key) of Sankalpa's model, when it is an OpenAI-compatible one."""
    try:
        cfg = tomllib.loads(path.read_text(encoding="utf-8"))
        kind, _, model = str(cfg.get("provider", "")).partition(":")
        base = cfg.get("base_urls", {}).get(kind)
        key = os.environ.get(cfg.get("keys", {}).get(kind, ""), "")
        if kind != "openai-compatible" or not (model and base and key):
            return None
        return base.rstrip("/") + "/chat/completions", model, key
    except Exception:
        return None


def parse_boxes(reply: str, names: list[str], width: int, height: int) -> list[tuple[str, Box]]:
    """The model's answer as boxes inside the image; anything else is dropped."""
    m = re.search(r"\[.*\]", reply or "", re.DOTALL)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except ValueError:
        return []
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
        x, y = max(0.0, x), max(0.0, y)
        w, h = min(w, width - x), min(h, height - y)
        if w >= 3 and h >= 3:
            out.append((name, (x, y, w, h)))
    return out


def ask_model(jpeg: bytes, width: int, height: int, names: list[str], timeout: float = 20.0) -> list[tuple[str, Box]]:
    import base64
    import urllib.request

    endpoint = model_endpoint()
    if endpoint is None:
        raise RuntimeError("no OpenAI-compatible model with a key in config/config.toml")
    url, model, key = endpoint
    body = {
        "model": model,
        "max_tokens": 1024,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": LOCATE_PROMPT.format(w=width, h=height, names=", ".join(names))},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()},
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
    return parse_boxes(reply, names, width, height)


# ------------------------------------------------------------------ the daemon


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def visible_windows(screen: Box) -> list[Box]:
    """The windows on the workspace in view, largest first: searching one at
    a time shows the detector each at a higher resolution than the whole
    screen does."""
    if plat.IS_WINDOWS:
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
    if plat.IS_WINDOWS:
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
                    overlay_command(), stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )
            try:
                self.overlay.stdin.write(message)
                self.overlay.stdin.flush()
                return
            except (BrokenPipeError, OSError):
                self.overlay = None

    def grab(self, region: Box):
        return grab_screen(region)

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

    # -- the model finds it, a visual tracker follows it

    def grab_jpeg(self, region: Box, scale: float = 1.0) -> tuple[bytes, int, int]:
        x, y, w, h = (int(round(v)) for v in region)
        if plat.IS_WINDOWS:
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
            import urllib.request

            urllib.request.urlretrieve(VITTRACK_URL, net)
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

    def run(self) -> None:
        self.load()
        tracks: list[tuple[str, Box]] = []
        misses = turn = 0
        noted = 0.0
        windows: list[Box] = []
        generation = -1
        searching_since = asked = 0.0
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
                searching_since, asked = time.monotonic(), 0.0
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
                searching_since = time.monotonic()
                self.show(tracks)
            else:
                misses += 1
                if misses == 4:
                    tracks = []
                    self.show([])
            self.found = len(found)
            dt = time.perf_counter() - t0
            self.fps = 0.8 * self.fps + 0.2 * (1.0 / dt) if self.fps else 1.0 / dt
            now = time.monotonic()
            if (
                not tracks
                and self.settings.ask_model
                and now - searching_since > self.settings.ask_after_s
                and now - asked > self.settings.recheck_s
            ):
                # The detector does not know this thing: ask Sankalpa's model.
                try:
                    t1 = time.perf_counter()
                    seeds = self.locate(screen, list(self.names))
                    log(f"the model answered in {time.perf_counter() - t1:.1f}s: {[(n, [round(v) for v in b]) for n, b in seeds]}")
                    if seeds and generation == self.generation:
                        self.follow_visual(generation, screen, seeds)
                        searching_since = time.monotonic()
                except Exception as exc:
                    log(f"asking the model failed: {type(exc).__name__}: {exc}")
                asked = time.monotonic()
            if time.monotonic() - noted > 2.0:
                noted = time.monotonic()
                where = "following" if following else "searching"
                boxes = [(label, [round(v) for v in b]) for label, b in found]
                log(f"{where} {self.fps:.1f}/s region={[round(v) for v in region]} found={boxes} conf={self.last_conf}")


def serve() -> int:
    settings = load_settings()
    try:
        client_socket().close()
        print("the tracker daemon is already running", file=sys.stderr)
        return 0
    except OSError:
        pass
    path = None if plat.IS_WINDOWS else socket_path()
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
    server.listen(4)
    log(f"listening on {path or f'127.0.0.1:{WINDOWS_PORT}'}")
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
        if path is not None:
            path.unlink(missing_ok=True)
        if tracker.overlay is not None:
            tracker.overlay.terminate()
    return 0


# ------------------------------------------------------------------ the client


def request(message: dict, timeout: float = 200.0) -> dict | None:
    try:
        s = client_socket()
    except OSError:
        return None
    try:
        s.settimeout(timeout)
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
            **plat.detached(),
        )
    for _ in range(300 if plat.IS_WINDOWS else 100):
        if request({"cmd": "warm"}, timeout=2) is not None:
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
