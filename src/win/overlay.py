"""Sankalpa's drawing overlay on Windows: the same JSON lines on standard
input as bin/sankalpa-overlay (rect, circle, arrow, point, clear, tracks),
drawn on a full-screen window that lets every click through.

The window is also left out of screen captures (WDA_EXCLUDEFROMCAPTURE,
Windows 10 2004 and later), so the tracker never sees its own boxes.
"""

from __future__ import annotations

import ctypes
import json
import math
import queue
import sys
import threading
import time
import tkinter as tk
import tomllib
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = PROJECT_DIR / "config" / "listener.toml"
KEY = "#010203"  # the colour Windows makes transparent
INK = "#ff730d"
TRACKS_STALE_S = 2.0


def duration() -> float:
    try:
        data = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        return max(2.0, float(data.get("overlay_duration_s", 12.0)))
    except Exception:
        return 12.0


def number(d: dict, key: str) -> float:
    v = d.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"{key} is not a number")
    return float(v)


def parse_drawing(line: str) -> dict | None:
    """One drawing from a JSON line; None for anything that is not one."""
    try:
        d = json.loads(line)
        if not isinstance(d, dict):
            return None
        shape = d.get("shape")
        if shape == "clear":
            return {"shape": "clear"}
        if shape == "tracks":
            boxes = []
            for b in d.get("boxes") or []:
                label = b.get("label")
                boxes.append({**{k: number(b, k) for k in "xywh"}, "label": label[:40] if isinstance(label, str) else ""})
            return {"shape": "tracks", "boxes": boxes[:16]}
        keys = {"rect": "xywh", "circle": "xyr", "arrow": ("x1", "y1", "x2", "y2"), "point": "xy"}.get(shape)
        if keys is None:
            return None
        out = {"shape": shape, **{k: number(d, k) for k in keys}}
        if shape == "point":
            label = d.get("label")
            out["label"] = label.strip()[:80] if isinstance(label, str) else ""
        return out
    except (ValueError, TypeError, AttributeError):
        return None


class Overlay:
    def __init__(self) -> None:
        try:  # coordinates are physical pixels, as the capture's are
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-transparentcolor", KEY)
        user32 = ctypes.windll.user32
        # The whole virtual desktop (every monitor).
        self.ox, self.oy = user32.GetSystemMetrics(76), user32.GetSystemMetrics(77)
        w, h = user32.GetSystemMetrics(78), user32.GetSystemMetrics(79)
        self.root.geometry(f"{w}x{h}+{self.ox}+{self.oy}")
        self.canvas = tk.Canvas(self.root, bg=KEY, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.root.update_idletasks()
        hwnd = user32.GetParent(self.root.winfo_id()) or self.root.winfo_id()
        GWL_EXSTYLE = -20
        WS_EX_LAYERED, WS_EX_TRANSPARENT, WS_EX_TOOLWINDOW, WS_EX_NOACTIVATE = 0x80000, 0x20, 0x80, 0x08000000
        style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        user32.SetWindowLongW(
            hwnd, GWL_EXSTYLE, style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
        )
        try:
            user32.SetWindowDisplayAffinity(hwnd, 0x11)  # WDA_EXCLUDEFROMCAPTURE
        except Exception:
            pass
        self.ttl = duration()
        self.shapes: list[tuple[float, dict]] = []
        self.tracks: list[dict] = []
        self.tracks_at = 0.0
        self.lines: queue.Queue[str | None] = queue.Queue()
        self.input_open = True
        self.dirty = True
        threading.Thread(target=self.read, daemon=True).start()
        self.root.after(30, self.tick)

    def read(self) -> None:
        for line in sys.stdin:
            self.lines.put(line)
        self.lines.put(None)

    def tick(self) -> None:
        now = time.monotonic()
        while True:
            try:
                line = self.lines.get_nowait()
            except queue.Empty:
                break
            if line is None:
                self.input_open = False
                continue
            d = parse_drawing(line)
            if d is None:
                continue
            self.dirty = True
            if d["shape"] == "tracks":
                self.tracks, self.tracks_at = d["boxes"], now
            elif d["shape"] == "clear":
                self.shapes.clear()
            else:
                self.shapes.append((now, d))
        kept = [(t, d) for t, d in self.shapes if now - t < self.ttl]
        if len(kept) != len(self.shapes):
            self.shapes, self.dirty = kept, True
        if self.tracks and now - self.tracks_at > TRACKS_STALE_S:
            self.tracks, self.dirty = [], True
        if self.dirty:
            self.draw()
            self.dirty = False
        if not self.shapes and not self.tracks and not self.input_open:
            self.root.destroy()
            return
        self.root.after(30, self.tick)

    def draw(self) -> None:
        c = self.canvas
        c.delete("all")
        ox, oy = self.ox, self.oy
        for _, d in self.shapes:
            shape = d["shape"]
            if shape == "rect":
                x, y = d["x"] - ox, d["y"] - oy
                c.create_rectangle(x, y, x + d["w"], y + d["h"], outline=INK, width=4)
            elif shape == "circle":
                x, y, r = d["x"] - ox, d["y"] - oy, max(4.0, d["r"])
                c.create_oval(x - r, y - r, x + r, y + r, outline=INK, width=4)
            elif shape == "arrow":
                c.create_line(
                    d["x1"] - ox, d["y1"] - oy, d["x2"] - ox, d["y2"] - oy, fill=INK, width=5, arrow="last", arrowshape=(22, 26, 9)
                )
            elif shape == "point":
                x, y = d["x"] - ox, d["y"] - oy
                c.create_oval(x - 9, y - 9, x + 9, y + 9, outline=INK, width=4)
                c.create_oval(x - 3, y - 3, x + 3, y + 3, fill=INK, outline=INK)
                if d.get("label"):
                    self.tag(x + 22, y - 14, d["label"], 13)
        for b in self.tracks:
            x, y = b["x"] - ox, b["y"] - oy
            c.create_rectangle(x, y, x + b["w"], y + b["h"], outline=INK, width=3)
            if b["label"]:
                # Above the box, never over the thing itself.
                self.tag(x, y - 28 if y - 28 >= 0 else y + b["h"] + 6, b["label"], 11)

    def tag(self, x: float, y: float, text: str, size: int) -> None:
        item = self.canvas.create_text(x + 6, y + 3, text=text, anchor="nw", fill="#0d0d0d", font=("Segoe UI", size, "bold"))
        x1, y1, x2, y2 = self.canvas.bbox(item)
        box = self.canvas.create_rectangle(x1 - 6, y1 - 3, x2 + 6, y2 + 3, fill=INK, outline=INK)
        self.canvas.tag_lower(box, item)


def main() -> int:
    if sys.platform != "win32":
        print("this overlay is for Windows; on Linux use bin/sankalpa-overlay", file=sys.stderr)
        return 2
    Overlay().root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
