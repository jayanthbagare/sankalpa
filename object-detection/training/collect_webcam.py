"""Interactive webcam image collector and lightweight bounding-box labeler.

Lets users capture frames from their actual webcam and save YOLO-format labels
into `datasets/webcam_custom/` (including empty background negatives and
horizontal / finger-gripped pen poses) to adapt fine-tuning to real room lighting.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
import time
from typing import List, Optional, Sequence, Tuple

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import AppConfig, BASE_DIR  # noqa: E402
from src.camera import WebcamStream  # noqa: E402
from training.prepare_datasets import DATASET_PRESETS  # noqa: E402


POSE_PROMPTS: Tuple[str, ...] = (
    "1) Hold tool HORIZONTALLY near camera",
    "2) Hold tool VERTICALLY near camera",
    "3) Hold tool DIAGONALLY / tilted",
    "4) Place tool FARTHER BACK on desk",
    "5) Partially COVER shaft with fingers",
    "6) Empty hand or blank room -> press [B]",
)


class _BoxAnnotator:
    """Minimal mouse-driven bounding box labeler for a single OpenCV window."""

    def __init__(
        self,
        frame,
        class_names: Sequence[str],
        prev_boxes: Optional[Sequence[Tuple[int, int, int, int, int]]] = None,
    ) -> None:
        self.base = frame
        self.class_names = list(class_names)
        self.h, self.w = frame.shape[:2]
        self.active_cls: int = 0
        self.boxes: List[Tuple[int, int, int, int, int]] = []  # (cls_id, x1, y1, x2, y2)
        self._prev_boxes = list(prev_boxes) if prev_boxes else []
        self._dragging = False
        self._start_pt = (0, 0)
        self._cur_pt = (0, 0)

    def mouse_cb(self, event: int, x: int, y: int, _flags: int, _param) -> None:
        assert cv2 is not None
        cx = max(0, min(self.w - 1, x))
        cy = max(0, min(self.h - 1, y))
        if event == cv2.EVENT_LBUTTONDOWN:
            self._dragging = True
            self._start_pt = (cx, cy)
            self._cur_pt = (cx, cy)
        elif event == cv2.EVENT_MOUSEMOVE and self._dragging:
            self._cur_pt = (cx, cy)
        elif event == cv2.EVENT_LBUTTONUP and self._dragging:
            self._dragging = False
            x1 = min(self._start_pt[0], cx)
            y1 = min(self._start_pt[1], cy)
            x2 = max(self._start_pt[0], cx)
            y2 = max(self._start_pt[1], cy)
            if (x2 - x1) >= 6 and (y2 - y1) >= 6:
                self.boxes.append((self.active_cls, x1, y1, x2, y2))

    def render(self):
        assert cv2 is not None
        canvas = self.base.copy()
        for cls_id, x1, y1, x2, y2 in self.boxes:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 230, 0), 2)
            label = self.class_names[cls_id] if 0 <= cls_id < len(self.class_names) else str(cls_id)
            cv2.putText(
                canvas,
                label,
                (x1, max(22, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
        if self._dragging:
            cv2.rectangle(canvas, self._start_pt, self._cur_pt, (0, 200, 255), 2)

        cv2.rectangle(canvas, (0, 0), (self.w, 68), (20, 20, 24), -1)
        cls_name = self.class_names[self.active_cls]
        class_bar = "  ".join(f"[{i}] {name}" for i, name in enumerate(self.class_names[:4]))
        cv2.putText(
            canvas,
            f"Active [{self.active_cls}] {cls_name}  |  Boxes: {len(self.boxes)}  |  {class_bar}",
            (14, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 160),
            2,
        )
        reuse_hint = " | [R] Reuse Last Box" if self._prev_boxes else ""
        cv2.putText(
            canvas,
            f"Drag box | [0-{len(self.class_names) - 1} / N / P] Class{reuse_hint} | [Z] Undo | [X] Clear | [Enter/S] Save | [Esc] Skip",
            (14, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (220, 220, 220),
            1,
        )
        return canvas

    def to_yolo_lines(self) -> List[str]:
        lines: List[str] = []
        for cls_id, x1, y1, x2, y2 in self.boxes:
            cx = ((x1 + x2) / 2.0) / self.w
            cy = ((y1 + y2) / 2.0) / self.h
            bw = (x2 - x1) / float(self.w)
            bh = (y2 - y1) / float(self.h)
            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        return lines


def _annotate_frame(
    frame,
    win_name: str,
    class_names: Sequence[str],
    prev_boxes: Optional[Sequence[Tuple[int, int, int, int, int]]] = None,
) -> Tuple[Optional[List[str]], Optional[List[Tuple[int, int, int, int, int]]]]:
    assert cv2 is not None
    editor = _BoxAnnotator(frame, class_names=class_names, prev_boxes=prev_boxes)
    cv2.setMouseCallback(win_name, editor.mouse_cb)
    try:
        while True:
            cv2.imshow(win_name, editor.render())
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 10, ord("s"), ord("S")):
                return editor.to_yolo_lines(), list(editor.boxes)
            if key in (27, ord("q"), ord("Q")):
                return None, None
            if key in (ord("n"), ord("N")):
                editor.active_cls = (editor.active_cls + 1) % len(class_names)
            elif key in (ord("p"), ord("P")):
                editor.active_cls = (editor.active_cls - 1) % len(class_names)
            elif key in (ord("r"), ord("R")) and editor._prev_boxes and not editor.boxes:
                editor.boxes = list(editor._prev_boxes)
            elif ord("0") <= key <= ord("9"):
                idx = key - ord("0")
                if idx < len(class_names):
                    editor.active_cls = idx
            elif key in (ord("z"), ord("Z")) and editor.boxes:
                editor.boxes.pop()
            elif key in (ord("x"), ord("X")):
                editor.boxes.clear()
    finally:
        cv2.setMouseCallback(win_name, lambda *args: None)


def collect_from_webcam(
    output_dir: Path,
    preset: str = "writing_tools",
    camera_index: int = 0,
    width: int = 1280,
    height: int = 720,
    quick_burst: int = 0,
    timer_seconds: float = 2.5,
) -> int:
    """Open webcam capture UI or grab frames cleanly into `datasets/webcam_custom/`."""
    if cv2 is None:
        print("[ERROR] OpenCV is required for webcam collection.")
        return 1
    if preset not in DATASET_PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from {sorted(DATASET_PRESETS)}.")
    class_names = DATASET_PRESETS[preset]

    img_dir = output_dir / "images"
    lbl_dir = output_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "classes.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")

    cam = WebcamStream(camera_index=camera_index, width=width, height=height, fps=30)
    cam.open()
    print(f"[INFO] Webcam ready at {cam.actual_width}x{cam.actual_height} (preset={preset}: {list(class_names)}).")

    saved = 0
    if quick_burst > 0:
        try:
            for idx in range(quick_burst):
                ok, frame = cam.read_frame()
                if ok and frame is not None:
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                    cv2.imwrite(str(img_dir / f"cam_{stamp}_{idx:02d}.jpg"), frame)
                    (lbl_dir / f"cam_{stamp}_{idx:02d}.txt").write_text("", encoding="utf-8")
                    saved += 1
                time.sleep(0.12)
        finally:
            cam.release()
        print(f"[DONE] Saved {saved} background burst frames to {output_dir}")
        return 0

    win_name = "Webcam Dataset Collector (Space: Snap | T: Timer | B: Background | Q: Quit)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(win_name, cam.actual_width, cam.actual_height)
    timer_deadline: Optional[float] = None
    last_boxes: List[Tuple[int, int, int, int, int]] = []

    try:
        while True:
            ok, frame = cam.read_frame()
            if not ok or frame is None:
                if (cv2.waitKey(10) & 0xFF) in (ord("q"), ord("Q")):
                    break
                continue

            now = time.monotonic()
            if timer_deadline is not None and now >= timer_deadline:
                timer_deadline = None
                lines, new_boxes = _annotate_frame(frame, win_name, class_names=class_names, prev_boxes=last_boxes)
                if lines is not None:
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                    cv2.imwrite(str(img_dir / f"cam_{stamp}.jpg"), frame)
                    (lbl_dir / f"cam_{stamp}.txt").write_text("\n".join(lines), encoding="utf-8")
                    saved += 1
                    if new_boxes:
                        last_boxes = new_boxes
                    print(f"[SAVED] Labeled sample #{saved} ({len(lines)} boxes)")
                continue

            preview = frame.copy()
            cv2.rectangle(preview, (0, 0), (preview.shape[1], 72), (20, 20, 24), -1)
            pose_hint = POSE_PROMPTS[saved % len(POSE_PROMPTS)]
            countdown_str = f"  |  SNAP IN {max(0.1, timer_deadline - now):.1f}s!" if timer_deadline is not None else ""
            cv2.putText(
                preview,
                f"Saved: {saved}  |  [Space] Snap  [T] {timer_seconds:.1f}s Timer  [B] Empty BG  [Q] Quit{countdown_str}",
                (14, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (0, 255, 160) if timer_deadline is None else (0, 215, 255),
                2,
            )
            cv2.putText(
                preview,
                f"Suggested pose: {pose_hint}  (Classes: {', '.join(f'{i}:{c}' for i, c in enumerate(class_names[:4]))})",
                (14, 54),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (220, 230, 240),
                1,
            )
            cv2.imshow(win_name, preview)
            key = cv2.waitKey(15) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("t"), ord("T")) and timer_deadline is None:
                timer_deadline = time.monotonic() + max(0.5, timer_seconds)
            elif key in (ord("b"), ord("B")):
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                cv2.imwrite(str(img_dir / f"bg_{stamp}.jpg"), frame)
                (lbl_dir / f"bg_{stamp}.txt").write_text("", encoding="utf-8")
                saved += 1
                print(f"[SAVED] Negative background sample #{saved}")
            elif key == ord(" "):
                timer_deadline = None
                lines, new_boxes = _annotate_frame(frame, win_name, class_names=class_names, prev_boxes=last_boxes)
                if lines is not None:
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                    cv2.imwrite(str(img_dir / f"cam_{stamp}.jpg"), frame)
                    (lbl_dir / f"cam_{stamp}.txt").write_text("\n".join(lines), encoding="utf-8")
                    saved += 1
                    if new_boxes:
                        last_boxes = new_boxes
                    print(f"[SAVED] Labeled sample #{saved} ({len(lines)} boxes)")

            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()

    print(f"[DONE] Collected {saved} frames in {output_dir}")
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    defaults = AppConfig()
    parser = argparse.ArgumentParser(description="Capture & label webcam frames for YOLO training.")
    parser.add_argument("--preset", type=str, choices=sorted(DATASET_PRESETS), default="writing_tools")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "datasets" / "webcam_custom")
    parser.add_argument("--camera", type=int, default=defaults.camera_index)
    parser.add_argument("--width", type=int, default=defaults.frame_width)
    parser.add_argument("--height", type=int, default=defaults.frame_height)
    parser.add_argument("--timer", type=float, default=2.5, help="Countdown seconds for [T] self-timer capture.")
    parser.add_argument("--burst-background", type=int, default=0, help="Non-interactive capture of N background frames.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    return collect_from_webcam(
        output_dir=args.output_dir,
        preset=args.preset,
        camera_index=args.camera,
        width=args.width,
        height=args.height,
        quick_burst=args.burst_background,
        timer_seconds=args.timer,
    )


if __name__ == "__main__":
    raise SystemExit(main())
