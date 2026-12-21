"""Webcam capture wrapper built on OpenCV."""

from __future__ import annotations

from pathlib import Path
import platform
import time
from typing import Any, Optional, Tuple

try:
    import numpy as np
except ImportError as exc:
    np = None  # type: ignore[assignment]
    _NUMPY_IMPORT_ERROR: Optional[Exception] = exc
else:
    _NUMPY_IMPORT_ERROR = None

try:
    import cv2
except ImportError as exc:  # pragma: no cover - surfaced cleanly at runtime
    cv2 = None  # type: ignore[assignment]
    _CV2_IMPORT_ERROR: Optional[Exception] = exc
else:
    _CV2_IMPORT_ERROR = None


class CameraError(RuntimeError):
    """Raised when the webcam or video file cannot be opened, permitted, or read."""


def pick_video_file(initial_dir: Optional[Path | str] = None) -> Optional[Path]:
    """Open a native OS file dialog so the user can choose a video file."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception as exc:
        raise CameraError(f"Video file dialog is unavailable ({exc}); pass --video PATH instead.") from exc

    root = None
    try:
        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        selected = filedialog.askopenfilename(
            parent=root,
            title="Select Video File for Object Detection",
            initialdir=str(initial_dir) if initial_dir else None,
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.webm *.m4v"),
                ("All files", "*.*"),
            ],
        )
    except Exception as exc:
        raise CameraError(f"Could not open video file dialog: {exc}") from exc
    finally:
        if root is not None:
            try:
                root.destroy()
            except Exception:
                pass

    return Path(selected) if selected else None


class WebcamStream:
    """Manages an OpenCV webcam or video-file stream with safe startup and cleanup."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        video_path: Optional[Path | str] = None,
        loop_video: bool = True,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self.video_path: Optional[Path] = Path(video_path) if video_path is not None else None
        self.loop_video = bool(loop_video)
        self.actual_width = width
        self.actual_height = height
        self.source_fps: float = float(fps)
        self.ended: bool = False
        self.looped_this_read: bool = False
        self._capture = None
        self._prefetched_frame: Optional[Any] = None

    @property
    def is_video_file(self) -> bool:
        return self.video_path is not None

    @property
    def is_open(self) -> bool:
        return self._capture is not None and bool(self._capture.isOpened())

    def _open_video_file(self) -> None:
        assert cv2 is not None and self.video_path is not None
        if not self.video_path.is_file():
            raise CameraError(f"Video file not found: {self.video_path}")

        cap = cv2.VideoCapture(str(self.video_path))
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            raise CameraError(f"Unable to open video file: {self.video_path}")

        ok, first_frame = cap.read()
        if not ok or first_frame is None or first_frame.size == 0:
            cap.release()
            raise CameraError(f"Video file contains no readable frames: {self.video_path}")

        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.source_fps = raw_fps if 1.0 <= raw_fps <= 240.0 else float(self.fps)
        self.actual_height, self.actual_width = int(first_frame.shape[0]), int(first_frame.shape[1])
        self._prefetched_frame = first_frame
        self.ended = False
        self.looped_this_read = False
        self._capture = cap

    def open(self) -> None:
        """Open the webcam or video file and configure capture resolution and frame rate."""
        if np is None:
            raise CameraError(
                "NumPy is not installed. Run 'pip install -r requirements.txt'. "
                f"Original error: {_NUMPY_IMPORT_ERROR}"
            )
        if cv2 is None:
            raise CameraError(
                "OpenCV (opencv-python) is not installed. "
                f"Original error: {_CV2_IMPORT_ERROR}"
            )

        if self.is_open:
            return

        if self.is_video_file:
            self._open_video_file()
            return

        # On Windows, prefer Media Foundation (CAP_MSMF) first because it typically delivers
        # full 15-30 FPS HD streams with better auto-exposure, falling back to CAP_DSHOW
        # if MSMF fails to deliver frames cleanly on this driver.
        backends = (
            [cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY]
            if platform.system() == "Windows"
            else [cv2.CAP_ANY]
        )

        cap = None
        last_shape: Tuple[int, int] = (self.height, self.width)
        for backend in backends:
            candidate = cv2.VideoCapture(self.camera_index, backend)
            if candidate is not None and candidate.isOpened():
                # Configure resolution before initial read so capture does not stay locked
                # on 640x480 defaults. Do not force MJPG after width/height on DSHOW, as
                # some Windows camera drivers emit all-zero black frames in that mode.
                candidate.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
                candidate.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
                candidate.set(cv2.CAP_PROP_FPS, float(self.fps))
                candidate.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                ok = False
                test_frame = None
                for _ in range(10):
                    ok, frame_candidate = candidate.read()
                    if (
                        ok
                        and frame_candidate is not None
                        and frame_candidate.size > 0
                        and int(frame_candidate.max()) > 0
                    ):
                        test_frame = frame_candidate
                        break
                    ok = False
                    time.sleep(0.05)

                if ok and test_frame is not None and test_frame.size > 0:
                    cap = candidate
                    last_shape = test_frame.shape[:2]
                    break
            if candidate is not None:
                candidate.release()

        if cap is None:
            raise CameraError(
                f"Unable to access webcam at index {self.camera_index}. "
                "Check that a camera is connected, not used by another application, "
                "and that camera permissions are enabled in OS Privacy Settings."
            )

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0) or int(last_shape[1])
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0) or int(last_shape[0])
        if actual_w > 0 and actual_h > 0:
            self.actual_width = actual_w
            self.actual_height = actual_h
        self.source_fps = float(self.fps)
        self._capture = cap

    def restart(self) -> None:
        """Rewind a video-file stream back to the first frame."""
        if not self.is_video_file or not self.is_open or self._capture is None or cv2 is None:
            return
        self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._prefetched_frame = None
        self.ended = False
        self.looped_this_read = False

    def read_frame(self) -> Tuple[bool, Optional[Any]]:
        """Read one BGR frame from the webcam or video file."""
        self.looped_this_read = False
        if not self.is_open or self._capture is None:
            return False, None

        if self.is_video_file:
            if self._prefetched_frame is not None:
                frame = self._prefetched_frame
                self._prefetched_frame = None
                return True, frame

            ok, frame = self._capture.read()
            if not ok or frame is None or frame.size == 0:
                if self.loop_video and cv2 is not None:
                    self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = self._capture.read()
                    if ok and frame is not None and frame.size > 0:
                        self.looped_this_read = True
                        return True, frame
                self.ended = True
                return False, None
            return True, frame

        ok, frame = self._capture.read()
        if not ok or frame is None or frame.size == 0:
            return False, None
        return True, frame

    def release(self) -> None:
        """Release the capture handle safely."""
        self._prefetched_frame = None
        if self._capture is not None:
            try:
                self._capture.release()
            finally:
                self._capture = None

    def __enter__(self) -> "WebcamStream":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
