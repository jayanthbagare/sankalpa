"""Hand landmark detection built on MediaPipe Hands.

Supports both the classic `mp.solutions.hands` API (Python 3.11 / mediapipe <= 0.10.21)
and the newer `mediapipe.tasks.python.vision.HandLandmarker` API (Python 3.12+/3.13+).
If MediaPipe fails to initialize or drops frames, the application can continue
detecting objects while clearly reporting that hand status is unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Any, List, Optional, Sequence, Tuple
import urllib.request

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]

try:
    import mediapipe as mp
except ImportError as exc:  # pragma: no cover - handled cleanly at runtime
    mp = None  # type: ignore[assignment]
    _MEDIAPIPE_IMPORT_ERROR: Optional[Exception] = exc
else:
    _MEDIAPIPE_IMPORT_ERROR = None


# Standard 21-landmark hand skeleton connections for drawing.
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17),                               # Palm base
)

# Fingertip landmark indices in MediaPipe's 21-point hand model.
FINGERTIP_INDICES: Tuple[int, ...] = (4, 8, 12, 16, 20)
PALM_ANCHOR_INDICES: Tuple[int, ...] = (0, 5, 9, 13, 17)


class HandDetectorError(RuntimeError):
    """Raised when MediaPipe Hands cannot be initialized."""


@dataclass(frozen=True)
class HandDetection:
    """Detected hand with 21 pixel-space landmarks and metadata."""

    landmarks: Tuple[Tuple[int, int], ...]
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    handedness: str = "Unknown"
    confidence: float = 1.0
    partially_obscured: bool = False

    @property
    def fingertips(self) -> List[Tuple[int, int]]:
        return [self.landmarks[i] for i in FINGERTIP_INDICES if i < len(self.landmarks)]

    @property
    def palm_center(self) -> Tuple[float, float]:
        pts = [self.landmarks[i] for i in PALM_ANCHOR_INDICES if i < len(self.landmarks)]
        if not pts:
            x1, y1, x2, y2 = self.bbox
            return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        return (
            sum(p[0] for p in pts) / len(pts),
            sum(p[1] for p in pts) / len(pts),
        )


def landmarks_to_pixels(
    normalized_landmarks: Sequence,
    frame_width: int,
    frame_height: int,
) -> Tuple[Tuple[int, int], ...]:
    """Convert MediaPipe normalized [0, 1] landmarks to clamped pixel coordinates."""
    points: List[Tuple[int, int]] = []
    for lm in normalized_landmarks:
        px = int(round(float(lm.x) * frame_width))
        py = int(round(float(lm.y) * frame_height))
        px = max(0, min(frame_width - 1, px))
        py = max(0, min(frame_height - 1, py))
        points.append((px, py))
    return tuple(points)


def compute_hand_bbox(
    points: Sequence[Tuple[int, int]],
    padding_px: int = 8,
    frame_width: Optional[int] = None,
    frame_height: Optional[int] = None,
) -> Tuple[int, int, int, int]:
    """Compute an axis-aligned bounding box around a set of 2D hand landmarks."""
    if not points:
        return (0, 0, 0, 0)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x1 = min(xs) - padding_px
    y1 = min(ys) - padding_px
    x2 = max(xs) + padding_px
    y2 = max(ys) + padding_px
    if frame_width is not None:
        x1 = max(0, x1)
        x2 = min(frame_width - 1, x2)
    if frame_height is not None:
        y1 = max(0, y1)
        y2 = min(frame_height - 1, y2)
    return (x1, y1, x2, y2)


def is_hand_partially_obscured(
    points: Sequence[Tuple[int, int]],
    frame_width: int,
    frame_height: int,
    confidence: float,
    edge_margin_px: int = 8,
    min_certain_confidence: float = 0.65,
    edge_margin_ratio: Optional[float] = 0.012,
) -> bool:
    """Heuristically flag whether a detected hand appears clipped or low-confidence."""
    if len(points) < 21:
        return True
    if confidence < min_certain_confidence:
        return True

    margin = (
        max(2, int(round(min(frame_width, frame_height) * edge_margin_ratio)))
        if edge_margin_ratio is not None and edge_margin_ratio > 0
        else max(1, edge_margin_px)
    )
    border_hits = sum(
        1
        for x, y in points
        if x <= margin
        or y <= margin
        or x >= frame_width - 1 - margin
        or y >= frame_height - 1 - margin
    )
    # If several landmarks are pressed against the frame border, the hand is likely cut off.
    if border_hits >= 3:
        return True

    min_span = max(12, int(round(min(frame_width, frame_height) * 0.025)))
    bbox = compute_hand_bbox(points, padding_px=0)
    span_w = bbox[2] - bbox[0]
    span_h = bbox[3] - bbox[1]
    if span_w < min_span or span_h < min_span:
        return True
    return False


def draw_hand_landmarks(
    frame: Any,
    hands: Sequence[HandDetection],
    landmark_color: Tuple[int, int, int] = (255, 180, 0),
    connection_color: Tuple[int, int, int] = (255, 255, 255),
    copy: bool = True,
) -> Any:
    """Render detected hand skeletons and handedness badges onto a BGR frame."""
    if cv2 is None:
        raise RuntimeError("OpenCV is required to draw hand landmarks.")

    output = frame.copy() if copy else frame
    for hand in hands:
        pts = hand.landmarks
        for start_idx, end_idx in HAND_CONNECTIONS:
            if start_idx < len(pts) and end_idx < len(pts):
                cv2.line(output, pts[start_idx], pts[end_idx], connection_color, 1, cv2.LINE_AA)

        for idx, (x, y) in enumerate(pts):
            radius = 4 if idx in FINGERTIP_INDICES else 2
            color = (140, 225, 255) if hand.partially_obscured else landmark_color
            cv2.circle(output, (x, y), radius, color, -1, cv2.LINE_AA)

        hx1, hy1, _, _ = hand.bbox
        status = " (obscured)" if hand.partially_obscured else ""
        label = f"{hand.handedness} Hand {hand.confidence:.2f}{status}"
        cv2.putText(
            output,
            label,
            (hx1, max(20, hy1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 230, 155),
            1,
            cv2.LINE_AA,
        )
    return output


class HandDetector:
    """MediaPipe Hands wrapper with automatic legacy/Tasks API support."""

    def __init__(
        self,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        edge_margin_px: int = 8,
        task_model_path: Optional[Path] = None,
        task_model_url: Optional[str] = None,
        inference_max_width: int = 640,
        min_certain_confidence: float = 0.65,
        edge_margin_ratio: Optional[float] = 0.012,
        use_video_mode: bool = True,
    ) -> None:
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.edge_margin_px = edge_margin_px
        self.task_model_path = task_model_path
        self.task_model_url = task_model_url
        self.inference_max_width = inference_max_width
        self.min_certain_confidence = min_certain_confidence
        self.edge_margin_ratio = edge_margin_ratio
        self.use_video_mode = use_video_mode

        self._lock = threading.RLock()
        self._closed: bool = False
        self._backend_kind: Optional[str] = None
        self._tasks_running_mode: str = "IMAGE"
        self._last_timestamp_ms: int = 0
        self._detector = None
        self._load_attempted: bool = False
        self.available: bool = False
        self.error_message: str = ""

    def load(self, force_retry: bool = False) -> bool:
        """Initialize MediaPipe Hands without crashing if unavailable."""
        with self._lock:
            if self._closed and not force_retry:
                return False
            self._closed = False
            if self._detector is not None and self.available:
                return True
            if self._load_attempted and not force_retry:
                return False
            self._load_attempted = True

            if mp is None:
                self.available = False
                self.error_message = (
                    f"MediaPipe is not installed ({_MEDIAPIPE_IMPORT_ERROR}). "
                    "Install with: pip install mediapipe"
                )
                return False

            # Path 1: Classic solutions API (standard on Python 3.11 / mediapipe <= 0.10.21).
            solutions = getattr(mp, "solutions", None)
            if solutions is not None and hasattr(solutions, "hands"):
                try:
                    self._detector = solutions.hands.Hands(
                        static_image_mode=False,
                        max_num_hands=self.max_num_hands,
                        min_detection_confidence=self.min_detection_confidence,
                        min_tracking_confidence=self.min_tracking_confidence,
                    )
                    self._backend_kind = "solutions"
                    self.available = True
                    self.error_message = ""
                    return True
                except Exception as exc:
                    self.available = False
                    self.error_message = f"MediaPipe solutions.hands failed to initialize: {exc}"
                    return False

            # Path 2: MediaPipe Tasks API (HandLandmarker) for newer mediapipe builds.
            # Prefer RunningMode.VIDEO with monotonic timestamps; fall back to IMAGE if unsupported.
            try:
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision as mp_vision

                model_path = self._ensure_task_model()
                try_video = self.use_video_mode and hasattr(mp_vision.RunningMode, "VIDEO")
                modes_to_try = (
                    [("VIDEO", mp_vision.RunningMode.VIDEO), ("IMAGE", mp_vision.RunningMode.IMAGE)]
                    if try_video
                    else [("IMAGE", mp_vision.RunningMode.IMAGE)]
                )
                last_exc: Optional[Exception] = None
                for mode_name, running_mode in modes_to_try:
                    try:
                        base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
                        options = mp_vision.HandLandmarkerOptions(
                            base_options=base_options,
                            num_hands=self.max_num_hands,
                            min_hand_detection_confidence=self.min_detection_confidence,
                            min_hand_presence_confidence=self.min_detection_confidence,
                            min_tracking_confidence=self.min_tracking_confidence,
                            running_mode=running_mode,
                        )
                        self._detector = mp_vision.HandLandmarker.create_from_options(options)
                        self._backend_kind = "tasks"
                        self._tasks_running_mode = mode_name
                        self._last_timestamp_ms = 0
                        self.available = True
                        self.error_message = ""
                        return True
                    except Exception as mode_exc:
                        last_exc = mode_exc
                if last_exc is not None:
                    raise last_exc
                return False
            except Exception as exc:
                self.available = False
                self.error_message = f"MediaPipe HandLandmarker unavailable: {exc}"
                return False

    def _ensure_task_model(self) -> Path:
        """Locate or download the MediaPipe hand_landmarker.task bundle if needed."""
        if self.task_model_path is None:
            raise HandDetectorError("No task_model_path configured for MediaPipe Tasks API.")
        if self.task_model_path.is_file():
            return self.task_model_path
        if not self.task_model_url:
            raise HandDetectorError(
                f"MediaPipe task model not found at {self.task_model_path} and no download URL provided."
            )
        self.task_model_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            # Under another name until complete: half a download would be taken for the model ever after.
            partial = self.task_model_path.with_suffix(".part")
            urllib.request.urlretrieve(self.task_model_url, str(partial))
            partial.replace(self.task_model_path)
        except Exception as exc:
            raise HandDetectorError(
                f"Could not download hand_landmarker.task from {self.task_model_url}: {exc}"
            ) from exc
        return self.task_model_path

    def detect(self, frame: Any) -> Tuple[List[HandDetection], bool]:
        """Detect hands in a BGR frame.

        Returns (hands, hand_detector_ok). Never raises on transient runtime
        failures so object detection continues uninterrupted.
        """
        if frame is None or frame.size == 0 or cv2 is None:
            return [], self.available

        height, width = frame.shape[:2]
        infer_frame = frame
        if self.inference_max_width > 0 and width > self.inference_max_width:
            target_w = self.inference_max_width
            target_h = max(1, int(round(height * (target_w / float(width)))))
            infer_frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        rgb = cv2.cvtColor(infer_frame, cv2.COLOR_BGR2RGB)
        if np is not None:
            rgb = np.ascontiguousarray(rgb)

        with self._lock:
            if self._closed:
                return [], False
            if self._detector is None and not self.load():
                return [], False
            if self._detector is None or self._closed:
                return [], False

            try:
                if self._backend_kind == "solutions":
                    return self._detect_solutions(rgb, width, height), True
                if self._backend_kind == "tasks":
                    return self._detect_tasks(rgb, width, height), True
            except Exception as exc:
                # If VIDEO mode fails at runtime on a specific platform/frame stream,
                # gracefully degrade to IMAGE mode once before marking unavailable.
                if self._backend_kind == "tasks" and self._tasks_running_mode == "VIDEO":
                    try:
                        self.use_video_mode = False
                        self.close()
                        self._closed = False
                        self._load_attempted = False
                        if self.load():
                            return self._detect_tasks(rgb, width, height), True
                    except Exception:
                        pass
                self.available = False
                self.error_message = f"Hand detection error: {exc}"
                return [], False

            return [], False

    def _build_hand_detection(
        self,
        normalized_landmarks: Sequence,
        width: int,
        height: int,
        handedness: str,
        confidence: float,
    ) -> HandDetection:
        """Convert normalized landmarks from MediaPipe into original-frame HandDetection."""
        points = landmarks_to_pixels(normalized_landmarks, width, height)
        bbox = compute_hand_bbox(points, padding_px=8, frame_width=width, frame_height=height)
        obscured = is_hand_partially_obscured(
            points,
            width,
            height,
            confidence,
            edge_margin_px=self.edge_margin_px,
            min_certain_confidence=self.min_certain_confidence,
            edge_margin_ratio=self.edge_margin_ratio,
        )
        return HandDetection(
            landmarks=points,
            bbox=bbox,
            handedness=handedness,
            confidence=confidence,
            partially_obscured=obscured,
        )

    def _detect_solutions(self, rgb: Any, width: int, height: int) -> List[HandDetection]:
        assert self._detector is not None
        results = self._detector.process(rgb)
        multi_lms = getattr(results, "multi_hand_landmarks", None)
        if not multi_lms:
            return []

        multi_handedness = getattr(results, "multi_handedness", None) or []
        hands: List[HandDetection] = []
        for idx, hand_lms in enumerate(multi_lms):
            handedness = "Unknown"
            conf = 1.0
            if idx < len(multi_handedness) and multi_handedness[idx].classification:
                cls_info = multi_handedness[idx].classification[0]
                handedness = str(getattr(cls_info, "label", "Unknown"))
                conf = float(getattr(cls_info, "score", 1.0))

            hands.append(self._build_hand_detection(hand_lms.landmark, width, height, handedness, conf))
        return hands

    def _detect_tasks(self, rgb: Any, width: int, height: int) -> List[HandDetection]:
        assert self._detector is not None
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self._tasks_running_mode == "VIDEO":
            now_ms = time.monotonic_ns() // 1_000_000
            timestamp_ms = max(self._last_timestamp_ms + 1, now_ms)
            self._last_timestamp_ms = timestamp_ms
            result = self._detector.detect_for_video(mp_image, timestamp_ms)
        else:
            result = self._detector.detect(mp_image)
        if not result.hand_landmarks:
            return []

        hands: List[HandDetection] = []
        for idx, hand_lms in enumerate(result.hand_landmarks):
            handedness = "Unknown"
            conf = 1.0
            if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                cat = result.handedness[idx][0]
                handedness = str(getattr(cat, "category_name", "Unknown") or "Unknown")
                conf = float(getattr(cat, "score", 1.0))

            hands.append(self._build_hand_detection(hand_lms, width, height, handedness, conf))
        return hands

    def close(self) -> None:
        """Release MediaPipe detector resources safely across threads."""
        with self._lock:
            self._closed = True
            if self._detector is not None:
                close_fn = getattr(self._detector, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
                self._detector = None
            self.available = False
