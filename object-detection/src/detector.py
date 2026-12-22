"""Open-vocabulary object detection using Ultralytics YOLO-World."""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
from pathlib import Path
import threading
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple
import zlib

from config import (
    ASPECT_CAPPED_FLAT_CLASSES,
    BASE_DIR,
    DETECTION_LABEL_ALIASES,
    DUAL_WORLD_ENSEMBLE_CLASSES,
    FLAT_CLASS_MAX_ASPECT_RATIO,
    HIGH_CONFIDENCE_CLASSES,
    HIGH_CONFIDENCE_MIN_SCORE,
    MODELS_DIR,
    NORMAL_OBJECT_MIN_SCORE,
    OVERLAP_CONFLICT_GROUPS,
    SMALL_HANDHELD_CLASSES,
    STRICT_WORLD_CLASSES,
    STRICT_WORLD_MIN_SCORE,
    ensure_runtime_dirs,
)
from .device_utils import DeviceInfo, clear_device_cache, detect_compute_device

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]

try:
    from ultralytics import YOLO, YOLOWorld
    from ultralytics.utils import events as _ultralytics_events

    _ultralytics_events.enabled = False  # no usage reports about the camera workstation
except ImportError as exc:  # pragma: no cover - surfaced cleanly at runtime
    YOLO = None  # type: ignore[assignment]
    YOLOWorld = None  # type: ignore[assignment]
    _ULTRALYTICS_IMPORT_ERROR: Optional[Exception] = exc
else:
    _ULTRALYTICS_IMPORT_ERROR = None


class DetectorError(RuntimeError):
    """Raised when the YOLO-World model cannot be loaded or queried."""


@dataclass(frozen=True)
class Detection:
    """Single detected object in image pixel coordinates."""

    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    color: str = ""
    color_confidence: float = 0.0

    @property
    def display_name(self) -> str:
        """Human-friendly label prefixed with color when available."""
        return f"{self.color} {self.label}" if self.color else self.label

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def width(self) -> int:
        return max(0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> int:
        return max(0, self.bbox[3] - self.bbox[1])

    @property
    def area(self) -> int:
        return self.width * self.height


def normalize_class_list(classes: Sequence[str]) -> List[str]:
    """Return deduplicated, lowercased, non-empty class labels preserving order."""
    seen: set[str] = set()
    cleaned: List[str] = []
    for raw in classes:
        label = " ".join(str(raw).strip().lower().split())
        if label and label not in seen:
            seen.add(label)
            cleaned.append(label)
    return cleaned


def _same_conflict_group(
    label_a: str,
    label_b: str,
    conflict_groups: Sequence[FrozenSet[str]],
) -> bool:
    if label_a == label_b:
        return True
    return any(label_a in grp and label_b in grp for grp in conflict_groups)


def extract_detections(
    results: Sequence,
    class_names: Sequence[str],
    confidence_threshold: float = 0.25,
    label_aliases: Optional[Dict[str, str]] = None,
    same_label_nms_iou: float = 0.50,
    high_conf_classes: Optional[Sequence[str] | FrozenSet[str]] = None,
    high_conf_min_score: float = 0.28,
    small_classes: Optional[Sequence[str] | FrozenSet[str]] = None,
    normal_min_score: float = 0.18,
    conflict_groups: Sequence[FrozenSet[str]] = OVERLAP_CONFLICT_GROUPS,
    allowed_classes: Optional[FrozenSet[str]] = None,
    strict_classes: Optional[Sequence[str] | FrozenSet[str]] = None,
    strict_min_score: float = 0.50,
    aspect_capped_classes: Optional[FrozenSet[str]] = None,
    max_aspect_ratio: float = 2.8,
) -> List[Detection]:
    """Convert Ultralytics prediction output into structured Detection objects.

    Separated from the model instance so detection parsing can be unit-tested
    independently without downloading weights.
    """
    if not results:
        return []

    first = results[0]
    boxes = getattr(first, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    # Ultralytics exposes tensors or arrays via .xyxy, .conf, .cls.
    xyxy_raw = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.asarray(boxes.xyxy)
    conf_raw = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)
    cls_raw = boxes.cls.cpu().numpy() if hasattr(boxes.cls, "cpu") else np.asarray(boxes.cls)

    names_map = getattr(first, "names", None)
    detections: List[Detection] = []

    for coords, conf_val, cls_val in zip(xyxy_raw, conf_raw, cls_raw):
        conf = float(conf_val)
        if conf < confidence_threshold:
            continue
        cls_idx = int(cls_val)
        if isinstance(names_map, dict) and cls_idx in names_map:
            label = str(names_map[cls_idx]).lower()
        elif 0 <= cls_idx < len(class_names):
            label = str(class_names[cls_idx]).lower()
        else:
            label = f"class_{cls_idx}"

        if label_aliases:
            label = label_aliases.get(label, label)
        if allowed_classes is not None and label not in allowed_classes:
            continue

        if strict_classes and label in strict_classes:
            if conf < max(confidence_threshold, strict_min_score):
                continue
        elif high_conf_classes and label in high_conf_classes:
            if conf < max(confidence_threshold, high_conf_min_score):
                continue
        elif small_classes is not None and label not in small_classes:
            if conf < max(confidence_threshold, normal_min_score):
                continue

        x1, y1, x2, y2 = (int(round(v)) for v in coords[:4])
        bw = x2 - x1
        bh = y2 - y1
        if bw <= 0 or bh <= 0:
            continue
        if aspect_capped_classes and label in aspect_capped_classes:
            if (max(bw, bh) / float(min(bw, bh))) >= max_aspect_ratio:
                continue
        detections.append(Detection(label=label, confidence=conf, bbox=(x1, y1, x2, y2)))

    detections.sort(key=lambda d: d.confidence, reverse=True)
    if (label_aliases or conflict_groups) and len(detections) > 1:
        # Collapse duplicate detections from synonym prompts or same-box stick lookalikes.
        deduped: List[Detection] = []
        for det in detections:
            if any(
                _same_conflict_group(kept.label, det.label, conflict_groups)
                and bbox_iou(kept.bbox, det.bbox) >= same_label_nms_iou
                for kept in deduped
            ):
                continue
            deduped.append(det)
        return deduped
    return detections


def summarize_detections(detections: Sequence[Detection]) -> Dict[str, int]:
    """Count detections per base object label."""
    counts: Dict[str, int] = {}
    for det in detections:
        counts[det.label] = counts.get(det.label, 0) + 1
    return counts


def summarize_colored_detections(detections: Sequence[Detection]) -> Dict[str, int]:
    """Count detections per color-qualified display name (e.g., 'red pen')."""
    counts: Dict[str, int] = {}
    for det in detections:
        key = det.display_name
        counts[key] = counts.get(key, 0) + 1
    return counts


def bbox_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """Compute Intersection-over-Union between two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    area_a = max(1.0, float((ax2 - ax1) * (ay2 - ay1)))
    area_b = max(1.0, float((bx2 - bx1) * (by2 - by1)))
    return inter / (area_a + area_b - inter)


def _box_overlap_ratio(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """Return intersection area divided by the smaller box area (0.0 to 1.0)."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    area_a = max(1.0, float((ax2 - ax1) * (ay2 - ay1)))
    area_b = max(1.0, float((bx2 - bx1) * (by2 - by1)))
    return inter / min(area_a, area_b)


_WORLD_CONFLICT_HANDHELD: FrozenSet[str] = frozenset(
    {"cell phone", "remote", "card", "scissors", "spoon"}
)


def merge_hybrid_detections(
    custom_detections: Sequence[Detection],
    world_detections: Sequence[Detection],
    cross_model_iou: float = 0.60,
    conflict_groups: Sequence[FrozenSet[str]] = OVERLAP_CONFLICT_GROUPS,
) -> List[Detection]:
    """Merge closed-set custom detections with open-vocabulary YOLO-World detections.

    Prevents YOLO-World handheld lookalikes (such as a false 'cell phone' box
    around a hand holding a pen) from overriding specialized custom detections.
    """
    if not custom_detections:
        return list(world_detections)
    if not world_detections:
        return list(custom_detections)

    kept_custom: List[Detection] = []
    for det in sorted(custom_detections, key=lambda d: d.confidence, reverse=True):
        if any(
            _same_conflict_group(prev.label, det.label, conflict_groups)
            and bbox_iou(prev.bbox, det.bbox) >= cross_model_iou
            for prev in kept_custom
        ):
            continue
        kept_custom.append(det)

    merged: List[Detection] = list(kept_custom)
    for wdet in sorted(world_detections, key=lambda d: d.confidence, reverse=True):
        suppressed = False
        for cdet in kept_custom:
            iou = bbox_iou(cdet.bbox, wdet.bbox)
            if iou >= cross_model_iou and _same_conflict_group(cdet.label, wdet.label, conflict_groups):
                suppressed = True
                break
            if iou >= 0.72:
                suppressed = True
                break
            if wdet.label in _WORLD_CONFLICT_HANDHELD and _box_overlap_ratio(cdet.bbox, wdet.bbox) >= 0.40:
                suppressed = True
                break
        if not suppressed:
            merged.append(wdet)

    merged.sort(key=lambda d: d.confidence, reverse=True)
    return merged


@dataclass
class _TrackedObject:
    label: str
    confidence: float
    bbox: Tuple[float, float, float, float]
    hits: int = 1
    missed: int = 0
    color_votes: Dict[str, float] = field(default_factory=dict)

    def add_color_vote(self, color: str, confidence: float) -> None:
        for key in list(self.color_votes.keys()):
            self.color_votes[key] *= 0.72
            if self.color_votes[key] < 0.05:
                del self.color_votes[key]
        if color:
            weight = max(0.25, float(confidence))
            self.color_votes[color] = self.color_votes.get(color, 0.0) + weight

    @property
    def best_color(self) -> Tuple[str, float]:
        if not self.color_votes:
            return "", 0.0
        total = sum(self.color_votes.values())
        best_name, best_weight = max(self.color_votes.items(), key=lambda kv: kv[1])
        return best_name, (best_weight / total if total > 0 else 0.0)


class DetectionStabilizer:
    """Smooths bounding boxes, color tags, and suppresses brief 1-frame flickers."""

    def __init__(
        self,
        iou_threshold: float = 0.30,
        max_missed_frames: int = 3,
        min_confirm_frames: int = 2,
        immediate_confidence: float = 0.45,
        bbox_alpha: float = 0.55,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed_frames = max_missed_frames
        self.min_confirm_frames = min_confirm_frames
        self.immediate_confidence = immediate_confidence
        self.bbox_alpha = bbox_alpha
        self._tracks: List[_TrackedObject] = []

    def update(self, detections: Sequence[Detection]) -> List[Detection]:
        """Match current frame detections to active tracks and return stabilized detections."""
        matched_tracks: set[int] = set()
        unmatched_dets: List[Detection] = []

        # Greedy matching by highest confidence detection to best matching same-label track.
        for det in detections:
            best_idx: Optional[int] = None
            best_score = -1.0
            det_cx, det_cy = det.center
            det_thin = min(det.width, det.height) <= 60
            for t_idx, tr in enumerate(self._tracks):
                if t_idx in matched_tracks or tr.label != det.label:
                    continue
                tr_box = (int(round(tr.bbox[0])), int(round(tr.bbox[1])), int(round(tr.bbox[2])), int(round(tr.bbox[3])))
                iou = bbox_iou(det.bbox, tr_box)
                tr_thin = min(tr_box[2] - tr_box[0], tr_box[3] - tr_box[1]) <= 60
                if iou < self.iou_threshold:
                    # Thin/long handheld objects (e.g. horizontal pens) shift across frames;
                    # scale center-distance tolerance to object length instead of a fixed 48 px.
                    if not (det_thin or tr_thin):
                        continue
                    tr_w = tr_box[2] - tr_box[0]
                    tr_h = tr_box[3] - tr_box[1]
                    max_shift = max(64.0, 0.45 * max(det.width, det.height, tr_w, tr_h))
                    tr_cx = (tr_box[0] + tr_box[2]) / 2.0
                    tr_cy = (tr_box[1] + tr_box[3]) / 2.0
                    dist_sq = (det_cx - tr_cx) ** 2 + (det_cy - tr_cy) ** 2
                    if dist_sq > max_shift * max_shift:
                        continue
                    match_score = 0.05 * (1.0 - min(1.0, (dist_sq ** 0.5) / max_shift))
                else:
                    match_score = iou
                # Slightly prefer tracks sharing the same color when similar boxes overlap.
                tr_color, _ = tr.best_color
                tie_boost = 0.05 if (det.color and tr_color == det.color) else 0.0
                score = match_score + tie_boost
                if score > best_score:
                    best_score = score
                    best_idx = t_idx

            if best_idx is not None:
                matched_tracks.add(best_idx)
                tr = self._tracks[best_idx]
                max_delta = max(abs(det.bbox[i] - tr.bbox[i]) for i in range(4))
                deadband = max(2.5, min(6.0, 0.015 * min(det.width, det.height)))
                if self.bbox_alpha >= 0.99:
                    box_a = self.bbox_alpha
                elif max_delta <= deadband:
                    # Damp tiny 1-4 px detector jitter on stationary objects
                    box_a = min(self.bbox_alpha, 0.12)
                elif max_delta <= deadband * 3.0:
                    box_a = self.bbox_alpha
                else:
                    # Track real motion quickly instead of lagging behind
                    box_a = max(self.bbox_alpha, 0.55)
                tr.bbox = (
                    box_a * det.bbox[0] + (1.0 - box_a) * tr.bbox[0],
                    box_a * det.bbox[1] + (1.0 - box_a) * tr.bbox[1],
                    box_a * det.bbox[2] + (1.0 - box_a) * tr.bbox[2],
                    box_a * det.bbox[3] + (1.0 - box_a) * tr.bbox[3],
                )
                conf_a = min(0.50, max(self.bbox_alpha, 0.35))
                tr.confidence = conf_a * det.confidence + (1.0 - conf_a) * tr.confidence
                tr.add_color_vote(det.color, det.color_confidence)
                tr.hits += 1
                tr.missed = 0
            else:
                unmatched_dets.append(det)

        for t_idx, tr in enumerate(self._tracks):
            if t_idx not in matched_tracks:
                tr.missed += 1

        for det in unmatched_dets:
            tr = _TrackedObject(
                label=det.label,
                confidence=det.confidence,
                bbox=(float(det.bbox[0]), float(det.bbox[1]), float(det.bbox[2]), float(det.bbox[3])),
            )
            tr.add_color_vote(det.color, det.color_confidence)
            self._tracks.append(tr)

        self._tracks = [tr for tr in self._tracks if tr.missed <= self.max_missed_frames]

        stabilized: List[Detection] = []
        for tr in self._tracks:
            confirmed = tr.hits >= self.min_confirm_frames or tr.confidence >= self.immediate_confidence
            if not confirmed:
                continue
            x1, y1, x2, y2 = (int(round(v)) for v in tr.bbox)
            if x2 > x1 and y2 > y1:
                best_color, best_color_conf = tr.best_color
                stabilized.append(
                    Detection(
                        label=tr.label,
                        confidence=tr.confidence,
                        bbox=(x1, y1, x2, y2),
                        color=best_color,
                        color_confidence=best_color_conf,
                    )
                )

        stabilized.sort(key=lambda d: d.confidence, reverse=True)
        return stabilized

    def reset(self) -> None:
        self._tracks.clear()


_OBJECT_COLOR_PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (150, 245, 170),  # Light Mint Green
    (255, 225, 130),  # Light Sky Cyan
    (135, 200, 255),  # Soft Peach Orange
    (245, 165, 245),  # Light Orchid
    (145, 245, 250),  # Pale Canary Yellow
    (175, 170, 255),  # Soft Coral
    (255, 195, 145),  # Pastel Azure
    (195, 250, 165),  # Spring Lime
    (220, 175, 255),  # Pastel Rose
    (250, 240, 180),  # Ice Aqua
    (160, 225, 255),  # Soft Gold
    (250, 185, 210),  # Soft Lavender
    (175, 240, 210),  # Light Sage
    (160, 175, 255),  # Soft Salmon
    (230, 248, 145),  # Light Turquoise
    (185, 255, 215),  # Pale Chartreuse
)

_FIXED_CLASS_COLOR_INDEX: Dict[str, int] = {
    "pen": 0,
    "cell phone": 1,
    "marker": 2,
    "book": 3,
    "pencil": 4,
    "cup": 5,
    "laptop": 6,
    "keys": 7,
    "notebook": 8,
    "watch": 9,
    "mug": 10,
    "glasses": 11,
    "mouse": 12,
    "computer mouse": 12,
    "person": 13,
    "bottle": 14,
    "highlighter": 15,
}


def class_box_color(label: str) -> Tuple[int, int, int]:
    """Return a deterministic, bright pastel BGR color for an object class."""
    norm = " ".join(str(label).strip().lower().split())
    if not norm:
        return _OBJECT_COLOR_PALETTE[0]
    idx = _FIXED_CLASS_COLOR_INDEX.get(norm)
    if idx is None:
        idx = zlib.crc32(norm.encode("utf-8")) % len(_OBJECT_COLOR_PALETTE)
    return _OBJECT_COLOR_PALETTE[idx]


def _contrast_text_color(bgr: Tuple[int, int, int]) -> Tuple[int, int, int]:
    b, g, r = bgr
    lum = 0.114 * b + 0.587 * g + 0.299 * r
    return (20, 20, 24) if lum >= 135.0 else (255, 255, 255)


def _rect_overlap_area(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> int:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0
    return (ix2 - ix1) * (iy2 - iy1)


def _place_label_rect(
    bbox: Tuple[int, int, int, int],
    badge_w: int,
    badge_h: int,
    frame_w: int,
    frame_h: int,
    placed_rects: Sequence[Tuple[int, int, int, int]],
    top_margin: int = 0,
) -> Tuple[int, int, int, int]:
    """Choose a frame-clamped badge rectangle that avoids overlapping earlier labels."""
    x1, y1, x2, y2 = bbox
    min_y = max(0, min(top_margin, max(0, frame_h - badge_h)))
    max_x = max(0, frame_w - badge_w)
    max_y = max(min_y, frame_h - badge_h)

    candidates: List[Tuple[int, int]] = [
        (x1, y1 - badge_h - 1),
        (x1 + 2, y1 + 2),
        (x1, y2 + 2),
        (x2 - badge_w, y1 - badge_h - 1),
        (x2 - badge_w, y2 + 2),
    ]
    step_y = badge_h + 3
    step_x = max(24, badge_w // 2)
    for k in range(1, 7):
        candidates.extend(
            [
                (x1, y1 - badge_h - 1 - k * step_y),
                (x1, y2 + 2 + k * step_y),
                (x1 + k * step_x, y1 - badge_h - 1),
                (x1 - k * step_x, y1 - badge_h - 1),
                (x1 + k * step_x, y2 + 2),
                (x1 - k * step_x, y2 + 2),
            ]
        )

    best_rect: Optional[Tuple[int, int, int, int]] = None
    best_overlap: Optional[int] = None
    for raw_x, raw_y in candidates:
        cx1 = max(0, min(max_x, raw_x))
        cy1 = max(min_y, min(max_y, raw_y))
        rect = (cx1, cy1, min(frame_w, cx1 + badge_w), min(frame_h, cy1 + badge_h))
        overlap = sum(_rect_overlap_area(rect, prev) for prev in placed_rects)
        if overlap == 0:
            return rect
        if best_overlap is None or overlap < best_overlap:
            best_overlap = overlap
            best_rect = rect

    assert best_rect is not None
    return best_rect


def _draw_soft_badge(
    output: Any,
    rect: Tuple[int, int, int, int],
    badge_bg: Tuple[int, int, int],
    alpha: float = 0.80,
) -> None:
    rx1, ry1, rx2, ry2 = rect
    if rx2 <= rx1 or ry2 <= ry1:
        return
    if np is not None and 0.0 < alpha < 1.0:
        roi = output[ry1:ry2, rx1:rx2]
        tint = np.empty_like(roi)
        tint[:] = badge_bg
        cv2.addWeighted(tint, alpha, roi, 1.0 - alpha, 0.0, dst=roi)
    else:
        cv2.rectangle(output, (rx1, ry1), (rx2, ry2), badge_bg, -1)


def draw_detections(
    frame: Any,
    detections: Sequence[Detection],
    status_tags: Optional[Dict[int, str]] = None,
    box_color: Tuple[int, int, int] = (0, 255, 0),
    uncertain_color: Tuple[int, int, int] = (0, 200, 255),
    dimmed_color: Tuple[int, int, int] = (180, 180, 185),
    focused_color: Optional[Tuple[int, int, int]] = None,
    copy: bool = True,
    per_class_colors: bool = True,
    box_thickness: int = 1,
    top_margin: int = 0,
) -> Any:
    """Draw thin light bounding boxes, per-class colors, and non-overlapping labels."""
    if cv2 is None:
        raise RuntimeError("OpenCV is required to draw detections.")

    output = frame.copy() if copy else frame
    frame_h, frame_w = output.shape[:2]
    status_tags = status_tags or {}
    thin = max(1, int(box_thickness))

    # Reserve closest label spots for active/held/focused objects before dimmed items.
    placement_order = sorted(
        enumerate(detections),
        key=lambda item: (
            1 if status_tags.get(item[0], "") == "DIMMED" else 0,
            0 if status_tags.get(item[0], "") in {"HELD", "FOCUSED"} else 1,
            -item[1].confidence,
            item[1].bbox[1],
            item[1].bbox[0],
        ),
    )

    placed_rects: List[Tuple[int, int, int, int]] = []
    draw_specs: Dict[int, Tuple[Tuple[int, int, int], int, float, Tuple[int, int, int], Tuple[int, int, int], str, Tuple[int, int, int, int], int, float]] = {}

    for idx, det in placement_order:
        tag = status_tags.get(idx, "")
        if tag == "DIMMED":
            color = dimmed_color
            thickness = 1
            font_scale = 0.33
            text_color = (225, 225, 230)
            badge_bg = (96, 98, 106)
            badge_alpha = 0.72
            caption = f"{det.display_name} {det.confidence:.2f}"
        else:
            if per_class_colors:
                color = class_box_color(det.label)
            elif tag in {"UNCERTAIN", "UNKNOWN"}:
                color = uncertain_color
            elif tag == "FOCUSED" and focused_color is not None:
                color = focused_color
            else:
                color = box_color
            thickness = thin
            font_scale = 0.36
            text_color = _contrast_text_color(color)
            badge_bg = color
            badge_alpha = 0.82
            caption = f"{det.display_name} {det.confidence:.2f}"
            if tag:
                caption = f"{caption} [{tag}]"

        (text_w, text_h), baseline = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        badge_w = min(max(12, frame_w), text_w + 5)
        badge_h = min(max(10, frame_h), text_h + baseline + 3)
        label_rect = _place_label_rect(
            bbox=det.bbox,
            badge_w=badge_w,
            badge_h=badge_h,
            frame_w=frame_w,
            frame_h=frame_h,
            placed_rects=placed_rects,
            top_margin=top_margin,
        )
        placed_rects.append(label_rect)
        draw_specs[idx] = (color, thickness, font_scale, text_color, badge_bg, caption, label_rect, baseline, badge_alpha)

    # Draw dimmed background items first so focused/held targets always stand out on top.
    draw_order = sorted(
        enumerate(detections),
        key=lambda item: 0 if status_tags.get(item[0], "") == "DIMMED" else 1,
    )

    for idx, det in draw_order:
        x1, y1, x2, y2 = det.bbox
        color, thickness, font_scale, text_color, badge_bg, caption, label_rect, baseline, badge_alpha = draw_specs[idx]
        cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)
        _draw_soft_badge(output, label_rect, badge_bg, alpha=badge_alpha)
        rx1, _, _, ry2 = label_rect
        text_y = max(9, ry2 - max(2, baseline // 2 + 1))
        cv2.putText(
            output,
            caption,
            (rx1 + 3, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_color,
            1,
            cv2.LINE_AA,
        )

    return output


class ObjectDetector:
    """Loads custom and/or YOLO-World detectors cleanly on the best available device."""

    def __init__(
        self,
        model_name: str = "yolov8s-worldv2.pt",
        target_classes: Sequence[str] = ("pen",),
        confidence_threshold: float = 0.25,
        image_size: int = 640,
        device: str = "auto",
        custom_model_path: Optional[Path | str] = None,
        custom_confidence_threshold: float = 0.25,
        detector_mode: str = "auto",
        open_vocab_fallback_stride: int = 0,
        enable_small_hand_roi: bool = True,
    ) -> None:
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.image_size = image_size
        self.requested_device = device
        self.custom_model_path = Path(custom_model_path) if custom_model_path else None
        self.custom_confidence_threshold = custom_confidence_threshold
        self.requested_mode = (detector_mode or "auto").strip().lower()
        self.open_vocab_fallback_stride = max(0, int(open_vocab_fallback_stride))
        self.enable_small_hand_roi = bool(enable_small_hand_roi)

        self._classes: List[str] = normalize_class_list(target_classes) or ["pen"]
        self._model = None          # Open-vocabulary YOLOWorld (or non-world YOLO when explicit)
        self._world_is_open_vocab: bool = True
        self._custom_model = None   # Fine-tuned closed-set YOLO weights when available
        self._custom_class_list: List[str] = []
        self._custom_classes: FrozenSet[str] = frozenset()
        self._active_mode: str = "yolo-world"
        self.device_info: DeviceInfo = detect_compute_device("cpu")
        self._cached_world_detections: List[Detection] = []
        self._infer_counter: int = 0
        self._lock = threading.Lock()

    @property
    def classes(self) -> List[str]:
        with self._lock:
            return list(self._classes)

    @property
    def active_mode(self) -> str:
        return self._active_mode

    @property
    def active_device(self) -> str:
        return self.device_info.device

    @property
    def is_loaded(self) -> bool:
        return self._model is not None or self._custom_model is not None

    @staticmethod
    def _resolve_weights_ref(path_or_name: Path | str) -> str:
        path = Path(path_or_name)
        if not path.is_absolute():
            if (MODELS_DIR / path).is_file():
                return str(MODELS_DIR / path)
            if (BASE_DIR / path).is_file():
                return str(BASE_DIR / path)
            if path.parent == Path("."):
                return str(MODELS_DIR / path)
        return str(path_or_name)

    @staticmethod
    def _extract_model_names(model: Any) -> List[str]:
        raw_names = getattr(model, "names", None)
        if isinstance(raw_names, dict):
            return [str(raw_names[idx]).strip().lower() for idx in sorted(raw_names.keys())]
        if isinstance(raw_names, (list, tuple)):
            return [str(n).strip().lower() for n in raw_names]
        return []

    def _world_classes_for(self, classes: Sequence[str], custom_classes: FrozenSet[str]) -> List[str]:
        if not custom_classes:
            return list(classes)
        return [
            c
            for c in classes
            if (c not in custom_classes or c in DUAL_WORLD_ENSEMBLE_CLASSES)
        ]

    def _load_world_model_locked(self, world_classes: List[str]) -> None:
        resolved_model = self._resolve_weights_ref(self.model_name)
        is_world_ckpt = "world" in Path(resolved_model).stem.lower()
        if is_world_ckpt:
            if YOLOWorld is None:
                raise DetectorError(
                    "Ultralytics YOLOWorld is not available. Run 'pip install ultralytics'. "
                    f"Original error: {_ULTRALYTICS_IMPORT_ERROR}"
                )
            model = YOLOWorld(resolved_model)
            model.set_classes(world_classes or ["object"])
            self._world_is_open_vocab = True
        else:
            if YOLO is None:
                raise DetectorError(f"Ultralytics YOLO is not available: {_ULTRALYTICS_IMPORT_ERROR}")
            model = YOLO(resolved_model)
            self._world_is_open_vocab = False
        gc.collect()
        self._model = model

    def load(self) -> None:
        """Load configured custom and/or YOLO-World models once on the resolved device."""
        with self._lock:
            if self.is_loaded:
                return
            ensure_runtime_dirs()
            if YOLOWorld is None and YOLO is None:
                raise DetectorError(
                    "Ultralytics is not installed. Run 'pip install ultralytics'. "
                    f"Original error: {_ULTRALYTICS_IMPORT_ERROR}"
                )

            self.device_info = detect_compute_device(self.requested_device)
            if self.device_info.warning:
                print(f"[WARNING] {self.device_info.warning}")

            resolved_custom: Optional[Path] = None
            if self.custom_model_path is not None:
                cand = (
                    self.custom_model_path
                    if self.custom_model_path.is_absolute()
                    else (BASE_DIR / self.custom_model_path)
                )
                if cand.is_file():
                    resolved_custom = cand

            mode = self.requested_mode
            if mode == "custom":
                if resolved_custom is None:
                    raise DetectorError(
                        f"Custom mode requested, but trained weights were not found at {self.custom_model_path}."
                    )
            elif mode == "hybrid" and resolved_custom is None:
                print(
                    f"[WARNING] Hybrid mode requested, but custom weights not found at {self.custom_model_path}; "
                    "running YOLO-World open-vocabulary mode."
                )
                mode = "yolo-world"
            elif mode == "auto":
                mode = "hybrid" if resolved_custom is not None else "yolo-world"

            try:
                if mode in {"custom", "hybrid"} and resolved_custom is not None:
                    assert YOLO is not None
                    custom_model = YOLO(str(resolved_custom))
                    custom_names = normalize_class_list(self._extract_model_names(custom_model))
                    self._custom_model = custom_model
                    self._custom_class_list = list(custom_names)
                    self._custom_classes = frozenset(custom_names)
                    for cname in custom_names:
                        if cname not in self._classes and self.requested_mode == "custom":
                            self._classes.append(cname)

                if mode == "custom":
                    self._classes = [c for c in self._classes if c in self._custom_classes] or list(self._custom_classes)
                    self._active_mode = "custom"
                elif mode == "hybrid":
                    world_classes = self._world_classes_for(self._classes, self._custom_classes)
                    if world_classes:
                        self._load_world_model_locked(world_classes)
                    self._active_mode = "hybrid"
                else:
                    self._load_world_model_locked(list(self._classes))
                    self._active_mode = "yolo-world" if self._world_is_open_vocab else "custom"
            except DetectorError:
                raise
            except Exception as exc:
                raise DetectorError(
                    f"Failed to load YOLO model(s) on {self.device_info.device}: {exc}"
                ) from exc

    def set_classes(self, classes: Iterable[str]) -> List[str]:
        """Update the active detector vocabulary dynamically."""
        cleaned = normalize_class_list(list(classes))
        if not cleaned:
            raise ValueError("At least one target object class must be provided.")
        with self._lock:
            self._classes = cleaned
            self._cached_world_detections = []
            self._infer_counter = 0

            if self._active_mode == "custom":
                return list(self._classes)

            world_classes = self._world_classes_for(self._classes, self._custom_classes)
            if self._model is None and world_classes:
                self._load_world_model_locked(world_classes)
            elif self._model is not None and self._world_is_open_vocab and world_classes:
                try:
                    self._model.set_classes(world_classes)
                    gc.collect()
                except Exception as exc:
                    raise DetectorError(f"Failed to update YOLO-World classes: {exc}") from exc
            return list(self._classes)

    def add_class(self, label: str) -> Tuple[bool, List[str]]:
        """Add a new class label to the open-vocabulary detector if not already present."""
        normalized = normalize_class_list([label])
        if not normalized:
            return False, self.classes
        target = normalized[0]
        with self._lock:
            if target in self._classes or target in self._custom_classes:
                if target not in self._classes:
                    self._classes.append(target)
                return False, list(self._classes)
            if self._active_mode == "custom":
                return False, list(self._classes)
            if self._model is not None and not self._world_is_open_vocab:
                return False, list(self._classes)

            updated = [*self._classes, target]
            world_classes = self._world_classes_for(updated, self._custom_classes)
            try:
                if self._model is None and world_classes:
                    self._load_world_model_locked(world_classes)
                elif self._model is not None and world_classes:
                    self._model.set_classes(world_classes)
                    gc.collect()
            except Exception as exc:
                raise DetectorError(f"Failed to register class '{target}': {exc}") from exc

            self._classes = updated
            self._cached_world_detections = []
            self._infer_counter = 0
            return True, list(self._classes)

    @staticmethod
    def _compute_hand_roi_box(
        hand_boxes: Sequence[Tuple[int, int, int, int]],
        frame_w: int,
        frame_h: int,
    ) -> Optional[Tuple[int, int, int, int]]:
        """Build a padded zoomed square ROI around detected hand(s) for tiny/held objects."""
        if not hand_boxes or frame_w <= 64 or frame_h <= 64:
            return None
        hx1 = min(b[0] for b in hand_boxes)
        hy1 = min(b[1] for b in hand_boxes)
        hx2 = max(b[2] for b in hand_boxes)
        hy2 = max(b[3] for b in hand_boxes)
        hw = max(40, hx2 - hx1)
        hh = max(40, hy2 - hy1)
        # Expand around fingertips & barrel axis while staying smaller than the full frame
        # so 720p held hands still receive crisp zoomed pixel detail.
        max_side = int(min(frame_w * 0.78, frame_h * 0.84))
        side = int(max(min(320, max_side), min(max_side, max(hw, hh) * 2.35)))
        cx = (hx1 + hx2) // 2
        cy = (hy1 + hy2) // 2 - int(0.18 * hh)
        rx1 = max(0, min(frame_w - side, cx - side // 2))
        ry1 = max(0, min(frame_h - side, cy - side // 2))
        rx2 = min(frame_w, rx1 + side)
        ry2 = min(frame_h, ry1 + side)
        if (rx2 - rx1) >= frame_w * 0.88 and (ry2 - ry1) >= frame_h * 0.88:
            return None
        return (rx1, ry1, rx2, ry2)

    @staticmethod
    def _shift_detections(detections: Sequence[Detection], dx: int, dy: int) -> List[Detection]:
        return [
            Detection(
                label=d.label,
                confidence=d.confidence,
                bbox=(d.bbox[0] + dx, d.bbox[1] + dy, d.bbox[2] + dx, d.bbox[3] + dy),
                color=d.color,
                color_confidence=d.color_confidence,
            )
            for d in detections
        ]

    @staticmethod
    def _dedupe_same_group(detections: Sequence[Detection], iou_thresh: float = 0.45) -> List[Detection]:
        kept: List[Detection] = []
        for det in sorted(detections, key=lambda d: d.confidence, reverse=True):
            if any(
                _same_conflict_group(prev.label, det.label, OVERLAP_CONFLICT_GROUPS)
                and bbox_iou(prev.bbox, det.bbox) >= iou_thresh
                for prev in kept
            ):
                continue
            kept.append(det)
        return kept

    def detect(
        self,
        frame: Any,
        hand_boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    ) -> List[Detection]:
        """Run custom + open-vocabulary detection cleanly on one BGR frame.

        When `hand_boxes` are provided (from MediaPipe Hands) and no clear small held
        object was spotted on the full frame around the hand(s), runs a fast zoomed ROI
        crop around the hand on GPU so distant/faint small items get 2x-3x pixel clarity.
        """
        if frame is None or frame.size == 0:
            return []
        if not self.is_loaded:
            self.load()

        frame_h, frame_w = frame.shape[:2]

        with self._lock:
            classes_snapshot = list(self._classes)
            custom_model = self._custom_model
            custom_classes = self._custom_classes
            world_model = self._model
            world_is_open = self._world_is_open_vocab
            device = self.device_info.device
            is_gpu = self.device_info.is_gpu
            world_classes = self._world_classes_for(classes_snapshot, custom_classes)
            stride = self.open_vocab_fallback_stride or (2 if is_gpu else 3)
            cycle = self._infer_counter
            run_world = world_model is not None and bool(world_classes) and (
                custom_model is None or (cycle % max(1, stride) == 0)
            )
            self._infer_counter += 1

            # Give GPU frames higher native pixel resolution so small objects keep detail;
            # keep CPU compact for smooth responsiveness.
            custom_imgsz = self.image_size if is_gpu else min(self.image_size, 512)
            world_imgsz = (
                (min(self.image_size, 640) if is_gpu else min(self.image_size, 448))
                if custom_model is not None
                else custom_imgsz
            )

            custom_results = None
            world_results = None
            try:
                if custom_model is not None:
                    custom_results = custom_model.predict(
                        source=frame,
                        conf=self.custom_confidence_threshold,
                        imgsz=custom_imgsz,
                        iou=0.45,
                        max_det=60,
                        device=device,
                        verbose=False,
                    )
                if run_world and world_model is not None:
                    world_results = world_model.predict(
                        source=frame,
                        conf=self.confidence_threshold,
                        imgsz=world_imgsz,
                        iou=0.45,
                        max_det=100,
                        device=device,
                        verbose=False,
                    )
            except Exception as exc:
                clear_device_cache(self.device_info)
                raise DetectorError(f"YOLO inference error on device '{device}': {exc}") from exc

            custom_dets: List[Detection] = []
            if custom_results is not None:
                allowed = frozenset(classes_snapshot)
                custom_dets = extract_detections(
                    results=custom_results,
                    class_names=self._custom_class_list or sorted(custom_classes),
                    confidence_threshold=self.custom_confidence_threshold,
                    same_label_nms_iou=0.50,
                    small_classes=SMALL_HANDHELD_CLASSES,
                    normal_min_score=max(self.custom_confidence_threshold, 0.32),
                    allowed_classes=allowed,
                    aspect_capped_classes=ASPECT_CAPPED_FLAT_CLASSES,
                    max_aspect_ratio=FLAT_CLASS_MAX_ASPECT_RATIO,
                )

            if run_world and world_results is not None:
                world_dets = extract_detections(
                    results=world_results,
                    class_names=world_classes if world_is_open else classes_snapshot,
                    confidence_threshold=self.confidence_threshold,
                    label_aliases=DETECTION_LABEL_ALIASES,
                    high_conf_classes=HIGH_CONFIDENCE_CLASSES,
                    high_conf_min_score=HIGH_CONFIDENCE_MIN_SCORE,
                    small_classes=SMALL_HANDHELD_CLASSES,
                    normal_min_score=NORMAL_OBJECT_MIN_SCORE,
                    allowed_classes=frozenset(world_classes) if custom_model is not None else frozenset(classes_snapshot),
                    strict_classes=STRICT_WORLD_CLASSES,
                    strict_min_score=STRICT_WORLD_MIN_SCORE,
                    aspect_capped_classes=ASPECT_CAPPED_FLAT_CLASSES,
                    max_aspect_ratio=FLAT_CLASS_MAX_ASPECT_RATIO,
                )
                self._cached_world_detections = world_dets
            elif custom_model is not None and world_model is not None and world_classes:
                world_dets = list(self._cached_world_detections)
            else:
                world_dets = []

            # Conditional zoomed hand-ROI pass: ONLY runs on GPU on non-world frames when
            # a visible hand lacks any firm small-object detection near it (preserves ~24+ FPS).
            if self.enable_small_hand_roi and is_gpu and hand_boxes and not run_world:
                roi_box = self._compute_hand_roi_box(hand_boxes, frame_w, frame_h)
                if roi_box is not None:
                    rx1, ry1, rx2, ry2 = roi_box
                    all_so_far = custom_dets + world_dets
                    has_hand_hit = any(
                        d.label in SMALL_HANDHELD_CLASSES
                        and d.confidence >= 0.24
                        and _box_overlap_ratio(d.bbox, roi_box) >= 0.35
                        for d in all_so_far
                    )
                    if not has_hand_hit:
                        roi_crop = frame[ry1:ry2, rx1:rx2]
                        if roi_crop.size > 0:
                            try:
                                if custom_model is not None:
                                    roi_conf = max(0.08, self.custom_confidence_threshold - 0.02)
                                    c_roi_res = custom_model.predict(
                                        source=roi_crop,
                                        conf=roi_conf,
                                        imgsz=416,
                                        iou=0.45,
                                        max_det=25,
                                        device=device,
                                        verbose=False,
                                    )
                                    roi_custom = extract_detections(
                                        results=c_roi_res,
                                        class_names=self._custom_class_list or sorted(custom_classes),
                                        confidence_threshold=roi_conf,
                                        same_label_nms_iou=0.45,
                                        small_classes=SMALL_HANDHELD_CLASSES,
                                        normal_min_score=max(roi_conf, 0.28),
                                        allowed_classes=frozenset(classes_snapshot),
                                        aspect_capped_classes=ASPECT_CAPPED_FLAT_CLASSES,
                                        max_aspect_ratio=FLAT_CLASS_MAX_ASPECT_RATIO,
                                    )
                                    custom_dets = self._dedupe_same_group(
                                        custom_dets + self._shift_detections(roi_custom, rx1, ry1)
                                    )
                                if world_model is not None and world_classes and (cycle % 4 == 3):
                                    w_roi_conf = max(0.08, self.confidence_threshold - 0.01)
                                    w_roi_res = world_model.predict(
                                        source=roi_crop,
                                        conf=w_roi_conf,
                                        imgsz=416,
                                        iou=0.45,
                                        max_det=30,
                                        device=device,
                                        verbose=False,
                                    )
                                    roi_world = extract_detections(
                                        results=w_roi_res,
                                        class_names=world_classes if world_is_open else classes_snapshot,
                                        confidence_threshold=w_roi_conf,
                                        label_aliases=DETECTION_LABEL_ALIASES,
                                        high_conf_classes=HIGH_CONFIDENCE_CLASSES,
                                        high_conf_min_score=HIGH_CONFIDENCE_MIN_SCORE,
                                        small_classes=SMALL_HANDHELD_CLASSES,
                                        normal_min_score=NORMAL_OBJECT_MIN_SCORE,
                                        allowed_classes=frozenset(SMALL_HANDHELD_CLASSES) & frozenset(world_classes if custom_model is not None else classes_snapshot),
                                        strict_classes=STRICT_WORLD_CLASSES,
                                        strict_min_score=STRICT_WORLD_MIN_SCORE,
                                        aspect_capped_classes=ASPECT_CAPPED_FLAT_CLASSES,
                                        max_aspect_ratio=FLAT_CLASS_MAX_ASPECT_RATIO,
                                    )
                                    world_dets = self._dedupe_same_group(
                                        world_dets + self._shift_detections(roi_world, rx1, ry1)
                                    )
                            except Exception:
                                pass

        if custom_model is None:
            return world_dets
        if not world_dets:
            return custom_dets
        return merge_hybrid_detections(custom_dets, world_dets)
