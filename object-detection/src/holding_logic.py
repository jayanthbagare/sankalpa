"""Spatial association logic between detected objects and MediaPipe hand landmarks."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

from config import NON_HOLDABLE_CLASSES
from .detector import Detection, bbox_iou, summarize_colored_detections, summarize_detections
from .hand_detector import HandDetection


# Explicit three-state holding outcomes required for reliable downstream decisions.
HOLDING_HELD = "HELD"
HOLDING_NOT_HELD = "NOT_HELD"
HOLDING_UNKNOWN = "UNKNOWN"

# Detailed diagnostic holding status labels
STATUS_HELD = "HELD"
STATUS_UNCERTAIN = "UNCERTAIN"
STATUS_VISIBLE_NOT_HELD = "VISIBLE_NOT_HELD"
STATUS_HAND_UNAVAILABLE = "HAND_UNAVAILABLE"
STATUS_SCENE_OBJECT = "SCENE_OBJECT"

_STATUS_TO_THREE_STATE: Dict[str, str] = {
    STATUS_HELD: HOLDING_HELD,
    STATUS_VISIBLE_NOT_HELD: HOLDING_NOT_HELD,
    STATUS_SCENE_OBJECT: HOLDING_NOT_HELD,
    STATUS_UNCERTAIN: HOLDING_UNKNOWN,
    STATUS_HAND_UNAVAILABLE: HOLDING_UNKNOWN,
}


@dataclass(frozen=True)
class FocusTarget:
    """Active user focus filter by color, object class, or both."""

    color: Optional[str] = None
    label: Optional[str] = None

    @property
    def is_active(self) -> bool:
        return bool(self.color or self.label)

    def matches(self, det: Detection) -> bool:
        if not self.is_active:
            return True
        if self.color and not self.label:
            if self.color == "orange":
                return det.color == "orange" or det.label == "orange"
            return det.color == self.color
        if self.label and det.label != self.label:
            return False
        if self.color and det.color != self.color:
            return False
        return True

    def describe(self) -> str:
        if self.color and self.label:
            return f"{self.color} {self.label}"
        if self.color:
            return f"{self.color} objects"
        if self.label:
            return self.label
        return ""


@dataclass(frozen=True)
class ObjectHoldingResult:
    """Holding assessment for a single detected object."""

    detection_index: int
    detection: Detection
    status: str  # HELD | UNCERTAIN | VISIBLE_NOT_HELD | HAND_UNAVAILABLE | SCENE_OBJECT
    min_distance_px: Optional[float]
    min_fingertip_distance_px: Optional[float]
    landmarks_inside: int
    hand_index: Optional[int]
    partially_obscured: bool
    reason: str
    focus_matched: bool = True
    holding_state: str = HOLDING_NOT_HELD  # Explicit 3-state: HELD | NOT_HELD | UNKNOWN
    normalized_distance: Optional[float] = None
    normalized_fingertip_distance: Optional[float] = None


@dataclass(frozen=True)
class SceneAssessment:
    """Complete snapshot of object detections, hands, and holding status for one frame."""

    detections: Tuple[Detection, ...]
    hands: Tuple[HandDetection, ...]
    hand_detector_available: bool
    hand_detector_error: str
    object_results: Tuple[ObjectHoldingResult, ...]
    object_counts: Dict[str, int]
    status_tags: Dict[int, str]
    focus_target: FocusTarget = field(default_factory=FocusTarget)
    colored_counts: Dict[str, int] = field(default_factory=dict)

    @property
    def held_objects(self) -> List[ObjectHoldingResult]:
        return [r for r in self.object_results if r.status == STATUS_HELD]

    @property
    def uncertain_objects(self) -> List[ObjectHoldingResult]:
        return [r for r in self.object_results if r.status == STATUS_UNCERTAIN]

    @property
    def visible_not_held_objects(self) -> List[ObjectHoldingResult]:
        return [r for r in self.object_results if r.status == STATUS_VISIBLE_NOT_HELD]

    @property
    def focused_results(self) -> List[ObjectHoldingResult]:
        return [r for r in self.object_results if r.focus_matched]

    @property
    def dimmed_results(self) -> List[ObjectHoldingResult]:
        return [r for r in self.object_results if not r.focus_matched]

    @property
    def focused_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for r in self.focused_results:
            key = r.detection.display_name
            counts[key] = counts.get(key, 0) + 1
        return counts

    @property
    def pen_count(self) -> int:
        return self.object_counts.get("pen", 0)

    @property
    def pen_detected(self) -> bool:
        return self.pen_count > 0

    @property
    def holding_pen(self) -> bool:
        return any(r.detection.label == "pen" and r.status == STATUS_HELD for r in self.object_results)

    @property
    def holding_pen_uncertain(self) -> bool:
        return any(r.detection.label == "pen" and r.holding_state == HOLDING_UNKNOWN for r in self.object_results)

    def holding_state_for(self, label: Optional[str] = "pen", color: Optional[str] = None) -> str:
        """Return explicit 3-state HELD / NOT_HELD / UNKNOWN summary for target detections."""
        if not self.hand_detector_available:
            return HOLDING_UNKNOWN
        flt = FocusTarget(color=color, label=label)
        matches = [r for r in self.object_results if flt.matches(r.detection)] if flt.is_active else list(self.object_results)
        if not matches:
            return HOLDING_NOT_HELD
        if any(r.holding_state == HOLDING_HELD for r in matches):
            return HOLDING_HELD
        if any(r.holding_state == HOLDING_UNKNOWN for r in matches):
            return HOLDING_UNKNOWN
        return HOLDING_NOT_HELD

    @property
    def pen_holding_state(self) -> str:
        """Explicit 3-state holding outcome (HELD | NOT_HELD | UNKNOWN) for pens."""
        return self.holding_state_for(label="pen")

    def state_fingerprint(self) -> Tuple:
        """Compact comparable signature used to avoid repeating identical voice answers."""
        counts_key = tuple(sorted((self.colored_counts or self.object_counts).items()))
        held_key = tuple(sorted(r.detection.display_name for r in self.held_objects))
        uncertain_key = tuple(sorted(r.detection.display_name for r in self.uncertain_objects))
        return (
            counts_key,
            len(self.hands),
            self.hand_detector_available,
            held_key,
            uncertain_key,
            self.focus_target.color,
            self.focus_target.label,
        )

    def with_focus(self, focus_target: FocusTarget) -> "SceneAssessment":
        """Return a shallow-retagged copy reflecting a new FocusTarget immediately."""
        updated_results: List[ObjectHoldingResult] = []
        updated_tags: Dict[int, str] = {}
        for r in self.object_results:
            matched = focus_target.matches(r.detection)
            updated_r = replace(r, focus_matched=matched) if matched != r.focus_matched else r
            updated_results.append(updated_r)
            tag = _status_tag_for(updated_r.status, focus_target.is_active, matched)
            if tag:
                updated_tags[updated_r.detection_index] = tag
        return replace(
            self,
            object_results=tuple(updated_results),
            status_tags=updated_tags,
            focus_target=focus_target,
        )


def point_to_box_distance(px: float, py: float, bbox: Tuple[int, int, int, int]) -> float:
    """Compute Euclidean distance in pixels from point (px, py) to an axis-aligned bbox.

    Returns 0.0 when the point lies inside or on the boundary of the box.
    """
    x1, y1, x2, y2 = bbox
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - y2)
    return math.hypot(dx, dy)


def box_overlap_ratio(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """Return intersection area divided by the smaller box's area (0.0 to 1.0)."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter_area = float((ix2 - ix1) * (iy2 - iy1))
    area_a = max(1.0, float((ax2 - ax1) * (ay2 - ay1)))
    area_b = max(1.0, float((bx2 - bx1) * (by2 - by1)))
    return inter_area / min(area_a, area_b)


def compute_hand_reference_size(hand: HandDetection) -> float:
    """Compute a resolution-independent geometric scale (in pixels) for a hand.

    Uses the wrist-to-middle-MCP palm span (landmarks 0 and 9) together with
    hand bounding box dimensions so proximity metrics stay invariant across
    resolutions and hand distances from the camera.
    """
    bx1, by1, bx2, by2 = hand.bbox
    bbox_span = max(float(bx2 - bx1), float(by2 - by1))
    palm_span = 0.0
    if len(hand.landmarks) >= 10:
        wx, wy = hand.landmarks[0]
        mx, my = hand.landmarks[9]
        palm_span = math.hypot(mx - wx, my - wy) * 2.0
    return max(bbox_span, palm_span, 1.0)


def resolve_edge_margin_px(
    frame_shape: Tuple[int, int],
    edge_margin_px: int = 8,
    edge_margin_ratio: Optional[float] = 0.012,
) -> int:
    """Convert normalized border margin to pixels for resolution invariance."""
    if edge_margin_ratio is not None and edge_margin_ratio > 0:
        height, width = frame_shape[:2]
        return max(2, int(round(min(height, width) * edge_margin_ratio)))
    return max(1, edge_margin_px)


def is_object_partially_obscured(
    detection: Detection,
    frame_shape: Tuple[int, int],
    edge_margin_px: int = 8,
    min_certain_confidence: float = 0.35,
    edge_margin_ratio: Optional[float] = 0.012,
) -> bool:
    """Return True when an object appears clipped at the frame edge or low-confidence."""
    height, width = frame_shape[:2]
    margin = resolve_edge_margin_px(frame_shape, edge_margin_px, edge_margin_ratio)
    x1, y1, x2, y2 = detection.bbox
    touches_edge = (
        x1 <= margin
        or y1 <= margin
        or x2 >= width - 1 - margin
        or y2 >= height - 1 - margin
    )
    if touches_edge:
        return True
    if detection.confidence < min_certain_confidence:
        return True
    return False


def is_holdable_object(
    detection: Detection,
    frame_shape: Tuple[int, int],
    non_holdable_classes: FrozenSet[str] = NON_HOLDABLE_CLASSES,
    max_frame_area_ratio: float = 0.45,
) -> bool:
    """Filter out scene fixtures and full-body detections from 'held' classification."""
    if detection.label.lower() in non_holdable_classes:
        return False
    height, width = frame_shape[:2]
    frame_area = max(1, height * width)
    if (detection.area / float(frame_area)) > max_frame_area_ratio:
        return False
    return True


def evaluate_object_hand_proximity(
    detection_index: int,
    detection: Detection,
    hands: Sequence[HandDetection],
    frame_shape: Tuple[int, int],
    hand_detector_available: bool = True,
    holding_threshold_px: float = 55.0,
    uncertain_margin_px: float = 20.0,
    min_certain_confidence: float = 0.35,
    edge_margin_px: int = 8,
    non_holdable_classes: FrozenSet[str] = NON_HOLDABLE_CLASSES,
    max_frame_area_ratio: float = 0.45,
    holding_norm_threshold: float = 0.35,
    uncertain_norm_margin: float = 0.25,
    edge_margin_ratio: Optional[float] = 0.012,
) -> ObjectHoldingResult:
    """Determine whether one detected object is HELD, NOT_HELD, or UNKNOWN.

    Uses resolution-independent landmark-to-box distances normalized by each
    hand's geometric span and requires multi-point grip evidence rather than
    mere bounding-box closeness.
    """
    if not is_holdable_object(
        detection,
        frame_shape=frame_shape,
        non_holdable_classes=non_holdable_classes,
        max_frame_area_ratio=max_frame_area_ratio,
    ):
        return ObjectHoldingResult(
            detection_index=detection_index,
            detection=detection,
            status=STATUS_SCENE_OBJECT,
            min_distance_px=None,
            min_fingertip_distance_px=None,
            landmarks_inside=0,
            hand_index=None,
            partially_obscured=False,
            reason="scene/background object",
            holding_state=HOLDING_NOT_HELD,
        )

    if not hand_detector_available:
        return ObjectHoldingResult(
            detection_index=detection_index,
            detection=detection,
            status=STATUS_HAND_UNAVAILABLE,
            min_distance_px=None,
            min_fingertip_distance_px=None,
            landmarks_inside=0,
            hand_index=None,
            partially_obscured=True,
            reason="hand detection unavailable",
            holding_state=HOLDING_UNKNOWN,
        )

    if not hands:
        return ObjectHoldingResult(
            detection_index=detection_index,
            detection=detection,
            status=STATUS_VISIBLE_NOT_HELD,
            min_distance_px=None,
            min_fingertip_distance_px=None,
            landmarks_inside=0,
            hand_index=None,
            partially_obscured=is_object_partially_obscured(
                detection, frame_shape, edge_margin_px, min_certain_confidence, edge_margin_ratio
            ),
            reason="no hands visible",
            holding_state=HOLDING_NOT_HELD,
        )

    hold_scale = max(0.1, holding_threshold_px / 55.0)
    unc_scale = max(0.0, uncertain_margin_px / 20.0)
    eff_norm_hold = holding_norm_threshold * hold_scale
    eff_norm_uncertain = eff_norm_hold + (uncertain_norm_margin * unc_scale)

    best_hand_idx: Optional[int] = None
    best_min_dist = float("inf")
    best_tip_dist = float("inf")
    best_norm_min = float("inf")
    best_norm_tip = float("inf")
    best_inside = 0
    best_close_tips = 0
    best_pinch = False

    for h_idx, hand in enumerate(hands):
        if not hand.landmarks:
            continue
        hand_span = compute_hand_reference_size(hand)
        all_dists = [point_to_box_distance(px, py, detection.bbox) for px, py in hand.landmarks]
        min_dist = min(all_dists)
        norm_min = min_dist / hand_span

        tip_pts = hand.fingertips
        tip_dists = [point_to_box_distance(px, py, detection.bbox) for px, py in tip_pts] if tip_pts else [min_dist]
        tip_dist = min(tip_dists)
        norm_tip = tip_dist / hand_span

        inside_count = sum(1 for d in all_dists if d == 0.0)
        tip_norm_list = [d / hand_span for d in tip_dists]
        close_tips = sum(1 for nd in tip_norm_list if nd <= eff_norm_hold * 0.85)

        # Thumb (#4) + at least one other fingertip engaging the object indicates pinch/grip.
        thumb_norm = tip_norm_list[0] if len(tip_norm_list) >= 2 else norm_tip
        other_tip_norm = min(tip_norm_list[1:]) if len(tip_norm_list) >= 2 else norm_tip
        pinch_grip = (thumb_norm <= eff_norm_hold * 0.80) and (other_tip_norm <= eff_norm_hold * 0.80)

        if (norm_tip, norm_min) < (best_norm_tip, best_norm_min):
            best_tip_dist = tip_dist
            best_min_dist = min_dist
            best_norm_tip = norm_tip
            best_norm_min = norm_min
            best_inside = inside_count
            best_close_tips = close_tips
            best_pinch = pinch_grip
            best_hand_idx = h_idx

    if best_hand_idx is None:
        return ObjectHoldingResult(
            detection_index=detection_index,
            detection=detection,
            status=STATUS_VISIBLE_NOT_HELD,
            min_distance_px=None,
            min_fingertip_distance_px=None,
            landmarks_inside=0,
            hand_index=None,
            partially_obscured=False,
            reason="no valid hand landmarks",
            holding_state=HOLDING_NOT_HELD,
        )

    matched_hand = hands[best_hand_idx]
    obj_obscured = is_object_partially_obscured(
        detection, frame_shape, edge_margin_px, min_certain_confidence, edge_margin_ratio
    )
    obscured = obj_obscured or matched_hand.partially_obscured

    # Strong geometric grip evidence: thumb+finger pinch, 2+ fingertips near the object,
    # or >=2 landmarks inside the box while at least one fingertip is close.
    has_grip_evidence = (
        best_pinch
        or best_close_tips >= 2
        or (best_inside >= 2 and best_norm_tip <= eff_norm_hold)
    )
    within_proximity = best_norm_min <= eff_norm_uncertain or best_norm_tip <= eff_norm_uncertain

    if has_grip_evidence and best_norm_tip <= eff_norm_hold:
        if obscured:
            return ObjectHoldingResult(
                detection_index=detection_index,
                detection=detection,
                status=STATUS_UNCERTAIN,
                min_distance_px=best_min_dist,
                min_fingertip_distance_px=best_tip_dist,
                landmarks_inside=best_inside,
                hand_index=best_hand_idx,
                partially_obscured=True,
                reason="close to hand, but hand or object is partially obscured or low-confidence",
                holding_state=HOLDING_UNKNOWN,
                normalized_distance=best_norm_min,
                normalized_fingertip_distance=best_norm_tip,
            )
        return ObjectHoldingResult(
            detection_index=detection_index,
            detection=detection,
            status=STATUS_HELD,
            min_distance_px=best_min_dist,
            min_fingertip_distance_px=best_tip_dist,
            landmarks_inside=best_inside,
            hand_index=best_hand_idx,
            partially_obscured=False,
            reason=f"multi-landmark grip verified (norm fingertip dist {best_norm_tip:.2f} <= {eff_norm_hold:.2f})",
            holding_state=HOLDING_HELD,
            normalized_distance=best_norm_min,
            normalized_fingertip_distance=best_norm_tip,
        )

    if within_proximity:
        return ObjectHoldingResult(
            detection_index=detection_index,
            detection=detection,
            status=STATUS_UNCERTAIN,
            min_distance_px=best_min_dist,
            min_fingertip_distance_px=best_tip_dist,
            landmarks_inside=best_inside,
            hand_index=best_hand_idx,
            partially_obscured=obscured,
            reason=f"near hand (norm dist {best_norm_min:.2f}), insufficient grip evidence",
            holding_state=HOLDING_UNKNOWN,
            normalized_distance=best_norm_min,
            normalized_fingertip_distance=best_norm_tip,
        )

    return ObjectHoldingResult(
        detection_index=detection_index,
        detection=detection,
        status=STATUS_VISIBLE_NOT_HELD,
        min_distance_px=best_min_dist,
        min_fingertip_distance_px=best_tip_dist,
        landmarks_inside=best_inside,
        hand_index=best_hand_idx,
        partially_obscured=obscured,
        reason=f"too far from hand (norm dist {best_norm_min:.2f} > {eff_norm_uncertain:.2f})",
        holding_state=HOLDING_NOT_HELD,
        normalized_distance=best_norm_min,
        normalized_fingertip_distance=best_norm_tip,
    )


def _status_tag_for(status: str, focus_active: bool, focus_matched: bool) -> str:
    """Resolve HUD box status badge honoring active focus dimming."""
    if focus_active and not focus_matched:
        return "DIMMED"
    if status == STATUS_HELD:
        return "HELD"
    if status in {STATUS_UNCERTAIN, STATUS_HAND_UNAVAILABLE}:
        return "UNKNOWN"
    if focus_active and focus_matched:
        return "FOCUSED"
    return ""


def assess_scene(
    detections: Sequence[Detection],
    hands: Sequence[HandDetection],
    frame_shape: Tuple[int, int],
    hand_detector_available: bool = True,
    hand_detector_error: str = "",
    holding_threshold_px: float = 55.0,
    uncertain_margin_px: float = 20.0,
    min_certain_confidence: float = 0.35,
    edge_margin_px: int = 8,
    non_holdable_classes: FrozenSet[str] = NON_HOLDABLE_CLASSES,
    max_frame_area_ratio: float = 0.45,
    focus_target: Optional[FocusTarget] = None,
    holding_norm_threshold: float = 0.35,
    uncertain_norm_margin: float = 0.25,
    edge_margin_ratio: Optional[float] = 0.012,
) -> SceneAssessment:
    """Assess all detections in a frame against detected hand landmarks and active focus."""
    active_focus = focus_target or FocusTarget()
    results: List[ObjectHoldingResult] = []
    status_tags: Dict[int, str] = {}

    for idx, det in enumerate(detections):
        item = evaluate_object_hand_proximity(
            detection_index=idx,
            detection=det,
            hands=hands,
            frame_shape=frame_shape,
            hand_detector_available=hand_detector_available,
            holding_threshold_px=holding_threshold_px,
            uncertain_margin_px=uncertain_margin_px,
            min_certain_confidence=min_certain_confidence,
            edge_margin_px=edge_margin_px,
            non_holdable_classes=non_holdable_classes,
            max_frame_area_ratio=max_frame_area_ratio,
            holding_norm_threshold=holding_norm_threshold,
            uncertain_norm_margin=uncertain_norm_margin,
            edge_margin_ratio=edge_margin_ratio,
        )
        matched = active_focus.matches(det)
        if matched != item.focus_matched:
            item = replace(item, focus_matched=matched)
        results.append(item)
        tag = _status_tag_for(item.status, active_focus.is_active, matched)
        if tag:
            status_tags[idx] = tag

    return SceneAssessment(
        detections=tuple(detections),
        hands=tuple(hands),
        hand_detector_available=hand_detector_available,
        hand_detector_error=hand_detector_error,
        object_results=tuple(results),
        object_counts=summarize_detections(detections),
        status_tags=status_tags,
        focus_target=active_focus,
        colored_counts=summarize_colored_detections(detections),
    )


@dataclass
class _HeldMemory:
    label: str
    bbox: Tuple[int, int, int, int]
    grace_left: int


class HoldingHysteresis:
    """Prevents brief 1-2 frame hand-landmark dropouts from flickering HELD status."""

    def __init__(self, grace_frames: int = 2, iou_threshold: float = 0.30) -> None:
        self.grace_frames = max(0, grace_frames)
        self.iou_threshold = iou_threshold
        self._held_memory: List[_HeldMemory] = []

    def reset(self) -> None:
        """Clear temporal holding memory (e.g. on video replay/loop)."""
        self._held_memory.clear()

    def stabilize(self, assessment: SceneAssessment) -> SceneAssessment:
        if self.grace_frames <= 0 or not assessment.hand_detector_available:
            return assessment

        active_focus = assessment.focus_target
        updated_results: List[ObjectHoldingResult] = []
        updated_tags: Dict[int, str] = {}
        new_memory: List[_HeldMemory] = []

        for res in assessment.object_results:
            if res.status == STATUS_HELD:
                updated_results.append(res)
                tag = _status_tag_for(res.status, active_focus.is_active, res.focus_matched)
                if tag:
                    updated_tags[res.detection_index] = tag
                new_memory.append(
                    _HeldMemory(
                        label=res.detection.label,
                        bbox=res.detection.bbox,
                        grace_left=self.grace_frames,
                    )
                )
                continue

            # Only bridge brief misses when hand detection dropped for a moment
            # (not when a hand is clearly visible far away from the object).
            can_bridge = (
                res.status in {STATUS_VISIBLE_NOT_HELD, STATUS_UNCERTAIN}
                and len(assessment.hands) == 0
            )
            matched_mem = None
            if can_bridge:
                for mem in self._held_memory:
                    if mem.label == res.detection.label and bbox_iou(res.detection.bbox, mem.bbox) >= self.iou_threshold:
                        matched_mem = mem
                        break

            if matched_mem is not None and matched_mem.grace_left > 0:
                bridged = replace(
                    res,
                    status=STATUS_HELD,
                    holding_state=HOLDING_HELD,
                    reason="stabilized across brief hand-tracking dropout",
                )
                updated_results.append(bridged)
                tag = _status_tag_for(bridged.status, active_focus.is_active, bridged.focus_matched)
                if tag:
                    updated_tags[res.detection_index] = tag
                new_memory.append(
                    _HeldMemory(
                        label=res.detection.label,
                        bbox=res.detection.bbox,
                        grace_left=matched_mem.grace_left - 1,
                    )
                )
            else:
                updated_results.append(res)
                tag = _status_tag_for(res.status, active_focus.is_active, res.focus_matched)
                if tag:
                    updated_tags[res.detection_index] = tag

        self._held_memory = new_memory
        return SceneAssessment(
            detections=assessment.detections,
            hands=assessment.hands,
            hand_detector_available=assessment.hand_detector_available,
            hand_detector_error=assessment.hand_detector_error,
            object_results=tuple(updated_results),
            object_counts=assessment.object_counts,
            status_tags=updated_tags,
            focus_target=active_focus,
            colored_counts=assessment.colored_counts,
        )
