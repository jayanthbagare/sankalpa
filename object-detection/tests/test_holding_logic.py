"""Geometric and resolution-independent unit tests for holding_logic.py."""

from typing import Tuple
import pytest

from src.detector import Detection
from src.hand_detector import HandDetection, compute_hand_bbox
from src.holding_logic import (
    HOLDING_HELD,
    HOLDING_NOT_HELD,
    HOLDING_UNKNOWN,
    HoldingHysteresis,
    STATUS_HELD,
    STATUS_SCENE_OBJECT,
    assess_scene,
    compute_hand_reference_size,
)


def _make_hand(
    wrist: Tuple[float, float],
    span: float,
    tip_offsets: Tuple[Tuple[float, float], ...] | None = None,
    confidence: float = 0.92,
    partially_obscured: bool = False,
    frame_w: int = 1280,
    frame_h: int = 720,
) -> HandDetection:
    """Build a synthetic 21-landmark hand anchored at `wrist` scaled by `span`."""
    wx, wy = wrist
    # Default realistic open/gripping hand geometry normalized in [0..1] * span:
    # Landmark 0 = wrist; 9 = middle MCP (~0.45 * span up so palm*2 ~ 0.9..1.0 span);
    # Tips: 4 (thumb), 8 (index), 12 (middle), 16 (ring), 20 (pinky).
    base_rel = [
        (0.0, 0.0),      # 0 wrist
        (-0.18, -0.14),  # 1
        (-0.28, -0.28),  # 2
        (-0.34, -0.40),  # 3
        (-0.36, -0.50),  # 4 thumb tip
        (-0.14, -0.42),  # 5 index MCP
        (-0.14, -0.60),  # 6
        (-0.14, -0.74),  # 7
        (-0.14, -0.86),  # 8 index tip
        (0.0, -0.45),    # 9 middle MCP
        (0.0, -0.65),    # 10
        (0.0, -0.80),    # 11
        (0.0, -0.92),    # 12 middle tip
        (0.14, -0.42),   # 13
        (0.14, -0.60),   # 14
        (0.14, -0.74),   # 15
        (0.14, -0.84),   # 16 ring tip
        (0.26, -0.36),   # 17 pinky MCP
        (0.28, -0.50),   # 18
        (0.30, -0.62),   # 19
        (0.30, -0.72),   # 20 pinky tip
    ]
    if tip_offsets is not None:
        tip_idxs = (4, 8, 12, 16, 20)
        for ti, off in zip(tip_idxs, tip_offsets):
            base_rel[ti] = off

    pts = tuple((int(round(wx + rx * span)), int(round(wy + ry * span))) for rx, ry in base_rel)
    bbox = compute_hand_bbox(pts, padding_px=8, frame_width=frame_w, frame_height=frame_h)
    return HandDetection(
        landmarks=pts,
        bbox=bbox,
        handedness="Right",
        confidence=confidence,
        partially_obscured=partially_obscured,
    )


def test_situation_a_pen_genuinely_held() -> None:
    # Thumb (#4) & index/middle tips gripping around pen box
    hand = _make_hand((640, 500), span=200.0)
    # Pen sits across thumb (-72,-100) and index/middle tips around (612..640, 316..400)
    pen = Detection("pen", 0.85, (560, 310, 650, 415), color="blue")
    scene = assess_scene([pen], [hand], (720, 1280), hand_detector_available=True)

    res = scene.object_results[0]
    assert res.holding_state == HOLDING_HELD
    assert res.status == STATUS_HELD
    assert scene.holding_pen is True
    assert scene.pen_holding_state == HOLDING_HELD
    assert res.normalized_fingertip_distance is not None


def test_situation_b_pen_on_table_no_hand() -> None:
    pen = Detection("pen", 0.82, (400, 320, 520, 350), color="red")
    scene = assess_scene([pen], [], (720, 1280), hand_detector_available=True)

    res = scene.object_results[0]
    assert res.holding_state == HOLDING_NOT_HELD
    assert scene.holding_pen is False
    assert scene.pen_holding_state == HOLDING_NOT_HELD


def test_situation_c_pen_visible_far_from_hand() -> None:
    hand = _make_hand((220, 520), span=180.0)
    pen = Detection("pen", 0.88, (900, 200, 1020, 240), color="green")
    scene = assess_scene([pen], [hand], (720, 1280), hand_detector_available=True)

    res = scene.object_results[0]
    assert res.holding_state == HOLDING_NOT_HELD
    assert scene.holding_pen is False
    assert scene.pen_holding_state == HOLDING_NOT_HELD


def test_situation_d_hand_visible_no_pen() -> None:
    hand = _make_hand((600, 500), span=180.0)
    scene = assess_scene([], [hand], (720, 1280), hand_detector_available=True)

    assert scene.pen_detected is False
    assert scene.pen_count == 0
    assert scene.holding_pen is False
    assert scene.pen_holding_state == HOLDING_NOT_HELD
    assert len(scene.hands) == 1


def test_situation_e_pen_near_wrist_only_insufficient_evidence_returns_unknown() -> None:
    # Hand is resting vertically with wrist near the bottom-right corner of a pen lying on a table,
    # while thumb and all fingertips point UP away from the pen (no pinch / multi-finger grip).
    hand = _make_hand((500, 500), span=200.0)
    # Pen sits purely right below the wrist at y=508..540 (far from all fingertips above y=400)
    pen = Detection("pen", 0.85, (420, 515, 560, 545), color="black")
    scene = assess_scene([pen], [hand], (720, 1280), hand_detector_available=True)

    res = scene.object_results[0]
    assert res.holding_state == HOLDING_UNKNOWN
    assert scene.holding_pen is False
    assert scene.pen_holding_state == HOLDING_UNKNOWN


def test_situation_f_partially_obscured_or_missing_detector_returns_unknown() -> None:
    # Case 1: Pen near edge of frame + gripping hand -> UNKNOWN (never HELD!)
    hand_edge = _make_hand((80, 180), span=160.0)
    pen_edge = Detection("pen", 0.85, (2, 18, 90, 95))
    scene_edge = assess_scene([pen_edge], [hand_edge], (720, 1280), hand_detector_available=True)
    assert scene_edge.object_results[0].holding_state == HOLDING_UNKNOWN
    assert scene_edge.holding_pen is False

    # Case 2: Low confidence pen near hand -> UNKNOWN
    hand_ok = _make_hand((640, 500), span=200.0)
    pen_low_conf = Detection("pen", 0.28, (560, 310, 650, 415))
    scene_low = assess_scene([pen_low_conf], [hand_ok], (720, 1280), hand_detector_available=True)
    assert scene_low.object_results[0].holding_state == HOLDING_UNKNOWN

    # Case 3: Partially obscured hand -> UNKNOWN
    hand_obs = _make_hand((640, 500), span=200.0, partially_obscured=True)
    pen_ok = Detection("pen", 0.85, (560, 310, 650, 415))
    scene_hobs = assess_scene([pen_ok], [hand_obs], (720, 1280), hand_detector_available=True)
    assert scene_hobs.object_results[0].holding_state == HOLDING_UNKNOWN

    # Case 4: Hand detector unavailable -> UNKNOWN
    scene_unavail = assess_scene([pen_ok], [], (720, 1280), hand_detector_available=False)
    assert scene_unavail.object_results[0].holding_state == HOLDING_UNKNOWN
    assert scene_unavail.pen_holding_state == HOLDING_UNKNOWN


@pytest.mark.parametrize("resolution", [(480, 640), (720, 1280), (1080, 1920)])
def test_resolution_independent_holding_and_not_held(resolution: Tuple[int, int]) -> None:
    h, w = resolution
    scale = h / 720.0
    hand = _make_hand((640 * scale, 500 * scale), span=200.0 * scale, frame_w=w, frame_h=h)
    pen_held = Detection(
        "pen", 0.85, (int(560 * scale), int(310 * scale), int(650 * scale), int(415 * scale))
    )
    pen_far = Detection(
        "pen", 0.85, (int(120 * scale), int(120 * scale), int(220 * scale), int(160 * scale))
    )
    scene = assess_scene([pen_held, pen_far], [hand], (h, w), hand_detector_available=True)

    assert scene.object_results[0].holding_state == HOLDING_HELD
    assert scene.object_results[1].holding_state == HOLDING_NOT_HELD
    assert compute_hand_reference_size(hand) == pytest.approx(200.0 * scale, rel=0.15)


def test_multiple_pens_only_one_held() -> None:
    hand = _make_hand((640, 500), span=200.0)
    pen_held = Detection("pen", 0.90, (560, 310, 650, 415), color="red")
    pen_desk1 = Detection("pen", 0.85, (150, 550, 260, 585), color="blue")
    pen_desk2 = Detection("pen", 0.80, (950, 520, 1080, 560), color="green")

    scene = assess_scene([pen_held, pen_desk1, pen_desk2], [hand], (720, 1280), True)
    assert scene.pen_count == 3
    assert scene.pen_holding_state == HOLDING_HELD
    assert scene.object_results[0].holding_state == HOLDING_HELD
    assert scene.object_results[1].holding_state == HOLDING_NOT_HELD
    assert scene.object_results[2].holding_state == HOLDING_NOT_HELD


def test_non_holdable_scene_objects_never_marked_held() -> None:
    hand = _make_hand((640, 500), span=200.0)
    person = Detection("person", 0.92, (400, 100, 900, 700))
    giant_box = Detection("notebook", 0.90, (50, 50, 1200, 680))  # >45% frame area
    scene = assess_scene([person, giant_box], [hand], (720, 1280), True)

    assert scene.object_results[0].status == STATUS_SCENE_OBJECT
    assert scene.object_results[0].holding_state == HOLDING_NOT_HELD
    assert scene.object_results[1].status == STATUS_SCENE_OBJECT
    assert scene.object_results[1].holding_state == HOLDING_NOT_HELD


def test_hysteresis_bridges_only_hand_dropout_not_far_hand() -> None:
    hand_held = _make_hand((640, 500), span=200.0)
    hand_far = _make_hand((150, 500), span=200.0)
    pen = Detection("pen", 0.85, (560, 310, 650, 415), color="red")

    hyst = HoldingHysteresis(grace_frames=2)
    s1 = hyst.stabilize(assess_scene([pen], [hand_held], (720, 1280), True))
    assert s1.pen_holding_state == HOLDING_HELD

    # Hand disappears briefly for 1 frame -> bridged
    s2 = hyst.stabilize(assess_scene([pen], [], (720, 1280), True))
    assert s2.pen_holding_state == HOLDING_HELD

    # If a hand IS visible far away -> NEVER bridged
    s3 = hyst.stabilize(assess_scene([pen], [hand_far], (720, 1280), True))
    assert s3.pen_holding_state == HOLDING_NOT_HELD
