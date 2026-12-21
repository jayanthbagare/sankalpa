"""Per-detection HSV color estimation with background-ring subtraction.

Separating object detection (YOLO-World) from color classification keeps
inference fast on CPU and handles thin or similar items of different colors
(e.g., red, blue, and black pens on a desk) far more reliably than multiplying
every class prompt by every color name.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, FrozenSet, List, Optional, Sequence, Tuple

from config import CANONICAL_COLORS, COLOR_ALIASES, COLOR_SKIP_CLASSES

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]


_CHROMATIC_COLORS: FrozenSet[str] = frozenset(
    {"red", "orange", "yellow", "green", "blue", "purple", "pink"}
)
_COLOR_TO_IDX = {name: idx for idx, name in enumerate(CANONICAL_COLORS)}


def normalize_color_name(color: Optional[str]) -> str:
    """Normalize a user or model color word to a canonical color name."""
    if not color:
        return ""
    c = " ".join(str(color).strip().lower().split())
    c = COLOR_ALIASES.get(c, c)
    return c if c in _COLOR_TO_IDX else ""


def _classify_pixels_hsv_lab(bgr_pixels: Any, weights: Optional[Any] = None) -> Any:
    """Map an (N, 3) uint8 BGR pixel array to a weighted 11-bin color histogram.

    Combines OpenCV HSV with CIELAB perceptual chroma (`C* = hypot(a*-128, b*-128)`)
    and channel spread so dim/noisy webcam pixels (where HSV `S` inflates sharply on
    near-black surfaces) stay cleanly in `black`/`gray` instead of flickering to green/blue.
    """
    assert cv2 is not None and np is not None
    if bgr_pixels.size == 0:
        return np.zeros(len(CANONICAL_COLORS), dtype=np.float32)

    reshaped = bgr_pixels.reshape(-1, 1, 3)
    hsv = cv2.cvtColor(reshaped, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    lab = cv2.cvtColor(reshaped, cv2.COLOR_BGR2Lab).reshape(-1, 3)

    h = hsv[:, 0].astype(np.int16)
    s = hsv[:, 1].astype(np.int16)
    v = hsv[:, 2].astype(np.int16)

    l_chan = lab[:, 0].astype(np.float32)
    a_off = lab[:, 1].astype(np.float32) - 128.0
    b_off = lab[:, 2].astype(np.float32) - 128.0
    chroma = np.hypot(a_off, b_off)

    bgr_i = bgr_pixels.astype(np.int16)
    spread = np.max(bgr_i, axis=1) - np.min(bgr_i, axis=1)

    if weights is None:
        w = np.ones(len(h), dtype=np.float32)
    else:
        w = np.asarray(weights, dtype=np.float32).reshape(-1)
    total_w = float(np.sum(w))
    if total_w <= 1e-6:
        return np.zeros(len(CANONICAL_COLORS), dtype=np.float32)

    hist = np.zeros(len(CANONICAL_COLORS), dtype=np.float32)

    # Gate chromaticity with perceptual Lab chroma + BGR spread so dark webcam sensor noise
    # never triggers fake saturated greens/blues on black objects.
    is_vivid = (s >= 56) & (v >= 32) & (chroma >= 11.5) & (spread >= 14)
    is_soft_color = (s >= 38) & (v >= 85) & (chroma >= 10.5) & (spread >= 16)
    is_chromatic = is_vivid | is_soft_color

    is_black = (~is_chromatic) & ((v < 82) & (l_chan < 92.0))
    is_white = (~is_chromatic) & (~is_black) & (s < 40) & (v >= 176) & (chroma < 14.0)
    is_gray = (~is_chromatic) & (~is_black) & (~is_white) & (s < 42) & (chroma < 16.0)
    is_muted_warm = (~is_chromatic) & (~is_black) & (~is_white) & (~is_gray)

    red_mask = is_chromatic & ((h <= 8) | (h >= 167))
    pink_from_red = red_mask & (s < 120) & (v >= 155)
    red_mask = red_mask & (~pink_from_red)

    orange_range = is_chromatic & (h >= 9) & (h <= 22)
    brown_mask = (orange_range & ((v < 140) | (s < 135))) | is_muted_warm
    orange_mask = orange_range & (~brown_mask)

    yellow_mask = is_chromatic & (h >= 23) & (h <= 35)
    green_mask = is_chromatic & (h >= 36) & (h <= 84)
    blue_mask = is_chromatic & (h >= 85) & (h <= 128)
    purple_range = is_chromatic & (h >= 129) & (h <= 148)
    pink_range = is_chromatic & (h >= 149) & (h <= 166)

    dark_pink = pink_range & (v < 115)
    purple_mask = purple_range | dark_pink
    pink_mask = (pink_range & (~dark_pink)) | pink_from_red

    masks = {
        "red": red_mask,
        "orange": orange_mask,
        "yellow": yellow_mask,
        "green": green_mask,
        "blue": blue_mask,
        "purple": purple_mask,
        "pink": pink_mask,
        "brown": brown_mask,
        "black": is_black,
        "white": is_white,
        "gray": is_gray,
    }
    for name, mask in masks.items():
        if np.any(mask):
            hist[_COLOR_TO_IDX[name]] = float(np.sum(w[mask])) / total_w

    return hist


def _pixels_to_color_hist(bgr_pixels: Any) -> Any:
    """Backward-compatible helper returning unweighted normalized 11-bin histogram."""
    return _classify_pixels_hsv_lab(bgr_pixels, weights=None)


def _sample_inner_and_ring(
    frame: Any,
    bbox: Tuple[int, int, int, int],
    crop_margin_ratio: float = 0.16,
) -> Tuple[Any, Any, Any]:
    """Extract subsampled inner BGR pixels, spatial weights, and outer background ring pixels."""
    assert cv2 is not None and np is not None
    frame_h, frame_w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(frame_w - 1, x1))
    y1 = max(0, min(frame_h - 1, y1))
    x2 = max(x1 + 1, min(frame_w, x2))
    y2 = max(y1 + 1, min(frame_h, y2))

    bw = x2 - x1
    bh = y2 - y1

    # Trim less along the thinner axis so slim objects (pens, pencils, markers) keep signal.
    mx = int(bw * (crop_margin_ratio * 0.45 if bw < bh * 0.6 else crop_margin_ratio))
    my = int(bh * (crop_margin_ratio * 0.45 if bh < bw * 0.6 else crop_margin_ratio))
    ix1, iy1 = x1 + mx, y1 + my
    ix2, iy2 = x2 - mx, y2 - my
    if ix2 - ix1 < 4 or iy2 - iy1 < 4:
        ix1, iy1, ix2, iy2 = x1, y1, x2, y2

    inner = frame[iy1:iy2, ix1:ix2]
    if inner.size == 0:
        empty = np.empty((0, 3), dtype=np.uint8)
        return empty, np.empty((0,), dtype=np.float32), empty

    # Cap crop dimensions for sub-millisecond Lab + HSV evaluation.
    if inner.shape[0] > 40 or inner.shape[1] > 40:
        inner = cv2.resize(inner, (min(40, inner.shape[1]), min(40, inner.shape[0])), interpolation=cv2.INTER_AREA)

    ih, iw = inner.shape[:2]
    ys = np.linspace(-1.0, 1.0, ih, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, iw, dtype=np.float32)[None, :]
    radial2 = (xs * xs + ys * ys) * 0.5
    # Center 60% spine gets slightly higher prior weight (great for diagonal thin objects inside boxes).
    spatial_w = np.clip(1.35 - 0.65 * radial2, 0.55, 1.35).reshape(-1)
    inner_pixels = inner.reshape(-1, 3)

    # Outer border ring (just outside the detected bbox) estimates desk/wall/skin surround.
    pad = max(6, min(22, int(0.16 * min(bw, bh))))
    ox1 = max(0, x1 - pad)
    oy1 = max(0, y1 - pad)
    ox2 = min(frame_w, x2 + pad)
    oy2 = min(frame_h, y2 + pad)

    ring_slices: List[Any] = []
    if oy1 < y1:
        ring_slices.append(frame[oy1:y1, ox1:ox2].reshape(-1, 3))
    if y2 < oy2:
        ring_slices.append(frame[y2:oy2, ox1:ox2].reshape(-1, 3))
    if ox1 < x1:
        ring_slices.append(frame[y1:y2, ox1:x1].reshape(-1, 3))
    if x2 < ox2:
        ring_slices.append(frame[y1:y2, x2:ox2].reshape(-1, 3))

    if ring_slices:
        ring_pixels = np.concatenate(ring_slices, axis=0)
        if len(ring_pixels) > 2000:
            step = max(1, len(ring_pixels) // 2000)
            ring_pixels = ring_pixels[::step]
    else:
        ring_pixels = np.empty((0, 3), dtype=np.uint8)

    return inner_pixels, spatial_w, ring_pixels


def _compute_foreground_novelty_weights(inner_pixels: Any, ring_pixels: Any) -> Any:
    """Compute per-pixel foreground novelty in Lab space against outer ring surround."""
    assert cv2 is not None and np is not None
    n = len(inner_pixels)
    if n == 0 or ring_pixels.size == 0:
        return np.ones(n, dtype=np.float32)

    if len(ring_pixels) > 64:
        step = max(1, len(ring_pixels) // 64)
        ring_sample = ring_pixels[::step][:64]
    else:
        ring_sample = ring_pixels

    in_lab = cv2.cvtColor(inner_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2Lab).reshape(-1, 3).astype(np.float32)
    bg_lab = cv2.cvtColor(ring_sample.reshape(-1, 1, 3), cv2.COLOR_BGR2Lab).reshape(-1, 3).astype(np.float32)

    # Weight chroma differences slightly higher than pure luminance shadows on desks/walls.
    scale = np.array([0.85, 1.15, 1.15], dtype=np.float32)
    diff = (in_lab[:, None, :] - bg_lab[None, :, :]) * scale[None, None, :]
    min_dist = np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))

    # Surround-matching pixels (~<11 Lab dist) get heavily suppressed; novel foreground gets ~1.0.
    novelty = np.clip((min_dist - 10.0) / 18.0, 0.05, 1.0)
    return novelty.astype(np.float32)


def classify_bgr_crop(
    frame: Any,
    bbox: Tuple[int, int, int, int],
    crop_margin_ratio: float = 0.16,
) -> Tuple[str, float]:
    """Estimate dominant color of an object inside `bbox`.

    Uses CIELAB background novelty weighting + spatial center prior so thin or
    diagonal items (like dark/colored pens against a skin or desk surround) isolate
    their barrel pixels accurately and avoid webcam shadow/glare misreads.
    """
    if np is None or cv2 is None or frame is None or getattr(frame, "size", 0) == 0:
        return "", 0.0

    inner_px, spatial_w, ring_px = _sample_inner_and_ring(frame, bbox, crop_margin_ratio=crop_margin_ratio)
    if inner_px.size == 0:
        return "", 0.0

    novelty_w = _compute_foreground_novelty_weights(inner_px, ring_px)
    fg_weights = spatial_w * novelty_w

    # Use Lab-isolated foreground weights when clear object/background contrast exists.
    mean_novelty = float(np.mean(novelty_w)) if len(novelty_w) > 0 else 1.0
    p_fg = _classify_pixels_hsv_lab(inner_px, weights=fg_weights if mean_novelty >= 0.14 else spatial_w)
    p_in = _classify_pixels_hsv_lab(inner_px, weights=spatial_w)
    p_bg = _classify_pixels_hsv_lab(ring_px) if ring_px.size > 0 else np.zeros_like(p_fg)

    # Blend foreground-weighted signal with excess-over-background distribution.
    white_idx = _COLOR_TO_IDX["white"]
    non_white_fg = 1.0 - float(p_fg[white_idx])
    excess = np.maximum(0.0, p_fg - 0.55 * p_bg)
    scores = np.zeros(len(CANONICAL_COLORS), dtype=np.float32)
    for idx, cname in enumerate(CANONICAL_COLORS):
        fg_share = float(p_fg[idx])
        fg_gain = float(excess[idx])
        # Suppress small glossy white specular highlights when body is mostly dark or colored.
        if cname == "white" and fg_share < 0.24 and non_white_fg >= 0.42:
            continue
        if fg_share < 0.05 or fg_gain < 0.04:
            continue
        salience = 1.32 if cname in _CHROMATIC_COLORS else 1.0
        scores[idx] = (0.65 * fg_gain + 0.35 * fg_share) * salience

    best_idx = int(np.argmax(scores))
    best_score = float(scores[best_idx])

    if best_score < 0.045:
        best_idx = int(np.argmax(p_in))
        best_score = float(p_in[best_idx])
        if best_score < 0.12:
            return "", 0.0

    denom = float(np.sum(scores)) if float(np.sum(scores)) > 0 else max(1.0, float(np.sum(p_in)))
    conf = min(1.0, max(0.0, best_score / max(denom, best_score)))
    return CANONICAL_COLORS[best_idx], conf


def annotate_detection_colors(
    frame: Any,
    detections: Sequence[Any],
    enabled: bool = True,
    crop_margin_ratio: float = 0.16,
    skip_classes: FrozenSet[str] = COLOR_SKIP_CLASSES,
) -> List[Any]:
    """Attach estimated color metadata to each Detection object without mutating originals."""
    if not enabled or frame is None or cv2 is None or np is None:
        return list(detections)

    annotated: List[Any] = []
    for det in detections:
        if det.label.lower() in skip_classes:
            annotated.append(replace(det, color="", color_confidence=0.0))
            continue
        color, color_conf = classify_bgr_crop(
            frame=frame,
            bbox=det.bbox,
            crop_margin_ratio=crop_margin_ratio,
        )
        annotated.append(replace(det, color=color, color_confidence=color_conf))
    return annotated
