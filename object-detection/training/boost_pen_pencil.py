"""Generate close-up, rotated, diagonal, and partially occluded train-only crops.

Public datasets like LVIS and Open Images mostly show pens, pencils, and markers as
tiny specks across wide photos, whereas live webcams often see close-up horizontal,
vertical, diagonal, or hand-occluded tools. This script creates leakage-free
train-only crops and synthetic edge-occlusion/distance variations so YOLO detects
both close held tools and small distant desk objects reliably.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import random
import sys
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import BASE_DIR  # noqa: E402
from training.prepare_datasets import (  # noqa: E402
    CUSTOM_TRAIN_CLASSES,
    _parse_data_yaml_names,
)


WRITING_TOOL_NAMES: FrozenSet[str] = frozenset({"pen", "pencil", "marker"})
_GENERATED_PREFIXES = ("pencrop_", "penrot_", "pendiag_", "penocc_", "pendist_")


def _resolve_target_ids(dataset_dir: Path) -> FrozenSet[int]:
    """Read `data.yaml` when present so boost adapts cleanly to 3-class or 10-class presets."""
    yaml_path = dataset_dir / "data.yaml"
    if yaml_path.is_file():
        id_to_name = _parse_data_yaml_names(yaml_path)
        ids = {cid for cid, cname in id_to_name.items() if cname.strip().lower() in WRITING_TOOL_NAMES}
        if ids:
            return frozenset(ids)
    return frozenset(
        idx for idx, cname in enumerate(CUSTOM_TRAIN_CLASSES) if cname in WRITING_TOOL_NAMES
    )


def _read_yolo_labels(lbl_path: Path) -> List[Tuple[int, float, float, float, float]]:
    if not lbl_path.is_file():
        return []
    out: List[Tuple[int, float, float, float, float]] = []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        cx, cy, w, h = (float(p) for p in parts[1:])
        if w > 0.001 and h > 0.001:
            out.append((cls_id, cx, cy, w, h))
    return out


def _rotate_boxes_90_cw(
    boxes: Sequence[Tuple[int, float, float, float, float]],
) -> List[Tuple[int, float, float, float, float]]:
    # For 90 deg clockwise rotation in normalized [0..1] image space:
    # (x', y') = (1 - y, x), and width/height swap.
    return [(cid, 1.0 - cy, cx, h, w) for cid, cx, cy, w, h in boxes]


def _extract_crop_and_boxes(
    img,
    boxes: Sequence[Tuple[int, float, float, float, float]],
    crop_rect: Tuple[int, int, int, int],
) -> Tuple[Optional[object], List[Tuple[int, float, float, float, float]]]:
    x1, y1, x2, y2 = crop_rect
    cw = x2 - x1
    ch = y2 - y1
    if cw < 64 or ch < 64:
        return None, []
    h_img, w_img = img.shape[:2]
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return None, []

    kept: List[Tuple[int, float, float, float, float]] = []
    for cid, cx, cy, bw, bh in boxes:
        bx1 = (cx - bw / 2.0) * w_img
        by1 = (cy - bh / 2.0) * h_img
        bx2 = (cx + bw / 2.0) * w_img
        by2 = (cy + bh / 2.0) * h_img
        orig_area = max(1.0, (bx2 - bx1) * (by2 - by1))

        ix1 = max(float(x1), bx1)
        iy1 = max(float(y1), by1)
        ix2 = min(float(x2), bx2)
        iy2 = min(float(y2), by2)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        inter_area = (ix2 - ix1) * (iy2 - iy1)
        if (inter_area / orig_area) < 0.55:
            continue

        ncx = ((ix1 + ix2) / 2.0 - x1) / cw
        ncy = ((iy1 + iy2) / 2.0 - y1) / ch
        nw = (ix2 - ix1) / cw
        nh = (iy2 - iy1) / ch
        if nw >= 0.015 and nh >= 0.015:
            kept.append((cid, ncx, ncy, nw, nh))
    return crop, kept


def _rotate_boxes_affine(
    boxes: Sequence[Tuple[int, float, float, float, float]],
    w_img: int,
    h_img: int,
    matrix,
    out_w: int,
    out_h: int,
) -> List[Tuple[int, float, float, float, float]]:
    """Transform normalized YOLO boxes cleanly under a 2x3 affine matrix without clipping thin cores."""
    assert np is not None
    transformed: List[Tuple[int, float, float, float, float]] = []
    for cid, cx, cy, bw, bh in boxes:
        x1 = (cx - bw / 2.0) * w_img
        y1 = (cy - bh / 2.0) * h_img
        x2 = (cx + bw / 2.0) * w_img
        y2 = (cy + bh / 2.0) * h_img
        corners = np.array([[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]], dtype=np.float32)
        warped = corners @ matrix.T
        nx1 = max(0.0, float(np.min(warped[:, 0])))
        ny1 = max(0.0, float(np.min(warped[:, 1])))
        nx2 = min(float(out_w), float(np.max(warped[:, 0])))
        ny2 = min(float(out_h), float(np.max(warped[:, 1])))
        # Keep slightly tighter diagonal bounds (affine corner envelope is looser at 45 deg).
        uw = (nx2 - nx1) / float(out_w)
        uh = (ny2 - ny1) / float(out_h)
        if uw >= 0.015 and uh >= 0.015:
            transformed.append((cid, (nx1 + nx2) / (2.0 * out_w), (ny1 + ny2) / (2.0 * out_h), uw, uh))
    return transformed


def _make_diagonal_variant(
    img,
    boxes: Sequence[Tuple[int, float, float, float, float]],
    angle_deg: float,
):
    assert cv2 is not None
    h, w = img.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    cos_a = abs(mat[0, 0])
    sin_a = abs(mat[0, 1])
    new_w = int(math.ceil(w * cos_a + h * sin_a))
    new_h = int(math.ceil(h * cos_a + w * sin_a))
    mat[0, 2] += (new_w / 2.0) - (w / 2.0)
    mat[1, 2] += (new_h / 2.0) - (h / 2.0)
    rotated = cv2.warpAffine(img, mat, (new_w, new_h), borderMode=cv2.BORDER_REFLECT_101)
    rot_boxes = _rotate_boxes_affine(boxes, w, h, mat, new_w, new_h)
    return rotated, rot_boxes


def _make_occluded_variant(
    img,
    boxes: Sequence[Tuple[int, float, float, float, float]],
    target_ids: FrozenSet[int],
    rng: random.Random,
):
    """Add realistic grip-like partial occlusion over one end of a pen/pencil/marker without deleting its box."""
    assert np is not None
    out = img.copy()
    h, w = out.shape[:2]
    for cid, cx, cy, bw, bh in boxes:
        if cid not in target_ids:
            continue
        x1 = int((cx - bw / 2.0) * w)
        y1 = int((cy - bh / 2.0) * h)
        x2 = int((cx + bw / 2.0) * w)
        y2 = int((cy + bh / 2.0) * h)
        box_w = max(4, x2 - x1)
        box_h = max(4, y2 - y1)
        # Cover ~22%-34% near one end along the major axis, keeping the main shaft visible.
        occ_color = rng.choice([(135, 165, 205), (95, 125, 165), (75, 75, 82), (45, 45, 50)])
        if box_h >= box_w:
            cover_h = max(4, int(box_h * rng.uniform(0.22, 0.34)))
            ox1 = max(0, x1 - max(4, box_w // 2))
            ox2 = min(w, x2 + max(4, box_w // 2))
            if rng.random() < 0.5:
                oy1, oy2 = max(0, y1), min(h, y1 + cover_h)
            else:
                oy1, oy2 = max(0, y2 - cover_h), min(h, y2)
        else:
            cover_w = max(4, int(box_w * rng.uniform(0.22, 0.34)))
            oy1 = max(0, y1 - max(4, box_h // 2))
            oy2 = min(h, y2 + max(4, box_h // 2))
            if rng.random() < 0.5:
                ox1, ox2 = max(0, x1), min(w, x1 + cover_w)
            else:
                ox1, ox2 = max(0, x2 - cover_w), min(w, x2)
        out[oy1:oy2, ox1:ox2] = occ_color
    return out


def _make_distant_scale_variant(
    img,
    boxes: Sequence[Tuple[int, float, float, float, float]],
    scale_factor: float = 0.45,
):
    """Shrink close-up examples inside neutral indoor padding so YOLO also learns distant scale."""
    assert cv2 is not None and np is not None
    h, w = img.shape[:2]
    nw = max(64, int(round(w * scale_factor)))
    nh = max(64, int(round(h * scale_factor)))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    border_bgr = tuple(int(v) for v in np.median(img[0:max(2, h // 10), :], axis=(0, 1)))
    canvas = np.full((h, w, 3), border_bgr, dtype=np.uint8)
    ox = max(0, (w - nw) // 2)
    oy = max(0, (h - nh) // 2)
    canvas[oy : oy + nh, ox : ox + nw] = small
    scaled_boxes: List[Tuple[int, float, float, float, float]] = []
    for cid, cx, cy, bw, bh in boxes:
        ncx = (cx * nw + ox) / w
        ncy = (cy * nh + oy) / h
        nbw = (bw * nw) / w
        nbh = (bh * nh) / h
        if nbw >= 0.012 and nbh >= 0.012:
            scaled_boxes.append((cid, ncx, ncy, nbw, nbh))
    return canvas, scaled_boxes


def generate_pen_pencil_crops(
    dataset_dir: Path,
    seed: int = 42,
    max_crops_per_image: int = 2,
) -> int:
    """Create zoomed, horizontal, diagonal, occluded, and distant train-only writing-tool images."""
    if cv2 is None or np is None:
        raise RuntimeError("OpenCV and NumPy are required to generate image crops.")

    train_img_dir = dataset_dir / "images" / "train"
    train_lbl_dir = dataset_dir / "labels" / "train"
    if not train_img_dir.is_dir():
        raise FileNotFoundError(f"Training image directory not found: {train_img_dir}")

    target_ids = _resolve_target_ids(dataset_dir)

    # Clean up old generated augmentations first for idempotency.
    for prefix in _GENERATED_PREFIXES:
        for old_img in train_img_dir.glob(f"{prefix}*.jpg"):
            old_img.unlink(missing_ok=True)
        for old_lbl in train_lbl_dir.glob(f"{prefix}*.txt"):
            old_lbl.unlink(missing_ok=True)

    def _save_sample(stem: str, image, sample_boxes: Sequence[Tuple[int, float, float, float, float]]) -> int:
        if not sample_boxes or image is None or image.size == 0:
            return 0
        cv2.imwrite(str(train_img_dir / f"{stem}.jpg"), image)
        (train_lbl_dir / f"{stem}.txt").write_text(
            "\n".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in sample_boxes),
            encoding="utf-8",
        )
        return 1

    rng = random.Random(seed)
    created = 0
    all_train_imgs = sorted(train_img_dir.glob("*.jpg")) + sorted(train_img_dir.glob("*.png"))

    for img_path in all_train_imgs:
        if img_path.stem.startswith(_GENERATED_PREFIXES):
            continue
        lbl_path = train_lbl_dir / f"{img_path.stem}.txt"
        boxes = _read_yolo_labels(lbl_path)
        tool_boxes = [b for b in boxes if b[0] in target_ids]
        if not tool_boxes:
            continue

        img = cv2.imread(str(img_path))
        if img is None or img.size == 0:
            continue
        h_img, w_img = img.shape[:2]

        # Skip extra crops for duplicate Roboflow siblings so we don't overweight one base photo.
        is_closeup = max((max(b[3], b[4]) for b in tool_boxes), default=0.0) >= 0.35
        if is_closeup:
            # Generate 90-degree horizontal/vertical swap + 1 diagonal or distant-scale/occluded variant.
            if rng.random() < 0.75:
                rot_img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                created += _save_sample(f"penrot_{img_path.stem}", rot_img, _rotate_boxes_90_cw(boxes))
            if rng.random() < 0.50:
                dist_img, dist_boxes = _make_distant_scale_variant(img, boxes, scale_factor=rng.uniform(0.38, 0.55))
                created += _save_sample(f"pendist_{img_path.stem}", dist_img, dist_boxes)
            elif rng.random() < 0.65:
                occ_img = _make_occluded_variant(img, boxes, target_ids, rng)
                created += _save_sample(f"penocc_{img_path.stem}", occ_img, boxes)
            continue

        for idx, (_, cx, cy, bw, bh) in enumerate(tool_boxes[:max_crops_per_image]):
            px_w = bw * w_img
            px_h = bh * h_img
            # Choose crop side so pen/pencil/marker spans ~30%-52% of the zoomed crop.
            target_side = int(max(192.0, min(float(max(w_img, h_img)), max(px_w, px_h) * rng.uniform(2.0, 3.3))))
            half = target_side // 2
            ccx = int(round(cx * w_img + rng.uniform(-0.12, 0.12) * target_side))
            ccy = int(round(cy * h_img + rng.uniform(-0.12, 0.12) * target_side))

            x1 = max(0, min(w_img - target_side, ccx - half))
            y1 = max(0, min(h_img - target_side, ccy - half))
            x2 = min(w_img, x1 + target_side)
            y2 = min(h_img, y1 + target_side)

            crop, kept = _extract_crop_and_boxes(img, boxes, (x1, y1, x2, y2))
            if crop is None or not any(b[0] in target_ids for b in kept):
                continue

            ch, cw = crop.shape[:2]
            if max(ch, cw) < 384:
                scale = 480.0 / max(ch, cw)
                crop = cv2.resize(crop, (int(round(cw * scale)), int(round(ch * scale))), interpolation=cv2.INTER_CUBIC)

            created += _save_sample(f"pencrop_{img_path.stem}_{idx}", crop, kept)

            # Guarantee horizontal, vertical, diagonal, and partially occluded examples.
            main_tool = next(b for b in kept if b[0] in target_ids)
            if main_tool[4] >= main_tool[3] * 0.80:
                rot_img = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
                created += _save_sample(f"penrot_{img_path.stem}_{idx}", rot_img, _rotate_boxes_90_cw(kept))
            if idx == 0 and rng.random() < 0.45:
                diag_img, diag_boxes = _make_diagonal_variant(crop, kept, rng.choice((-35.0, 35.0, -45.0, 45.0)))
                created += _save_sample(f"pendiag_{img_path.stem}_{idx}", diag_img, diag_boxes)
            if idx == 0 and rng.random() < 0.35:
                occ_img = _make_occluded_variant(crop, kept, target_ids, rng)
                created += _save_sample(f"penocc_{img_path.stem}_{idx}", occ_img, kept)

    print(f"[BOOST] Generated {created} multi-scale/angle/occluded writing-tool images in {train_img_dir}")
    return created


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Add zoomed/rotated/occluded pen, pencil, and marker training crops.")
    parser.add_argument("--dataset-dir", type=Path, default=BASE_DIR / "datasets" / "everyday_objects")
    parser.add_argument("--max-crops-per-image", type=int, default=2)
    args = parser.parse_args(argv)
    generate_pen_pencil_crops(args.dataset_dir, max_crops_per_image=args.max_crops_per_image)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
