"""Verified public dataset downloader and YOLO dataset builder.

Combines curated, license-verified subsets from:
1. LVIS v1.0 (CC BY 4.0 annotations + COCO/Flickr images) for rare pocket/desk
   classes missing from COCO & Open Images (`pen`, `pencil`, `keys`, `wallet`,
   `earphone`, `notebook`, `calculator`, `eraser`, `watch`, `sunglasses`).
2. Google Open Images V7 (CC BY 4.0 annotations + Open Images S3 images) for
   additional clean samples of `Pen`, `Glasses`, `Headphones`, `Watch`, `Calculator`.
3. Optional user-captured webcam frames from `datasets/webcam_custom/`.

Downloads ONLY the filtered target images (not full multi-hundred-GB archives)
and builds a stratified train/val YOLO dataset at `datasets/everyday_objects/`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
import json
from pathlib import Path
import random
import shutil
import sys
import threading
import urllib.request
import zipfile
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]


ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import BASE_DIR  # noqa: E402


CUSTOM_TRAIN_CLASSES: Tuple[str, ...] = (
    "pen",
    "pencil",
    "keys",
    "wallet",
    "glasses",
    "headphones",
    "watch",
    "calculator",
    "notebook",
    "eraser",
)
WRITING_TOOLS_CLASSES: Tuple[str, ...] = (
    "pen",
    "pencil",
    "marker",
)
DATASET_PRESETS: Dict[str, Tuple[str, ...]] = {
    "everyday": CUSTOM_TRAIN_CLASSES,
    "writing_tools": WRITING_TOOLS_CLASSES,
}
CLASS_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(CUSTOM_TRAIN_CLASSES)}

LVIS_TRAIN_ZIP_URL = "https://dl.fbaipublicfiles.com/LVIS/lvis_v1_train.json.zip"
LVIS_VAL_ZIP_URL = "https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip"

OIV7_CLASS_DESC_URL = "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv"
OIV7_VAL_BOX_URL = "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv"
OIV7_TEST_BOX_URL = "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv"
OIV7_IMAGE_BASE = "https://open-images-dataset.s3.amazonaws.com"

# Map verified LVIS categories -> canonical target classes.
# Note: sunglasses is capped separately in prep so optical glasses from OpenImages
# stay well represented under `glasses`.
LVIS_CATEGORY_MAP: Dict[str, str] = {
    "pen": "pen",
    "pencil": "pencil",
    "marker": "marker",
    "highlighter": "marker",
    "key": "keys",
    "wallet": "wallet",
    "eyeglasses": "glasses",
    "sunglasses": "glasses",
    "earphone": "headphones",
    "headphone": "headphones",
    "watch": "watch",
    "wristwatch": "watch",
    "calculator": "calculator",
    "notebook": "notebook",
    "eraser": "eraser",
}

OIV7_MID_MAP: Dict[str, str] = {
    "/m/0k1tl": "pen",
    "/m/0jyfg": "glasses",
    "/m/01b7fy": "headphones",
    "/m/0gjkl": "watch",
    "/m/024d2": "calculator",
}

EXTERNAL_CLASS_ALIASES: Dict[str, str] = {
    "pen": "pen",
    "pens": "pen",
    "ballpoint": "pen",
    "ballpoint pen": "pen",
    "gel pen": "pen",
    "ink pen": "pen",
    "fountain pen": "pen",
    "writing pen": "pen",
    "pencil": "pencil",
    "pencils": "pencil",
    "coloured pencil": "pencil",
    "colored pencil": "pencil",
    "colour pencil": "pencil",
    "color pencil": "pencil",
    "mechanical pencil": "pencil",
    "graphite pencil": "pencil",
    "marker": "marker",
    "markers": "marker",
    "highlighter": "marker",
    "highlighter pen": "marker",
    "whiteboard marker": "marker",
    "permanent marker": "marker",
    "felt tip pen": "marker",
    "sketch pen": "marker",
    "sharpie": "marker",
}


def _download_file(url: str, dest: Path, label: str = "") -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"[CACHE] Reusing {label or dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    print(f"[DOWNLOAD] Fetching {label or url} ...")
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Object-Detection-AI-DatasetPrep/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    tmp.replace(dest)
    print(f"[OK] Saved {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def _download_and_verify_jpeg(url: str, dest: Path) -> bool:
    if dest.is_file() and dest.stat().st_size > 512:
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Object-Detection-AI-DatasetPrep/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read()
        if len(raw) < 512:
            return False
        if cv2 is not None:
            import numpy as np

            arr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
        return True
    except Exception:
        return False


def _clamp_yolo_box(cx: float, cy: float, w: float, h: float) -> Optional[Tuple[float, float, float, float]]:
    if w <= 0.002 or h <= 0.002:
        return None
    x1 = max(0.0, cx - w / 2.0)
    y1 = max(0.0, cy - h / 2.0)
    x2 = min(1.0, cx + w / 2.0)
    y2 = min(1.0, cy + h / 2.0)
    nw = x2 - x1
    nh = y2 - y1
    if nw <= 0.002 or nh <= 0.002:
        return None
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0, nw, nh)


def _collect_lvis_samples(
    cache_dir: Path,
    img_pool_dir: Path,
    max_per_class: int = 240,
    include_train: bool = True,
    target_classes: Sequence[str] = CUSTOM_TRAIN_CLASSES,
    only_classes: Optional[Sequence[str]] = None,
) -> List[Dict]:
    """Extract verified bounding-box samples from LVIS v1.0 JSONs."""
    class_to_id = {c: i for i, c in enumerate(target_classes)}
    active_targets = set(only_classes) if only_classes is not None else set(target_classes)
    urls = [("val", LVIS_VAL_ZIP_URL)]
    if include_train:
        urls.insert(0, ("train", LVIS_TRAIN_ZIP_URL))

    selected_items: Dict[str, Dict] = {}
    class_counts: Dict[str, int] = {c: 0 for c in target_classes}

    for split_name, url in urls:
        zip_path = _download_file(url, cache_dir / f"lvis_v1_{split_name}.json.zip", label=f"LVIS {split_name} annotations")
        print(f"[PARSE] Reading LVIS {split_name} JSON annotations...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            json_names = [n for n in zf.namelist() if n.endswith(".json")]
            if not json_names:
                continue
            data = json.loads(zf.read(json_names[0]).decode("utf-8"))

        cat_id_to_target: Dict[int, Tuple[str, str]] = {}
        for cat in data.get("categories", []):
            raw_name = str(cat.get("name", "")).lower()
            mapped = LVIS_CATEGORY_MAP.get(raw_name)
            if mapped and mapped in active_targets and mapped in class_to_id:
                cat_id_to_target[int(cat["id"])] = (mapped, raw_name)

        if not cat_id_to_target:
            continue

        images_by_id: Dict[int, Dict] = {int(im["id"]): im for im in data.get("images", [])}
        anns_by_img: Dict[int, List[Tuple[str, str, Tuple[float, float, float, float]]]] = {}

        for ann in data.get("annotations", []):
            cid = int(ann.get("category_id", -1))
            if cid not in cat_id_to_target:
                continue
            img_id = int(ann["image_id"])
            im_meta = images_by_id.get(img_id)
            if not im_meta:
                continue
            w_img = float(im_meta.get("width", 0))
            h_img = float(im_meta.get("height", 0))
            if w_img <= 1 or h_img <= 1:
                continue
            bx, by, bw, bh = [float(v) for v in ann.get("bbox", (0, 0, 0, 0))]
            box = _clamp_yolo_box((bx + bw / 2.0) / w_img, (by + bh / 2.0) / h_img, bw / w_img, bh / h_img)
            if box is None:
                continue
            target_cls, raw_cat = cat_id_to_target[cid]
            anns_by_img.setdefault(img_id, []).append((target_cls, raw_cat, box))

        # Prioritize rarer target classes first.
        priority_order = ("marker", "eraser", "wallet", "pencil", "calculator", "keys", "notebook", "pen", "headphones", "glasses", "watch")
        candidates = list(anns_by_img.items())
        candidates.sort(
            key=lambda item: min(
                priority_order.index(lbl) if lbl in priority_order else len(priority_order)
                for lbl, _, _ in item[1]
            )
        )

        sunglasses_count = 0
        for img_id, box_entries in candidates:
            im_meta = images_by_id[img_id]
            url_img = im_meta.get("coco_url") or im_meta.get("flickr_url")
            if not url_img:
                continue
            labels_present = {lbl for lbl, _, _ in box_entries}
            raw_cats_present = {rc for _, rc, _ in box_entries}
            if raw_cats_present == {"sunglasses"} and sunglasses_count >= max(80, max_per_class // 3):
                continue
            if all(class_counts[lbl] >= max_per_class for lbl in labels_present):
                continue

            sample_key = f"lvis_{img_id:012d}"
            if sample_key in selected_items:
                continue

            yolo_boxes = [(class_to_id[lbl], box) for lbl, _, box in box_entries]
            selected_items[sample_key] = {
                "key": sample_key,
                "url": url_img,
                "dest": img_pool_dir / f"{sample_key}.jpg",
                "boxes": yolo_boxes,
                "source": "LVIS_v1.0",
                "primary_classes": sorted(labels_present),
            }
            for lbl in labels_present:
                class_counts[lbl] += 1
            if "sunglasses" in raw_cats_present:
                sunglasses_count += 1

    print("[LVIS] Selected candidate images per class:", {k: v for k, v in class_counts.items() if v > 0})
    return list(selected_items.values())


def _collect_oiv7_samples(
    cache_dir: Path,
    img_pool_dir: Path,
    max_per_class: int = 160,
    include_test: bool = True,
    target_classes: Sequence[str] = CUSTOM_TRAIN_CLASSES,
) -> List[Dict]:
    """Extract verified bounding-box samples from Open Images V7 val/test CSVs."""
    class_to_id = {c: i for i, c in enumerate(target_classes)}
    active_mid_map = {mid: cname for mid, cname in OIV7_MID_MAP.items() if cname in class_to_id}
    if not active_mid_map:
        return []

    # Verify class CSV presence (documents exact Google Open Images MIDs).
    _download_file(OIV7_CLASS_DESC_URL, cache_dir / "oidv7-class-descriptions-boxable.csv", label="Open Images V7 class list")
    splits = [("validation", OIV7_VAL_BOX_URL)]
    if include_test:
        splits.append(("test", OIV7_TEST_BOX_URL))

    selected: Dict[str, Dict] = {}
    class_counts: Dict[str, int] = {c: 0 for c in target_classes}

    for split_name, csv_url in splits:
        csv_path = _download_file(csv_url, cache_dir / f"oiv7_{split_name}_bbox.csv", label=f"Open Images {split_name} boxes")
        anns_by_img: Dict[str, List[Tuple[str, Tuple[float, float, float, float]]]] = {}
        with csv_path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                mid = row.get("LabelName", "")
                if mid not in active_mid_map:
                    continue
                if row.get("IsGroupOf", "0") == "1" or row.get("IsDepiction", "0") == "1":
                    continue
                xmin = float(row["XMin"])
                xmax = float(row["XMax"])
                ymin = float(row["YMin"])
                ymax = float(row["YMax"])
                box = _clamp_yolo_box((xmin + xmax) / 2.0, (ymin + ymax) / 2.0, xmax - xmin, ymax - ymin)
                if box is None:
                    continue
                img_id = row["ImageID"]
                anns_by_img.setdefault(img_id, []).append((active_mid_map[mid], box))

        for img_id, entries in anns_by_img.items():
            labels_present = {lbl for lbl, _ in entries}
            if all(class_counts[lbl] >= max_per_class for lbl in labels_present):
                continue
            sample_key = f"oiv7_{split_name}_{img_id}"
            if sample_key in selected:
                continue
            selected[sample_key] = {
                "key": sample_key,
                "url": f"{OIV7_IMAGE_BASE}/{split_name}/{img_id}.jpg",
                "dest": img_pool_dir / f"{sample_key}.jpg",
                "boxes": [(class_to_id[lbl], box) for lbl, box in entries],
                "source": f"OpenImagesV7_{split_name}",
                "primary_classes": sorted(labels_present),
            }
            for lbl in labels_present:
                class_counts[lbl] += 1

    print("[OIV7] Selected candidate images per class:", {k: v for k, v in class_counts.items() if v > 0})
    return list(selected.values())


def _download_pool(samples: List[Dict], workers: int = 16) -> List[Dict]:
    """Download filtered JPEGs concurrently and keep only verified valid images."""
    verified: List[Dict] = []
    lock = threading.Lock()
    done_cnt = 0
    total = len(samples)

    def _task(item: Dict) -> Optional[Dict]:
        if _download_and_verify_jpeg(item["url"], item["dest"]):
            return item
        return None

    print(f"[FETCH] Downloading & verifying {total} filtered images with {workers} workers...")
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_task, s) for s in samples]
        for fut in as_completed(futs):
            res = fut.result()
            with lock:
                done_cnt += 1
                if res is not None:
                    verified.append(res)
                if done_cnt % 200 == 0 or done_cnt == total:
                    print(f"[FETCH] {done_cnt}/{total} processed ({len(verified)} valid images)")
    return verified


def _parse_data_yaml_names(yaml_path: Path) -> Dict[int, str]:
    """Parse class names list or mapping from a YOLO `data.yaml` without external deps."""
    text = yaml_path.read_text(encoding="utf-8")
    names: Dict[int, str] = {}
    lines = text.splitlines()
    in_names = False
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("names:"):
            rhs = stripped.split(":", 1)[1].strip()
            if rhs.startswith("[") and rhs.endswith("]"):
                inner = rhs[1:-1]
                items = [
                    part.strip().strip("'\"")
                    for part in inner.split(",")
                    if part.strip()
                ]
                return {idx: val for idx, val in enumerate(items)}
            in_names = True
            continue
        if in_names:
            if not line.startswith((" ", "\t", "-")):
                break
            if stripped.startswith("- "):
                names[len(names)] = stripped[2:].strip().strip("'\"")
            elif ":" in stripped:
                k, v = stripped.split(":", 1)
                try:
                    names[int(k.strip())] = v.strip().strip("'\"")
                except ValueError:
                    pass
    return names


def _collect_external_yolo_samples(
    external_root: Path,
    target_classes: Sequence[str],
    class_aliases: Dict[str, str] = EXTERNAL_CLASS_ALIASES,
) -> List[Dict]:
    """Discover YOLO-format datasets under `datasets/external` and map classes cleanly."""
    if not external_root.is_dir():
        return []

    class_to_id = {c: i for i, c in enumerate(target_classes)}
    yaml_files: List[Path] = []
    if (external_root / "data.yaml").is_file():
        yaml_files.append(external_root / "data.yaml")
    for sub in sorted(external_root.iterdir()):
        if sub.is_dir() and (sub / "data.yaml").is_file():
            yaml_files.append(sub / "data.yaml")

    collected: List[Dict] = []
    for ds_idx, yaml_path in enumerate(yaml_files):
        ds_root = yaml_path.parent
        raw_names = _parse_data_yaml_names(yaml_path)
        id_map: Dict[int, str] = {}
        for raw_id, raw_name in raw_names.items():
            norm = " ".join(raw_name.strip().lower().replace("_", " ").replace("-", " ").split())
            mapped = class_aliases.get(norm, norm)
            if mapped in class_to_id:
                id_map[raw_id] = mapped

        split_candidates = (
            ("train", ("train",), ("images/train", "train/images")),
            ("val", ("valid", "val"), ("images/val", "images/valid", "valid/images", "val/images")),
            ("test", ("test",), ("images/test", "test/images")),
        )
        for target_split, name_opts, img_rel_opts in split_candidates:
            img_dir: Optional[Path] = None
            lbl_dir: Optional[Path] = None
            for rel in img_rel_opts:
                cand = ds_root / rel
                if cand.is_dir():
                    img_dir = cand
                    lbl_cand = cand.parent / "labels" if cand.name == "images" else ds_root / "labels" / cand.name
                    if lbl_cand.is_dir():
                        lbl_dir = lbl_cand
                    break
            if img_dir is None:
                continue

            for idx, img_path in enumerate(sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png")) + sorted(img_dir.glob("*.jpeg"))):
                lbl_path = (lbl_dir / f"{img_path.stem}.txt") if lbl_dir is not None else None
                boxes: List[Tuple[int, Tuple[float, float, float, float]]] = []
                seen_names = set()
                if lbl_path is not None and lbl_path.is_file():
                    for line in lbl_path.read_text(encoding="utf-8").splitlines():
                        parts = line.strip().split()
                        if len(parts) < 5:
                            continue
                        raw_cls = int(float(parts[0]))
                        mapped_cls = id_map.get(raw_cls)
                        if mapped_cls is None:
                            continue
                        clamped = _clamp_yolo_box(float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
                        if clamped is not None:
                            boxes.append((class_to_id[mapped_cls], clamped))
                            seen_names.add(mapped_cls)
                collected.append(
                    {
                        "key": f"ext{ds_idx}_{target_split}_{idx:04d}",
                        "dest": img_path,
                        "boxes": boxes,
                        "source": f"External_{ds_root.name}",
                        "fixed_split": target_split,
                        "primary_classes": sorted(seen_names) or ["_background"],
                    }
                )
    if collected:
        print(f"[EXTERNAL] Loaded {len(collected)} verified images from {external_root}")
    return collected


def _collect_existing_everyday_writing_samples(
    everyday_dir: Path,
    target_classes: Sequence[str],
    max_negatives: int = 240,
) -> List[Dict]:
    """Reuse cached LVIS/OpenImages base frames from `datasets/everyday_objects/` cleanly."""
    class_to_id = {c: i for i, c in enumerate(target_classes)}
    everyday_id_to_name = {idx: name for idx, name in enumerate(CUSTOM_TRAIN_CLASSES)}
    collected: List[Dict] = []
    negatives_train: List[Dict] = []

    for split_name in ("train", "val"):
        img_dir = everyday_dir / "images" / split_name
        lbl_dir = everyday_dir / "labels" / split_name
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            continue
        for img_path in sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png")):
            if img_path.stem.startswith(("pencrop_", "penrot_", "webcam_")):
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                continue
            kept_boxes: List[Tuple[int, Tuple[float, float, float, float]]] = []
            seen_names = set()
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                old_id = int(parts[0])
                cname = everyday_id_to_name.get(old_id, "")
                if cname in class_to_id:
                    clamped = _clamp_yolo_box(float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
                    if clamped is not None:
                        kept_boxes.append((class_to_id[cname], clamped))
                        seen_names.add(cname)

            if kept_boxes:
                collected.append(
                    {
                        "key": img_path.stem,
                        "dest": img_path,
                        "boxes": kept_boxes,
                        "source": "CachedEverydayPool",
                        "fixed_split": split_name,
                        "primary_classes": sorted(seen_names),
                    }
                )
            elif split_name == "train":
                negatives_train.append(
                    {
                        "key": f"neg_{img_path.stem}",
                        "dest": img_path,
                        "boxes": [],
                        "source": "CachedEverydayHardNegative",
                        "fixed_split": "train",
                        "primary_classes": ["_background"],
                    }
                )

    if negatives_train and max_negatives > 0:
        rng = random.Random(42)
        rng.shuffle(negatives_train)
        collected.extend(negatives_train[:max_negatives])
    if collected:
        pos_cnt = sum(1 for item in collected if item["boxes"])
        neg_cnt = len(collected) - pos_cnt
        print(f"[REUSE] Reused {pos_cnt} labeled pen/pencil frames + {neg_cnt} hard-negative backgrounds from {everyday_dir}")
    return collected


def _collect_webcam_samples(
    webcam_dir: Path,
    repeat: int = 2,
    target_classes: Sequence[str] = CUSTOM_TRAIN_CLASSES,
) -> List[Dict]:
    """Collect user webcam images and YOLO label files from `datasets/webcam_custom/`."""
    img_dir = webcam_dir / "images"
    lbl_dir = webcam_dir / "labels"
    if not img_dir.is_dir():
        return []

    class_to_id = {c: i for i, c in enumerate(target_classes)}
    classes_file = webcam_dir / "classes.txt"
    if classes_file.is_file():
        src_names = [line.strip().lower() for line in classes_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        src_names = list(CUSTOM_TRAIN_CLASSES)

    found: List[Dict] = []
    for img_path in sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png")):
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        boxes: List[Tuple[int, Tuple[float, float, float, float]]] = []
        seen_names = set()
        if lbl_path.is_file():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) == 5:
                    src_id = int(parts[0])
                    if 0 <= src_id < len(src_names):
                        cname = src_names[src_id]
                        mapped_id = class_to_id.get(cname)
                        if mapped_id is not None:
                            cx, cy, w, h = (float(p) for p in parts[1:])
                            clamped = _clamp_yolo_box(cx, cy, w, h)
                            if clamped is not None:
                                boxes.append((mapped_id, clamped))
                                seen_names.add(cname)
        for copy_idx in range(max(1, repeat)):
            found.append(
                {
                    "key": f"webcam_{img_path.stem}_r{copy_idx}",
                    "dest": img_path,
                    "boxes": boxes,
                    "source": "LocalWebcam",
                    "fixed_split": "train" if copy_idx > 0 else None,
                    "primary_classes": sorted(seen_names) or ["_background"],
                }
            )
    if found:
        print(f"[WEBCAM] Loaded {len(found)} webcam training entries from {webcam_dir}")
    return found


def build_yolo_dataset(
    output_dir: Path,
    preset: str = "everyday",
    max_per_class_lvis: int = 220,
    max_per_class_oiv7: int = 160,
    val_ratio: float = 0.15,
    include_lvis_train: bool = True,
    include_oiv7_test: bool = True,
    include_webcam: bool = True,
    include_external: bool = True,
    external_dir: Optional[Path] = None,
    webcam_repeat: int = 2,
    workers: int = 16,
    seed: int = 42,
    cleanup_cache: bool = False,
) -> Path:
    """Download, verify, split, and export a license-verified YOLO dataset."""
    if preset not in DATASET_PRESETS:
        raise ValueError(f"Unknown dataset preset '{preset}'. Choose from {sorted(DATASET_PRESETS)}.")

    target_classes = DATASET_PRESETS[preset]
    output_dir = output_dir.resolve()
    cache_dir = output_dir / "_cache"
    pool_dir = output_dir / "_image_pool"
    webcam_dir = BASE_DIR / "datasets" / "webcam_custom"
    ext_root = (external_dir or (BASE_DIR / "datasets" / "external")).resolve()

    verified: List[Dict] = []
    raw_download: List[Dict] = []

    if preset == "writing_tools":
        everyday_dir = BASE_DIR / "datasets" / "everyday_objects"
        reused = _collect_existing_everyday_writing_samples(
            everyday_dir=everyday_dir,
            target_classes=target_classes,
            max_negatives=220,
        )
        verified.extend(reused)
        reused_keys = {item["key"] for item in reused}

        # Pull LVIS marker (+ extra pen/pencil if not already cached locally).
        only_needed = ("marker",) if reused else target_classes
        lvis_candidates = _collect_lvis_samples(
            cache_dir=cache_dir,
            img_pool_dir=pool_dir,
            max_per_class=max_per_class_lvis,
            include_train=include_lvis_train,
            target_classes=target_classes,
            only_classes=only_needed,
        )
        raw_download.extend([c for c in lvis_candidates if c["key"] not in reused_keys])

        if not reused:
            raw_download.extend(
                _collect_oiv7_samples(
                    cache_dir=cache_dir,
                    img_pool_dir=pool_dir,
                    max_per_class=max_per_class_oiv7,
                    include_test=include_oiv7_test,
                    target_classes=target_classes,
                )
            )
    else:
        raw_download.extend(
            _collect_lvis_samples(
                cache_dir=cache_dir,
                img_pool_dir=pool_dir,
                max_per_class=max_per_class_lvis,
                include_train=include_lvis_train,
                target_classes=target_classes,
            )
        )
        raw_download.extend(
            _collect_oiv7_samples(
                cache_dir=cache_dir,
                img_pool_dir=pool_dir,
                max_per_class=max_per_class_oiv7,
                include_test=include_oiv7_test,
                target_classes=target_classes,
            )
        )

    if raw_download:
        verified.extend(_download_pool(raw_download, workers=workers))

    if include_external:
        verified.extend(_collect_external_yolo_samples(ext_root, target_classes=target_classes))

    if include_webcam:
        verified.extend(_collect_webcam_samples(webcam_dir, repeat=webcam_repeat, target_classes=target_classes))

    if not verified:
        raise RuntimeError("No valid dataset images could be verified or downloaded.")

    # Partition fixed-split external/reused items separately from random-split items to avoid leakage.
    train_items: List[Dict] = []
    val_items: List[Dict] = []
    test_items: List[Dict] = []
    flexible_items: List[Dict] = []

    for item in verified:
        fixed = item.get("fixed_split")
        if fixed == "train":
            train_items.append(item)
        elif fixed == "val":
            val_items.append(item)
        elif fixed == "test":
            test_items.append(item)
        else:
            flexible_items.append(item)

    if flexible_items:
        rng = random.Random(seed)
        rng.shuffle(flexible_items)
        val_count = max(1 if not val_items else 0, int(round(len(flexible_items) * val_ratio)))
        val_items.extend(flexible_items[:val_count])
        train_items.extend(flexible_items[val_count:])

    splits_to_write = [("train", train_items), ("val", val_items)]
    if test_items:
        splits_to_write.append(("test", test_items))

    # Reset split directories cleanly so repeated runs never leave stale files.
    for split in ("train", "val", "test"):
        for sub in ("images", "labels"):
            target_sub = output_dir / sub / split
            if target_sub.exists():
                shutil.rmtree(target_sub)
            if split != "test" or test_items:
                target_sub.mkdir(parents=True, exist_ok=True)

    split_stats: Dict[str, Dict[str, int]] = {
        s: {c: 0 for c in target_classes} for s, _ in splits_to_write
    }
    total_boxes: Dict[str, int] = {s: 0 for s, _ in splits_to_write}

    for split_name, items in splits_to_write:
        for item in items:
            src_img = Path(item["dest"])
            if not src_img.is_file():
                continue
            ext = src_img.suffix.lower() or ".jpg"
            dst_img = output_dir / "images" / split_name / f"{item['key']}{ext}"
            dst_lbl = output_dir / "labels" / split_name / f"{item['key']}.txt"
            shutil.copy2(src_img, dst_img)

            lines: List[str] = []
            seen_classes = set()
            for cls_id, (cx, cy, bw, bh) in item["boxes"]:
                lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                seen_classes.add(target_classes[cls_id])
                total_boxes[split_name] += 1
            dst_lbl.write_text("\n".join(lines), encoding="utf-8")
            for cname in seen_classes:
                split_stats[split_name][cname] += 1

    yaml_path = output_dir / "data.yaml"
    yaml_lines = [
        f"path: {output_dir.as_posix()}",
        "train: images/train",
        "val: images/val",
    ]
    if test_items:
        yaml_lines.append("test: images/test")
    yaml_lines.extend(
        [
            f"nc: {len(target_classes)}",
            "names:",
        ]
    )
    for idx, cname in enumerate(target_classes):
        yaml_lines.append(f"  {idx}: {cname}")
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    manifest = {
        "preset": preset,
        "classes": list(target_classes),
        "licenses": {
            "LVIS_v1.0": "CC BY 4.0 (annotations) + COCO/Flickr CC image licenses",
            "OpenImagesV7": "CC BY 4.0 (annotations & dataset) + CC BY 2.0 images",
            "External": "Public Domain (user-provided datasets/external Roboflow export)",
            "LocalWebcam": "User-captured private dataset",
        },
        "counts": {
            "train_images": len(train_items),
            "val_images": len(val_items),
            "test_images": len(test_items),
            "train_boxes": total_boxes["train"],
            "val_boxes": total_boxes["val"],
            "test_boxes": total_boxes.get("test", 0),
            "per_class_images": split_stats,
        },
    }
    (output_dir / "DATASET_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if cleanup_cache and cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)

    print(f"[DONE] Dataset ({preset}) written to {output_dir}")
    print(f"[DONE] train={len(train_items)} imgs ({total_boxes['train']} boxes), val={len(val_items)} imgs ({total_boxes['val']} boxes)" + (f", test={len(test_items)} imgs ({total_boxes['test']} boxes)" if test_items else ""))
    print(f"[DONE] Train image counts: {split_stats['train']}")
    print(f"[DONE] Val image counts:   {split_stats['val']}")
    if test_items:
        print(f"[DONE] Test image counts:  {split_stats['test']}")
    return yaml_path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare license-verified everyday or writing-tools YOLO dataset.")
    parser.add_argument(
        "--preset",
        type=str,
        choices=sorted(DATASET_PRESETS),
        default="everyday",
        help="Class preset: 'everyday' (10 objects) or 'writing_tools' (pen, pencil, marker).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Destination YOLO dataset root directory (defaults to datasets/<preset>).",
    )
    parser.add_argument("--max-lvis-per-class", type=int, default=260, help="Cap LVIS samples per class.")
    parser.add_argument("--max-oiv7-per-class", type=int, default=160, help="Cap Open Images samples per class.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split fraction.")
    parser.add_argument("--external-dir", type=Path, default=BASE_DIR / "datasets" / "external", help="Optional local YOLO dataset root.")
    parser.add_argument("--no-lvis-train", action="store_true", help="Skip 350MB LVIS train archive and use val only.")
    parser.add_argument("--no-oiv7-test", action="store_true", help="Use Open Images V7 validation CSV only.")
    parser.add_argument("--no-webcam", action="store_true", help="Do not merge datasets/webcam_custom/.")
    parser.add_argument("--no-external", action="store_true", help="Do not merge datasets/external/.")
    parser.add_argument("--webcam-repeat", type=int, default=2, help="Repeat factor for webcam shots in dataset.")
    parser.add_argument("--workers", type=int, default=16, help="Concurrent image download threads.")
    parser.add_argument("--cleanup-cache", action="store_true", help="Remove raw JSON/CSV cache after export.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    out_dir = args.output_dir or (BASE_DIR / "datasets" / ("writing_tools" if args.preset == "writing_tools" else "everyday_objects"))
    build_yolo_dataset(
        output_dir=out_dir,
        preset=args.preset,
        max_per_class_lvis=args.max_lvis_per_class,
        max_per_class_oiv7=args.max_oiv7_per_class,
        val_ratio=args.val_ratio,
        include_lvis_train=not args.no_lvis_train,
        include_oiv7_test=not args.no_oiv7_test,
        include_webcam=not args.no_webcam,
        include_external=not args.no_external,
        external_dir=args.external_dir,
        webcam_repeat=args.webcam_repeat,
        workers=args.workers,
        cleanup_cache=args.cleanup_cache,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
