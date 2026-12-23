"""Instruments taught by showing: the local registry and the look-alike verifier.

Nothing here is trained. An instrument is enrolled from 3-5 camera views:

  Tier A  YOLOE visual-prompt embeddings (VPEs), one per view, L2-normalised
          and averaged, bound to the detector next to the text prompts
          (src/tracker.py: enroll_instrument, the tray profile).
  Tier B  frozen DINOv2 features of the whole masked instrument and of its
          tip / jaws (cut along the mask's principal axis, so rotation does
          not matter), plus its length in mm when an ArUco marker is on the
          mat. A settled detection is scored against every enrolled
          instrument; below a similarity floor, or too close to the runner-up,
          it is UNVERIFIED rather than named wrong.

The registry is plain files, editable by hand, under state/instruments/:

  index.json                       instruments, kits (tray profiles), the active kit
  <instrument_id>/vpe.npy          the averaged Tier A embedding
  <instrument_id>/verifier.npz     Tier B prototypes: full (K, D), tip (K, D)
  <instrument_id>/refs/*.png       reference crops: full masked tool and tip

Everything but the DINOv2 embedder is numpy / OpenCV only, and tested in
tests/test_tracker.py.
"""

from __future__ import annotations

import json
import re
import threading
import time
import unicodedata
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
REGISTRY_DIR = PROJECT_DIR / "state" / "instruments"
DEFAULT_KITS = {
    "demo_utensils": "Demo: kitchen utensils standing in for instruments",
    "general_laparotomy": "General laparotomy tray",
}
MAX_PROTOTYPES = 48  # per instrument; the oldest correction goes first


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def slug(name: str) -> str:
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_") or "instrument"


def normalize_name(text: str) -> str:
    """How names are compared: lower case, no accents, punctuation or articles."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"'s\b", "", text)
    words = re.sub(r"[^a-z0-9]+", " ", text).split()
    return " ".join(w for w in words if w not in ("the", "a", "an", "my", "this", "that"))


# ------------------------------------------------------------------ vectors

def l2n(v: np.ndarray, axis: int = -1) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.maximum(n, 1e-12)


def average_embeddings(shots: list[np.ndarray]) -> np.ndarray:
    """Several views' embeddings as one: each L2-normalised (so no view
    weighs more for being brighter or larger), averaged, normalised again.
    Any shape whose last axis is the embedding ((D,), (1, 1, D)) is taken."""
    if not shots:
        raise ValueError("no views to average")
    rows = np.stack([np.asarray(s, dtype=np.float32).reshape(-1) for s in shots])
    if not np.isfinite(rows).all():
        raise ValueError("an embedding is not finite")
    return l2n(l2n(rows).mean(axis=0))


def build_profile(vpes: dict[str, np.ndarray], order: list[str]) -> tuple[np.ndarray, list[str], dict[str, str]]:
    """The tray profile for the detector: embeddings (1, N, D) float32 in
    `order`, the generic class names YOLOE gives visual prompts (object0,
    object1, ...), and the sidecar map class index -> instrument_id."""
    ids = [i for i in order if i in vpes]
    if not ids:
        raise ValueError("no enrolled instrument has an embedding")
    emb = np.stack([l2n(np.asarray(vpes[i], dtype=np.float32).reshape(-1)) for i in ids])[None]
    names = [f"object{k}" for k in range(len(ids))]
    return emb.astype(np.float32), names, {str(k): i for k, i in enumerate(ids)}


def write_sidecar(path: Path, classes: dict[str, str], kit: str, imgsz: int, model: str) -> None:
    data = {"kit": kit, "imgsz": imgsz, "model": model, "classes": classes, "saved_at": now_iso()}
    _write_json(path, data)


def read_sidecar(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data.get("classes"), dict):
        raise ValueError(f"{path}: no class map")
    return data


# ------------------------------------------------------------------ the registry

def _write_json(path: Path, data) -> None:
    from counts import write_private

    write_private(Path(path), (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def _write_arrays(path: Path, save, *args, **arrays) -> None:
    """np.save / np.savez_compressed, whole or not at all: half an embedding
    file would keep the tracker from starting."""
    import io

    from counts import write_private

    data = io.BytesIO()
    save(data, *args, **arrays)
    write_private(path, data.getvalue())


class Registry:
    """state/instruments/: one JSON index, a folder per instrument."""

    def __init__(self, root: Path | None = None):
        self.root = Path(root or REGISTRY_DIR)
        self.lock = threading.RLock()
        self.data = self._load()

    @property
    def index_path(self) -> Path:
        return self.root / "index.json"

    def _load(self) -> dict:
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            data = {}
        data.setdefault("version", 1)
        data.setdefault("instruments", {})
        kits = data.setdefault("kits", {})
        for kit, description in DEFAULT_KITS.items():
            kits.setdefault(kit, {"description": description, "instruments": []})
        data.setdefault("active_kit", "demo_utensils")
        return data

    def reload(self) -> None:
        with self.lock:
            self.data = self._load()

    def save(self) -> None:
        with self.lock:
            _write_json(self.index_path, self.data)

    # -- instruments

    def instrument(self, instrument_id: str) -> dict | None:
        return self.data["instruments"].get(instrument_id)

    def dir(self, instrument_id: str) -> Path:
        return self.root / instrument_id

    def add_instrument(
        self,
        name: str,
        aliases: list[str] | None = None,
        default_tray_count: int | None = 1,
        kit: str | None = None,
        expected_length_mm: float | None = None,
    ) -> dict:
        """A new record (or the existing one of that name, updated)."""
        with self.lock:
            kit = kit or self.data["active_kit"]
            base = slug(name)
            existing = next((r for r in self.data["instruments"].values() if normalize_name(r["canonical_name"]) == normalize_name(name)), None)
            if existing is None:
                instrument_id, n = base, 2
                while instrument_id in self.data["instruments"]:
                    instrument_id, n = f"{base}_{n}", n + 1
                record = {
                    "instrument_id": instrument_id,
                    "canonical_name": name.strip(),
                    "spoken_aliases": [],
                    "default_tray_count": 1,
                    "expected_length_mm": None,
                    "kits": [],
                    "references": [],
                    "embeddings": {"vpe": None, "verifier": None},
                    "created_at": now_iso(),
                    "updated_at": now_iso(),
                }
                self.data["instruments"][instrument_id] = record
            else:
                record = existing
            for alias in aliases or []:
                alias = alias.strip()
                if alias and alias.lower() not in (a.lower() for a in record["spoken_aliases"]):
                    record["spoken_aliases"].append(alias)
            if default_tray_count is not None:  # not said (by voice): what it was stays
                record["default_tray_count"] = max(0, int(default_tray_count))
            if expected_length_mm is not None:
                record["expected_length_mm"] = float(expected_length_mm)
            self.add_to_kit(record["instrument_id"], kit, save=False)
            record["updated_at"] = now_iso()
            self.save()
            return record

    def add_to_kit(self, instrument_id: str, kit: str, save: bool = True) -> None:
        with self.lock:
            entry = self.data["kits"].setdefault(kit, {"description": "", "instruments": []})
            if instrument_id not in entry["instruments"]:
                entry["instruments"].append(instrument_id)
            record = self.data["instruments"][instrument_id]
            if kit not in record["kits"]:
                record["kits"].append(kit)
            if save:
                self.save()

    def set_active_kit(self, kit: str) -> None:
        with self.lock:
            if kit not in self.data["kits"]:
                raise KeyError(f"no kit {kit!r}; kits: {', '.join(sorted(self.data['kits']))}")
            self.data["active_kit"] = kit
            self.save()

    @property
    def active_kit(self) -> str:
        return self.data["active_kit"]

    def kit_instruments(self, kit: str | None = None) -> list[str]:
        kit = kit or self.active_kit
        ids = self.data["kits"].get(kit, {}).get("instruments", [])
        return [i for i in ids if i in self.data["instruments"]]

    def expected_counts(self, kit: str | None = None) -> dict[str, int | None]:
        """How many of each instrument the kit should hold; None where the
        (hand-edited) index gives no usable number."""
        out = {}
        for i in self.kit_instruments(kit):
            n = self.data["instruments"][i].get("default_tray_count")
            out[i] = n if type(n) is int and n >= 0 else None
        return out

    def resolve(self, said: str) -> str | None:
        """An instrument id from its id, name or a spoken alias (exact after
        normalising; the fuzzy, phonetic match is done in rs/, which sends ids)."""
        key = normalize_name(said)
        for record in self.data["instruments"].values():
            names = [record["instrument_id"].replace("_", " "), record["canonical_name"], *record["spoken_aliases"]]
            if key in (normalize_name(n) for n in names):
                return record["instrument_id"]
        return None

    # -- embeddings and references

    def set_vpe(self, instrument_id: str, vpe: np.ndarray) -> Path:
        with self.lock:
            path = self.dir(instrument_id) / "vpe.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            _write_arrays(path, np.save, l2n(np.asarray(vpe, dtype=np.float32).reshape(-1)))
            record = self.data["instruments"][instrument_id]
            record["embeddings"]["vpe"] = str(path.relative_to(self.root))
            record["updated_at"] = now_iso()
            self.save()
            return path

    def vpe(self, instrument_id: str) -> np.ndarray | None:
        record = self.instrument(instrument_id)
        rel = record and record["embeddings"].get("vpe")
        if not rel or not (self.root / rel).is_file():
            return None
        return np.load(self.root / rel)

    def bank(self, instrument_id: str) -> dict[str, np.ndarray] | None:
        record = self.instrument(instrument_id)
        rel = record and record["embeddings"].get("verifier")
        if not rel or not (self.root / rel).is_file():
            return None
        with np.load(self.root / rel) as data:
            return {"full": data["full"].astype(np.float32), "tip": data["tip"].astype(np.float32)}

    def append_prototype(self, instrument_id: str, full: np.ndarray, tip: np.ndarray, source: str = "enroll",
                         crops: tuple | None = None) -> int:
        """Add one view's Tier B embeddings (and its crops) to an instrument:
        how enrolment builds the bank, and how a correction teaches it the
        room's light and glare. Returns how many prototypes it now has."""
        with self.lock:
            record = self.data["instruments"][instrument_id]
            bank = self.bank(instrument_id) or {"full": np.zeros((0, np.size(full)), np.float32),
                                                "tip": np.zeros((0, np.size(tip)), np.float32)}
            bank = append_prototype(bank, full, tip)
            folder = self.dir(instrument_id)
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "verifier.npz"
            _write_arrays(path, np.savez_compressed, full=bank["full"], tip=bank["tip"])
            record["embeddings"]["verifier"] = str(path.relative_to(self.root))
            if crops is not None:
                import cv2

                refs = folder / "refs"
                refs.mkdir(exist_ok=True)
                stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{len(record['references']) + 1:03d}"
                full_path, tip_path = refs / f"{stamp}-{source}-full.png", refs / f"{stamp}-{source}-tip.png"
                cv2.imwrite(str(full_path), crops[0])
                cv2.imwrite(str(tip_path), crops[1])
                record["references"].append({
                    "full": str(full_path.relative_to(self.root)),
                    "tip": str(tip_path.relative_to(self.root)),
                    "source": source,
                    "added_at": now_iso(),
                })
            record["updated_at"] = now_iso()
            self.save()
            return len(bank["full"])

    def set_shape_norm(self, instrument_id: str, norm: dict | None) -> None:
        """One tool's usual mask area and solidity (from its enrolment views),
        for telling a pile of tools from one (src/counts.py)."""
        if not norm:
            return
        with self.lock:
            record = self.data["instruments"][instrument_id]
            record["shape_norm"] = norm
            record["updated_at"] = now_iso()
            self.save()

    def shape_norm(self, instrument_id: str) -> dict | None:
        """The stored norm, else one worked out from the enrolment reference
        crops (instruments enrolled before norms, or the range of their views,
        were kept), and stored."""
        record = self.instrument(instrument_id)
        if record is None:
            return None
        stored = record.get("shape_norm")
        if stored and stored.get("length"):
            return stored
        import counts

        shapes = []
        for ref in record.get("references", []):
            if ref.get("source") != "enroll":
                continue
            try:
                import cv2

                image = cv2.imread(str(self.root / ref["full"]))
            except Exception:
                image = None
            if image is not None:
                # The reference crop is the masked tool on plain grey (orient()).
                shapes.append(mask_shape(np.any(image != 128, axis=2).astype(np.uint8) * 255))
        norm = counts.shape_norm(shapes)
        self.set_shape_norm(instrument_id, norm)
        return norm or stored

    def summary(self) -> dict:
        with self.lock:
            return {
                "active_kit": self.active_kit,
                "kits": {k: v.get("instruments", []) for k, v in self.data["kits"].items()},
                "instruments": {
                    i: {
                        "canonical_name": r["canonical_name"],
                        "spoken_aliases": r["spoken_aliases"],
                        "default_tray_count": r["default_tray_count"],
                        "expected_length_mm": r["expected_length_mm"],
                        "views": sum(1 for x in r["references"] if x["source"] == "enroll"),
                        "corrections": sum(1 for x in r["references"] if x["source"] == "correction"),
                        "enrolled": bool(r["embeddings"].get("vpe")),
                    }
                    for i, r in self.data["instruments"].items()
                },
            }


def append_prototype(bank: dict[str, np.ndarray], full: np.ndarray, tip: np.ndarray, most: int = MAX_PROTOTYPES) -> dict[str, np.ndarray]:
    """The bank with one more (full, tip) prototype, normalised; at most
    `most` kept, the oldest dropped first."""
    full = l2n(np.asarray(full, np.float32).reshape(1, -1))
    tip = l2n(np.asarray(tip, np.float32).reshape(1, -1))
    out = {"full": np.concatenate([bank["full"].reshape(-1, full.shape[1]), full]),
           "tip": np.concatenate([bank["tip"].reshape(-1, tip.shape[1]), tip])}
    return {k: v[-most:] for k, v in out.items()}


# ------------------------------------------------------------------ geometry: masks, principal axis, tip

def polygon_mask(polygon: np.ndarray, shape: tuple[int, int], offset: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """A uint8 mask (0 / 255) of `shape` from a polygon in pixels, moved by -offset."""
    import cv2

    mask = np.zeros(shape[:2], np.uint8)
    pts = np.round(np.asarray(polygon, np.float32) - np.asarray(offset, np.float32)).astype(np.int32)
    if len(pts) >= 3:
        cv2.fillPoly(mask, [pts], 255)
    return mask


def mask_shape(mask: np.ndarray) -> dict | None:
    """Area, solidity and length of everything in a mask (src/counts.py: shape_of).
    A tool's mask often comes in pieces (glare, blood, a thin shaft): all of
    them are measured, so half a tool is never taken for the whole."""
    import cv2

    import counts

    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    area = sum(cv2.contourArea(c) for c in contours)
    if area <= 0:
        return None
    hull = counts.polygon_area(cv2.convexHull(np.concatenate(contours)).reshape(-1, 2).tolist())
    if hull <= 0:
        return None
    axis = principal_axis(mask)
    return {"area": round(area, 1), "solidity": round(min(1.0, area / hull), 4), "length": round(axis["length"], 1) if axis else None}


def principal_axis(mask: np.ndarray) -> dict | None:
    """PCA of the mask's pixels: centre, unit major axis, length along it
    (pixels) and width across it. None for an empty mask."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 10:
        return None
    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    centre = pts.mean(axis=0)
    cov = np.cov((pts - centre).T)
    values, vectors = np.linalg.eigh(cov)
    major = vectors[:, int(np.argmax(values))]
    along = (pts - centre) @ major
    across = (pts - centre) @ np.array([-major[1], major[0]])
    return {
        "centre": centre,
        "axis": major,
        "length": float(along.max() - along.min() + 1),
        "width": float(across.max() - across.min() + 1),
        "angle_deg": float(np.degrees(np.arctan2(major[1], major[0]))),
    }


def orient(image: np.ndarray, mask: np.ndarray, pad: int = 8) -> tuple[np.ndarray, np.ndarray] | None:
    """Image and mask turned so the instrument's major axis is horizontal
    and its narrower end (tips, jaws) points right, cut to the instrument,
    with the background (the drape) blanked to grey. Rotating or flipping
    the instrument on the mat gives the same picture."""
    import cv2

    pa = principal_axis(mask)
    if pa is None:
        return None
    h, w = mask.shape[:2]
    cx, cy = pa["centre"]
    rot = cv2.getRotationMatrix2D((cx, cy), pa["angle_deg"], 1.0)
    # Room for the whole thing after turning.
    side = int(np.ceil(np.hypot(h, w)))
    rot[0, 2] += side / 2 - cx
    rot[1, 2] += side / 2 - cy
    img = cv2.warpAffine(image, rot, (side, side), flags=cv2.INTER_LINEAR, borderValue=(128, 128, 128))
    m = cv2.warpAffine(mask, rot, (side, side), flags=cv2.INTER_NEAREST, borderValue=0)
    ys, xs = np.nonzero(m)
    if len(xs) < 10:
        return None
    x0, x1 = max(0, xs.min() - pad), min(side, xs.max() + pad + 1)
    y0, y1 = max(0, ys.min() - pad), min(side, ys.max() + pad + 1)
    img, m = img[y0:y1, x0:x1].copy(), m[y0:y1, x0:x1].copy()
    # The narrow end goes right: compare how thick the mask is in each end quarter.
    thickness = (m > 0).sum(axis=0).astype(np.float64)
    cols = np.nonzero(thickness)[0]
    first, last = cols.min(), cols.max()
    q = max(1, (last - first + 1) // 4)
    left, right = thickness[first : first + q].mean(), thickness[last - q + 1 : last + 1].mean()
    if left < right:
        img, m = img[:, ::-1].copy(), m[:, ::-1].copy()
    img[m == 0] = 128
    return img, m


def tip_crop(image: np.ndarray, mask: np.ndarray, fraction: float = 0.35) -> np.ndarray | None:
    """The working end (tips / jaws): the last `fraction` of the instrument
    along its principal axis, oriented as `orient` does."""
    out = orient(image, mask)
    if out is None:
        return None
    img, m = out
    cols = np.nonzero((m > 0).any(axis=0))[0]
    start = int(cols.max() - fraction * (cols.max() - cols.min() + 1))
    tip = img[:, max(0, start) :]
    rows = np.nonzero((m[:, max(0, start) :] > 0).any(axis=1))[0]
    if len(rows):
        tip = tip[max(0, rows.min() - 4) : rows.max() + 5]
    return tip.copy()


def full_crop(image: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    out = orient(image, mask)
    return None if out is None else out[0]


# ------------------------------------------------------------------ scale: an ArUco marker on the mat

def aruco_px_per_mm(image: np.ndarray, marker_mm: float, dictionary: str = "DICT_4X4_50") -> float | None:
    """Pixels per millimetre from an ArUco marker of side `marker_mm` lying
    on the mat (the mean of its four sides). None when there is none."""
    import cv2

    if not marker_mm or marker_mm <= 0:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)))
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None or not len(corners):
        return None
    c = corners[0].reshape(4, 2)
    sides = [np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]
    return float(np.mean(sides)) / marker_mm


def length_mm(mask: np.ndarray, px_per_mm: float | None) -> float | None:
    pa = principal_axis(mask)
    if pa is None or not px_per_mm:
        return None
    return pa["length"] / px_per_mm


# ------------------------------------------------------------------ scoring

def score_candidates(
    full: np.ndarray,
    tip: np.ndarray,
    banks: dict[str, dict[str, np.ndarray]],
    measured_mm: float | None = None,
    expected_mm: dict[str, float | None] | None = None,
    w_full: float = 0.4,
    w_tip: float = 0.6,
    w_length: float = 0.15,
    length_tolerance_mm: float = 20.0,
) -> list[tuple[str, float]]:
    """Each instrument's score for one detection, best first: the weighted
    cosine similarity of the whole instrument and of its tip to the closest
    prototype of each, less up to `w_length` when its measured length is
    `length_tolerance_mm` or more away from the instrument's expected one."""
    full = l2n(np.asarray(full, np.float32).reshape(-1))
    tip = l2n(np.asarray(tip, np.float32).reshape(-1))
    scores = []
    for instrument_id, bank in banks.items():
        if not len(bank["full"]):
            continue
        s_full = float(np.max(l2n(bank["full"]) @ full))
        s_tip = float(np.max(l2n(bank["tip"]) @ tip))
        score = (w_full * s_full + w_tip * s_tip) / (w_full + w_tip)
        expected = (expected_mm or {}).get(instrument_id)
        if measured_mm is not None and expected:
            score -= w_length * min(1.0, abs(measured_mm - expected) / length_tolerance_mm)
        scores.append((instrument_id, round(score, 4)))
    return sorted(scores, key=lambda s: -s[1])


def verdict(scores: list[tuple[str, float]], floor: float = 0.6, margin: float = 0.04) -> dict:
    """VERIFIED only when the best score clears `floor` and beats the
    runner-up by `margin`; otherwise UNVERIFIED, with the best guess kept
    for a person to check, never a silent wrong name."""
    if not scores:
        return {"status": "UNVERIFIED", "instrument_id": None, "best_guess": None, "score": 0.0, "margin": 0.0,
                "reason": "nothing enrolled to compare with"}
    best_id, best = scores[0]
    second = scores[1][1] if len(scores) > 1 else None
    gap = best - second if second is not None else best
    out = {"best_guess": best_id, "score": best, "margin": round(gap, 4), "runner_up": scores[1][0] if len(scores) > 1 else None}
    if best < floor:
        return {**out, "status": "UNVERIFIED", "instrument_id": None, "reason": f"similarity {best:.2f} < {floor:.2f}"}
    if second is not None and gap < margin:
        return {**out, "status": "UNVERIFIED", "instrument_id": None, "reason": f"margin {gap:.3f} < {margin:.3f}"}
    return {**out, "status": "VERIFIED", "instrument_id": best_id, "reason": ""}


# ------------------------------------------------------------------ the frozen embedder

class Dinov2Embedder:
    """DINOv2 ViT-S/14 (torch.hub, frozen): one L2-normalised vector per
    picture. Loaded on first use, off the live loop; ~22M parameters.

    torch.hub runs the repository's code, so it is pinned to one commit: a
    later change to that repository never runs here by itself."""

    REPO = "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"

    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, name: str = "dinov2_vits14", size: int = 224):
        self.name, self.size = name, size
        self.model = None
        self.lock = threading.Lock()

    def load(self):
        if self.model is None:
            import torch

            # skip_validation: torch.hub only takes a branch or tag head as valid.
            model = torch.hub.load(self.REPO, self.name, trust_repo=True, skip_validation=True, verbose=False)
            self.model = model.eval()
        return self.model

    def prepare(self, image: np.ndarray) -> np.ndarray:
        """BGR picture -> square, padded with grey (the aspect kept), RGB, normalised, CHW."""
        import cv2

        h, w = image.shape[:2]
        k = self.size / max(h, w)
        resized = cv2.resize(image, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
        canvas = np.full((self.size, self.size, 3), 128, np.uint8)
        y0, x0 = (self.size - resized.shape[0]) // 2, (self.size - resized.shape[1]) // 2
        canvas[y0 : y0 + resized.shape[0], x0 : x0 + resized.shape[1]] = resized
        rgb = canvas[:, :, ::-1].astype(np.float32) / 255.0
        return ((rgb - self.MEAN) / self.STD).transpose(2, 0, 1)

    def embed(self, images: list[np.ndarray]) -> np.ndarray:
        import torch

        with self.lock:
            model = self.load()
            batch = torch.from_numpy(np.stack([self.prepare(i) for i in images]))
            with torch.inference_mode():
                out = model(batch)
        return l2n(out.numpy())
