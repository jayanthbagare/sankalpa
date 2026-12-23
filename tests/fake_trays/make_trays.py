#!/usr/bin/env python3
"""Fake pre-op and post-op tray videos, for testing Sankalpa's count.

    python tests/fake_trays/make_trays.py --photos DIR --out DIR [--only 02_one_missing] [--stills]

Real photos of single instruments (on a plain background) are cut out and laid
on a drawn tray: clean and tidy before the operation, bloodied and untidy
after it. What lies on each tray is written beside its video, so a count can
be marked right or wrong. The photos and videos are not kept in git.

Needs numpy, OpenCV and the ffmpeg program. See README.md in this folder.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
W, H = 1920, 1080
PX_PER_MM = 3.2  # the picture shows about 60 x 34 cm
FPS, SECONDS = 25, 8
SWAY_PX = 3.0  # how far the picture drifts, as from a camera on an arm


# ------------------------------------------------------------------ cutting an instrument out of its photo

def background_distance(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(how far each pixel is from the photo's smooth background, the signed
    Lab difference). The background is a cubic surface fitted to the pixels
    that agree with it."""
    h, w = image.shape[:2]
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = xx / w - 0.5, yy / h - 0.5
    terms = np.stack([np.ones_like(x), x, y, x * x, y * y, x * y, x**3, y**3, x * x * y, x * y * y], -1).reshape(-1, 10)
    flat = lab.reshape(-1, 3)
    ok = np.ones(len(flat), bool)
    for _ in range(6):
        some = np.flatnonzero(ok)[::37]
        fit, *_ = np.linalg.lstsq(terms[some], flat[some], rcond=None)
        diff = flat - terms @ fit
        dist = np.sqrt((diff[:, 0] * 0.7) ** 2 + (diff[:, 1] * 2) ** 2 + (diff[:, 2] * 2) ** 2)
        ok = dist < max(4.0, 2.5 * float(np.median(dist[ok])))
    return dist.reshape(h, w), diff.reshape(h, w, 3)


def polygon(points: list, shape: tuple) -> np.ndarray:
    """A mask of a shape given in fractions of the photo's width and height."""
    h, w = shape[:2]
    return cv2.fillPoly(np.zeros((h, w), np.uint8), [np.int32([[x * w, y * h] for x, y in points])], 255)


def cut_out(photo: np.ndarray, size: int = 1600, erase: list = (), solid: list = ()) -> list[np.ndarray]:
    """Every instrument in the photo as a BGRA picture, left to right.
    Soft shadows are left behind; holes (finger rings) are see-through.
    `erase`: polygons in which writing is wiped off (an owner's name).
    `solid`: polygons without holes, where bright steel looks like background."""
    k = min(1.0, size / max(photo.shape[:2]))
    image = cv2.resize(photo, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else photo.copy()
    for points in erase:
        where = cv2.GaussianBlur(polygon(points, image.shape), (0, 0), 3)[..., None] / 255.0
        image = (image * (1 - where) + cv2.medianBlur(image, 61) * where).astype(np.uint8)
    filled = np.zeros(image.shape[:2], bool)
    for points in solid:
        filled |= polygon(points, image.shape) > 0
    dist, diff = background_distance(image)
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grad = cv2.magnitude(cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1))
    near_edge = cv2.dilate((grad > 60).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    shadow = (diff[..., 0] < 0) & (diff[..., 0] > -45) & (np.abs(diff[..., 1]) < 3) & (np.abs(diff[..., 2]) < 4) & ~near_edge
    mask = (((dist > 14) & ~shadow) | (grad > 60)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    # What is enclosed is a hole only when it looks like the background.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(255 - mask, connectivity=4)
    edge = set(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]).tolist())
    for i in range(1, n):
        if i not in edge:
            region = labels == i
            area = stats[i, cv2.CC_STAT_AREA]
            in_shade = area < 6000 and float(np.median(diff[..., 0][region])) > -25 and float(np.mean(shadow[region])) > 0.5
            if area < 120 or filled[region].mean() > 0.5 or (float(np.median(dist[region])) > 7 and not in_shade):
                mask[region] = 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    least = 0.12 * max((stats[i, cv2.CC_STAT_AREA] for i in range(1, n)), default=0)
    pieces = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < max(1500, least):
            continue
        alpha = (labels == i).astype(np.uint8) * 255
        alpha = cv2.GaussianBlur(cv2.erode(alpha, np.ones((3, 3), np.uint8)), (3, 3), 0)
        p = 4
        box = np.s_[max(0, y - p):y + h + p, max(0, x - p):x + w + p]
        pieces.append((x, np.dstack([image[box], alpha[box]])))
    return [piece for _, piece in sorted(pieces, key=lambda q: q[0])]


def upright(piece: np.ndarray, tip: str) -> np.ndarray:
    """Turned so that its long axis stands up and its working end is on top."""
    ys, xs = np.nonzero(piece[..., 3] > 128)
    points = np.stack([xs, ys], 1).astype(np.float32)
    centre = points.mean(0)
    axis = np.linalg.eigh(np.cov((points - centre).T))[1][:, 1]
    want = np.array({"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}[tip], np.float32)
    if axis @ want < 0:
        axis = -axis
    turned = turn(piece, float(np.degrees(np.arctan2(axis[0], -axis[1]))))
    ys, xs = np.nonzero(turned[..., 3] > 8)
    return turned[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def turn(piece: np.ndarray, degrees: float, scale: float = 1.0) -> np.ndarray:
    """Turned anticlockwise and scaled, on a canvas that holds all of it."""
    h, w = piece.shape[:2]
    if scale < 0.6:  # warpAffine alone would alias
        piece = cv2.resize(piece, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
        h, w = piece.shape[:2]
        scale = 1.0
    m = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, scale)
    c, s = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(np.ceil(w * c + h * s)) + 2, int(np.ceil(w * s + h * c)) + 2
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    alpha = piece[..., 3:].astype(np.float32) / 255
    pre = np.dstack([piece[..., :3] * alpha, piece[..., 3]]).astype(np.float32)
    out = cv2.warpAffine(pre, m, (nw, nh), flags=cv2.INTER_LINEAR)
    a = np.maximum(out[..., 3:] / 255, 1e-3)
    return np.dstack([np.clip(out[..., :3] / a, 0, 255), out[..., 3]]).astype(np.uint8)


# ------------------------------------------------------------------ blood and dirt

def noise(shape: tuple[int, int], scale: float, rng: np.random.Generator, octaves: int = 4) -> np.ndarray:
    """Cloudy noise, 0-1, with features about `scale` pixels wide."""
    h, w = shape
    total, weight = np.zeros((h, w), np.float32), 1.0
    for _ in range(octaves):
        gh, gw = max(2, int(h / scale) + 2), max(2, int(w / scale) + 2)
        total += weight * cv2.resize(rng.random((gh, gw), np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        weight, scale = weight / 2, max(1.0, scale / 2)
    low, high = np.percentile(total[::4, ::4], (1, 99))
    return np.clip((total - low) / max(1e-6, high - low), 0, 1)


FRESH = np.array([2.5, 2.8, 0.62], np.float32)  # how strongly a film takes out blue, green and red light
DRIED = np.array([3.0, 2.5, 1.15], np.float32)


def stain(image: np.ndarray, film: np.ndarray, dried: np.ndarray | float, gloss: float) -> np.ndarray:
    """`image` seen through a film of blood (its thickness per pixel; 1 is
    nearly opaque): thin is a red tint, thick is dark, wet edges shine."""
    dried = np.broadcast_to(np.asarray(dried, np.float32), film.shape)[..., None]
    film = film.astype(np.float32)
    absorb = FRESH * (1 - dried) + DRIED * dried
    out = image.astype(np.float32) * np.exp(-absorb * film[..., None])
    # Blood scatters a little red of its own, so it is never black.
    out += np.array([10, 6, 52], np.float32) * (1 - np.exp(-1.6 * film))[..., None] * (1 - 0.45 * dried)
    if gloss:
        soft = cv2.GaussianBlur(film, (0, 0), 1.6)
        slope = cv2.Sobel(soft, cv2.CV_32F, 1, 0) + cv2.Sobel(soft, cv2.CV_32F, 0, 1)
        out += (np.clip(slope - 0.35, 0, 1) * gloss * (1 - dried[..., 0]) * 170)[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def soil(piece: np.ndarray, amount: float, rng: np.random.Generator) -> np.ndarray:
    """An upright instrument after use: blood mostly at the working end,
    smears where a glove held it, some of it dried, and bone dust."""
    h, w = piece.shape[:2]
    down = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    reach = 0.25 + 0.45 * amount * rng.uniform(0.7, 1.2)
    tip = np.clip(1.15 - down / reach, 0, 1)
    grip = np.exp(-(((down - rng.uniform(0.6, 0.85)) / 0.12) ** 2)) * rng.uniform(0.2, 0.8)
    cover = np.clip(0.12 + 0.85 * tip + 0.45 * grip, 0, 1) * (0.45 + 0.55 * amount)
    blotch = 0.65 * noise((h, w), 55, rng) + 0.35 * noise((h, w), 12, rng)
    film = np.clip((blotch - (1 - cover)) * 3.2, 0, 1.5) * (0.35 + 0.9 * noise((h, w), 30, rng, 2))
    streak = cv2.resize(rng.random((max(2, h // 90), max(2, w // 3)), np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    film += 0.45 * np.clip(streak - 0.62, 0, 1) * cover  # wiped along its length
    film += 0.02 * amount
    dried = np.clip(noise((h, w), 80, rng, 2) * 1.6 - 0.5, 0, 1)
    out = stain(piece[..., :3], film, dried, gloss=0.9)
    dust = (noise((h, w), 5, rng, 2) > 0.93) & (rng.random((h, w)) < 0.7) & (film > 0.15)
    out[dust] = (0.45 * out[dust] + 0.55 * np.array([165, 190, 205])).astype(np.uint8)
    return np.dstack([out, piece[..., 3]])


def swab(rng: np.random.Generator) -> np.ndarray:
    """A used gauze swab, upright BGRA, about 7 cm: not an instrument, never counted."""
    n = int(72 * PX_PER_MM)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    weave = 6 * (np.sin(xx * 1.9) + np.sin(yy * 1.9))
    folds = 60 * (noise((n, n), 60, rng) - 0.5)
    base = np.clip(np.array([222, 228, 230], np.float32) + (weave + folds)[..., None], 0, 255).astype(np.uint8)
    film = np.clip((noise((n, n), 90, rng) - 0.35) * 2.4, 0, 1.2)
    angle = np.arctan2(yy - n / 2, xx - n / 2)
    radius = n * (0.40 + 0.035 * np.sin(3 * angle + rng.uniform(0, 6)) + 0.03 * np.sin(7 * angle + rng.uniform(0, 6)))
    square = np.maximum(np.abs(xx - n / 2), np.abs(yy - n / 2))
    alpha = cv2.GaussianBlur(np.where(square < radius, 255, 0).astype(np.uint8), (3, 3), 0)
    return np.dstack([stain(base, film, 0.35, 0.0), alpha])


# ------------------------------------------------------------------ the tray

def draw_surface(rng: np.random.Generator, blood: float = 0.0) -> np.ndarray:
    """A steel tray lined with a blue drape; `blood` adds drips and pools."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    drape = np.full((H, W, 3), (140, 98, 48), np.float32)
    weave = 3.0 * (np.sin(xx * 1.7) * np.sin(yy * 1.7)) + rng.normal(0, 3.0, (H, W)).astype(np.float32)
    creases = 26 * (noise((H, W), 420, rng, 3) - 0.5) + 14 * (noise((H, W), 120, rng, 2) - 0.5)
    drape = np.clip(drape * (1 + (creases / 100)[..., None]) + weave[..., None], 0, 255).astype(np.uint8)
    if blood:
        film = np.clip((noise((H, W), 260, rng) - (1.02 - 0.22 * blood)) * 5, 0, 0.9)
        for _ in range(int(20 + 70 * blood)):
            x, y = int(rng.uniform(0, W)), int(rng.uniform(0, H))
            r = float(np.clip(rng.lognormal(1.5, 0.7), 2, 26))
            size = (max(1, int(r)), max(1, int(r * rng.uniform(0.6, 1.0))))
            cv2.ellipse(film, (x, y), size, float(rng.uniform(0, 180)), 0, 360, float(rng.uniform(0.5, 1.1)), -1, cv2.LINE_AA)
        drape = stain(drape, cv2.GaussianBlur(film, (0, 0), 1.4), np.clip(noise((H, W), 300, rng, 2) - 0.3, 0, 1), 0.25)
    rim = 34
    inside = np.minimum(np.minimum(xx, W - 1 - xx), np.minimum(yy, H - 1 - yy))
    steel = 168 + 34 * np.sin(inside / rim * np.pi) + 8 * np.sin((xx + yy) / 90)
    edge = np.clip((rim - inside) / 2, 0, 1)[..., None]
    shade = 1 - 0.35 * np.exp(-np.clip(inside - rim, 0, None) / 16)
    out = drape * shade[..., None] * (1 - edge) + np.dstack([steel * 1.0, steel * 0.99, steel * 0.96]) * edge
    return np.clip(out, 0, 255).astype(np.uint8)


def paste(scene: np.ndarray, piece: np.ndarray, x: int, y: int) -> None:
    """Lay a piece on the scene with its shadow, in place."""
    ph, pw = piece.shape[:2]
    pad = 18
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + pw + pad), min(H, y + ph + pad)
    alpha = np.zeros((ph + 2 * pad, pw + 2 * pad), np.uint8)
    alpha[pad:pad + ph, pad:pad + pw] = piece[..., 3]
    colour = np.zeros((*alpha.shape, 3), np.uint8)
    colour[pad:pad + ph, pad:pad + pw] = piece[..., :3]
    cast = cv2.GaussianBlur(np.roll(alpha, (7, 5), (0, 1)), (0, 0), 5).astype(np.float32) / 255
    touch = cv2.GaussianBlur(alpha, (0, 0), 2).astype(np.float32) / 255
    dark = 1 - np.maximum(0.42 * cast, 0.35 * touch)
    cut = np.s_[y0 - (y - pad):y1 - (y - pad), x0 - (x - pad):x1 - (x - pad)]
    a = (alpha[cut].astype(np.float32) / 255)[..., None]
    under = scene[y0:y1, x0:x1] * dark[cut][..., None]
    scene[y0:y1, x0:x1] = np.clip(under * (1 - a) + colour[cut] * a, 0, 255).astype(np.uint8)


Q = 4  # placing is worked out on a quarter-size map


def footprint(piece: np.ndarray, gap: int) -> np.ndarray:
    """Where a piece must not touch another, quarter size. Finger rings count as filled."""
    h, w = piece.shape[:2]
    small = cv2.resize(piece[..., 3], (w // Q + 1, h // Q + 1), interpolation=cv2.INTER_AREA)
    small = cv2.copyMakeBorder(small, gap, gap, gap, gap, cv2.BORDER_CONSTANT, value=0)
    contours, _ = cv2.findContours((small > 20).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = cv2.drawContours(np.zeros_like(small), contours, -1, 1, -1)
    return cv2.dilate(filled, np.ones((2 * gap + 1, 2 * gap + 1), np.uint8)) > 0


def arrange(pieces: list[np.ndarray], tidy: bool, rng: np.random.Generator, gap: int = 3) -> list[tuple[np.ndarray, int, int]]:
    """Lay every piece on the tray, none touching another: (turned piece, x, y) in the order given.
    Tidy: side by side, nearly straight. Untidy: at any angle that fits."""
    order = sorted(range(len(pieces)), key=lambda i: -pieces[i].shape[0] * pieces[i].shape[1])
    edge = 44 // Q
    for attempt in range(40):
        taken = np.ones((H // Q, W // Q), np.float32)
        taken[edge:-edge, edge:-edge] = 0
        done: dict[int, tuple[np.ndarray, int, int]] = {}
        for i in order:
            for k in range(12):
                spread = 3 if tidy else 14 + 5 * k
                angle = rng.normal(0, spread) + (180 if rng.random() < (0.25 if tidy else 0.5) else 0)
                piece = turn(pieces[i], angle)
                mark = footprint(piece, gap).astype(np.float32)
                mh, mw = mark.shape
                if mh > taken.shape[0] or mw > taken.shape[1]:
                    continue
                # Every place where it touches nothing, all at once.
                gy, gx = np.nonzero(cv2.matchTemplate(taken, mark, cv2.TM_CCORR) < 0.5)
                if not len(gx):
                    continue
                # Fill from the left, loosely, so that room is left for the rest.
                pick = int(np.argmin(gx + rng.uniform(0, 6 if tidy else 80, len(gx))))
                x0, y0 = int(gx[pick]), int(gy[pick])
                taken[y0:y0 + mh, x0:x0 + mw] = np.maximum(taken[y0:y0 + mh, x0:x0 + mw], mark)
                done[i] = (piece, (x0 + gap) * Q, (y0 + gap) * Q)
                break
            else:
                break
        if len(done) == len(pieces):
            # The whole group to the middle of the tray.
            free = W - 44 - max(x + p.shape[1] for p, x, _ in done.values())
            return [(done[i][0], done[i][1] + max(0, free // 2), done[i][2]) for i in range(len(pieces))]
    raise RuntimeError(f"{len(pieces)} pieces do not fit on the tray without touching")


def lay_across(top: np.ndarray, under: tuple[np.ndarray, int, int], rng: np.random.Generator) -> tuple[np.ndarray, int, int]:
    """`top` crossing the middle of a piece that already lies there."""
    piece, x, y = under
    turned = turn(top, float(rng.choice([-1, 1]) * rng.uniform(35, 60)))
    h, w = turned.shape[:2]
    cx, cy = x + piece.shape[1] / 2, y + piece.shape[0] / 2
    return turned, int(np.clip(cx - w / 2, 44, W - 44 - w)), int(np.clip(cy - h / 2, 44, H - 44 - h))


# ------------------------------------------------------------------ a tray, its truth and its video

class Kit:
    def __init__(self, path: Path, photos: Path):
        self.data = json.loads(path.read_text(encoding="utf-8"))
        self.instruments = {i["id"]: i for i in self.data["instruments"]}
        self.pieces: dict[str, list[np.ndarray]] = {}
        cache: dict[str, list[np.ndarray]] = {}
        for ident, ins in self.instruments.items():
            views = []
            for view in ins["views"]:
                name = view["photo"]
                if name not in cache:
                    photo = cv2.imread(str(photos / name))
                    if photo is None:
                        raise SystemExit(f"no photo {photos / name}")
                    cache[name] = cut_out(photo, erase=view.get("erase", ()), solid=view.get("solid", ()))
                found = cache[name]
                if "piece" not in view and len(found) != 1:
                    raise SystemExit(f"{name}: {len(found)} things found; say which with \"piece\"")
                piece = upright(found[view.get("piece", 0)], view.get("tip", ins["tip"]))
                views.append(turn(piece, 0, ins["length_mm"] * PX_PER_MM / piece.shape[0]))
            self.pieces[ident] = views

    def pre_items(self) -> list[str]:
        return [i for i, ins in self.instruments.items() for _ in range(ins.get("count", 1))]


def post_items(pre: list[str], scenario: dict) -> list[str]:
    out = list(pre)
    for gone in scenario.get("remove", []):
        out.remove(gone)
    return out + list(scenario.get("add", []))


def expected_diff(pre: list[str], post: list[str]) -> dict:
    a, b = Counter(pre), Counter(post)
    return {"missing": dict(sorted((a - b).items())), "extra": dict(sorted((b - a).items()))}


def build(kit: Kit, items: list[str], rng: np.random.Generator, tidy: bool, dirt: float = 0.0, swabs: int = 0,
          pile: list | None = None) -> tuple[np.ndarray, list[dict]]:
    """One tray picture, and what lies where on it."""
    seen: Counter = Counter()
    pieces = []
    for ident in items:
        views = kit.pieces[ident]
        # Before the operation the first view; afterwards it may lie on its other side.
        k = seen[ident] % len(views) if tidy or rng.random() < 0.5 else int(rng.integers(len(views)))
        seen[ident] += 1
        pieces.append(soil(views[k], dirt * rng.uniform(0.7, 1.2), rng) if dirt else views[k])
    tops = {items.index(top): items.index(under) for top, under in pile or []}
    flat = [i for i in range(len(items)) if i not in tops]
    extras = [swab(rng) for _ in range(swabs)]
    laid = arrange([pieces[i] for i in flat] + extras, tidy, rng)
    where = dict(zip(flat, laid))
    for top, under in tops.items():
        where[top] = lay_across(pieces[top], where[under], rng)
    scene = draw_surface(rng, dirt)
    for piece, x, y in laid[len(flat):]:
        paste(scene, piece, x, y)
    truth, solid = [], []
    for i in flat + list(tops):
        piece, x, y = where[i]
        paste(scene, piece, x, y)
        ys, xs = np.nonzero(piece[..., 3] > 128)
        truth.append({"id": items[i], "name": kit.instruments[items[i]]["name"],
                      "box": [int(x + xs.min()), int(y + ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1],
                      "in_pile": False})
        solid.append(np.zeros((H, W), bool))
        solid[-1][y:y + piece.shape[0], x:x + piece.shape[1]] = piece[..., 3] > 128
    # Whatever the ones on top really touch is part of the pile, planned or not.
    for t in range(len(flat), len(truth)):
        for u in range(t):
            if (solid[t] & solid[u]).any():
                truth[t]["in_pile"] = truth[u]["in_pile"] = True
    return scene, truth


def film(scene: np.ndarray, path: Path, rng: np.random.Generator) -> None:
    """The picture as a camera above the tray would give it: a slow drift,
    lamp flicker, a passing soft shadow and sensor noise. It loops without a
    jump, because the tracker plays a file over and over."""
    grain = [rng.normal(0, 2.2, (H // 2, W // 2, 1)).astype(np.float32) for _ in range(6)]
    grain = [cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.int16) for g in grain]
    grain = [np.dstack([g] * 3) for g in grain]
    yy, xx = np.mgrid[0:H // 8, 0:W // 8].astype(np.float32)
    phase = rng.uniform(0, 2 * np.pi, 4)
    big = cv2.copyMakeBorder(cv2.GaussianBlur(scene, (3, 3), 0), 8, 8, 8, 8, cv2.BORDER_REFLECT)
    command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS),
               "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    out = subprocess.Popen(command, stdin=subprocess.PIPE)
    n = FPS * SECONDS
    for f in range(n):
        a = 2 * np.pi * f / n
        dx, dy = SWAY_PX * np.sin(a + phase[0]), SWAY_PX * 0.7 * np.sin(2 * a + phase[1])
        m = np.float32([[1, 0, 8 + dx], [0, 1, 8 + dy]])
        frame = cv2.warpAffine(big, m, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        cx, cy = W / 16 * (1 + 0.7 * np.cos(a + phase[2])), H / 16 * (1 + 0.7 * np.sin(a + phase[3]))
        light = 1.03 - 0.10 * np.exp(-(((xx - cx) / 60) ** 2 + ((yy - cy) / 45) ** 2)) + 0.012 * np.sin(5 * a)
        light = cv2.resize((light * 128).astype(np.uint8), (W, H), interpolation=cv2.INTER_LINEAR)
        frame = cv2.multiply(frame, cv2.merge([light] * 3), scale=1 / 128)
        frame = cv2.add(frame, grain[f % len(grain)], dtype=cv2.CV_8U)
        out.stdin.write(frame.tobytes())
    out.stdin.close()
    if out.wait():
        raise RuntimeError(f"ffmpeg failed on {path}")


def teach_pictures(kit: Kit, folder: Path, rng: np.random.Generator, shots: int = 4) -> None:
    """Each instrument alone on the clean tray, turned `shots` ways: what
    `sankalpa enroll` would see. boxes.json has x1, y1, x2, y2 for each."""
    folder.mkdir(parents=True, exist_ok=True)
    surface, boxes = draw_surface(rng), {}
    for ident, views in kit.pieces.items():
        for k in range(shots):
            piece = turn(views[k % len(views)], 360 * k / shots / 2 + rng.uniform(-12, 12))
            h, w = piece.shape[:2]
            x = int(np.clip(W / 2 - w / 2 + rng.uniform(-200, 200), 44, W - 44 - w))
            y = int(np.clip(H / 2 - h / 2 + rng.uniform(-60, 60), 44, max(45, H - 44 - h)))
            scene = surface.copy()
            paste(scene, piece, x, y)
            name = f"{ident}_{k + 1}.jpg"
            cv2.imwrite(str(folder / name), scene, [cv2.IMWRITE_JPEG_QUALITY, 80])
            ys, xs = np.nonzero(piece[..., 3] > 128)
            boxes[name] = {"id": ident, "box": [int(x + xs.min()), int(y + ys.min()), int(x + xs.max()) + 1, int(y + ys.max()) + 1]}
    (folder / "boxes.json").write_text(json.dumps(boxes, indent=1))


def make(kit: Kit, scenario: dict, number: int, seed: int, out: Path, stills_only: bool) -> dict:
    cv2.setNumThreads(1)  # one process per scenario already
    rng = np.random.default_rng([seed, number])
    folder = out / scenario["id"]
    folder.mkdir(parents=True, exist_ok=True)
    pre = kit.pre_items()
    post = post_items(pre, scenario)
    record = {"id": scenario["id"], "about": scenario["about"], "kit": kit.data["kit"], "seed": seed, "px_per_mm": PX_PER_MM,
              "boxes_drift_px": SWAY_PX, "expected": {**expected_diff(pre, post), "pile": bool(scenario.get("pile"))}}
    for phase, items, options in (
        ("pre", pre, {"tidy": True}),
        ("post", post, {"tidy": False, "dirt": scenario.get("soil", 0.5), "swabs": scenario.get("swabs", 0), "pile": scenario.get("pile")}),
    ):
        scene, truth = build(kit, items, rng, **options)
        cv2.imwrite(str(folder / f"{phase}.jpg"), scene, [cv2.IMWRITE_JPEG_QUALITY, 93])
        if not stills_only:
            film(scene, folder / f"{phase}.mp4", rng)
        record[phase] = {"total": len(items), "counts": dict(sorted(Counter(items).items())), "items": truth}
    (folder / "truth.json").write_text(json.dumps(record, indent=1))
    return record


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--photos", type=Path, required=True, help="folder with the instrument photos named in the kit file")
    parser.add_argument("--out", type=Path, required=True, help="where the videos go")
    parser.add_argument("--kit", type=Path, default=HERE / "kit.json")
    parser.add_argument("--only", action="append", help="one scenario id; may be repeated")
    parser.add_argument("--seed", type=int, default=1, help="another seed lays and bloodies every tray differently")
    parser.add_argument("--stills", action="store_true", help="pictures only, no videos")
    args = parser.parse_args(argv)
    kit = Kit(args.kit, args.photos)
    scenarios = [(n, s) for n, s in enumerate(kit.data["scenarios"]) if not args.only or s["id"] in args.only]
    if not scenarios:
        parser.error("no such scenario")
    teach_pictures(kit, args.out / "teach", np.random.default_rng(args.seed))
    # Not forked: OpenCV's threads do not survive a fork, and it would hang.
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(make, kit, s, n, args.seed, args.out, args.stills) for n, s in scenarios]
        for job in jobs:
            r = job.result()
            print(f"{r['id']}: pre {r['pre']['total']}, post {r['post']['total']}, expected {r['expected']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
