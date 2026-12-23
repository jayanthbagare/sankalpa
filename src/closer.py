"""The close look a tray count is taken from.

The live loop looks at a small picture with a high bar, to keep its pace and
never flash a box on nothing. That bar loses most of a real tray: bright steel
under theatre light, thin drills, anything soiled. So a count looks at its one
picture again, large and with a low bar (`tracker_count_size`,
`tracker_count_confidence`), which finds nearly every instrument, but several
times over: whole, in parts, and two together as one.

`choose` sorts that out with what the look-alike check (Tier B) says of each
outline. An outline explains the tray better the more of it is one enrolled
tool, whole: a part explains less, and two tools taken for one look like
neither. What the check cannot name is never dropped for that: when nothing
better covers it, it stays, UNVERIFIED, for a person.

numpy and OpenCV only, no model: tested in tests/test_tracker.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

SMALL = 4  # outlines are compared with each other at 1/4 of the picture's size
SURE = 0.8  # a look-alike score that alone leaves no doubt
SPECK = 0.05  # a piece of a mask smaller than this part of its largest is noise


@dataclass
class Look:
    """One outline of the close look, in the picture's pixels."""

    label: str
    instrument_id: str | None
    score: float  # the detector's
    mask: np.ndarray  # uint8 0 / 255, only the part of the picture at `at`
    at: tuple[int, int]
    box: tuple[float, float, float, float]  # x, y, w, h of the mask
    shape: dict
    small: np.ndarray = None  # the mask over the whole picture, at 1/SMALL
    verdict: dict = field(default_factory=dict)
    scores: list = field(default_factory=list)  # every instrument's, best first
    weight: float = 0.0


def clean(mask: np.ndarray, least: float = SPECK) -> tuple[np.ndarray, list[np.ndarray]]:
    """A mask without its specks, and its pieces, largest first."""
    import cv2

    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8))
    if n < 2:
        return np.zeros(mask.shape, np.uint8), []
    areas = stats[1:, cv2.CC_STAT_AREA]
    order = [i for i in np.argsort(-areas) if areas[i] >= least * areas.max()]
    return np.isin(labels, [i + 1 for i in order]).astype(np.uint8) * 255, [(labels == i + 1).astype(np.uint8) * 255 for i in order]


def looks_from(label: str, instrument_id: str | None, score: float, mask: np.ndarray, own: float = 0.25) -> list[Look]:
    """One detection's mask (the whole picture's size) as a `Look`; and each
    large piece of it as one too, when it comes in pieces: two tools side by
    side are often one mask, and only their pieces are tools."""
    import instruments as ins

    ys, xs = np.nonzero(mask)
    if len(xs) < 30:
        return []
    x0, y0 = int(xs.min()), int(ys.min())
    whole, pieces = clean(np.ascontiguousarray(mask[y0:int(ys.max()) + 1, x0:int(xs.max()) + 1]))
    total = int(np.count_nonzero(whole))
    parts = [p for p in pieces if np.count_nonzero(p) >= own * total] if len(pieces) > 1 else []
    out = []
    for m in [whole, *parts]:
        ys, xs = np.nonzero(m)
        if len(xs) < 30:
            continue
        a, b, c, d = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        m = np.ascontiguousarray(m[b:d, a:c])
        shape = ins.mask_shape(m)
        if shape is None or not shape.get("length"):
            continue
        at = (x0 + a, y0 + b)
        full = np.zeros((mask.shape[0] // SMALL + 1, mask.shape[1] // SMALL + 1), bool)
        ys, xs = np.nonzero(m)
        full[(ys + at[1]) // SMALL, (xs + at[0]) // SMALL] = True
        out.append(Look(label, instrument_id, float(score), m, at, (float(at[0]), float(at[1]), float(c - a), float(d - b)), shape, full))
    return out


def shared(a: Look, b: Look) -> tuple[float, float]:
    """How much two outlines have in common: of both together, and of the smaller."""
    both = int(np.count_nonzero(a.small & b.small))
    na, nb = int(np.count_nonzero(a.small)), int(np.count_nonzero(b.small))
    return both / max(1, na + nb - both), both / max(1, min(na, nb))


def distinct(looks: list[Look], same: float = 0.92) -> list[Look]:
    """The outlines without the ones found twice, the detector's surest kept:
    each one left is worth asking the look-alike check about."""
    kept: list[Look] = []
    for a in sorted(looks, key=lambda k: -k.score):
        if all(shared(a, b)[0] <= same for b in kept):
            kept.append(a)
    return kept


def cut(image: np.ndarray, look: Look, margin: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """The picture around one outline, and its mask there."""
    x, y, w, h = look.box
    x0, y0 = int(max(0, x - margin * w)), int(max(0, y - margin * h))
    x1, y1 = int(min(image.shape[1], x + w * (1 + margin))), int(min(image.shape[0], y + h * (1 + margin)))
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    top, left = look.at[1] - y0, look.at[0] - x0
    mask[top:top + look.mask.shape[0], left:left + look.mask.shape[1]] = look.mask
    return np.ascontiguousarray(image[y0:y1, x0:x1]), mask


# ------------------------------------------------------------------ size as evidence

def _range(norm: dict | None) -> tuple[float, float] | None:
    span = (norm or {}).get("length")
    return (float(span[0]), float(span[1])) if span and span[0] > 0 else None


def length_off(length: float, norm: dict | None, scale: float) -> float:
    """How far a length is from an instrument's own, as a log ratio; 0 within
    the range its enrolment views showed (a tool on its side looks shorter)."""
    span = _range(norm)
    if span is None or not length:
        return 0.0
    length = length / scale
    return 0.0 if span[0] <= length <= span[1] else min(abs(math.log(length / span[0])), abs(math.log(length / span[1])))


def tray_scale(looks: list[Look], norms: dict[str, dict | None], sure: float = SURE, least: int = 3) -> float | None:
    """How large this tray's picture shows things against the enrolment's,
    from the tools whose looks alone leave no doubt: the camera may hang
    higher than it did then. None when too few say, or when they disagree:
    then lengths prove nothing."""
    ratios = []
    for k in looks:
        span = _range(norms.get(k.verdict.get("instrument_id")))
        if k.verdict.get("status") == "VERIFIED" and k.verdict["score"] >= sure and span and span[0] >= 0.9 * span[1]:
            ratios.append(k.shape["length"] / span[1])
    if len(ratios) < least:
        return None
    middle = float(np.median(ratios))
    agree = sum(1 for r in ratios if abs(math.log(r / middle)) < 0.1)
    return middle if agree >= max(least, 0.5 * len(ratios)) else None


def area_off(area: float, norm: dict | None, scale: float) -> float:
    """The same for the area, as a length (its square root), so that of two
    tools of one length the broader is told from the narrower."""
    if not norm or not norm.get("area_max") or not area:
        return 0.0
    area = area / scale ** 2
    if norm["area_min"] <= area <= norm["area_max"]:
        return 0.0
    return min(abs(math.log(area / norm["area_min"])), abs(math.log(area / norm["area_max"]))) / 2


def ragged(look: Look, norm: dict | None) -> float:
    """How much less solid an outline is than any view of the tool: cloth,
    blood or a neighbour is in it, or a piece of the tool is not."""
    least = (norm or {}).get("solidity_min") or (norm or {}).get("solidity")
    return max(0.0, least - look.shape["solidity"]) if least else 0.0


def weigh_size(look: Look, norms: dict[str, dict | None], scale: float, floor: float, margin: float,
                 weight: float = 0.15, tolerance: float = 0.25, misfit: float = 0.1) -> None:
    """Take up to `weight` off each instrument whose size this is not, and
    judge again. Size may settle a tie between look-alikes (two drills); it
    never overrules the look: when it says another name, a person decides."""
    import instruments as ins

    if not look.scores:
        return
    by_look = look.scores[0][0]

    def off(i: str) -> float:
        return max(length_off(look.shape["length"], norms.get(i), scale), area_off(look.shape["area"], norms.get(i), scale))

    look.scores = sorted(((i, round(s - weight * min(1.0, off(i) / tolerance), 4)) for i, s in look.scores), key=lambda s: -s[1])
    look.verdict = {**look.verdict, **ins.verdict(look.scores, floor, margin)}
    if look.verdict["best_guess"] != by_look:
        look.verdict.update(status="UNVERIFIED", instrument_id=None, reason="its size is another instrument's")
    elif look.verdict["status"] == "VERIFIED" and off(by_look) > misfit:
        # Blood hides the look, and two retractors of one length differ by
        # little else than their width: the size must fit, too.
        look.verdict.update(status="UNVERIFIED", instrument_id=None, reason="its size does not fit")
    elif look.verdict["status"] == "VERIFIED" and ragged(look, norms.get(by_look)) > 0.2:
        # Something else is in the outline, so its size proves nothing.
        look.verdict.update(status="UNVERIFIED", instrument_id=None, reason="its outline is not clean")


# ------------------------------------------------------------------ which outlines are the tools

def explains(look: Look, norm: dict | None) -> float:
    """How much of the tray an outline explains as one whole tool: its area,
    up to one tool's, by how much it looks like that tool; less when it is
    clearly larger (two together) or smaller (a part) than any view of it."""
    area = look.shape["area"]
    sure = max(0.01, (look.verdict.get("score") or 0.0) - 0.3) * math.sqrt(max(0.0, look.score))
    if not norm or not norm.get("area"):
        return area * sure
    most, least = norm.get("area_max") or norm["area"], norm.get("area_min") or norm["area"]
    return min(area, most) * sure * min(1.0, most / area) * min(1.0, area / least) * (1.0 - 0.5 * ragged(look, norm))


def is_whole(look: Look, norm: dict | None, scale: float | None, sure: float = SURE) -> bool:
    """One tool beyond doubt: verified, and of its own size."""
    if look.verdict.get("status") != "VERIFIED" or look.verdict["score"] < sure or not norm or not norm.get("area"):
        return False
    ratio = look.shape["area"] / (norm.get("area_max") or norm["area"])
    return abs(math.log(ratio)) < 0.25 and (scale is None or length_off(look.shape["length"], norm, scale) < 0.1)


def choose(looks: list[Look], norms: dict[str, dict | None], floor: float, margin: float, use_size: bool = True,
           inside: float = 0.6, faint: float = 0.03) -> list[Look]:
    """One outline for each tool on the tray, out of the judged `looks`
    (each with its `verdict` and `scores`). Two outlines cannot both stand
    when one lies mostly inside the other, unless the inner one is, beyond
    doubt, another tool (a saw blade lying between a clamp's legs). One the
    detector is hardly sure of (below `faint`) stands only when it is a whole
    tool beyond doubt: such outlines are found in empty cloth, too."""
    scale = tray_scale(looks, norms) if use_size else None
    if scale is not None:
        for k in looks:
            weigh_size(k, norms, scale, floor, margin)
    for k in looks:
        k.weight = explains(k, norms.get(k.verdict.get("best_guess")))

    def clash(a: Look, b: Look) -> bool:
        of_both, of_smaller = shared(a, b)
        if of_both > 0.5:
            return True
        if of_smaller < inside:
            return False
        guess = a.verdict.get("best_guess")
        return not (guess != b.verdict.get("best_guess") and is_whole(a, norms.get(guess), scale))

    kept: list[Look] = []
    for a in sorted(looks, key=lambda k: -k.weight):
        if a.score < faint and not is_whole(a, norms.get(a.verdict.get("best_guess")), scale):
            continue
        if not any(clash(a, b) for b in kept):
            kept.append(a)
    return sorted(kept, key=lambda k: (k.box[0] + k.box[2] / 2, k.box[1]))


def heap(looks: list[Look]) -> set[int]:
    """Of the chosen outlines, the ones that look like tools lying across each
    other. The upper tool cuts the lower one's outline in pieces, so an
    outline nobody could verify touches at least two others, one of them not
    verified either. Tools that merely lie close are at most a pair of those."""
    import cv2

    amber = [k.verdict.get("status") != "VERIFIED" for k in looks]
    grown = [cv2.dilate(k.small.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0 for k in looks]
    beside: dict[int, set[int]] = {i: set() for i in range(len(looks))}
    for i in range(len(looks)):
        for j in range(i + 1, len(looks)):
            if (amber[i] or amber[j]) and np.count_nonzero(grown[i] & grown[j]) >= 12:
                beside[i].add(j)
                beside[j].add(i)
    out: set[int] = set()
    for i, near in beside.items():
        if amber[i] and len(near) >= 2 and any(amber[j] for j in near):
            out |= {i} | {j for j in near if amber[j]}
    return out


def only_one(looks: list[Look]) -> tuple[Look | None, int]:
    """While enrolling: the outline of the one thing on the mat, and how many
    separate things there seem to be. Nothing is known yet to compare with, so
    the detector's surest outline stands, or a larger one it is a part of."""
    kept: list[Look] = []
    for a in sorted(looks, key=lambda k: -k.score * math.sqrt(k.shape["area"])):
        if all(shared(a, b)[1] < 0.5 for b in kept):
            kept.append(a)
    if not kept:
        return None, 0
    top = kept[0].score * math.sqrt(kept[0].shape["area"])
    return kept[0], sum(1 for k in kept if k.score * math.sqrt(k.shape["area"]) >= 0.4 * top)
