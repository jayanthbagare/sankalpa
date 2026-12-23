"""The boxes of an instrument someone asked for by name ("track the Allis",
"where is the trocar?").

The live loop misses most of a real tray (src/closer.py says why), so what was
asked for is found by the count's close look, compared with every instrument of
the kit: with only the one asked for to compare with, a look-alike would pass
for it. A close look takes seconds; between two of them each box follows its
own piece of the picture, and is not drawn when that piece is not there.

numpy and OpenCV only, no model: tested in tests/test_tracker.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HALF = 2  # pieces of the picture are compared at half size
MARGIN = 10  # pixels around a tool that are followed with it
REACH = 48  # how far a tool may move between two frames, in pixels
SAME = 0.6  # correlation under which the piece is not there any more


@dataclass
class Spot:
    """One outline that is, or may be, what was asked for."""

    instrument_id: str
    name: str
    sure: bool  # VERIFIED; else only the best guess, for a person to check
    box: tuple[float, float, float, float]  # in the picture's pixels
    patch: np.ndarray = None
    seen: bool = True  # its piece was found in the newest frame


def spots_from(image: np.ndarray, chosen: list, asked: list[str], name_of) -> list[Spot]:
    """The outlines a close look chose (`closer.choose`) that are, or look
    most like, an instrument asked for."""
    small = gray(image)
    out = []
    for look in chosen:
        v = look.verdict or {}
        sure = v.get("status") == "VERIFIED"
        instrument = v.get("instrument_id") if sure else v.get("best_guess")
        if instrument in asked:
            out.append(Spot(instrument, name_of(instrument), sure, tuple(look.box), piece(small, look.box)[0]))
    return out


def gray(image: np.ndarray) -> np.ndarray:
    import cv2

    small = cv2.resize(image, (image.shape[1] // HALF, image.shape[0] // HALF), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def piece(small: np.ndarray, box, more: int = 0) -> tuple[np.ndarray, int, int]:
    """The part of the half-size picture around a box, and where it starts."""
    x, y, w, h = box
    grow = MARGIN + more
    x0, y0 = max(0, int((x - grow) / HALF)), max(0, int((y - grow) / HALF))
    x1, y1 = int((x + w + grow) / HALF), int((y + h + grow) / HALF)
    return small[y0:y1, x0:x1].copy(), x0, y0


def follow(spots: list[Spot], image: np.ndarray) -> None:
    """Move each box to where its piece of the picture is now."""
    import cv2

    if not spots:
        return
    small = gray(image)
    for s in spots:
        around, _, _ = piece(small, s.box, REACH)
        if s.patch is None or around.shape[0] < s.patch.shape[0] or around.shape[1] < s.patch.shape[1] or min(s.patch.shape) < 4:
            s.seen = False
            continue
        _, best, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(around, s.patch, cv2.TM_CCOEFF_NORMED))
        s.seen = best >= SAME
        if s.seen:
            _, ax, ay = piece(small, s.box, REACH)
            _, px, py = piece(small, s.box)
            s.box = (s.box[0] + (ax + dx - px) * HALF, s.box[1] + (ay + dy - py) * HALF, s.box[2], s.box[3])


def summary(asked: list[str], spots: list[Spot], unnamed: int, name_of) -> str:
    """What the close look found, for the picture and to be said aloud. "Not
    seen" is never "not there": what nobody could name may be it."""
    parts = []
    for i in asked:
        sure = sum(1 for s in spots if s.instrument_id == i and s.sure)
        maybe = sum(1 for s in spots if s.instrument_id == i and not s.sure)
        said = f"{sure} in view" if sure else ""
        if maybe:
            said += (", " if said else "") + f"{maybe} to check"
        if not said:
            said = "not seen" + (f", and {unnamed} here could not be identified" if unnamed else "")
        parts.append(f"{name_of(i)}: {said}")
    return "; ".join(parts)
