"""Pre- and post-operative tray counts: an assistive cross-check, never the count.

Sankalpa's tray count is a verification aid used ALONGSIDE the mandatory
manual surgical count. It never replaces it, and nothing here is final until
a person confirms it (`sankalpa confirm`). When Sankalpa and the manual count
disagree, the manual count and the facility's discrepancy procedure win.

A count session is one JSON file, state/counts/<session_id>.json, with its
pictures in state/counts/<session_id>/:

  session_id, kit_name, status      OPEN -> PRE_LOCKED -> (DISCREPANCY ->) RECONCILED
  pre_op                            the opening count: tray picture, items
                                    (box, thumbnail, verdict), counts, and how
                                    they differ from the kit's expected counts
  post_op_attempts[]                each closing scan: its items, the diff
                                    against pre_op, resolution notes
  sign_offs[]                       who confirmed what, when (optional initials)
  last_seen                         instrument_id -> {timestamp, tray_zone}

Statuses only move forward when a person confirms (`confirm`), except that a
closing scan that does not match marks the session DISCREPANCY (and a later
matching one puts it back to PRE_LOCKED, still waiting for confirmation).

Everything here is plain Python (no numpy, no model): the gate, the window
that aggregates a count, the diff, the pile check, last-seen callouts and the
session store are tested in tests/test_tracker.py.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
COUNTS_DIR = PROJECT_DIR / "state" / "counts"

OPEN, PRE_LOCKED, DISCREPANCY, RECONCILED = "OPEN", "PRE_LOCKED", "DISCREPANCY", "RECONCILED"
STATUSES = (OPEN, PRE_LOCKED, DISCREPANCY, RECONCILED)
# A count that names no session only ever goes on with one this recent: an
# older one is most likely another patient's, left unreconciled.
SESSION_MAX_AGE_S = 24 * 3600.0

HANDS_MESSAGE = "Hands detected \u2014 clear tray to count"
OVERLAP_MESSAGE = "OVERLAPPING TOOLS \u2014 PLEASE SEPARATE"
ASSIST_NOTE = ("Assistive count verification aid only: it does not replace the mandatory manual count. "
               "If it disagrees with the manual count, the manual count and your discrepancy procedure win.")


def now_iso(t: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(t))


def clock(t: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(t))


# ------------------------------------------------------------------ the gate

def gate(tray_clear: bool | None) -> str | None:
    """None when a count may be taken now; else why not. A count is never
    taken while a hand is in view, or when hands are not being watched."""
    if tray_clear is None:
        return "hands are not being watched (tracker_watch_hands = false): a count cannot be gated"
    if not tray_clear:
        return HANDS_MESSAGE
    return None


class Aggregator:
    """One count, taken over a short window (1.5-2.0 s) of the tracker's
    stable objects rather than from one frame: a track is in the count when
    it was among the stable objects in at least `min_ratio` of the frames,
    under the name (and instrument) it had most often. A hand coming into
    view at any time spoils the count (`error`); the caller says so."""

    def __init__(self, window_s: float = 1.75, min_ratio: float = 0.6, min_frames: int = 3):
        self.window_s = min(2.0, max(1.5, window_s))
        self.min_ratio, self.min_frames = min_ratio, min_frames
        self.started: float | None = None
        self.frames = 0
        self.tracks: dict[int, dict] = {}
        self.result: list[dict] | None = None
        self.error = ""
        self.evidence = None  # what the last counted frame showed (the caller's own)
        self.done = threading.Event()

    def fail(self, reason: str) -> None:
        """No count comes out of this window, and why."""
        if not self.done.is_set():
            self.error = reason
            self.done.set()

    def feed(self, now: float, stable: list[dict], tray_clear: bool | None, evidence=None) -> None:
        if self.done.is_set():
            return
        reason = gate(tray_clear)
        if reason:
            self.fail(reason)
            return
        self.evidence = evidence
        if self.started is None:
            self.started = now
        self.frames += 1
        for o in stable:
            t = self.tracks.setdefault(o["id"], {"seen": 0, "labels": {}, "instruments": {}, "last": o})
            t["seen"] += 1
            t["labels"][o.get("label", "")] = t["labels"].get(o.get("label", ""), 0) + 1
            if o.get("instrument_id"):
                t["instruments"][o["instrument_id"]] = t["instruments"].get(o["instrument_id"], 0) + 1
            t["last"] = o
        if now - self.started >= self.window_s - 1e-9 and self.frames >= self.min_frames:
            self.result = []
            for tid in sorted(self.tracks):
                t = self.tracks[tid]
                if t["seen"] / self.frames < self.min_ratio:
                    continue
                pick = lambda votes: max(sorted(votes), key=lambda k: votes[k]) if votes else None  # noqa: E731
                self.result.append({"id": tid, "label": pick(t["labels"]) or "", "instrument_id": pick(t["instruments"]),
                                    "box": list(t["last"]["box"]), "seen_ratio": round(t["seen"] / self.frames, 3)})
            self.done.set()


# ------------------------------------------------------------------ one tool of a count

def make_item(track_id: int, detector_id: str | None, verdict: dict | None, box, frame, shape: dict | None,
              pile: str | None, names: dict[str, str]) -> dict:
    """One tool of a count, as kept in the session. VERIFIED only on the
    fine-grained verifier's word (Tier B); without one it is UNVERIFIED,
    whatever the detector called it, with that kept as the best guess."""
    v = verdict or {}
    verified = v.get("status") == "VERIFIED" and bool(v.get("instrument_id"))
    instrument = v["instrument_id"] if verified else None
    guess = v.get("best_guess") or detector_id
    return {
        "track_id": int(track_id),
        "instrument_id": instrument,
        "detector_id": detector_id,
        "name": names.get(instrument, instrument) if instrument else "UNVERIFIED",
        "status": "VERIFIED" if verified else "UNVERIFIED",
        "best_guess": guess,
        "best_guess_name": names.get(guess, guess) if guess else None,
        "score": v.get("score"),
        "margin": v.get("margin"),
        "reason": v.get("reason") or ("" if verdict else "not checked (no outline, or the verifier is off)"),
        "box": [round(float(x), 1) for x in box],
        "tray_zone": tray_zone(box, frame),
        "shape": shape,
        "overlap": bool(pile),
        "overlap_reason": pile,
        "thumbnail": None,
    }


# ------------------------------------------------------------------ the diff

def tally(items: list[dict]) -> dict[str, int]:
    """Per instrument: the VERIFIED items only (an amber one is not counted as anything)."""
    out: dict[str, int] = {}
    for it in items:
        if it.get("status") == "VERIFIED" and it.get("instrument_id"):
            out[it["instrument_id"]] = out.get(it["instrument_id"], 0) + 1
    return dict(sorted(out.items()))


def diff_counts(pre: dict[str, int], items: list[dict]) -> dict:
    """The closing scan against the opening count, per instrument:
    matched (both), missing (pre > post), extra (post > pre); and the items
    that cannot be counted as anything (unverified, or a pile). Balanced
    only when nothing is missing, extra, unverified or piled up."""
    post = tally(items)
    ids = sorted(set(pre) | set(post))
    matched = {i: min(pre.get(i, 0), post.get(i, 0)) for i in ids if min(pre.get(i, 0), post.get(i, 0)) > 0}
    missing = {i: pre.get(i, 0) - post.get(i, 0) for i in ids if pre.get(i, 0) > post.get(i, 0)}
    extra = {i: post.get(i, 0) - pre.get(i, 0) for i in ids if post.get(i, 0) > pre.get(i, 0)}
    unverified = sum(1 for it in items if it.get("status") != "VERIFIED" or not it.get("instrument_id"))
    overlaps = sum(1 for it in items if it.get("overlap"))
    return {
        "matched": matched,
        "missing": missing,
        "extra": extra,
        "unverified": unverified,
        "overlaps": overlaps,
        "pre_total": sum(pre.values()),
        "post_total": len(items),
        "balanced": not missing and not extra and not unverified and not overlaps,
    }


def diff_expected(expected: dict[str, int | None], counts: dict[str, int]) -> dict:
    """The opening count against the kit list: short (fewer than expected),
    over (more, or not in the kit at all), and unset (the library gives no
    expected count, so that instrument is not checked). A tool the camera
    misses at both counts matches itself; only this comparison shows it."""
    short, over, unset = {}, {}, []
    for i in sorted(set(expected) | set(counts)):
        want, got = expected.get(i, 0), counts.get(i, 0)
        if want is None:
            unset.append(i)
        elif got < want:
            short[i] = want - got
        elif got > want:
            over[i] = got - want
    return {"short": short, "over": over, "unset": unset}


def missing_refs(pre_items: list[dict], post_items: list[dict], instrument_id: str, n: int) -> list[dict]:
    """The pre-op items of an instrument that are most likely the `n`
    missing ones: each post-op one of that instrument takes the pre-op one
    nearest to where it lies (the camera does not move), and those left over
    are missing; so the ghost is the very tool, and where it lay."""
    pre = [it for it in pre_items if it.get("instrument_id") == instrument_id]
    post = [it for it in post_items if it.get("instrument_id") == instrument_id]

    def centre(b):
        return (b[0] + b[2] / 2, b[1] + b[3] / 2)

    pairs = sorted(
        ((centre(p["box"])[0] - centre(q["box"])[0]) ** 2 + (centre(p["box"])[1] - centre(q["box"])[1]) ** 2, i, j)
        for i, p in enumerate(pre) for j, q in enumerate(post)
    )
    taken, used = set(), set()
    for _, i, j in pairs:
        if i not in taken and j not in used:
            taken.add(i)
            used.add(j)
    left = [p for i, p in enumerate(pre) if i not in taken]
    return (left + [p for i, p in enumerate(pre) if i in taken])[:n]


def item_roles(pre: dict[str, int], items: list[dict]) -> list[str]:
    """How each box is drawn: "overlap" (red, a pile), "unverified" (amber),
    "matched" (green, accounted for by the opening count) or "extra"."""
    left = dict(pre)
    roles = []
    for it in items:
        if it.get("overlap"):
            roles.append("overlap")
        elif it.get("status") != "VERIFIED" or not it.get("instrument_id"):
            roles.append("unverified")
        elif left.get(it["instrument_id"], 0) > 0:
            left[it["instrument_id"]] -= 1
            roles.append("matched")
        else:
            roles.append("extra")
    return roles


# ------------------------------------------------------------------ piles: overlapping tools

def polygon_area(points) -> float:
    pts = [(float(p[0]), float(p[1])) for p in points]
    if len(pts) < 3:
        return 0.0
    return abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]))) / 2.0


def convex_hull(points) -> list[tuple[float, float]]:
    """Andrew's monotone chain."""
    pts = sorted({(float(p[0]), float(p[1])) for p in points})
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def shape_of(points) -> dict | None:
    """A mask outline's area (px) and solidity (area / convex hull area)."""
    if points is None or len(points) < 3:
        return None
    area = polygon_area(points)
    hull = polygon_area(convex_hull(points))
    if area <= 0 or hull <= 0:
        return None
    return {"area": round(area, 1), "solidity": round(min(1.0, area / hull), 4)}


def shape_norm(shapes: list[dict | None]) -> dict | None:
    """One instrument's single-tool norm from its enrolment views: the median
    area and solidity, and what its views ranged over. A tool lies on its side
    in some views and flat in others, so the largest single view, not the
    middle one, is what a pile must exceed; `length` is [shortest, longest]."""
    good = [s for s in shapes if s]
    if not good:
        return None

    def median(values):
        v = sorted(values)
        n = len(v)
        return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2

    norm = {"area": round(median([s["area"] for s in good]), 1), "solidity": round(median([s["solidity"] for s in good]), 4),
            "samples": len(good), "area_min": min(s["area"] for s in good), "area_max": max(s["area"] for s in good),
            "solidity_min": min(s["solidity"] for s in good)}
    lengths = [s["length"] for s in good if s.get("length")]
    if lengths:
        norm["length"] = [min(lengths), max(lengths)]
    return norm


def overlap_suspected(shape: dict | None, norm: dict | None, area_ratio: float = 1.6, solidity_drop: float = 0.2) -> str | None:
    """Why one mask looks like more than one tool (a pile), or None. Against
    the instrument's enrolled single-tool norm: much more area than one, or a
    clearly less solid outline (crossed tools) with more area than one.
    No norm (enrolled before norms were kept): no verdict, never a guess."""
    if not shape or not norm or not norm.get("area"):
        return None
    ratio = shape["area"] / (norm.get("area_max") or norm["area"])
    solidity = norm.get("solidity_min") or norm["solidity"]
    if ratio >= area_ratio:
        return f"{ratio:.1f}x the area of one"
    if shape["solidity"] < solidity - solidity_drop and ratio >= 1.15:
        return f"outline {shape['solidity']:.2f} solid vs {solidity:.2f} for one, {ratio:.1f}x the area"
    return None


# ------------------------------------------------------------------ last seen

ROWS = ("top", "middle", "bottom")
COLS = ("left", "centre", "right")


def tray_zone(box, frame) -> str:
    """Where a box is on the tray, in words a nurse can use: a 3 x 3 grid."""
    fx, fy, fw, fh = frame
    cx = (box[0] + box[2] / 2 - fx) / fw if fw else 0.5
    cy = (box[1] + box[3] / 2 - fy) / fh if fh else 0.5
    col = COLS[min(2, max(0, int(cx * 3)))]
    row = ROWS[min(2, max(0, int(cy * 3)))]
    if row == "middle":
        return "centre of the tray" if col == "centre" else f"{col} side of the tray"
    return f"{row}-{col} of the tray"


class LastSeen:
    """instrument_id -> {timestamp, tray_zone}: where each instrument was
    last steady in view during the session."""

    def __init__(self, data: dict | None = None):
        self.map: dict[str, dict] = dict(data or {})

    def update(self, instrument_id: str, timestamp: float, box, frame) -> None:
        self.map[instrument_id] = {"timestamp": round(timestamp, 3), "time": clock(timestamp), "tray_zone": tray_zone(box, frame)}

    def callout(self, instrument_id: str, name: str, visible: int) -> str:
        """What to say when a nurse calls out an instrument by name."""
        if visible > 0:
            return f"{name}: {visible} in view now"
        seen = self.map.get(instrument_id)
        if seen is None:
            return f"{name}: not currently visible \u2014 not seen during this session"
        return f"{name}: not currently visible \u2014 last seen in {seen['tray_zone']} at {clock(seen['timestamp'])}"


# ------------------------------------------------------------------ sessions

SESSION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,80}$")


def private_dir(path: Path) -> None:
    """A folder only its owner can open (tray pictures, initials, notes)."""
    path.mkdir(parents=True, exist_ok=True, mode=0o700)


def write_private(path: Path, data: bytes) -> None:
    """A whole file or the old one, never half of one, and on the disk before
    this returns (a power cut must not lose a signed count); only the owner
    can read it."""
    path = Path(path)
    private_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0), 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    if os.name == "posix":  # the rename itself, too
        folder = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)


def _write_json(path: Path, data) -> None:
    write_private(path, (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


class SessionStore:
    """state/counts/: one JSON file per session, its pictures in a folder of the same name."""

    def __init__(self, root: Path | None = None):
        self.root = Path(root or COUNTS_DIR)

    def path(self, session_id: str) -> Path:
        if not SESSION_ID.match(session_id or ""):
            raise ValueError(f"not a session id: {session_id!r}")
        return self.root / f"{session_id}.json"

    def media(self, session_id: str) -> Path:
        self.path(session_id)  # checks the id
        return self.root / session_id

    def new(self, kit: str, now: float | None = None) -> dict:
        now = time.time() if now is None else now
        base = time.strftime("%Y%m%d-%H%M%S", time.localtime(now)) + "-" + re.sub(r"[^A-Za-z0-9_-]+", "_", kit)[:40]
        session_id, n = base, 2
        while self.path(session_id).exists():
            session_id, n = f"{base}-{n}", n + 1
        session = {
            "session_id": session_id,
            "kit_name": kit,
            "status": OPEN,
            "created_at": now_iso(now),
            "updated_at": now_iso(now),
            "note": ASSIST_NOTE,
            "pre_op": None,
            "post_op_attempts": [],
            "sign_offs": [],
            "last_seen": {},
        }
        self.save(session, now)
        return session

    def load(self, session_id: str) -> dict:
        try:
            return json.loads(self.path(session_id).read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise KeyError(f"no count session {session_id!r}") from None

    def save(self, session: dict, now: float | None = None) -> None:
        session["updated_at"] = now_iso(now)
        _write_json(self.path(session["session_id"]), session)

    def sessions(self) -> list[dict]:
        out = []
        for path in sorted(self.root.glob("*.json")):
            try:
                out.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        return sorted(out, key=lambda s: (s.get("created_at", ""), s.get("session_id", "")))

    def latest(self, kit: str | None = None, statuses: tuple = STATUSES, max_age_s: float | None = None) -> dict | None:
        """The newest such session; with `max_age_s`, only one begun that recently."""
        found = [s for s in self.sessions() if s.get("status") in statuses and (kit is None or s.get("kit_name") == kit)
                 and (max_age_s is None or age_s(s) <= max_age_s)]
        return found[-1] if found else None


def age_s(session: dict, now: float | None = None) -> float:
    """Seconds since the session was begun; endless when that cannot be read."""
    try:
        begun = datetime.datetime.fromisoformat(session["created_at"]).timestamp()
    except (KeyError, TypeError, ValueError):
        return float("inf")
    return (time.time() if now is None else now) - begun


# ------------------------------------------------------------------ sign-off

def check_initials(text: str, rule: str) -> str:
    """Initials as `sankalpa count` sends them ("AB/CD"), checked again here
    against `count_signoff`: whoever asks, a count is not confirmed without
    the initials the facility asks for. ValueError says what is wrong."""
    groups = [g.strip().upper() for g in text.split("/") if g.strip()]
    if len(groups) > 3 or any(not g.isalpha() or len(g) > 4 for g in groups):
        raise ValueError("initials are 1-4 letters each, at most three people's, e.g. AB/CD")
    if rule == "single" and not groups:
        raise ValueError("initials are needed")
    if rule == "dual" and len(set(groups)) < 2:
        raise ValueError("two different people's initials are needed, e.g. AB/CD")
    return "/".join(groups)


def capture_digest(capture: dict) -> str:
    """What was counted, as one checksum (SHA-256): the person confirms the
    count they were shown, not one taken meanwhile, and a signed count that
    was changed afterwards is noticed. What confirming adds is left out."""
    body = {k: v for k, v in capture.items() if k not in ("confirmed_at", "resolution_notes")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def check_signed(session: dict) -> None:
    """ValueError when the locked pre-op count is not the one that was signed."""
    signed = [s for s in session.get("sign_offs", []) if s.get("phase") == "pre" and s.get("capture_sha256")]
    if signed and signed[-1]["capture_sha256"] != capture_digest(session.get("pre_op") or {}):
        raise ValueError(f"the pre-op count of {session['session_id']} was changed after it was signed: "
                         "do not use it, rely on the manual count")


def recount(capture: dict, pre: dict[str, int] | None = None) -> dict:
    """A capture's counts (and, for a closing scan, its diff) from its items again."""
    items = capture["items"]
    capture["counts"] = tally(items)
    capture["total"] = len(items)
    capture["unverified"] = sum(1 for it in items if it.get("status") != "VERIFIED" or not it.get("instrument_id"))
    capture["overlaps"] = sum(1 for it in items if it.get("overlap"))
    if capture.get("expected") is not None:
        capture["expected_diff"] = diff_expected(capture["expected"], capture["counts"])
    if pre is not None:
        capture["diff"] = diff_counts(pre, items)
    return capture


def keep_manual(capture: dict, before: dict | None) -> None:
    """A recount that gives no manual count keeps the one given before: a
    disagreement does not go away by scanning again without it."""
    if capture.get("manual_total") is None:
        capture["manual_total"] = (before or {}).get("manual_total")


def manual_differs(capture: dict) -> bool:
    return capture.get("manual_total") is not None and capture["manual_total"] != capture.get("total")


def record_pre(session: dict, capture: dict) -> dict:
    """The opening count, taken again as often as needed until it is locked."""
    if session["status"] != OPEN:
        raise ValueError(f"the pre-op count of {session['session_id']} is already locked ({session['status']})")
    capture.setdefault("confirmed_at", None)
    keep_manual(capture, session.get("pre_op"))
    session["pre_op"] = recount(capture)
    return session["pre_op"]


def record_post(session: dict, capture: dict) -> dict:
    """One closing scan, against the locked opening count. A scan that does
    not match marks the session DISCREPANCY; a matching one leaves it
    PRE_LOCKED: nothing is RECONCILED until a person confirms."""
    if session["status"] not in (PRE_LOCKED, DISCREPANCY):
        raise ValueError(f"session {session['session_id']} is {session['status']}: "
                         + ("lock the pre-op count first" if session["status"] == OPEN else "it is closed"))
    check_signed(session)
    attempt = {**capture, "attempt": len(session["post_op_attempts"]) + 1, "resolution_notes": [], "confirmed_at": None}
    keep_manual(attempt, current(session, "post"))
    recount(attempt, session["pre_op"]["counts"])
    session["post_op_attempts"].append(attempt)
    session["status"] = PRE_LOCKED if attempt["diff"]["balanced"] else DISCREPANCY
    return attempt


def current(session: dict, phase: str) -> dict | None:
    if phase == "pre":
        return session.get("pre_op")
    return session["post_op_attempts"][-1] if session.get("post_op_attempts") else None


def blockers(session: dict, phase: str, note: str = "", override_overlap: bool = False) -> list[str]:
    """What stands between this count and a person's confirmation. A
    discrepancy (with the pre-op count, the kit list or the manual count) can
    be passed only with a note, written after the manual count resolved it;
    amber items must be fixed (named), and a pile separated (or explicitly
    overridden)."""
    capture = current(session, phase)
    out = []
    if capture is None:
        return [f"no {'pre-op' if phase == 'pre' else 'post-op'} count taken yet"]
    if phase == "pre" and session["status"] != OPEN:
        out.append(f"the pre-op count is already {session['status']}")
    if phase == "post" and session["status"] == RECONCILED:
        out.append("the session is already RECONCILED")
    if capture.get("overlaps") and not override_overlap:
        out.append(OVERLAP_MESSAGE)
    if capture.get("unverified"):
        out.append(f"{capture['unverified']} UNVERIFIED: tap the amber box or say \"correct number N to ...\"")
    if phase == "pre" and not capture.get("total"):
        out.append("nothing was counted")
    if manual_differs(capture) and not note.strip():
        out.append(f"the manual count is {capture['manual_total']}, Sankalpa saw {capture['total']}: the manual count rules. "
                   "Recount (--manual N if it was corrected), or confirm with a note")
    expected = capture.get("expected_diff") or {}
    if phase == "pre" and (expected.get("short") or expected.get("over")) and not note.strip():
        out.append("differs from the kit's expected counts: check the tray and recount, correct the kit list, "
                   "or confirm with a note saying why")
    if phase == "post":
        d = capture["diff"]
        if (d["missing"] or d["extra"]) and not note.strip():
            out.append("discrepancy: say \"recount\", or confirm with a resolution note once the manual count has resolved it")
    return out


def confirm(session: dict, phase: str, initials: str = "", note: str = "", override_overlap: bool = False,
            now: float | None = None, seen: str | None = None) -> dict:
    """A person confirmed the count (`sankalpa confirm`): only now does the
    session become PRE_LOCKED or RECONCILED. Refused while anything blocks
    it, or when the count is no longer the one they were shown (`seen`, its
    `capture_digest`)."""
    problems = blockers(session, phase, note, override_overlap)
    if problems:
        raise ValueError("; ".join(problems))
    if phase == "post":
        check_signed(session)
    digest = capture_digest(current(session, phase))
    if seen is not None and seen != digest:
        raise ValueError("the count changed after it was shown to you: count again, and confirm that one")
    now = time.time() if now is None else now
    capture = current(session, phase)
    capture["confirmed_at"] = now_iso(now)
    sign = {"phase": phase, "confirmed_at": now_iso(now), "initials": initials.strip() or None,
            "attempt": capture.get("attempt"), "override_overlap": bool(override_overlap and capture.get("overlaps")),
            "note": note.strip() or None, "statement": "confirmed by staff alongside the manual count",
            "capture_sha256": digest}
    if note.strip() and phase == "post":
        capture["resolution_notes"].append({"at": now_iso(now), "kind": "note", "text": note.strip(), "initials": sign["initials"]})
    session["sign_offs"].append(sign)
    session["status"] = PRE_LOCKED if phase == "pre" else RECONCILED
    return sign


def apply_correction(session: dict, phase: str, track_id: int, instrument_id: str, name: str, source: str = "voice",
                     now: float | None = None) -> dict | None:
    """Staff named an item of the current count (an amber one, usually):
    that item becomes VERIFIED as `instrument_id`, and the counts and the
    diff are worked out again at once, without counting the tray again.
    None when the count has no item of that track, or is already confirmed
    (a locked pre-op count, a reconciled session: those records stay as signed)."""
    capture = current(session, phase)
    if capture is None or capture.get("confirmed_at") or session["status"] == RECONCILED:
        return None
    if phase == "pre" and session["status"] != OPEN:
        return None
    item = next((it for it in capture["items"] if it.get("track_id") == track_id), None)
    if item is None:
        return None
    before = item.get("instrument_id") or item.get("best_guess")
    item.update(status="VERIFIED", instrument_id=instrument_id, name=name, corrected=source)
    if phase == "post":
        capture["resolution_notes"].append({"at": now_iso(now), "kind": "correction", "track_id": track_id,
                                            "from": before, "to": instrument_id, "source": source})
    recount(capture, session["pre_op"]["counts"] if phase == "post" else None)
    if phase == "post" and session["status"] != RECONCILED:
        session["status"] = PRE_LOCKED if capture["diff"]["balanced"] else DISCREPANCY
    return item


def summary_lines(session: dict, phase: str, names: dict[str, str]) -> list[str]:
    """The count, said plainly, for the confirmation and the notification."""
    capture = current(session, phase)
    if capture is None:
        return []
    name = lambda i: names.get(i, i)  # noqa: E731
    lines = []
    if phase == "pre":
        expected = capture.get("expected_diff") or {}
        differs = ": DIFFERS FROM THE KIT LIST" if expected.get("short") or expected.get("over") else ""
        lines.append(f"PRE-OP: {capture['total']} item{'s' if capture['total'] != 1 else ''} seen ({session['kit_name']}){differs}")
        lines += [f"  SHORT {n} \u00d7 {name(i)} (kit list: {capture['expected'][i]})" for i, n in expected.get("short", {}).items()]
        lines += [f"  OVER {n} \u00d7 {name(i)} (kit list: {capture['expected'].get(i, 0)})" for i, n in expected.get("over", {}).items()]
        lines += [f"  {name(i)}: no expected count in the kit list, not checked" for i in expected.get("unset", [])]
        lines += [f"  {n} \u00d7 {name(i)}" for i, n in capture["counts"].items()]
    else:
        d = capture["diff"]
        head = "MATCHES the pre-op count" if d["balanced"] else "DISCREPANCY"
        lines.append(f"POST-OP scan {capture['attempt']}: {head} ({d['post_total']} seen, {d['pre_total']} at pre-op)")
        lines.append(f"  compared with the pre-op count of {session['pre_op'].get('confirmed_at') or '?'} ({session['kit_name']})")
        lines += [f"  MISSING {n} \u00d7 {name(i)}" for i, n in d["missing"].items()]
        lines += [f"  EXTRA {n} \u00d7 {name(i)}" for i, n in d["extra"].items()]
        lines += [f"  matched {n} \u00d7 {name(i)}" for i, n in d["matched"].items()]
    if capture.get("manual_total") is not None:
        lines.append(f"  manual count {capture['manual_total']}: "
                     + (f"DISAGREES, Sankalpa saw {capture['total']}" if manual_differs(capture) else "agrees"))
    if capture.get("unverified"):
        lines.append(f"  {capture['unverified']} UNVERIFIED (amber): check by eye")
    if capture.get("overlaps"):
        lines.append(f"  {capture['overlaps']} {OVERLAP_MESSAGE}")
    return lines
