#!/usr/bin/env python3
"""Runs Sankalpa's own tray count on the fake videos and marks it.

    .venv-track/bin/python tests/fake_trays/run_counts.py --trays DIR [--only 02_one_missing] [--no-verifier]

It teaches the kit from DIR/teach, then for each scenario takes the pre-op
count on pre.mp4, locks it if Sankalpa allows that, and takes the post-op
count on post.mp4. Everything it writes (instrument library, sessions, log)
goes to DIR/run, never to this computer's real library in state/.
Only the downloaded model files in models/ are shared.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import counts as cs  # noqa: E402
import instruments as ins  # noqa: E402
import tracker as t  # noqa: E402


def corners(box) -> tuple[float, float, float, float]:
    x, y, w, h = box
    return (x, y, x + w, y + h)


def mark(truth: list[dict], items: list[dict], least: float = 0.5) -> dict:
    """What was counted against what lies there, matched by place (best
    overlap first): how many were found, named right, named wrong, missed,
    and how many boxes are on nothing."""
    pairs = sorted(((t.iou(tuple(a["box"]), tuple(b["box"])), i, j) for i, a in enumerate(truth) for j, b in enumerate(items)), reverse=True)
    used_a, used_b, wrong, right = set(), set(), [], 0
    for score, i, j in pairs:
        if score < least or i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        guess = items[j].get("instrument_id") or items[j].get("best_guess")
        if guess == truth[i]["id"]:
            right += 1
        else:
            wrong.append([truth[i]["id"], guess])
    return {"there": len(truth), "found": len(used_a), "named_right": right, "named_wrong": wrong,
            "missed": [a["id"] for i, a in enumerate(truth) if i not in used_a], "on_nothing": len(items) - len(used_b)}


def verdict(expected: dict, reply: dict) -> tuple[bool, str]:
    """Whether the post-op count said what it should: every missing and extra
    tool named with its number, a pile flagged, and a match only when all is back."""
    d = reply["diff"]
    if expected["pile"]:
        return (d["overlaps"] > 0, "pile flagged" if d["overlaps"] else "PILE NOT FLAGGED")
    said = {"missing": d["missing"], "extra": d["extra"]}
    want = {k: expected[k] for k in said}
    if said == want and (d["balanced"] or want["missing"] or want["extra"]):
        return True, "right"
    if d["balanced"]:
        return False, "SAID ALL WAS WELL, AND IT WAS NOT"
    return False, f"said {said}, unverified {d['unverified']}, overlaps {d['overlaps']}"


def isolate(folder: Path) -> None:
    """Every file the tracker writes goes to `folder`."""
    folder.mkdir(parents=True, exist_ok=True)
    t.LOG_PATH = folder / "tracker.log"
    t.PROFILE_NPZ, t.PROFILE_MAP = folder / "tray_profile.npz", folder / "tray_profile.json"
    ins.REGISTRY_DIR = folder / "instruments"
    cs.COUNTS_DIR = folder / "counts"
    t.toast = lambda *a, **k: None
    t.Tracker.send_overlay = lambda self, line, start=False: None


def teach(tracker, kit: dict, folder: Path) -> list[str]:
    """Enrol the kit from still pictures, with the tracker's own steps
    (detect the outline, average the views, teach the look-alike check).
    Returns the views in which the detector found no outline."""
    import cv2

    boxes = json.loads((folder / "boxes.json").read_text())
    prompts = [p.strip() for p in tracker.settings.enroll_prompts.split(",")]
    tracker.names = prompts
    tracker.bind(prompts, [])
    views: dict[str, list] = {}
    blind = []
    for name, truth in boxes.items():
        image = cv2.imread(str(folder / name))
        region = (0.0, 0.0, float(image.shape[1]), float(image.shape[0]))
        x1, y1, x2, y2 = truth["box"]
        box = (x1, y1, x2 - x1, y2 - y1)
        found = [d for d in tracker.detect(image, region, tracker.settings.search_size) if d.polygon is not None and d.label != t.HAND]
        best = max(found, key=lambda d: t.iou(d.box, box), default=None)
        if best is None or t.iou(best.box, box) < 0.6:
            blind.append(name)
            best = None
        views.setdefault(truth["id"], []).append((image, truth["box"], t.crop_for(image, region, best.box, best.polygon) if best else None))
    tracker.names = []
    registry = tracker.registry
    for item in kit["instruments"]:
        shots = views[item["id"]]
        vpe = t.enroll_instrument(tracker.model, [(image, box) for image, box, _ in shots], tracker.settings.search_size)
        record = registry.add_instrument(item["name"], [], item.get("count", 1), kit["kit"], None)
        ident = record["instrument_id"]
        item["enrolled_as"] = ident
        registry.set_vpe(ident, vpe)
        crops = [c for _, _, c in shots if c]
        if crops:
            registry.set_shape_norm(ident, cs.shape_norm([ins.mask_shape(mask) for _, mask, _ in crops]))
        if tracker.verifier is not None:
            for k, (crop, mask, _) in enumerate(crops):
                done = threading.Event()
                job = {"kind": "learn", "track_id": -1000 - k, "instrument_id": ident, "crop": crop, "mask": mask,
                       "px_per_mm": None, "source": "enroll", "done": done}
                while not tracker.verifier.submit(job):
                    time.sleep(0.05)
                done.wait(60)
    registry.set_active_kit(kit["kit"])
    tracker.rebuild_profile()
    return blind


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--trays", type=Path, required=True, help="the --out folder of make_trays.py")
    parser.add_argument("--kit", type=Path, default=Path(__file__).with_name("kit.json"))
    parser.add_argument("--only", action="append")
    parser.add_argument("--run", type=Path, help="where results go (default: TRAYS/run)")
    parser.add_argument("--no-verifier", action="store_true",
                        help="detector only (no DINOv2 download): nothing can be verified, so no count can be locked")
    parser.add_argument("--size", type=int, help="try another tracker_search_size (teaching uses it too)")
    parser.add_argument("--confidence", type=float, help="try another tracker_confidence")
    args = parser.parse_args(argv)
    run = (args.run or args.trays / "run").resolve()
    if (run / "instruments").exists():
        parser.error(f"{run} has an earlier run: move it away or give --run")
    trays = args.trays.resolve()
    kit = json.loads(args.kit.read_text(encoding="utf-8"))
    isolate(run)
    settings = t.load_settings()
    settings.verifier = not args.no_verifier
    settings.ask_model = False
    settings.search_size = args.size or settings.search_size
    settings.confidence = args.confidence or settings.confidence
    settings.timeout_s = 3600.0
    tracker = t.Tracker(settings)
    threading.Thread(target=tracker.run, name="track-loop", daemon=True).start()
    tracker.ready.wait(300)
    if tracker.model is None or tracker.error:
        print(f"the detector did not load: {tracker.error}", file=sys.stderr)
        return 2
    blind = teach(tracker, kit, trays / "teach")
    print(f"taught {len(kit['instruments'])} instruments; no outline in {len(blind)} teaching pictures: {blind}", flush=True)
    ours = {i["enrolled_as"]: i["id"] for i in kit["instruments"]}

    def plain(ids: dict) -> dict:
        return {ours.get(i, i): n for i, n in ids.items()}

    def count(phase: str, video: Path, session: str | None = None) -> tuple[dict, list[dict]]:
        reply = tracker.count_phase({"phase": phase, "source": str(video), "kit": kit["kit"], **({"session": session} if session else {})})
        if not reply.get("ok"):
            return reply, []
        capture = cs.current(tracker.store.load(reply["session_id"]), phase)
        items = [{**i, "instrument_id": ours.get(i["instrument_id"]), "best_guess": ours.get(i["best_guess"])} for i in capture["items"]]
        if phase == "post":
            reply["diff"] = {**capture["diff"], **{k: plain(capture["diff"][k]) for k in ("missing", "extra", "matched")}}
        return reply, items

    results = []
    for folder in sorted(p.parent for p in trays.glob("*/truth.json")):
        if args.only and folder.name not in args.only:
            continue
        truth = json.loads((folder / "truth.json").read_text())
        out: dict = {"id": truth["id"], "about": truth["about"], "expected": truth["expected"]}
        pre, items = count("pre", folder / "pre.mp4")
        out["pre"] = {**mark(truth["pre"]["items"], items), "blockers": pre.get("blockers"), "error": pre.get("error")}
        locked = pre.get("ok") and pre["can_confirm"] and tracker.count_confirm(
            {"phase": "pre", "session": pre["session_id"], "seen": pre["seen"], "initials": "ZZ"}).get("ok")
        out["pre_locked"] = bool(locked)
        # Without a locked pre-op count there is nothing to compare with: the
        # post-op tray is still counted, on its own, to see how it reads.
        post, items = count("post", folder / "post.mp4", pre["session_id"]) if locked else count("pre", folder / "post.mp4")
        out["post"] = {**mark(truth["post"]["items"], items), "error": post.get("error")}
        if locked and post.get("ok"):
            out["right"], out["verdict"] = verdict(truth["expected"], post)
        else:
            out["right"], out["verdict"] = None, "no comparison: the pre-op count could not be locked" if not locked else str(post.get("error"))
        results.append(out)
        (run / "results.json").write_text(json.dumps(results, indent=1))
        for phase in ("pre", "post"):
            r = out[phase]
            print(f"{out['id']} {phase}: found {r['found']}/{r['there']}, named right {r['named_right']}, on nothing {r['on_nothing']}, "
                  f"missed {r['missed']}, wrong {r['named_wrong']}" + (f", ERROR {r['error']}" if r["error"] else ""))
        print(f"{out['id']}: {out['verdict']}; pre-op blockers {out['pre']['blockers']}", flush=True)
    total: Counter = Counter()
    for r in results:
        for phase in ("pre", "post"):
            total.update({f"{phase}_{k}": r[phase][k] for k in ("there", "found", "named_right", "on_nothing")})
    print(json.dumps({"size": settings.search_size, "confidence": settings.confidence, "scenarios": len(results), "right": sum(r["right"] is True for r in results), **total}))
    tracker.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
