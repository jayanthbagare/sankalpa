#!/usr/bin/env python3
"""Asks Sankalpa for instruments by name on the fake videos, and checks that
the box is drawn on the right one.

    .venv-track/bin/python tests/fake_trays/run_pointing.py --trays DIR [--taught RUN]
        [--only 01_all_back] [--heard voice.json] [--stills DIR]

Every instrument is asked for on every pre.mp4 and post.mp4. With `--heard`
(what tests/voice/run_voice.py --json wrote), the messages Sankalpa made of the
spoken requests are sent instead, one instrument at a time, as in use.
It fails when a box carries another instrument's name for certain.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import run_counts as rc

t = rc.t


def ask(tracker, message: dict, wait_s: float = 90.0) -> float:
    """One request, and how long until its boxes are there."""
    t0 = time.monotonic()
    reply = t.answer(tracker, message)
    if not reply.get("ok"):
        raise RuntimeError(reply.get("error"))
    while not tracker.spots_said:
        if time.monotonic() - t0 > wait_s:
            raise RuntimeError("no answer")
        time.sleep(0.05)
    took = time.monotonic() - t0
    time.sleep(1.0)  # the boxes follow the picture meanwhile
    return took


def mark(truth: list[dict], boxes: list[dict], asked: dict[str, str], ours: dict[str, str]) -> Counter:
    """The boxes drawn against where the instruments asked for lie."""
    out: Counter = Counter()
    left = [a for a in truth if a["id"] in asked]
    out["there"] = len(left)
    for b in boxes:
        box = (b["x"], b["y"], b["w"], b["h"])
        here = max(truth, key=lambda a: t.iou(tuple(a["box"]), box), default=None)
        on = here if here and t.iou(tuple(here["box"]), box) >= 0.5 else None
        if b.get("status") == "UNVERIFIED":
            out["to_check"] += 1
            if on in left:
                left.remove(on)
                out["there_to_check"] += 1
        elif on is not None and ours.get(b["label"]) == on["id"] and on in left:
            left.remove(on)
            out["right"] += 1
        else:
            out["WRONG"] += 1
            print(f"  WRONG: {b['label']} drawn on {on and on['id']}")
    out["not_boxed"] = len(left)
    if left:
        print(f"  not boxed: {[a['id'] for a in left]}")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--trays", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True, help="where everything it writes goes")
    parser.add_argument("--taught", type=Path)
    parser.add_argument("--only", action="append")
    parser.add_argument("--heard", type=Path)
    parser.add_argument("--voice", default="ksp")
    parser.add_argument("--stills", type=Path)
    parser.add_argument("--least", type=float, default=0.9, help="the part of the instruments asked for that must get a box, with their name or to check")
    args = parser.parse_args()
    # Loading the detector changes the working directory.
    for name in ("trays", "taught", "heard", "stills"):
        if getattr(args, name):
            setattr(args, name, getattr(args, name).resolve())
    kit = json.loads(Path(__file__).with_name("kit.json").read_text(encoding="utf-8"))
    run = args.run.resolve()
    rc.isolate(run)
    if args.taught:
        shutil.copytree(args.taught / "instruments", run / "instruments")
        for name in ("tray_profile.npz", "tray_profile.json"):
            shutil.copy(args.taught / name, run / name)
    settings = t.load_settings()
    settings.ask_model, settings.timeout_s = False, 3600.0
    settings.count_verify_wait_s = 60.0  # a test machine has no graphics card: slower is not worse
    tracker = t.Tracker(settings)
    tracker.view = lambda feed: None
    threading.Thread(target=tracker.run, daemon=True).start()
    tracker.ready.wait(300)
    if tracker.model is None or tracker.error:
        print(f"the detector did not load: {tracker.error}", file=sys.stderr)
        return 2
    if args.taught:
        for item in kit["instruments"]:
            item["enrolled_as"] = tracker.registry.resolve(item["name"])
    else:
        rc.teach(tracker, kit, args.trays / "teach")
    enrolled = {i["id"]: i["enrolled_as"] for i in kit["instruments"]}
    ours = {i["name"]: i["id"] for i in kit["instruments"]}
    if args.heard:
        messages = [json.loads(goes.removeprefix("tracker ")) for r in json.loads(args.heard.read_text())
                    if r["voice"] == args.voice for _, goes in r["heard"][-1:] if goes.startswith("tracker {")]
        messages = [m for m in messages if m["cmd"] == "track" and m.get("instruments")]
    else:
        messages = [{"cmd": "track", "names": [], "instruments": list(enrolled)}]
    total: Counter = Counter()
    for folder in sorted(p.parent for p in args.trays.glob("*/truth.json")):
        if args.only and folder.name not in args.only:
            continue
        truth = json.loads((folder / "truth.json").read_text())
        for phase in ("pre", "post"):
            for message in messages:
                asked = message["instruments"]
                took = ask(tracker, {**message, "instruments": [enrolled[i] for i in asked], "source": str(folder / f"{phase}.mp4")})
                boxes = [b for b in tracker.viewer_message.get("boxes", []) if b.get("fresh") is not False]
                result = mark(truth[phase]["items"], boxes, asked, ours)
                total.update(result)
                print(f"{folder.name} {phase}: {tracker.spots_said if len(asked) < 3 else ''} {dict(result)} ({took:.1f} s)", flush=True)
                if args.stills:
                    import cv2

                    args.stills.mkdir(parents=True, exist_ok=True)
                    picture = t.draw_viewer(tracker.feed.latest(), tracker.viewer_message)
                    cv2.imwrite(str(args.stills / f"{folder.name}_{phase}_{'_'.join(asked) if len(asked) < 3 else 'all'}.jpg"), picture)
    # An instrument lying in a pile may well get no box: it is said to be unseen.
    good = not total["WRONG"] and total["right"] + total["there_to_check"] >= args.least * total["there"]
    print(json.dumps(dict(total)))
    tracker.stop()
    sys.stdout.flush()
    os._exit(0 if good else 1)


if __name__ == "__main__":
    sys.exit(main())
