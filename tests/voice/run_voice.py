#!/usr/bin/env python3
"""The voice test: plays the recordings to Sankalpa's own listener and checks
that it understood which instrument was asked for.

    cargo build --release --manifest-path rs/Cargo.toml
    python tests/voice/run_voice.py [--only ksp] [--binary rs/target/release/sankalpa]

It uses the real wake word, speech model (models/ggml-base.bin, downloaded if
missing) and name matching, in a folder of its own: nothing is run, and this
computer's instruments and state are not touched. Needs ffmpeg.

It fails when an instrument is taken for ANOTHER one, even once, and when
fewer than `--least` of the requests are understood.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LINE = re.compile(r'^([\d.]+)s: ([\d.]+)s of audio, \d+ms: (".*") -> (.*)$')


def home(folder: Path, kit: dict) -> None:
    """A project folder with this kit's instruments and nothing else."""
    (folder / "config").mkdir()
    config = (ROOT / "config" / "listener.toml").read_text(encoding="utf-8")
    # Whisper's threads wait for each other in a loop: with one for each core,
    # anything else that runs makes it ten times slower. What it hears is the same.
    config = re.sub(r"(?m)^cpu_threads = .*$", f"cpu_threads = {max(1, (os.cpu_count() or 2) // 2)}", config)
    (folder / "config" / "listener.toml").write_text(config, encoding="utf-8")
    (ROOT / "models").mkdir(exist_ok=True)
    (folder / "models").symlink_to(ROOT / "models")
    (folder / "state" / "instruments").mkdir(parents=True)
    (folder / "state" / "instruments" / "index.json").write_text(json.dumps({
        "active_kit": kit["kit"],
        "instruments": {i["id"]: {"canonical_name": i["name"], "spoken_aliases": i.get("aliases", [])} for i in kit["instruments"]},
    }))


def heard(binary: Path, folder: Path, name: str) -> list[tuple[float, str, str]]:
    """What the listener made of one recording: (when, words, where it goes)."""
    wav = folder / f"{name}.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(HERE / "recordings" / f"{name}.ogg"), "-ar", "16000", "-ac", "1",
                    "-c:a", "pcm_s16le", "-bitexact", str(wav)], check=True)
    env = {**os.environ, "SANKALPA_HOME": str(folder), "SANKALPA_VISION_PORT": "1", "XDG_RUNTIME_DIR": str(folder)}
    done = subprocess.run([str(binary), "listen", "--file", str(wav)], env=env, capture_output=True, text=True, timeout=1200)
    if done.returncode:
        raise SystemExit(f"{name}: {done.stderr.strip()[-600:]}")
    found = [LINE.match(line) for line in done.stdout.splitlines()]
    return [(float(m[1]) - float(m[2]), m[3], m[4]) for m in found if m]


def mark(request: dict, goes: str) -> str:
    """'right', 'wrong' (another instrument than the one said), or 'missed'."""
    message = json.loads(goes.removeprefix("tracker ")) if goes.startswith("tracker {") else {}
    ids = message.get("instruments") or []
    # "locate" carries the id, or the words as heard when they are no instrument's.
    ids = ids or ([message["instrument"]] if message.get("instrument") in KIT_IDS else [])
    want = request.get("instruments") or ([request["instrument"]] if request.get("instrument") else [])
    if set(ids) - set(want):
        return "wrong"
    if not want and "cmd" not in request:
        return "right"
    same = message.get("cmd") == request.get("cmd") and message.get("phase") == request.get("phase")
    return "right" if same and sorted(ids) == sorted(want) else "missed"


KIT = json.loads((ROOT / "tests" / "fake_trays" / "kit.json").read_text(encoding="utf-8"))
KIT_IDS = {i["id"] for i in KIT["instruments"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--binary", type=Path, default=ROOT / "rs" / "target" / "release" / "sankalpa")
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--least", type=float, default=0.9, help="the part of the requests that must be understood")
    parser.add_argument("--json", type=Path, help="write every request's result here")
    args = parser.parse_args()
    requests = json.loads((HERE / "requests.json").read_text(encoding="utf-8"))
    times = json.loads((HERE / "recordings" / "times.json").read_text())
    names = args.only or list(times)
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        home(Path(tmp), KIT)
        for name in names:
            said = heard(args.binary.resolve(), Path(tmp), name)
            for k, request in enumerate(requests):
                start = times[name][k]
                end = times[name][k + 1] if k + 1 < len(requests) else float("inf")
                parts = [(w, g) for at, w, g in said if start - 0.6 <= at < end - 0.6]
                # Cut in two by a pause: any part taken for another instrument counts.
                marks = [mark(request, g) for _, g in parts]
                result = "wrong" if "wrong" in marks else "right" if marks and marks[-1] == "right" else "missed"
                results.append({"voice": name, "said": request["say"], "result": result, "heard": parts})
                if result != "right":
                    print(f"{result.upper():7}{name}: {request['say']!r} heard as {parts}")
    for name in names:
        mine = [r["result"] for r in results if r["voice"] == name]
        print(f"{name}: {mine.count('right')} of {len(mine)} understood, {mine.count('wrong')} taken for another instrument")
    if args.json:
        args.json.write_text(json.dumps(results, indent=1))
    right, wrong = (sum(r["result"] == k for r in results) for k in ("right", "wrong"))
    print(f"all voices: {right} of {len(results)} understood, {wrong} taken for another instrument")
    return 0 if not wrong and right >= args.least * len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
