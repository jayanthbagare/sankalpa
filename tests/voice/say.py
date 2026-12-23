#!/usr/bin/env python3
"""Speaks the requests in requests.json, one recording for each voice:

    pip install piper-tts==1.9.2 numpy
    python tests/voice/say.py --voice en_US-arctic-medium.onnx

The voice file (and its .json) is Piper's own, from huggingface.co/rhasspy/piper-voices
(en/en_US/arctic/medium). Only the speakers under the CMU ARCTIC licence are
used, which allows any use. ksp speaks Indian English, awb Scottish, the others
American. The recordings are in the repository, so the test does not need Piper.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SPEAKERS = {"ksp": 3, "awb": 0, "bdl": 7, "slt": 2, "clb": 4}
GAP_S = 1.6  # longer than the listener's silence_ms: each request is one utterance


def main() -> int:
    from piper_tts import PiperVoice, SynthesisConfig

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--voice", required=True)
    parser.add_argument("--only", nargs="*", default=list(SPEAKERS))
    parser.add_argument("--out", type=Path, default=HERE / "recordings")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    voice = PiperVoice.load(args.voice)
    rate = voice.config.sample_rate
    requests = json.loads((HERE / "requests.json").read_text(encoding="utf-8"))
    times_file = args.out / "times.json"  # when each request starts, in seconds
    times = json.loads(times_file.read_text()) if times_file.exists() else {}
    hiss = np.random.default_rng(1)
    for name in args.only:
        config = SynthesisConfig(speaker_id=SPEAKERS[name], length_scale=1.05)
        parts = [np.zeros(rate // 2)]
        times[name] = []
        for request in requests:
            times[name].append(round(sum(map(len, parts)) / rate, 2))
            parts += [chunk.audio_float_array for chunk in voice.synthesize(request["say"], syn_config=config)]
            parts.append(np.zeros(int(GAP_S * rate)))
        sound = np.concatenate(parts)
        sound = 0.3 * sound / np.abs(sound).max() + hiss.normal(0, 0.0008, len(sound))  # a room is never silent
        pcm = (np.clip(sound, -1, 1) * 32767).astype("<i2").tobytes()
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(rate), "-ac", "1", "-i", "-",
                        "-ar", "16000", "-c:a", "libopus", "-b:a", "32k", str(args.out / f"{name}.ogg")], input=pcm, check=True)
        times_file.write_text(json.dumps(times) + "\n")
        print(f"{name}: {len(sound) / rate:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
