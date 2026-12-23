# Voice test

Checks that Sankalpa understands which instrument was asked for. `requests.json` holds 32 spoken requests: "track the
..." and "where is the ..." for each of the 12 instruments of the fake trays (`tests/fake_trays/kit.json`), in full and
said short; the pre-op and post-op count; and requests that must *not* be taken for one of these instruments, such as
"track the drill bit" when there are two. `recordings/` has them in five voices.

```bash
cargo build --release --manifest-path rs/Cargo.toml
python tests/voice/run_voice.py          # needs ffmpeg; about a minute and a half
```

The recordings go through the real listener (`sankalpa listen --file`: wake word, Whisper, name matching), in a folder
of its own. It fails when an instrument is taken for another one even once, or when under 90% are understood.

| 23 December 2026 | Before the fixes it led to | After |
| :--- | :--- | :--- |
| Understood | 144 of 160 | 159 of 160 |
| Taken for another instrument | 1 ("drill bit", heard as "Dribbit") | 0 |

`tests/fake_trays/run_pointing.py --heard` sends what was understood to the tracker and checks the box on the videos.

The voices are synthetic (Piper, `en_US-arctic-medium`; the speakers are ones recorded for CMU ARCTIC, Copyright (c)
2004 Carnegie Mellon University, free for any use). ksp speaks Indian English. `say.py` makes them again. They are
clear, close to the microphone and without theatre noise or masks: real staff should be recorded before relying on it.
