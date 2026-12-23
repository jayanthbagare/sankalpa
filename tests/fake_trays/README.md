# Fake tray videos

Videos of instrument trays before an operation (clean, laid out) and after it (bloodied, untidy), made from photos of
single instruments, for testing Sankalpa's tray count without an operating theatre. What lies on each tray is known, so
a count can be marked right or wrong.

One set is here, in `trays/` (15 MB, seed 4). **The original photos are not in git**: the repository is public, and some
instruments are engraved with a person's name. `erase` in `kit.json` wipes that name before anything is drawn. Look at
a new photo for names before adding what is made from it.

## Make more videos

Needs `numpy`, OpenCV and the `ffmpeg` program. Put the photos that `kit.json` names into one folder, then:

```bash
python tests/fake_trays/make_trays.py --photos ~/tray-photos --out ~/fake-trays          # all of them, about a minute
python tests/fake_trays/make_trays.py --photos ~/tray-photos --out ~/fake-trays-2 --seed 2   # laid and bloodied differently
python tests/fake_trays/make_trays.py --photos ~/tray-photos --out ~/look --only 06_pile --stills
```

Each scenario gets a folder with `pre.mp4`, `post.mp4` (1920x1080, 8 s, looping without a jump), a still of each, and
`truth.json`: every instrument on each tray with its box, the counts, and which are missing or extra. The picture
drifts by up to 3 pixels, so a box is right to within that. `teach/` has four pictures of each instrument alone, for
enrolling it.

| Scenario | After the operation |
| :--- | :--- |
| `01_all_back` | everything is back |
| `02_one_missing` | one drill bit is missing |
| `03_one_of_two_missing` | one of two identical forceps is missing |
| `04_one_extra` | an instrument that was not on the pre-op tray |
| `05_same_total_wrong_tool` | one drill bit missing, a look-alike in its place: the total is the same |
| `06_pile` | everything is back, but one instrument lies across others |
| `07_heavy_soiling` | everything is back, heavily bloodied, with used swabs |

## Run the count on them

With the tracker's virtualenv (`.venv-track`, see the main README):

```bash
.venv-track/bin/python tests/fake_trays/run_counts.py --trays tests/fake_trays/trays --run ~/count-1
.venv-track/bin/python tests/fake_trays/run_counts.py --trays ~/fake-trays-2 --run ~/count-2 --taught ~/count-1   # taught already
```

It teaches the kit, takes the pre-op and post-op counts with Sankalpa's own code, names the amber boxes that lie on an
instrument as staff would, and compares the count with the truth, both at once and after that naming.
Results go to `results.json` in the `--run` folder, with the marked tray pictures in `counts/`. The computer's real instrument library and count sessions are not touched.
`--no-verifier` skips the look-alike check and its download; nothing can then be verified, so no count can be locked,
and only the detector is marked.

### What it gave (23 December 2026)

| | Before `src/closer.py` | With it, on `trays/` |
| :--- | :--- | :--- |
| Instruments found | 2 of 195 | 192 of 195 |
| Given another instrument's name with confidence | 0 | 0 |
| Amber boxes staff had to name | nothing to name | 15, over 14 counts |
| Scenarios right after that | 0 of 7 | 7 of 7 |

The "before" column was measured on an earlier set laid by the same program. The fixes were tuned on seeds 1 to 3;
`trays/` (seed 4) was made after the last fix. The three missed boxes: a 2.5 mm drill outlined only in part, and two
instruments in the pile, which was flagged.

## Ask for an instrument by name on them

```bash
.venv-track/bin/python tests/fake_trays/run_pointing.py --trays tests/fake_trays/trays --run ~/boxes-1 --taught ~/count-1 --stills ~/stills
```

It asks for every instrument on every video and compares the boxes with the truth. On `trays/`: 193 of 195 instruments
got a box, 27 of those boxes amber ("check this one"), none with another instrument's name. The two without a box lie in
the pile. `--heard` sends the requests the voice test understood instead (`tests/voice/run_voice.py --json`), one at a
time.

## Add an instrument or a scenario

Both are entries in `kit.json`. A photo needs one instrument (or several that do not touch) on a plain background.
`tip` says where the working end points in the photo: that end gets most of the blood. If a photo holds several,
`piece` picks one, counted from the left. Names, and lengths marked `guess`, still need checking by someone who knows
the set.

## What these videos do not show

- Hands. Nothing here tests the "hands detected" gate.
- True depth: each instrument is a flat cut-out, so its reflections do not change when it is turned.
- Real blood. It is drawn. A good result here is a reason to test on a real tray, not a replacement for it.
