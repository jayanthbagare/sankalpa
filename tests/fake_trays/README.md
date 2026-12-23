# Fake tray videos

Videos of instrument trays before an operation (clean, laid out) and after it (bloodied, untidy), made from photos of
single instruments, for testing Sankalpa's tray count without an operating theatre. What lies on each tray is known, so
a count can be marked right or wrong.

**The photos, videos and results are not in git.** The repository is public, and the instruments carry names and
engravings. Keep them outside the repository.

## Make the videos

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
.venv-track/bin/python tests/fake_trays/run_counts.py --trays ~/fake-trays
.venv-track/bin/python tests/fake_trays/run_counts.py --trays ~/fake-trays --run ~/try-1280 --size 1280 --confidence 0.05
```

It teaches the kit, takes the pre-op and post-op counts with Sankalpa's own code, and compares them with the truth.
Results go to `~/fake-trays/run/results.json`. The computer's real instrument library and count sessions are not touched.
`--no-verifier` skips the look-alike check and its download; nothing can then be verified, so no count can be locked,
and only the detector is marked.

## Add an instrument or a scenario

Both are entries in `kit.json`. A photo needs one instrument (or several that do not touch) on a plain background.
`tip` says where the working end points in the photo: that end gets most of the blood. If a photo holds several,
`piece` picks one, counted from the left. Names, and lengths marked `guess`, still need checking by someone who knows
the set.

## What these videos do not show

- Hands. Nothing here tests the "hands detected" gate.
- True depth: each instrument is a flat cut-out, so its reflections do not change when it is turned.
- Real blood. It is drawn. A good result here is a reason to test on a real tray, not a replacement for it.
