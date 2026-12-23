#!/usr/bin/env python3
"""The tracker daemon's parts that need no model: python3 tests/test_tracker.py

(Understanding a spoken request is tested in rs/src/track.rs: cargo test.)
"""
import os
import sys
import threading
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import tracker as t  # noqa: E402


class Geometry(unittest.TestCase):
    screen = (0.0, 0.0, 2560.0, 1440.0)

    def test_window(self):
        self.assertEqual(t.search_window([], self.screen), self.screen)
        self.assertEqual(t.search_window([(1000, 500, 100, 100)], self.screen), (810.0, 310.0, 480.0, 480.0))
        # At a corner it stays on screen and keeps its size.
        self.assertEqual(t.search_window([(2500, 1400, 50, 30)], self.screen), (2080.0, 960.0, 480.0, 480.0))
        # Something huge: never larger than the screen.
        self.assertEqual(t.search_window([(0, 0, 2560, 1440)], self.screen), self.screen)

    def test_smooth(self):
        old = [("pen", (100.0, 100.0, 50.0, 50.0))]
        (label, box), = t.smooth(old, [("pen", (110.0, 100.0, 50.0, 50.0))], keep=0.5)
        self.assertEqual((label, box), ("pen", (105.0, 100.0, 50.0, 50.0)))
        # A jump, or another thing's box, is taken as it is.
        far = [("pen", (900.0, 100.0, 50.0, 50.0))]
        self.assertEqual(t.smooth(old, far), far)
        other = [("cup", (100.0, 100.0, 50.0, 50.0))]
        self.assertEqual(t.smooth(old, other), other)

    def test_ppm(self):
        w, h, rgb = t.parse_ppm(b"P6\n# made by a test\n2 1\n255\n" + bytes(range(6)))
        self.assertEqual((w, h, bytes(rgb)), (2, 1, bytes(range(6))))
        with self.assertRaises(ValueError):
            t.parse_ppm(b"P6\n2 2\n255\n\x00")

    def test_message(self):
        self.assertEqual(
            t.overlay_message([("pen", (1.04, 2.0, 3.0, 4.0))]),
            '{"shape": "tracks", "boxes": [{"x": 1.0, "y": 2.0, "w": 3.0, "h": 4.0, "label": "pen"}]}\n',
        )

    def test_ask_interval(self):
        # Each empty answer doubles the wait, up to 16x; a find resets it.
        self.assertEqual([t.ask_interval(6.0, n) for n in range(6)], [6.0, 12.0, 24.0, 48.0, 96.0, 96.0])
        self.assertEqual(t.ask_interval(6.0, 0), 6.0)


D = t.Detection
PEN = (100.0, 100.0, 20.0, 200.0)
MUG = (400.0, 300.0, 120.0, 120.0)


class Dedup(unittest.TestCase):
    def test_one_box_many_names_is_one_object(self):
        found = [D("brown pencil", (101, 99, 20, 201), 0.41), D("brown pen", PEN, 0.45)]
        (pen,) = t.dedup(found, 0.5, 0.08)
        self.assertEqual((pen.label, pen.score, pen.candidates), ("brown pen", 0.45, ["brown pencil"]))

    def test_three_names_on_one_pen(self):
        found = [D("blue pen", PEN, 0.62), D("blue pencil", PEN, 0.58), D("blue watch", PEN, 0.30)]
        (pen,) = t.dedup(found, 0.5, 0.08)
        # The watch is far below the pen's score: suppressed, not a candidate.
        self.assertEqual((pen.label, pen.candidates), ("blue pen", ["blue pencil"]))

    def test_clear_winner_needs_no_verify(self):
        (pen,) = t.dedup([D("pen", PEN, 0.8), D("pencil", PEN, 0.5)], 0.5, 0.08)
        self.assertIsNone(pen.candidates)

    def test_separate_things_and_low_overlap_stay(self):
        out = t.dedup([D("pen", PEN, 0.5), D("mug", MUG, 0.7), D("pen", (100, 260, 20, 200), 0.4)], 0.5, 0.08)
        self.assertEqual([d.label for d in out], ["mug", "pen", "pen"])

    def test_a_part_inside_the_same_thing_is_not_another(self):
        # Seen live: one tie as (438, 432, 84, 286) and (446, 440, 42, 280), IoU 0.49.
        out = t.dedup([D("tie", (438, 432, 84, 286), 0.66), D("tie", (446, 440, 42, 280), 0.25)], 0.5, 0.08)
        self.assertEqual(len(out), 1)
        # A different thing lying inside a bigger one's box stays its own.
        out = t.dedup([D("tray", (0, 0, 500, 300), 0.8), D("scalpel", (50, 50, 200, 20), 0.6)], 0.5, 0.08)
        self.assertEqual([d.label for d in out], ["tray", "scalpel"])

    def test_message_marks_verify_and_keeps_the_old_form(self):
        line = t.overlay_message([("pen", (1, 2, 3, 4), {"verify": True, "candidates": ["pencil"]})], {"count": 1})
        self.assertEqual(
            line,
            '{"shape": "tracks", "boxes": [{"x": 1, "y": 2, "w": 3, "h": 4, "label": "pen", "verify": true, '
            '"candidates": ["pencil"]}], "hud": {"count": 1}}\n',
        )
        self.assertEqual(t.overlay_message([("pen", (1, 2, 3, 4), {})]), t.overlay_message([("pen", (1, 2, 3, 4))]))


def run(consensus, frames, fps=20.0, start=0.0, hands=None):
    """Feed `frames` (each a list of Detections) at `fps`; the last time."""
    now = start
    for i, found in enumerate(frames):
        now = start + i / fps
        consensus.update(now, found, hands=hands)
    return now


class Counting(unittest.TestCase):
    def test_fresh_and_frames_since_seen(self):
        c = t.Consensus()
        run(c, [[D("pen", PEN, 0.5)]] * 5 + [[]] * 3)
        (pen,) = c.objects()
        self.assertEqual((pen["is_fresh"], pen["frames_since_seen"]), (False, 3))

    def test_ghost_boxes_are_not_counted(self):
        c = t.Consensus(window_s=1.5, min_ratio=0.7, max_gap=2)
        run(c, [[D("pen", PEN, 0.5), D("mug", MUG, 0.6)]] * 30)
        self.assertEqual(len(c.stable_objects()), 2)
        # The pen is taken away: its box may still be on screen for a moment,
        # but within max_gap + 1 frames it is no longer counted.
        run(c, [[D("mug", MUG, 0.6)]] * 3, start=1.5)
        self.assertEqual([o["label"] for o in c.stable_objects()], ["mug"])
        self.assertEqual(t.fresh_count(c.objects()), 1)
        # A box kept for display, never seen this frame, counts as nothing.
        ghost = {"label": "pen", "is_fresh": False, "frames_since_seen": 1}
        self.assertEqual(t.fresh_count([ghost]), 0)

    def test_a_one_frame_dropout_keeps_the_count(self):
        c = t.Consensus(window_s=1.5, min_ratio=0.7, max_gap=2)
        frames = [[D("pen", PEN, 0.5)]] * 30
        counts = []
        for i, found in enumerate(frames[:25] + [[]] + frames[:9]):
            c.update(i / 20.0, found)
            counts.append(len(c.stable_objects()))
        self.assertEqual(counts[24], 1)  # counted before the dropout
        self.assertEqual(counts[25:], [1] * 10)  # the dropout frame and after

    def test_a_flicker_is_never_counted(self):
        c = t.Consensus(window_s=1.5, min_ratio=0.7)
        stray = D("pen", (900, 900, 30, 30), 0.17)
        seen = []
        for i in range(60):
            c.update(i / 20.0, [D("mug", MUG, 0.6)] + ([stray] if i in (25, 26) else []))
            seen.append([o["label"] for o in c.stable_objects()])
        self.assertTrue(all("pen" not in labels for labels in seen))
        self.assertEqual(seen[-1], ["mug"])

    def test_a_new_thing_counts_only_after_a_while(self):
        c = t.Consensus(window_s=1.5, min_ratio=0.7)
        run(c, [[D("pen", PEN, 0.5)]] * 10)  # 0.45 s
        self.assertEqual(c.stable_objects(), [])
        run(c, [[D("pen", PEN, 0.5)]] * 22)  # 1.05 s
        self.assertEqual(len(c.stable_objects()), 1)

    def test_a_name_flicker_keeps_one_object_and_its_usual_name(self):
        c = t.Consensus()
        frames = [[D("pen" if i % 4 else "pencil", PEN, 0.5)] for i in range(30)]
        run(c, frames)
        (obj,) = c.stable_objects()
        self.assertEqual(obj["label"], "pen")

    def test_outside_the_region_looked_at_is_not_a_miss(self):
        c = t.Consensus()
        run(c, [[D("pen", PEN, 0.5)]] * 30)
        c.update(1.55, [], region=(1000.0, 1000.0, 500.0, 500.0))
        (pen,) = c.objects()
        self.assertEqual(pen["frames_since_seen"], 0)


class Hands(unittest.TestCase):
    def test_held_does_not_flip_on_one_frame(self):
        d = t.Debounce("UNKNOWN", frames=5, seconds=0.3)
        states = [d.update(raw, i / 20.0) for i, raw in enumerate(["HELD", "UNKNOWN"] * 10)]
        self.assertEqual(set(states), {"UNKNOWN"})
        states = [d.update("HELD", 1.0 + i / 20.0) for i in range(6)]
        self.assertEqual(states, ["UNKNOWN"] * 4 + ["HELD"] * 2)

    def test_held_follows_a_slow_camera_by_time(self):
        d = t.Debounce("UNKNOWN", frames=5, seconds=0.3)
        self.assertEqual([d.update("HELD", s) for s in (0.0, 0.2, 0.4)], ["UNKNOWN", "UNKNOWN", "HELD"])

    def test_a_hand_on_a_counted_object_is_held(self):
        c = t.Consensus(held_frames=3)
        hand = (95.0, 150.0, 60.0, 60.0)
        run(c, [[D("pen", PEN, 0.5)]] * 5, hands=[hand])
        self.assertEqual(c.objects()[0]["held"], "HELD")
        run(c, [[D("pen", PEN, 0.5)]] * 5, hands=[], start=1.0)
        self.assertEqual(c.objects()[0]["held"], "UNKNOWN")

    def test_tray_clear_needs_a_second_with_no_hand(self):
        tray = t.TrayClear(hold_s=1.0)
        self.assertFalse(tray.update(0, 0.0))
        self.assertFalse(tray.update(0, 0.9))
        self.assertTrue(tray.update(0, 1.0))
        # One hand in one frame: not clear at once, and the second starts over.
        self.assertFalse(tray.update(1, 1.05))
        self.assertFalse(tray.update(0, 1.10))
        self.assertFalse(tray.update(0, 2.05))
        self.assertTrue(tray.update(0, 2.10))

    def test_hud(self):
        self.assertEqual(t.hud_text({"count": 3, "tray_clear": True}), "3 OBJECTS  |  TRAY CLEAR")
        self.assertEqual(t.hud_text({"count": 1, "verify": 1, "tray_clear": False}), "1 OBJECT  |  1 TO VERIFY  |  HANDS IN FRAME")
        self.assertEqual(t.hud_text({"count": 0}), "0 OBJECTS")


class LocalOnly(unittest.TestCase):
    def test_camera_mode_never_asks_the_model(self):
        s = t.Settings(ask_model=True)
        self.assertTrue(t.may_ask_model(s, ""))
        self.assertTrue(t.may_ask_model(s, "screen"))
        for source in ("/dev/video0", "0", "rtsp://10.0.0.5/stream", "/tmp/tray.mp4"):
            self.assertFalse(t.may_ask_model(s, source), source)
        self.assertFalse(t.may_ask_model(t.Settings(ask_model=False), ""))

    def test_the_last_guard_refuses_to_send(self):
        t.LOCAL_ONLY.set()
        try:
            with self.assertRaisesRegex(RuntimeError, "camera mode"):
                t.ask_model(b"", 1, 1, ["pen"])
        finally:
            t.LOCAL_ONLY.clear()

    def test_settings_are_read(self):
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False) as f:
            f.write('tracker_dedup_iou = 0.6\ntracker_consensus_window_s = 2\ntracker_source = "/dev/video0"\n'
                    "tracker_watch_hands = false\n")
        s = t.load_settings(Path(f.name))
        self.assertEqual((s.dedup_iou, s.consensus_window_s, s.source, s.watch_hands), (0.6, 2.0, "/dev/video0", False))
        # A bool where a number goes, or a number where a bool goes, is ignored.
        with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False) as f:
            f.write("tracker_ask_model = false\ntracker_max_boxes = true\ntracker_watch_hands = 0\n")
        s = t.load_settings(Path(f.name))
        self.assertEqual((s.ask_model, s.max_boxes, s.watch_hands), (False, 6, True))


# ------------------------------------------------------------------ instruments (need numpy and OpenCV:
# run with .venv-track/bin/python; the plain system Python skips them)

try:
    import cv2
    import numpy as np

    import instruments as ins
except ImportError:  # pragma: no cover
    np = None

needs_cv = unittest.skipIf(np is None, "numpy / OpenCV not installed (use .venv-track/bin/python)")
MODEL = Path(__file__).resolve().parent.parent / "models" / "yoloe-11s-seg.pt"


def unit(seed: int, d: int = 512):
    v = np.random.default_rng(seed).normal(size=d).astype(np.float32)
    return v / np.linalg.norm(v)


def wedge(angle: float = 0.0, flip: bool = False, size: int = 400):
    """A synthetic instrument: wide ring end, narrow tip end, at `angle` degrees.
    Returns (image, mask): the tip end is painted bright so it can be found."""
    mask = np.zeros((size, size), np.uint8)
    pts = np.array([[60, 170], [60, 230], [340, 205], [340, 195]], np.int32)  # wide at x=60, tip at x=340
    if flip:
        pts[:, 0] = size - pts[:, 0]
    cv2.fillPoly(mask, [pts], 255)
    image = np.full((size, size, 3), 40, np.uint8)
    image[mask > 0] = (180, 180, 180)
    tip_x = 340 if not flip else size - 340
    cv2.circle(image, (tip_x - (15 if not flip else -15), 200), 6, (0, 0, 255), -1)  # a red mark near the tip
    rot = cv2.getRotationMatrix2D((size / 2, size / 2), angle, 1.0)
    return cv2.warpAffine(image, rot, (size, size), borderValue=(40, 40, 40)), cv2.warpAffine(mask, rot, (size, size), flags=cv2.INTER_NEAREST)


@needs_cv
class Enrolment(unittest.TestCase):
    def test_views_are_normalised_then_averaged(self):
        a, b = unit(1), unit(2)
        # A view's scale (brightness, size) must not weigh more.
        avg = ins.average_embeddings([a * 10.0, b.reshape(1, 1, -1) * 0.1])
        want = (a + b) / np.linalg.norm(a + b)
        np.testing.assert_allclose(avg, want, atol=1e-6)
        self.assertAlmostEqual(float(np.linalg.norm(avg)), 1.0, places=5)
        with self.assertRaises(ValueError):
            ins.average_embeddings([])

    def test_enroll_instrument_takes_three_to_five_views_at_the_live_size(self):
        seen = []

        def fake_vpe(model, image, box, imgsz):
            seen.append(imgsz)
            return unit(len(seen)).reshape(1, 1, -1)

        shots = [(None, [0, 0, 10, 10])] * 4
        out = t.enroll_instrument(None, shots, 640, embed=fake_vpe)
        self.assertEqual(seen, [640] * 4)
        np.testing.assert_allclose(out, ins.average_embeddings([unit(k) for k in (1, 2, 3, 4)]), atol=1e-6)
        for n in (2, 6):
            with self.assertRaises(ValueError):
                t.enroll_instrument(None, [(None, [0, 0, 1, 1])] * n, 640, embed=fake_vpe)

    def test_the_profile_maps_classes_to_instruments(self):
        emb, names, classes = ins.build_profile({"metz": unit(1), "kocher": unit(2)}, ["kocher", "metz", "absent"])
        self.assertEqual((emb.shape, emb.dtype), ((1, 2, 512), np.float32))
        self.assertEqual(names, ["object0", "object1"])
        self.assertEqual(classes, {"0": "kocher", "1": "metz"})

    def test_checkpoint_must_be_promptable_seg(self):
        self.assertEqual(t.promptable_checkpoint("yoloe-11l-seg.pt"), "yoloe-11l-seg.pt")
        for bad in ("yoloe-11s-seg-pf.pt", "yoloe-11s.pt", "yolo11n.pt"):
            self.assertEqual(t.promptable_checkpoint(bad), "yoloe-11s-seg.pt", bad)

    @unittest.skipUnless(MODEL.is_file(), "models/yoloe-11s-seg.pt not downloaded")
    def test_real_views_are_saved_and_reloaded_through_yoloe(self):
        """The real thing: VPEs from YOLOE on a picture, averaged, saved with
        save_prompt_embeddings, read back with load_prompt_embeddings."""
        import os
        import tempfile

        import ultralytics
        from ultralytics import YOLOE

        here = os.getcwd()
        os.chdir(MODEL.parent)
        try:
            model = YOLOE(str(MODEL))
        finally:
            os.chdir(here)
        image = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "zidane.jpg"))
        tie = [437, 432, 522, 718]
        shots = [(image, tie), (cv2.flip(image, 1), [1280 - 522, 432, 1280 - 437, 718]), (image, [440, 440, 515, 700])]
        vpe = t.enroll_instrument(model, shots, 640)
        self.assertEqual(vpe.shape, (512,))
        with tempfile.TemporaryDirectory() as tmp:
            npz, side = Path(tmp) / "tray_profile.npz", Path(tmp) / "tray_profile.json"
            t.save_tray_profile(model, {"tie": vpe}, ["tie"], "demo_utensils", 640, npz, side)
            fresh = YOLOE(str(MODEL))
            profile, sidecar = t.load_tray_profile(fresh, npz, side)
        self.assertEqual((sidecar["classes"], sidecar["imgsz"], sidecar["kit"]), ({"0": "tie"}, 640, "demo_utensils"))
        np.testing.assert_allclose(profile["tie"].numpy(), vpe, atol=1e-6)
        # Bound to the detector, the averaged prompt finds the tie again.
        fresh.set_classes(["object0"], profile["tie"].reshape(1, 1, -1))
        result = fresh.predict(image, imgsz=640, conf=0.1, verbose=False)[0]
        self.assertTrue(any(t.iou((x1, y1, x2 - x1, y2 - y1), (437, 432, 85, 286)) > 0.5
                            for x1, y1, x2, y2 in result.boxes.xyxy.tolist()))


@needs_cv
class TipCrop(unittest.TestCase):
    def test_principal_axis_follows_the_instrument(self):
        for angle in (0, 37, 90, 145):
            _, mask = wedge(angle)
            pa = ins.principal_axis(mask)
            # Along the axis ~280 px long, across it ~60 px wide, whatever the turn.
            self.assertAlmostEqual(pa["length"], 281, delta=6)
            self.assertLess(pa["width"], 75)

    def test_the_tip_is_the_narrow_end_turned_right(self):
        for angle in (0, 37, 90, 145, 260):
            for flip in (False, True):
                image, mask = wedge(angle, flip)
                tip = ins.tip_crop(image, mask, fraction=0.35)
                red = (tip[:, :, 2] > 200) & (tip[:, :, 1] < 80)
                self.assertTrue(red.any(), f"angle {angle} flip {flip}: the red tip mark is not in the tip crop")
                # Oriented: the crop is wider than tall, and the mark is in its right half.
                self.assertGreater(tip.shape[1], tip.shape[0])
                self.assertGreater(np.nonzero(red)[1].mean(), tip.shape[1] / 2)

    def test_turning_gives_the_same_picture(self):
        crops = [ins.full_crop(*wedge(a, f)) for a, f in ((0, False), (73, False), (200, True))]
        shapes = np.array([c.shape[:2] for c in crops])
        self.assertLess(np.ptp(shapes[:, 0]), 6)
        self.assertLess(np.ptp(shapes[:, 1]), 6)

    def test_the_background_is_masked_out(self):
        image, mask = wedge(30)
        image[mask == 0] = (0, 255, 0)  # a green drape
        full = ins.full_crop(image, mask)
        green = (full[:, :, 1] == 255) & (full[:, :, 0] == 0)
        self.assertFalse(green.any())

    def test_length_needs_a_scale(self):
        _, mask = wedge(0)
        self.assertIsNone(ins.length_mm(mask, None))
        self.assertAlmostEqual(ins.length_mm(mask, 2.0), 140.5, delta=3)

    def test_aruco_marker_gives_the_scale(self):
        side = 120  # px, for a 40 mm marker: 3 px per mm
        marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 7, side)
        mat = np.full((400, 400, 3), 255, np.uint8)
        mat[100 : 100 + side, 100 : 100 + side] = marker[:, :, None]
        self.assertAlmostEqual(ins.aruco_px_per_mm(mat, 40.0), 3.0, delta=0.1)
        self.assertIsNone(ins.aruco_px_per_mm(np.full((200, 200, 3), 255, np.uint8), 40.0))
        self.assertIsNone(ins.aruco_px_per_mm(mat, 0))


@needs_cv
class Verification(unittest.TestCase):
    def banks(self):
        return {
            "debakey": {"full": np.stack([unit(1, 8)]), "tip": np.stack([unit(2, 8)])},
            "adson": {"full": np.stack([unit(3, 8)]), "tip": np.stack([unit(4, 8)])},
        }

    def test_the_closest_instrument_wins_by_a_margin(self):
        scores = ins.score_candidates(unit(1, 8), unit(2, 8), self.banks())
        self.assertEqual(scores[0], ("debakey", 1.0))
        v = ins.verdict(scores, floor=0.6, margin=0.04)
        self.assertEqual((v["status"], v["instrument_id"]), ("VERIFIED", "debakey"))

    def test_below_the_floor_is_unverified_not_misnamed(self):
        v = ins.verdict([("debakey", 0.55), ("adson", 0.2)], floor=0.6, margin=0.04)
        self.assertEqual((v["status"], v["instrument_id"], v["best_guess"]), ("UNVERIFIED", None, "debakey"))

    def test_a_near_tie_is_unverified(self):
        v = ins.verdict([("debakey", 0.82), ("adson", 0.80)], floor=0.6, margin=0.04)
        self.assertEqual((v["status"], v["runner_up"]), ("UNVERIFIED", "adson"))
        self.assertIn("margin", v["reason"])
        self.assertEqual(ins.verdict([])["status"], "UNVERIFIED")

    def test_tip_weighs_more_than_the_whole(self):
        # Same handle as DeBakey, Adson's tip: the tip decides.
        scores = dict(ins.score_candidates(unit(1, 8), unit(4, 8), {
            "debakey": {"full": np.stack([unit(1, 8)]), "tip": np.stack([unit(2, 8)])},
            "adson": {"full": np.stack([unit(1, 8)]), "tip": np.stack([unit(4, 8)])},
        }))
        self.assertGreater(scores["adson"], scores["debakey"])

    def test_length_separates_look_alikes(self):
        same = {"full": np.stack([unit(1, 8)]), "tip": np.stack([unit(2, 8)])}
        banks = {"kelly_14cm": same, "kelly_16cm": same}
        expected = {"kelly_14cm": 140.0, "kelly_16cm": 160.0}
        scores = ins.score_candidates(unit(1, 8), unit(2, 8), banks, 158.0, expected)
        self.assertEqual(scores[0][0], "kelly_16cm")
        self.assertEqual(ins.verdict(scores, 0.6, 0.04)["status"], "VERIFIED")
        # No scale: the two cannot be told apart, and it says so.
        self.assertEqual(ins.verdict(ins.score_candidates(unit(1, 8), unit(2, 8), banks), 0.6, 0.04)["status"], "UNVERIFIED")


class FakeEmbedder:
    """Stands in for DINOv2: the instrument's mean colour (the grey the
    background is blanked to left out), normalised."""

    def embed(self, images):
        rows = []
        for im in images:
            px = im.reshape(-1, 3).astype(np.float32)
            px = px[(np.abs(px - 128).sum(axis=1) > 3)]
            rows.append(px.mean(axis=0))
        return ins.l2n(np.stack(rows))


@needs_cv
class Corrections(unittest.TestCase):
    def setUp(self):
        import tempfile

        self.tmp = tempfile.TemporaryDirectory()
        self.reg = ins.Registry(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_append_prototype_is_bounded(self):
        bank = {"full": np.zeros((0, 8), np.float32), "tip": np.zeros((0, 8), np.float32)}
        for k in range(5):
            bank = ins.append_prototype(bank, unit(k, 8) * 3, unit(k + 10, 8), most=3)
        self.assertEqual(bank["full"].shape, (3, 8))
        np.testing.assert_allclose(bank["full"][-1], unit(4, 8), atol=1e-6)  # newest kept, normalised

    def test_a_correction_adds_a_prototype_and_its_crops(self):
        rec = self.reg.add_instrument("Metzenbaum scissors", ["metz", "fine scissors"], 2, "general_laparotomy", 180)
        iid = rec["instrument_id"]
        self.assertEqual(iid, "metzenbaum_scissors")
        image, mask = wedge(20)
        self.assertEqual(self.reg.append_prototype(iid, unit(1, 8), unit(2, 8), "enroll", (image, image)), 1)
        self.assertEqual(self.reg.append_prototype(iid, unit(3, 8), unit(4, 8), "correction", (image, image)), 2)
        again = ins.Registry(Path(self.tmp.name))  # from disk
        self.assertEqual(again.bank(iid)["full"].shape, (2, 8))
        refs = again.instrument(iid)["references"]
        self.assertEqual([r["source"] for r in refs], ["enroll", "correction"])
        self.assertTrue(all((Path(self.tmp.name) / r["full"]).is_file() for r in refs))

    def test_verifier_learns_from_a_correction(self):
        """correct_label's job: the live crop becomes a prototype; the same
        thing seen again is then VERIFIED as that instrument."""
        a = self.reg.add_instrument("DeBakey forceps", ["debakey"], 1)["instrument_id"]
        b = self.reg.add_instrument("Adson forceps", ["adson"], 1)["instrument_id"]
        settings = t.Settings(verify_floor=0.9, verify_margin=0.001)
        v = t.Verifier(self.reg, settings, embedder=FakeEmbedder())
        image, mask = wedge(10)
        other = image.copy()
        other[mask > 0] = (30, 160, 230)  # Adson: another colour
        v.run_job({"kind": "learn", "track_id": -1, "instrument_id": b, "crop": other, "mask": mask, "source": "enroll"})
        before = v.run_job({"kind": "verify", "track_id": 3, "crop": image, "mask": mask})
        self.assertEqual(before["status"], "UNVERIFIED")  # nothing like it enrolled yet
        taught = v.run_job({"kind": "learn", "track_id": 3, "instrument_id": a, "crop": image, "mask": mask})
        self.assertEqual((taught["status"], taught["instrument_id"]), ("VERIFIED", a))
        image2, mask2 = wedge(120)  # the same instrument, turned
        after = v.run_job({"kind": "verify", "track_id": 3, "crop": image2, "mask": mask2})
        self.assertEqual((after["status"], after["instrument_id"]), ("VERIFIED", a))
        self.assertEqual(self.reg.summary()["instruments"][a]["corrections"], 1)

    def test_registry_kits_aliases_and_ids(self):
        r = self.reg
        self.assertEqual(r.active_kit, "demo_utensils")
        self.assertIn("general_laparotomy", r.data["kits"])
        r.add_instrument("Kocher clamp", ["kocher"], 4, "general_laparotomy")
        r.add_instrument("Kocher clamp", ["straight kocher"], 6, "general_laparotomy")  # the same one, updated
        rec = r.instrument("kocher_clamp")
        self.assertEqual((rec["spoken_aliases"], rec["default_tray_count"]), (["kocher", "straight kocher"], 6))
        self.assertEqual(r.resolve("the Kocher"), "kocher_clamp")
        self.assertEqual(r.resolve("Kocher Clamp"), "kocher_clamp")
        self.assertIsNone(r.resolve("mixter"))
        r.set_active_kit("general_laparotomy")
        self.assertEqual(r.kit_instruments(), ["kocher_clamp"])
        with self.assertRaises(KeyError):
            r.set_active_kit("cardiac")
        self.assertEqual(ins.Registry(Path(self.tmp.name)).active_kit, "general_laparotomy")


class EnrolSteps(unittest.TestCase):
    def frame(self, flow, now, objects, tray_clear=True, hands=0):
        return flow.step(now, objects, tray_clear, hands)

    def test_views_are_taken_one_still_instrument_at_a_time(self):
        flow = t.EnrollFlow("metz", shots=3, settle_s=0.5)
        tool = D("tool", (100, 100, 30, 200), 0.6, polygon=[(100, 100), (130, 100), (115, 300)])
        # Hands in view, or two things on the mat: no view.
        self.assertIsNone(self.frame(flow, 0.0, [tool], tray_clear=False, hands=1))
        self.assertIsNone(self.frame(flow, 0.1, [tool, D("tool", MUG, 0.5, polygon=[(0, 0), (1, 0), (1, 1)])]))
        self.assertIn("2 things", flow.message)
        # Alone and still for settle_s: take it.
        self.assertIsNone(self.frame(flow, 1.0, [tool]))
        self.assertIsNone(self.frame(flow, 1.3, [tool]))
        self.assertEqual(self.frame(flow, 1.6, [tool]), "capture")
        flow.captured("view 1")
        # The same pose again is not a new view: a hand must turn it first.
        self.assertIsNone(self.frame(flow, 3.0, [tool]))
        self.assertIsNone(self.frame(flow, 3.6, [tool]))
        self.assertIn("turn or flip", flow.message)
        self.frame(flow, 4.0, [tool], tray_clear=False, hands=1)
        self.assertIsNone(self.frame(flow, 5.0, [tool]))
        self.assertEqual(self.frame(flow, 5.6, [tool]), "capture")
        flow.captured("view 2")
        self.frame(flow, 6.0, [], tray_clear=False, hands=1)
        self.frame(flow, 7.0, [tool])
        self.assertEqual(self.frame(flow, 7.6, [tool]), "capture")
        flow.captured("view 3")
        self.assertEqual((flow.phase, len(flow.views)), ("saving", 3))

    def test_no_view_without_a_clean_mask_and_shots_are_three_to_five(self):
        flow = t.EnrollFlow("metz", shots=9)
        self.assertEqual(flow.shots, 5)
        self.assertEqual(t.EnrollFlow("x", shots=1).shots, 3)
        bare = D("tool", (100, 100, 30, 200), 0.6)
        for k in range(10):
            self.assertIsNone(flow.step(k * 0.2, [bare], True, 0))
        self.assertIn("outline", flow.message)


class ModelParsing(unittest.TestCase):
    def test_parse_boxes_pixels_and_norm1000(self):
        raw = '[{"name": "pen", "x": 100, "y": 200, "w": 50, "h": 250}]'
        self.assertEqual(t.parse_boxes(raw, ["pen"], 1920, 1080, norm1000=False), [("pen", (100.0, 200.0, 50.0, 250.0))])
        self.assertEqual(t.parse_boxes(raw, ["pen"], 1920, 1080, norm1000=True), [("pen", (192.0, 216.0, 96.0, 270.0))])

    def test_model_endpoint_gemini_and_openai_compatible(self):
        with tempfile.TemporaryDirectory() as tmp:
            gem_cfg = Path(tmp) / "gem.toml"
            gem_cfg.write_text('provider = "gemini:gemini-3.1-flash-lite"\n[keys]\ngemini = "TEST_GEM_KEY"\n', encoding="utf-8")
            oai_cfg = Path(tmp) / "oai.toml"
            oai_cfg.write_text(
                'provider = "openai-compatible:anthropic/claude-haiku-5.5"\n'
                '[keys]\nopenai-compatible = "TEST_OAI_KEY"\n'
                '[base_urls]\nopenai-compatible = "https://openrouter.ai/api/v1"\n',
                encoding="utf-8",
            )
            old_g = os.environ.get("TEST_GEM_KEY")
            old_o = os.environ.get("TEST_OAI_KEY")
            os.environ["TEST_GEM_KEY"] = "secret-gem"
            os.environ["TEST_OAI_KEY"] = "secret-oai"
            try:
                ep = t.model_endpoint(gem_cfg)
                self.assertIsNotNone(ep)
                kind, url, model, key = ep
                self.assertEqual((kind, model, key), ("gemini", "gemini-3.1-flash-lite", "secret-gem"))
                self.assertTrue(url.endswith("/models/gemini-3.1-flash-lite:generateContent"))

                ep2 = t.model_endpoint(oai_cfg)
                self.assertEqual(
                    ep2,
                    ("openai-compatible", "https://openrouter.ai/api/v1/chat/completions", "anthropic/claude-haiku-5.5", "secret-oai"),
                )
            finally:
                os.environ.pop("TEST_GEM_KEY", None) if old_g is None else os.environ.__setitem__("TEST_GEM_KEY", old_g)
                os.environ.pop("TEST_OAI_KEY", None) if old_o is None else os.environ.__setitem__("TEST_OAI_KEY", old_o)


# ------------------------------------------------------------------ tray counts (src/counts.py)

import counts as cs  # noqa: E402

FRAME = (0.0, 0.0, 1200.0, 900.0)
NAMES = {"kocher": "Kocher clamp", "metz": "Metzenbaum scissors", "adson": "Adson forceps"}
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "count_session.json"


def obj(tid, instrument, box=(100.0, 100.0, 60.0, 240.0)):
    """A stable object as Consensus.stable_objects gives it."""
    return {"id": tid, "label": NAMES.get(instrument, instrument), "instrument_id": instrument, "box": box}


def item(tid, instrument, status="VERIFIED", overlap=None, box=(100.0, 100.0, 60.0, 240.0)):
    v = {"status": status, "instrument_id": instrument if status == "VERIFIED" else None, "best_guess": instrument,
         "score": 0.8 if status == "VERIFIED" else 0.5, "margin": 0.1, "reason": ""}
    return cs.make_item(tid, instrument, v, box, FRAME, {"area": 5000.0, "solidity": 0.7}, overlap, NAMES)


def capture(items):
    return {"captured_at": cs.now_iso(), "image": "x/tray.jpg", "image_annotated": "x/tray-annotated.jpg",
            "frame": list(FRAME), "items": items}


class CountGate(unittest.TestCase):
    """Hand-in-frame count rejection: never a count with tray_clear false."""

    def test_hands_in_frame_refuses_the_count(self):
        self.assertEqual(cs.gate(False), cs.HANDS_MESSAGE)
        self.assertEqual(cs.HANDS_MESSAGE, "Hands detected \u2014 clear tray to count")
        self.assertIsNone(cs.gate(True))
        # Hands not watched at all: no count either (nothing can gate it).
        self.assertIn("not being watched", cs.gate(None))

    def test_a_hand_during_the_window_spoils_the_count(self):
        agg = cs.Aggregator(1.75)
        agg.feed(0.0, [obj(1, "kocher")], True)
        agg.feed(0.5, [obj(1, "kocher")], True)
        agg.feed(0.9, [obj(1, "kocher")], False)  # a hand comes in
        self.assertTrue(agg.done.is_set())
        self.assertEqual(agg.error, cs.HANDS_MESSAGE)
        self.assertIsNone(agg.result)
        agg.feed(3.0, [obj(1, "kocher")], True)  # nothing after it is taken
        self.assertIsNone(agg.result)

    def test_the_window_is_one_and_a_half_to_two_seconds(self):
        self.assertEqual(cs.Aggregator(0.2).window_s, 1.5)
        self.assertEqual(cs.Aggregator(9.0).window_s, 2.0)
        agg = cs.Aggregator(1.75)
        frames = [k * 0.1 for k in range(30)]
        for now in frames:
            if agg.done.is_set():
                break
            # Track 2 drops out of most frames: a flicker is not counted.
            stable = [obj(1, "kocher"), obj(3, "metz")] + ([obj(2, "adson")] if now < 0.3 else [])
            agg.feed(now, stable, True)
        self.assertTrue(agg.done.is_set())
        self.assertEqual(agg.error, "")
        self.assertGreaterEqual(agg.frames, 17)  # not before 1.75 s of frames
        self.assertEqual([r["id"] for r in agg.result], [1, 3])
        self.assertEqual(agg.result[0]["instrument_id"], "kocher")

    def test_the_majority_name_wins_over_the_window(self):
        agg = cs.Aggregator(1.5)
        for k in range(20):
            agg.feed(k * 0.1, [obj(1, "adson" if k % 4 == 0 else "kocher")], True)
        self.assertEqual(agg.result[0]["instrument_id"], "kocher")


class PrePostDiff(unittest.TestCase):
    """Exact pre/post diff math: matched, missing, extra, unverified."""

    def test_matched_missing_extra_and_unverified(self):
        pre = {"kocher": 3, "metz": 2, "adson": 1}
        post = [item(1, "kocher"), item(2, "kocher"), item(3, "metz"), item(4, "metz"), item(5, "metz"),
                item(6, "adson", status="UNVERIFIED")]
        d = cs.diff_counts(pre, post)
        self.assertEqual(d["matched"], {"kocher": 2, "metz": 2})
        self.assertEqual(d["missing"], {"kocher": 1, "adson": 1})  # an amber one counts as nothing
        self.assertEqual(d["extra"], {"metz": 1})
        self.assertEqual((d["unverified"], d["overlaps"], d["pre_total"], d["post_total"]), (1, 0, 6, 6))
        self.assertFalse(d["balanced"])
        self.assertEqual(cs.item_roles(pre, post), ["matched", "matched", "matched", "matched", "extra", "unverified"])

    def test_a_full_match_is_balanced(self):
        pre = {"kocher": 2, "metz": 1}
        d = cs.diff_counts(pre, [item(1, "metz"), item(2, "kocher"), item(3, "kocher")])
        self.assertEqual((d["matched"], d["missing"], d["extra"], d["unverified"]), ({"kocher": 2, "metz": 1}, {}, {}, 0))
        self.assertTrue(d["balanced"])

    def test_everything_missing_and_an_empty_pre(self):
        self.assertEqual(cs.diff_counts({"kocher": 2}, [])["missing"], {"kocher": 2})
        d = cs.diff_counts({}, [item(1, "metz")])
        self.assertEqual((d["extra"], d["balanced"]), ({"metz": 1}, False))

    def test_a_pile_is_never_balanced(self):
        d = cs.diff_counts({"kocher": 1}, [item(1, "kocher", overlap="2.1x the area of one")])
        self.assertEqual((d["matched"], d["overlaps"], d["balanced"]), ({"kocher": 1}, 1, False))
        self.assertEqual(cs.item_roles({"kocher": 1}, [item(1, "kocher", overlap="x")]), ["overlap"])

    def test_the_ghost_is_the_very_tool_that_went(self):
        left, mid, right = (100.0, 300.0, 60.0, 240.0), (500.0, 300.0, 60.0, 240.0), (900.0, 300.0, 60.0, 240.0)
        pre = [item(1, "kocher", box=left), item(2, "kocher", box=mid), item(3, "kocher", box=right), item(4, "metz", box=mid)]
        # The middle Kocher went; the others moved a little.
        post = [item(7, "kocher", box=(905.0, 310.0, 60.0, 240.0)), item(8, "kocher", box=(96.0, 298.0, 60.0, 240.0))]
        self.assertEqual([it["track_id"] for it in cs.missing_refs(pre, post, "kocher", 1)], [2])
        self.assertEqual([it["track_id"] for it in cs.missing_refs(pre, [], "kocher", 2)], [1, 2])
        self.assertEqual(cs.missing_refs(pre, post, "adson", 1), [])

    def test_without_the_verifier_nothing_is_verified(self):
        it = cs.make_item(4, "kocher", None, (0, 0, 10, 10), FRAME, None, None, NAMES)
        self.assertEqual((it["status"], it["instrument_id"], it["best_guess"]), ("UNVERIFIED", None, "kocher"))


def outline(w: float, h: float, x: float = 0.0, y: float = 0.0) -> list:
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


class Overlap(unittest.TestCase):
    """The overlapping-cluster warning against an enrolled single tool's norm."""

    def setUp(self):
        # A thin tool, enrolled from four views: about 40 x 250 px, fairly solid.
        self.norm = cs.shape_norm([cs.shape_of(outline(40, 250)), cs.shape_of(outline(42, 248)),
                                   cs.shape_of(outline(38, 252)), None])

    def test_area_and_solidity_of_an_outline(self):
        self.assertEqual(cs.shape_of(outline(10, 20)), {"area": 200.0, "solidity": 1.0})
        # An L: 3/4 of its hull's area... less, as the hull cuts the corner.
        ell = [(0, 0), (20, 0), (20, 10), (10, 10), (10, 20), (0, 20)]
        self.assertEqual(cs.shape_of(ell)["area"], 300.0)
        self.assertAlmostEqual(cs.shape_of(ell)["solidity"], 300 / 350, places=3)
        self.assertIsNone(cs.shape_of([(0, 0), (1, 1)]))
        self.assertEqual((self.norm["area"], self.norm["samples"]), (10000.0, 3))

    def test_one_tool_is_not_a_pile(self):
        self.assertIsNone(cs.overlap_suspected(cs.shape_of(outline(41, 251)), self.norm))
        self.assertIsNone(cs.overlap_suspected(cs.shape_of(outline(50, 260)), self.norm))  # a little larger, turned

    def test_two_tools_side_by_side_in_one_mask_is_a_pile(self):
        reason = cs.overlap_suspected(cs.shape_of(outline(85, 250)), self.norm)
        self.assertIn("2.0x the area of one", reason)  # of the largest view of one

    def test_two_crossed_tools_is_a_pile(self):
        # An X of two 40 x 250 bars: less solid than one, about 1.7x its area.
        cross = [(105, 0), (145, 0), (145, 105), (250, 105), (250, 145), (145, 145), (145, 250), (105, 250),
                 (105, 145), (0, 145), (0, 105), (105, 105)]
        shape = cs.shape_of(cross)
        self.assertLess(shape["solidity"], 0.5)
        self.assertIsNotNone(cs.overlap_suspected(shape, self.norm))
        # Crossed, but only 1.2x the area: the outline alone gives it away.
        small = {"area": 12000.0, "solidity": 0.45}
        self.assertIn("solid", cs.overlap_suspected(small, {"area": 10000.0, "solidity": 0.9}))

    def test_a_tool_taught_flat_and_on_its_side_is_not_a_pile_when_flat(self):
        norm = cs.shape_norm([{"area": 27000.0, "solidity": 0.43, "length": 495.0}, {"area": 15000.0, "solidity": 0.56, "length": 494.0},
                              {"area": 15500.0, "solidity": 0.57, "length": 496.0}])
        self.assertEqual((norm["area"], norm["area_max"], norm["length"]), (15500.0, 27000.0, [494.0, 496.0]))
        self.assertIsNone(cs.overlap_suspected({"area": 28000.0, "solidity": 0.4}, norm))
        self.assertIsNotNone(cs.overlap_suspected({"area": 54000.0, "solidity": 0.4}, norm))

    def test_no_norm_no_guess(self):
        self.assertIsNone(cs.overlap_suspected(cs.shape_of(outline(400, 400)), None))
        self.assertIsNone(cs.overlap_suspected(None, self.norm))


@needs_cv
class CloseLook(unittest.TestCase):
    """src/closer.py: one outline for each tool, out of the many a low bar gives."""

    NORMS = {
        "clamp": {"area": 8000.0, "area_min": 7800.0, "area_max": 8200.0, "length": [400.0, 402.0]},
        "saw": {"area": 6000.0, "area_min": 5900.0, "area_max": 6100.0, "length": [200.0, 202.0]},
        "drill_long": {"area": 3000.0, "area_min": 2900.0, "area_max": 3100.0, "length": [300.0, 302.0]},
        "drill_short": {"area": 2400.0, "area_min": 2300.0, "area_max": 2500.0, "length": [240.0, 242.0]},
    }

    def look(self, rects, score=0.5, **scores):
        """An outline made of rectangles (x, y, w, h), judged with these look-alike scores."""
        import closer

        mask = np.zeros((600, 800), bool)
        for x, y, w, h in rects:
            mask[y:y + h, x:x + w] = True
        k = closer.looks_from("tool", None, score, mask)[0]
        k.scores = sorted(((i, scores.get(i, 0.1)) for i in self.NORMS), key=lambda s: -s[1])
        k.verdict = ins.verdict(k.scores)
        return k

    def choose(self, *looks, **kw):
        import closer

        return closer.choose(list(looks), self.NORMS, 0.6, 0.04, **kw)

    def names(self, chosen):
        return sorted(k.verdict["instrument_id"] or "?" for k in chosen)

    def others(self):
        """Three tools nobody could mistake: they give the tray its scale."""
        return [self.look([(20 + 60 * i, 20, 30, 200)], saw=0.95) for i in range(3)]

    def test_the_whole_tool_stands_not_its_part(self):
        whole = self.look([(400, 50, 20, 400)], clamp=0.75)
        part = self.look([(400, 50, 20, 180)], score=0.9, clamp=0.8)
        (kept,) = self.choose(part, whole)
        self.assertEqual(kept.box, whole.box)

    def test_two_tools_taken_for_one_give_way_to_the_two(self):
        a, b = self.look([(300, 50, 10, 300)], drill_long=0.85), self.look([(320, 50, 10, 300)], drill_long=0.85)
        both = self.look([(300, 50, 10, 300), (320, 50, 10, 300)], score=0.9, drill_long=0.7)
        self.assertEqual(self.names(self.choose(both, a, b)), ["drill_long", "drill_long"])

    def test_pieces_of_a_mask_are_looked_at_on_their_own(self):
        import closer

        mask = np.zeros((600, 800), bool)
        mask[50:350, 300:310] = mask[50:350, 340:350] = True
        mask[500:503, 700:703] = True  # a speck
        whole, a, b = closer.looks_from("tool", None, 0.5, mask)
        self.assertEqual((whole.box, a.box[2:], b.box[2:]), ((300.0, 50.0, 50.0, 300.0), (10.0, 300.0), (10.0, 300.0)))

    def test_a_tool_lying_within_anothers_outline_is_counted(self):
        clamp = self.look([(300, 50, 20, 400)], clamp=0.9)
        inner = self.look([(300, 50, 30, 200)], saw=0.95)
        self.assertEqual(self.names(self.choose(clamp, inner, *self.others())), ["clamp", "saw", "saw", "saw", "saw"])
        # A part of the clamp that only looks a little like a saw is not.
        inner = self.look([(300, 50, 30, 200)], saw=0.7)
        self.assertEqual(self.names(self.choose(clamp, inner, *self.others())), ["clamp", "saw", "saw", "saw"])

    def test_what_nothing_explains_stays_for_a_person(self):
        unknown = self.look([(500, 300, 90, 90)], score=0.2)
        (kept,) = self.choose(unknown)
        self.assertEqual(kept.verdict["status"], "UNVERIFIED")
        # One Tier B had no time for, too.
        unknown.verdict, unknown.scores = {}, []
        self.assertEqual(len(self.choose(unknown)), 1)

    def test_a_faint_outline_counts_only_as_a_whole_tool(self):
        self.assertEqual(self.choose(self.look([(500, 300, 90, 90)], score=0.012)), [])
        self.assertEqual(self.names(self.choose(self.look([(500, 20, 10, 300)], score=0.012, drill_long=0.9))), ["drill_long"])

    def test_length_settles_two_look_alike_drills(self):
        drill = self.look([(500, 20, 10, 240)], drill_long=0.89, drill_short=0.90)
        self.assertEqual(drill.verdict["status"], "UNVERIFIED")
        self.assertIn("drill_short", self.names(self.choose(drill, *self.others())))
        # With nothing to tell the tray's scale from, length proves nothing.
        drill = self.look([(500, 20, 10, 240)], drill_long=0.89, drill_short=0.90)
        self.assertEqual(self.names(self.choose(drill)), ["?"])

    def test_size_never_overrules_the_look(self):
        # It looks like the long drill and is as long as the short one: a person decides.
        drill = self.look([(500, 20, 10, 240)], drill_long=0.85, drill_short=0.80)
        kept = [k for k in self.choose(drill, *self.others()) if k.box[0] == 500][0]
        self.assertEqual((kept.verdict["status"], kept.verdict["best_guess"]), ("UNVERIFIED", "drill_short"))
        self.assertIn("size", kept.verdict["reason"])

    def test_a_sure_look_of_the_wrong_size_is_not_verified(self):
        half = self.look([(500, 20, 20, 200)], clamp=0.95)
        kept = [k for k in self.choose(half, *self.others()) if k.box[0] == 500][0]
        self.assertEqual(kept.verdict["status"], "UNVERIFIED")

    def test_an_outline_with_something_else_in_it_is_not_verified(self):
        self.NORMS["clamp"]["solidity_min"] = 0.95
        self.addCleanup(self.NORMS["clamp"].pop, "solidity_min")
        ragged = self.look([(500, 20, 18, 400), (560, 20, 10, 80)], clamp=0.95)
        kept = [k for k in self.choose(ragged, *self.others()) if k.box[0] == 500][0]
        self.assertEqual((kept.verdict["status"], kept.verdict["reason"]), ("UNVERIFIED", "its outline is not clean"))

    def test_tools_across_each_other_are_a_heap(self):
        import closer

        over = self.look([(300, 200, 300, 16)], clamp=0.4)  # lies across the next one, and cuts it in two
        upper, lower = self.look([(400, 60, 60, 138)], saw=0.4), self.look([(400, 218, 60, 138)], saw=0.4)
        apart = self.look([(700, 60, 30, 200)], saw=0.95)
        self.assertEqual(closer.heap([over, upper, lower, apart]), {0, 1, 2})
        # Two that only lie close, one of them bloodied beyond naming, are not.
        self.assertEqual(closer.heap([self.look([(300, 50, 30, 200)], saw=0.95), self.look([(332, 50, 30, 200)], saw=0.4)]), set())

    def test_a_camera_hung_higher_than_at_enrolment(self):
        # Everything at 0.8 of its taught size: still what it is.
        small = [self.look([(20 + 60 * i, 20, 24, 160)], saw=0.95) for i in range(3)]
        drill = self.look([(500, 20, 8, 192)], drill_long=0.89, drill_short=0.90)
        self.assertEqual(self.names(self.choose(drill, *small)), ["drill_short", "saw", "saw", "saw"])

    def test_one_thing_on_the_mat(self):
        import closer

        whole, part = self.look([(300, 50, 20, 400)], score=0.05), self.look([(300, 50, 20, 100)], score=0.06)
        look, things = closer.only_one([part, whole])
        self.assertEqual((look.box, things), (whole.box, 1))
        self.assertEqual(closer.only_one([whole, self.look([(600, 50, 20, 400)], score=0.05)])[1], 2)
        self.assertEqual(closer.only_one([]), (None, 0))


class LastSeenCallout(unittest.TestCase):
    """last_seen lookup when a called-out tool is absent."""

    def test_zones_of_the_tray(self):
        self.assertEqual(cs.tray_zone((10, 10, 50, 50), FRAME), "top-left of the tray")
        self.assertEqual(cs.tray_zone((575, 425, 50, 50), FRAME), "centre of the tray")
        self.assertEqual(cs.tray_zone((1100, 420, 50, 50), FRAME), "right side of the tray")
        self.assertEqual(cs.tray_zone((1150, 850, 50, 50), FRAME), "bottom-right of the tray")

    def test_an_absent_tool_is_said_where_and_when_it_was_last_seen(self):
        seen = cs.LastSeen()
        at = 1797845405.0
        seen.update("kocher", at, (40, 700, 60, 180), FRAME)
        said = seen.callout("kocher", "Kocher clamp", visible=0)
        self.assertEqual(said, f"Kocher clamp: not currently visible \u2014 last seen in bottom-left of the tray at {cs.clock(at)}")
        self.assertRegex(cs.clock(at), r"^\d\d:\d\d:\d\d$")
        # Moved since: the newest place wins.
        seen.update("kocher", at + 60, (575, 425, 50, 50), FRAME)
        self.assertIn("centre of the tray", seen.callout("kocher", "Kocher clamp", 0))

    def test_in_view_or_never_seen(self):
        seen = cs.LastSeen({"metz": {"timestamp": 1.0, "time": "00:00:01", "tray_zone": "centre of the tray"}})
        self.assertEqual(seen.callout("metz", "Metzenbaum scissors", 2), "Metzenbaum scissors: 2 in view now")
        self.assertEqual(seen.callout("adson", "Adson forceps", 0), "Adson forceps: not currently visible \u2014 not seen during this session")


class CountSessions(unittest.TestCase):
    """The session record and the human confirmation gate."""

    def setUp(self):
        import tempfile

        self.dir = tempfile.TemporaryDirectory()
        self.store = cs.SessionStore(Path(self.dir.name))

    def tearDown(self):
        self.dir.cleanup()

    def locked(self):
        s = self.store.new("general_laparotomy")
        cs.record_pre(s, capture([item(1, "kocher"), item(2, "kocher"), item(3, "metz")]))
        cs.confirm(s, "pre", initials="AB")
        return s

    def test_nothing_is_locked_or_reconciled_without_a_person(self):
        s = self.store.new("general_laparotomy")
        self.assertEqual(s["status"], cs.OPEN)
        cs.record_pre(s, capture([item(1, "kocher"), item(2, "metz")]))
        self.assertEqual(s["status"], cs.OPEN)  # counted, not locked
        cs.confirm(s, "pre", initials="AB/CD")
        self.assertEqual(s["status"], cs.PRE_LOCKED)
        self.assertEqual(s["sign_offs"][0]["initials"], "AB/CD")
        with self.assertRaises(ValueError):
            cs.record_pre(s, capture([item(1, "kocher")]))  # a locked count is not taken again
        cs.record_post(s, capture([item(5, "kocher"), item(6, "metz")]))
        self.assertEqual(s["status"], cs.PRE_LOCKED)  # it matches, and still waits for a person
        cs.confirm(s, "post", initials="AB/CD")
        self.assertEqual(s["status"], cs.RECONCILED)
        self.store.save(s)
        self.assertEqual(self.store.load(s["session_id"])["status"], cs.RECONCILED)

    def test_a_post_count_needs_a_locked_pre_count(self):
        s = self.store.new("general_laparotomy")
        with self.assertRaises(ValueError):
            cs.record_post(s, capture([item(1, "kocher")]))
        self.assertIn("no pre-op count", cs.blockers(s, "pre")[0])

    def test_a_discrepancy_blocks_until_recounted_or_noted(self):
        s = self.locked()
        attempt = cs.record_post(s, capture([item(7, "kocher"), item(8, "metz")]))
        self.assertEqual((s["status"], attempt["attempt"], attempt["diff"]["missing"]), (cs.DISCREPANCY, 1, {"kocher": 1}))
        self.assertTrue(any("discrepancy" in b for b in cs.blockers(s, "post")))
        with self.assertRaises(ValueError):
            cs.confirm(s, "post")
        # Recount: found under a towel, the tray matches again.
        again = cs.record_post(s, capture([item(7, "kocher"), item(8, "metz"), item(9, "kocher")]))
        self.assertEqual((s["status"], again["attempt"], cs.blockers(s, "post")), (cs.PRE_LOCKED, 2, []))
        self.assertEqual(len(s["post_op_attempts"]), 2)

    def test_a_tool_missed_at_both_counts_is_caught_by_the_kit_list(self):
        s = self.store.new("general_laparotomy")
        seen = [item(1, "kocher"), item(2, "metz")]
        cs.record_pre(s, {**capture(seen), "expected": {"kocher": 2, "metz": 1}})
        self.assertEqual(s["pre_op"]["expected_diff"], {"short": {"kocher": 1}, "over": {}, "unset": []})
        self.assertTrue(any("expected counts" in b for b in cs.blockers(s, "pre")))
        with self.assertRaises(ValueError):
            cs.confirm(s, "pre", initials="AB/CD")
        lines = cs.summary_lines(s, "pre", NAMES)
        self.assertIn("DIFFERS FROM THE KIT LIST", lines[0])
        self.assertIn("  SHORT 1 \u00d7 Kocher clamp (kit list: 2)", lines)
        # Recounted with the tool in view, it can be locked.
        cs.record_pre(s, {**capture([*seen, item(3, "kocher")]), "expected": {"kocher": 2, "metz": 1}})
        self.assertEqual(cs.blockers(s, "pre"), [])

    def test_a_kit_difference_passes_only_with_a_note_that_is_kept(self):
        s = self.store.new("general_laparotomy")
        cs.record_pre(s, {**capture([item(1, "kocher")]), "expected": {"kocher": 2}})
        self.assertTrue(cs.blockers(s, "pre", note="  "))
        sign = cs.confirm(s, "pre", initials="AB/CD", note="one Kocher out for repair")
        self.assertEqual((s["status"], sign["note"]), (cs.PRE_LOCKED, "one Kocher out for repair"))
        cs.check_signed(s)

    def test_more_than_the_kit_list_and_no_number_set(self):
        d = cs.diff_expected({"kocher": 1, "metz": None, "adson": 0}, {"kocher": 2, "metz": 5, "stray": 1})
        self.assertEqual(d, {"short": {}, "over": {"kocher": 1, "stray": 1}, "unset": ["metz"]})

    def test_naming_an_amber_item_checks_the_kit_list_again(self):
        s = self.store.new("general_laparotomy")
        cs.record_pre(s, {**capture([item(1, "kocher"), item(2, "kocher", status="UNVERIFIED")]), "expected": {"kocher": 2}})
        self.assertEqual(s["pre_op"]["expected_diff"]["short"], {"kocher": 1})
        cs.apply_correction(s, "pre", 2, "kocher", "Kocher clamp")
        self.assertEqual((s["pre_op"]["expected_diff"]["short"], cs.blockers(s, "pre")), ({}, []))

    def test_the_manual_count_blocks_and_outlives_a_recount(self):
        s = self.store.new("general_laparotomy")
        cs.record_pre(s, {**capture([item(1, "kocher")]), "manual_total": 2})
        self.assertTrue(any("manual count is 2" in b for b in cs.blockers(s, "pre")))
        cs.record_pre(s, capture([item(1, "kocher")]))  # "recount", with no number
        self.assertTrue(any("manual count is 2" in b for b in cs.blockers(s, "pre")))
        cs.record_pre(s, {**capture([item(1, "kocher")]), "manual_total": 1})
        self.assertEqual(cs.blockers(s, "pre"), [])
        cs.confirm(s, "pre", initials="AB")
        # The scans match each other; the manual count still rules.
        cs.record_post(s, {**capture([item(5, "kocher")]), "manual_total": 0})
        self.assertTrue(s["post_op_attempts"][-1]["diff"]["balanced"])
        cs.record_post(s, capture([item(5, "kocher")]))
        self.assertTrue(any("manual count is 0" in b for b in cs.blockers(s, "post")))

    def test_a_noted_discrepancy_can_be_reconciled(self):
        s = self.locked()
        cs.record_post(s, capture([item(7, "kocher"), item(8, "metz")]))
        sign = cs.confirm(s, "post", initials="AB/CD", note="Kocher sent with specimen; manual count agrees")
        self.assertEqual((s["status"], sign["note"]), (cs.RECONCILED, "Kocher sent with specimen; manual count agrees"))
        self.assertEqual(s["post_op_attempts"][-1]["resolution_notes"][-1]["kind"], "note")

    def test_unverified_and_piles_block_the_lock(self):
        s = self.store.new("general_laparotomy")
        cs.record_pre(s, capture([item(1, "kocher"), item(2, "metz", status="UNVERIFIED"), item(3, "kocher", overlap="2x")]))
        problems = cs.blockers(s, "pre")
        self.assertIn(cs.OVERLAP_MESSAGE, problems)
        self.assertTrue(any("UNVERIFIED" in p for p in problems))
        with self.assertRaises(ValueError):
            cs.confirm(s, "pre")
        # Overriding the pile is explicit, and kept in the sign-off; the amber one still needs a name.
        self.assertNotIn(cs.OVERLAP_MESSAGE, cs.blockers(s, "pre", override_overlap=True))

    def test_fixing_an_amber_item_reevaluates_the_diff_without_a_recount(self):
        s = self.locked()
        cs.record_post(s, capture([item(7, "kocher"), item(8, "metz"), item(9, "kocher", status="UNVERIFIED")]))
        self.assertEqual((s["status"], s["post_op_attempts"][-1]["diff"]["missing"]), (cs.DISCREPANCY, {"kocher": 1}))
        fixed = cs.apply_correction(s, "post", 9, "kocher", "Kocher clamp", source="tap")
        self.assertEqual((fixed["status"], fixed["instrument_id"], fixed["corrected"]), ("VERIFIED", "kocher", "tap"))
        d = s["post_op_attempts"][-1]["diff"]
        self.assertEqual((d["missing"], d["unverified"], d["balanced"], s["status"]), ({}, 0, True, cs.PRE_LOCKED))
        note = s["post_op_attempts"][-1]["resolution_notes"][-1]
        self.assertEqual((note["kind"], note["track_id"], note["to"]), ("correction", 9, "kocher"))
        self.assertIsNone(cs.apply_correction(s, "post", 99, "kocher", "Kocher clamp"))  # no such item
        # A locked pre-op count is not changed by a correction.
        self.assertIsNone(cs.apply_correction(s, "pre", 1, "metz", "Metzenbaum scissors"))

    def test_the_store_finds_sessions_and_refuses_odd_ids(self):
        a = self.store.new("demo_utensils", now=1797845400.0)
        b = self.store.new("demo_utensils", now=1797845400.0)  # same second: its own id
        self.assertNotEqual(a["session_id"], b["session_id"])
        self.assertEqual(self.store.latest(kit="demo_utensils")["session_id"], b["session_id"])
        self.assertIsNone(self.store.latest(kit="demo_utensils", statuses=(cs.RECONCILED,)))
        for bad in ("../etc/passwd", "", "a/b"):
            with self.assertRaises(ValueError):
                self.store.path(bad)
        with self.assertRaises(KeyError):
            self.store.load("nope")

    def test_the_summary_says_what_to_check(self):
        s = self.locked()
        cs.record_post(s, capture([item(7, "kocher"), item(8, "metz"), item(9, "adson")]))
        lines = cs.summary_lines(s, "post", NAMES)
        self.assertTrue(lines[0].startswith("POST-OP scan 1: DISCREPANCY"))
        self.assertIn("  MISSING 1 \u00d7 Kocher clamp", lines)
        self.assertIn("  EXTRA 1 \u00d7 Adson forceps", lines)

    def test_the_session_file_keeps_the_shape_rust_reads(self):
        """tests/fixtures/count_session.json is what rs/src/count.rs reads
        (cargo test): a session made here has the same keys, all the way down."""
        import json

        fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        s = self.store.new("general_laparotomy")
        cs.record_pre(s, {**capture([item(1, "kocher")]), "expected": {"kocher": 1}})
        cs.confirm(s, "pre", initials="AB")
        cs.record_post(s, capture([item(7, "kocher")]))
        seen = cs.LastSeen()
        seen.update("kocher", 1.0, (0, 0, 5, 5), FRAME)
        s["last_seen"] = seen.map
        self.assertEqual(set(s), set(fixture))
        self.assertEqual(set(s["pre_op"]), set(fixture["pre_op"]))
        self.assertEqual(set(s["pre_op"]["items"][0]), set(fixture["pre_op"]["items"][0]))
        self.assertEqual(set(s["post_op_attempts"][0]), set(fixture["post_op_attempts"][0]))
        self.assertEqual(set(s["post_op_attempts"][0]["diff"]), set(fixture["post_op_attempts"][0]["diff"]))
        self.assertEqual(set(s["sign_offs"][0]), set(fixture["sign_offs"][0]))
        self.assertEqual(set(s["last_seen"]["kocher"]), set(fixture["last_seen"]["kocher_clamp"]))
        self.assertIn(fixture["status"], cs.STATUSES)


@needs_cv
class CountPictures(unittest.TestCase):
    def test_a_mask_outline_matches_the_polygon_shape(self):
        mask = np.zeros((300, 300), np.uint8)
        cv2.rectangle(mask, (50, 20), (89, 269), 255, -1)
        shape = ins.mask_shape(mask)
        self.assertAlmostEqual(shape["area"], 39 * 249, delta=60)
        self.assertGreater(shape["solidity"], 0.98)

    def test_the_viewer_draws_roles_and_the_ghost_panel(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        message = {"boxes": [{"x": 10, "y": 300, "w": 50, "h": 100, "label": cs.OVERLAP_MESSAGE, "role": "overlap"},
                             {"x": 200, "y": 300, "w": 50, "h": 100, "label": "Kocher clamp", "role": "matched"}],
                   "hud": {"count": 2, "tray_clear": True, "reconcile": "POST-OP SCAN 1: 1 MISSING", "notice": cs.HANDS_MESSAGE}}
        ghost = {"name": "Kocher clamp", "n": 1, "image": np.full((200, 60, 3), 200, np.uint8)}
        out = t.draw_viewer(frame, message, [ghost])
        self.assertEqual(out.shape, (480, 640 + 260, 3))  # the panel beside the picture
        self.assertTrue((out[350, 10] == t.RED).all())  # the pile's edge is red (below the HUD)
        self.assertTrue((out[350, 200] == t.GREEN).all())
        self.assertEqual(t.hud_lines(message["hud"])[1:], ["POST-OP SCAN 1: 1 MISSING", cs.HANDS_MESSAGE])
        self.assertEqual(t.ascii_text("A \u2014 B \u00d7 2"), "A - B x 2")


class Cap:
    """A camera that gives `good` pictures and then none."""

    def __init__(self, good):
        self.good = good

    def isOpened(self):
        return True

    def get(self, _):
        return 30.0

    def read(self):
        import time

        time.sleep(0.01)
        self.good -= 1
        return (True, np.zeros((480, 640, 3), np.uint8)) if self.good >= 0 else (False, None)

    def release(self):
        pass


@needs_cv
class Safety(unittest.TestCase):
    """What must never pass for a good count, and what must stay private."""

    def setUp(self):
        import tempfile

        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        self.tr = t.Tracker(t.Settings())
        self.tr.store = cs.SessionStore(self.root / "counts")
        self.tr.say = lambda *a, **k: None
        self.tr.send_overlay = lambda *a, **k: None

    def tearDown(self):
        self.dir.cleanup()

    def tools(self, n):
        return [t.Detection("tool", (i * 30.0, 100.0, 20.0, 300.0), 0.9, None, "kocher") for i in range(n)]

    def test_a_full_tray_is_counted_whole(self):
        self.tr.instruments = ["kocher"]
        for n in (9, 10, 40):
            found, _, _ = self.tr.count(self.tools(n), (0, 0, 1920, 1080), True)
            self.assertEqual(len(found), n)

    def test_more_than_can_be_counted_is_refused(self):
        self.tr.instruments = ["kocher"]
        self.tr.aggregator = agg = cs.Aggregator()
        self.tr.count(self.tools(61), (0, 0, 1920, 1080), True)
        self.assertTrue(agg.done.is_set())
        self.assertIsNone(agg.result)
        self.assertIn("too many", agg.error)

    def test_a_dead_camera_gives_no_old_picture(self):
        import time

        real, stale = t.open_capture, t.CameraFeed.STALE_S
        t.open_capture, t.CameraFeed.STALE_S = (lambda source: Cap(3)), 0.2
        try:
            feed = t.CameraFeed("/dev/video9")
            self.assertEqual(feed.grab((0, 0, 640, 480)).shape, (480, 640, 3))
            time.sleep(0.4)
            with self.assertRaises(t.CameraLost):
                feed.grab((0, 0, 640, 480))
            feed.close()
        finally:
            t.open_capture, t.CameraFeed.STALE_S = real, stale
        self.tr.aggregator = agg = cs.Aggregator()
        self.tr.lose_camera()
        self.assertIn("camera", agg.error)
        self.assertFalse(self.tr.count_snapshot()["ok"])

    def test_a_camera_is_not_released_while_it_is_read(self):
        """OpenCV hangs or crashes on it, and the tracker with it."""
        import time

        class Slow(Cap):
            reading = clash = released = False

            def read(self):
                self.reading = True
                time.sleep(0.1)
                self.reading = False
                return super().read()

            def release(self):
                self.clash = self.clash or self.reading
                self.released = True

        cap = Slow(10**6)
        real, t.open_capture = t.open_capture, lambda source: cap
        try:
            feed = t.CameraFeed("/dev/video9")
            time.sleep(0.05)  # in the middle of the next read
            feed.close()
        finally:
            t.open_capture = real
        self.assertTrue(cap.released)  # and free to be opened again
        self.assertFalse(cap.clash)

    def test_the_screen_never_stands_in_for_a_camera(self):
        grabbed = []
        real, t.grab_screen = t.grab_screen, grabbed.append
        try:
            self.tr.source = "/dev/video9"  # and no feed: it could not be opened
            with self.assertRaises(t.CameraLost):
                self.tr.grab((0, 0, 640, 480))
            self.tr.model, self.tr.active, self.tr.source = object(), True, "/dev/video0"
            self.tr.ready.set()

            def closed(source):
                raise RuntimeError("cannot open")

            opened, t.open_capture = t.open_capture, closed
            try:
                reply = self.tr.track(["pen"], "/dev/video9", resolve=False)
            finally:
                t.open_capture = opened
                t.LOCAL_ONLY.clear()
            self.assertEqual((reply["ok"], self.tr.active, self.tr.source), (False, False, "/dev/video0"))
        finally:
            t.grab_screen = real
        self.assertEqual(grabbed, [])

    def test_old_verdicts_do_not_pass_to_new_track_numbers(self):
        class Registry:
            data = {"instruments": {}}

        v = t.Verifier(Registry(), t.Settings(), embedder=object())
        v.results[1] = {"status": "VERIFIED", "instrument_id": "kocher"}
        started, go = threading.Event(), threading.Event()

        def slow(job):
            started.set()
            go.wait(5)
            return {"status": "VERIFIED", "instrument_id": "kocher"}

        v.run_job = slow
        done = threading.Event()
        self.assertTrue(v.submit({"kind": "verify", "track_id": 2, "done": done}))
        started.wait(5)
        v.start_over()  # while a job for the old number 2 still runs
        go.set()
        self.assertTrue(done.wait(5))
        self.assertEqual(v.results, {})

    def test_settings_that_cannot_be_read_send_nothing_and_sign_nothing(self):
        path = self.root / "listener.toml"
        for text in ("tracker_ask_model = false\nbroken = [", 'tracker_ask_model = "false"'):
            path.write_text(text)
            self.assertFalse(t.load_settings(path).ask_model)
        for text in ("broken = [", 'count_signoff = "duel"'):
            path.write_text(text)
            with self.assertRaises(ValueError):
                t.signoff_rule(path)
        path.write_text('count_signoff = "dual"')
        self.assertEqual(t.signoff_rule(path), "dual")

    def test_camera_passwords_are_not_shown(self):
        self.assertEqual(t.safe_source("rtsp://nurse:p%40ss@10.0.0.5:554/tray?token=abc"), "rtsp://10.0.0.5:554/tray")
        self.assertEqual(t.safe_source("/dev/video0"), "/dev/video0")

    def pre(self, **kw):
        s = self.tr.store.new("general_laparotomy", **kw)
        cs.record_pre(s, capture([item(1, "kocher"), item(2, "metz")]))
        self.tr.store.save(s)
        return s

    def confirm(self, s, **kw):
        rule, t.signoff_rule = t.signoff_rule, lambda: "dual"
        try:
            return self.tr.count_confirm({"session": s["session_id"], "phase": "pre", "initials": "AB/CD",
                                          "seen": cs.capture_digest(s["pre_op"]), **kw})
        finally:
            t.signoff_rule = rule

    def test_the_daemon_itself_asks_for_the_initials(self):
        s = self.pre()
        for initials in ("", "AB", "AB/ab", "A1/CD"):
            self.assertFalse(self.confirm(s, initials=initials)["ok"], initials)
        self.assertEqual(self.confirm(s)["status"], cs.PRE_LOCKED)

    def test_only_the_count_that_was_shown_is_confirmed(self):
        s = self.pre()
        shown = cs.capture_digest(s["pre_op"])
        again = self.tr.store.load(s["session_id"])
        cs.record_pre(again, capture([item(1, "kocher")]))  # a recount, while the question is on screen
        self.tr.store.save(again)
        reply = self.confirm(s, seen=shown)
        self.assertIn("changed after it was shown", reply["error"])
        self.assertFalse(self.confirm(s, seen="")["ok"])
        self.assertEqual(self.tr.store.load(s["session_id"])["status"], cs.OPEN)

    def test_a_signed_count_changed_later_is_noticed(self):
        s = self.pre()
        self.confirm(s)
        s = self.tr.store.load(s["session_id"])
        cs.check_signed(s)
        s["pre_op"]["counts"]["kocher"] = 0
        with self.assertRaises(ValueError):
            cs.record_post(s, capture([item(5, "metz")]))

    def test_an_old_session_is_not_taken_for_this_case(self):
        import time

        self.pre(now=time.time() - 3 * 86400)
        self.assertIsNone(self.tr.store.latest(max_age_s=cs.SESSION_MAX_AGE_S))
        new = self.pre()
        self.assertEqual(self.tr.store.latest(max_age_s=cs.SESSION_MAX_AGE_S)["session_id"], new["session_id"])

    def test_last_seen_does_not_cross_from_one_case_to_the_next(self):
        self.tr.last_seen.update("kocher", 100.0, (0, 0, 5, 5), FRAME)
        self.tr.last_seen.update("metz", 200.0, (0, 0, 5, 5), FRAME)
        self.tr.last_seen_in({"session_id": "S2", "last_seen": {}}, since=150.0)
        self.assertEqual(set(self.tr.last_seen.map), {"metz"})

    @unittest.skipIf(t.IS_WINDOWS, "POSIX permissions")
    def test_records_are_for_their_owner_only(self):
        import os

        s = self.pre()
        path = self.tr.store.path(s["session_id"])
        self.assertEqual((path.stat().st_mode & 0o777, path.parent.stat().st_mode & 0o777), (0o600, 0o700))
        old = self.root / "old"
        old.mkdir()
        (old / "x.log").write_text("x")
        (old / "x.log").chmod(0o644)
        umask = os.umask(0o022)
        try:
            t.lock_down(old)
        finally:
            os.umask(umask)
        self.assertEqual(((old / "x.log").stat().st_mode & 0o777, old.stat().st_mode & 0o777), (0o600, 0o700))

    def test_ten_tools_then_nine_from_picture_to_sign_off(self):
        """The whole count, all but the detector and DINOv2: ten tools are
        locked, one goes, and the closing count says which."""
        import time

        class Checker:
            """Tier B that knows every tool for a Kocher."""

            def embed(self, images):
                return np.stack([np.ones(4, np.float32) / 2 for _ in images])

        tr = self.tr
        tr.registry = ins.Registry(self.root / "instruments")
        kocher = tr.registry.add_instrument("Kocher clamp", default_tray_count=11)["instrument_id"]
        tr.registry.append_prototype(kocher, np.ones(4), np.ones(4))
        tr.verifier = t.Verifier(tr.registry, tr.settings, embedder=Checker())
        tr.model, tr.active, tr.instruments = object(), True, [kocher]
        tr.started = time.monotonic() - 60
        tr.ready.set()
        tr.ensure_kit_tracking = lambda kit, source: None
        region, image = (0.0, 0.0, 1280.0, 480.0), np.full((480, 1280, 3), 90, np.uint8)
        there, running = list(range(10)), threading.Event()
        running.set()

        def look_closer(picture):
            """The close look finds each tool, and also a part of each."""
            import closer

            looks = []
            for i in list(there):
                mask = np.zeros((480, 1280), bool)
                mask[100:400, 20 + i * 120:60 + i * 120] = True
                looks += closer.looks_from("tool", kocher, 0.5, mask)
                mask[200:] = False
                looks += closer.looks_from("tool", kocher, 0.6, mask)
            return looks, hands_seen[0]

        hands_seen = [0]
        tr.look_closer = look_closer

        def loop():
            while running.is_set():
                found = []
                for i in list(there):
                    x = 20.0 + i * 120
                    outline = np.array([[x, 100], [x + 40, 100], [x + 25, 400], [x + 15, 400]])
                    found.append(t.Detection("Kocher clamp", (x, 100.0, 40.0, 300.0), 0.9, None, kocher, outline))
                tr.last_frame = (image, region)
                tr.count(found, region, True)
                time.sleep(0.03)

        thread = threading.Thread(target=loop, daemon=True)
        thread.start()
        rule, t.signoff_rule = t.signoff_rule, lambda: "dual"
        try:
            time.sleep(1.8)
            self.assertFalse(tr.count_phase({"phase": "pre", "manual": "ten"})["ok"])
            hands_seen[0] = 1  # a hand only the close look sees: no count
            self.assertEqual(tr.count_phase({"phase": "pre"}).get("gate"), "hands")
            hands_seen[0] = 0
            short = tr.count_phase({"phase": "pre", "manual": 10})
            self.assertEqual((short["total"], len(short["blockers"])), (10, 1))  # the kit list says 11
            self.assertIn("expected counts", short["blockers"][0])
            refused = tr.count_confirm({"session": short["session_id"], "initials": "AB/CD", "phase": "pre", "seen": short["seen"]})
            self.assertFalse(refused["ok"])
            tr.registry.add_instrument("Kocher clamp", default_tray_count=10)  # the list is corrected
            pre = tr.count_phase({"phase": "pre"})
            self.assertEqual((pre.get("error"), pre.get("total"), pre.get("blockers")), (None, 10, []))
            sign = {"session": pre["session_id"], "initials": "AB/CD"}
            self.assertEqual(tr.count_confirm({**sign, "phase": "pre", "seen": pre["seen"]})["status"], cs.PRE_LOCKED)
            there.remove(4)
            time.sleep(1.8)
            post = tr.count_phase({"phase": "post"})
            self.assertEqual((post["total"], post["diff"]["missing"], post["status"]), (9, {"Kocher clamp": 1}, cs.DISCREPANCY))
            self.assertFalse(tr.count_confirm({**sign, "phase": "post", "seen": post["seen"]})["ok"])
            there.append(4)
            time.sleep(1.8)
            again = tr.count_phase({"phase": "recount"})
            self.assertEqual((again["total"], again["diff"]["balanced"], again["blockers"]), (10, True, []))
            self.assertFalse(tr.count_confirm({**sign, "phase": "post", "seen": post["seen"]})["ok"])  # the earlier scan
            self.assertEqual(tr.count_confirm({**sign, "phase": "post", "seen": again["seen"]})["status"], cs.RECONCILED)
        finally:
            t.signoff_rule = rule
            running.clear()
            thread.join(5)
        session = tr.store.load(pre["session_id"])
        self.assertTrue(all((tr.store.root / it["thumbnail"]).is_file() for it in session["pre_op"]["items"]))

    def test_an_instrument_asked_for_is_boxed_and_compared_with_the_whole_kit(self):
        """"Track the Allis": the close look's boxes for it, a doubtful one
        amber, and a look-alike never under its name."""
        import closer
        import instruments as ins
        import numpy as np
        import pointing

        tr = self.tr
        tr.registry = ins.Registry(self.root / "instruments")
        allis = tr.registry.add_instrument("Allis forceps")["instrument_id"]
        clamp = tr.registry.add_instrument("Long clamp")["instrument_id"]
        tr.profile = {allis: 1, clamp: 1}
        tr.instruments, tr.active, tr.source = [allis], True, "tray.mp4"
        rng = np.random.default_rng(3)
        image = rng.integers(0, 255, (600, 1200, 3), np.uint8)
        asked_with = []

        def look_closer(picture, kit=None):
            asked_with.append(set(kit))
            looks = []
            for x in (100, 400, 700):
                mask = np.zeros((600, 1200), bool)
                mask[150:450, x:x + 50] = True
                looks += closer.looks_from("tool", None, 0.8, mask)
            return looks, 0

        def judge(picture, looks, kit=None, number=0):
            asked_with.append(set(kit))
            names = {100: ("VERIFIED", allis), 400: ("UNVERIFIED", allis), 700: ("VERIFIED", clamp)}
            for look in looks:
                status, i = names[look.at[0]]
                look.scores = [(i, 0.9)]
                look.verdict = {"status": status, "instrument_id": i if status == "VERIFIED" else None, "best_guess": i, "score": 0.9}

        tr.look_closer, tr.judge = look_closer, judge
        tr.last_frame = (image, (0.0, 0.0, 1200.0, 600.0))
        tr.point_at([allis])
        self.assertEqual(tr.with_asked([("Allis forceps", (700, 150, 50, 300), {"id": 3})])[0][0], "Allis forceps")  # not looked yet
        tr.spot(image, tr.last_frame[1], tr.asked_at)
        self.assertEqual(asked_with, [{allis, clamp}] * 2)
        self.assertEqual(tr.spots_said, "Allis forceps: 1 in view, 1 to check")
        boxes = tr.with_asked([("Allis forceps", (700.0, 150.0, 50.0, 300.0), {"id": 3})])
        self.assertEqual([(b[0], b[1][0], b[2]["status"]) for b in boxes], [("Allis forceps", 100.0, "VERIFIED"), ("", 400.0, "UNVERIFIED")])
        self.assertIn(allis, tr.last_seen.map)
        # The picture moves: the boxes go with it. It is covered: they go away.
        pointing.follow(tr.spots, np.roll(image, (6, -10), (0, 1)))
        self.assertEqual([s.box[:2] for s in tr.spots], [(90.0, 156.0), (390.0, 156.0)])
        pointing.follow(tr.spots, np.full_like(image, 90))
        self.assertEqual([s.seen for s in tr.spots], [False, False])
        self.assertEqual(tr.with_asked([]), [])
        # A counted box keeps its number and name.
        pointing.follow(tr.spots, np.roll(image, (6, -10), (0, 1)))
        counted = tr.with_asked([("Allis forceps", (92.0, 156.0, 50.0, 300.0), {"id": 7, "role": "matched"})])
        self.assertEqual((counted[0][2]["id"], counted[0][2].get("asked"), len(counted)), (7, True, 2))
        # Hands: no new look. Something else asked for meanwhile: the old answer is dropped.
        tr.point_at([clamp])
        tr.spot(image, tr.last_frame[1], 0.0)
        self.assertEqual((tr.spots, tr.spots_said), ([], ""))
        tr.look_closer = lambda picture, kit=None: ([], 1)
        tr.spot(image, tr.last_frame[1], tr.asked_at)
        self.assertEqual(tr.spots_said, "")
        self.assertEqual(pointing.summary([clamp], [], 2, tr.canonical), "Long clamp: not seen, and 2 here could not be identified")

    def test_a_silent_client_holds_up_no_one_and_junk_is_refused(self):
        import json
        import socket

        work, leave = threading.Lock(), threading.Event()

        def ask(line):
            a, b = socket.socketpair()
            threading.Thread(target=t.handle, args=(b, self.tr, work, leave), daemon=True).start()
            if line is None:
                return a
            with a:
                a.settimeout(5)
                a.sendall(line)
                return json.loads(a.makefile().readline())

        silent = ask(None)
        with work:  # a count is being taken
            self.assertTrue(ask(b'{"cmd": "status"}\n')["ok"])
            self.assertTrue(ask(b'{"cmd": "stop"}\n')["ok"])
        for junk in (b"[]\n", b"nonsense\n", b"x" * (t.MAX_REQUEST + 1)):
            self.assertFalse(ask(junk)["ok"])
        silent.close()
        self.assertFalse(leave.is_set())
        self.assertTrue(ask(b'{"cmd": "quit"}\n')["ok"])
        self.assertTrue(leave.wait(2))


if __name__ == "__main__":
    unittest.main()
