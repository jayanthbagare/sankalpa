#!/usr/bin/env python3
"""The tracker daemon's parts that need no model: python3 tests/test_tracker.py

(Understanding a spoken request is tested in rs/src/track.rs: cargo test.)
"""
import sys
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


if __name__ == "__main__":
    unittest.main()
