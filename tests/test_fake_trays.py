#!/usr/bin/env python3
"""The fake tray maker, on drawn instruments: python3 tests/test_fake_trays.py (needs numpy and OpenCV)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "fake_trays"))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import make_trays as m  # noqa: E402
import run_counts as r  # noqa: E402


def photo(shapes) -> np.ndarray:
    """A plain, unevenly lit background with dark steel shapes on it."""
    h, w = 1000, 800
    ramp = np.linspace(195, 215, w, dtype=np.float32)[None, :, None]
    image = np.broadcast_to(ramp, (h, w, 3)).astype(np.uint8).copy()
    for draw in shapes:
        draw(image)
    return image


def ring_tool(x):
    def draw(image):
        cv2.line(image, (x, 100), (x, 700), (90, 95, 100), 26)
        cv2.circle(image, (x, 780), 70, (90, 95, 100), 20)
    return draw


class CutOut(unittest.TestCase):
    def test_ring_is_see_through(self):
        piece, = m.cut_out(photo([ring_tool(400)]))
        alpha = piece[..., 3]
        self.assertAlmostEqual(alpha.shape[0], 780 + 80 - 87, delta=20)
        centre = alpha[alpha.shape[0] - 80 - 8:alpha.shape[0] - 80 + 8, alpha.shape[1] // 2 - 8:alpha.shape[1] // 2 + 8]
        self.assertEqual(int(centre.max()), 0)
        self.assertGreater(int(alpha[200, alpha.shape[1] // 2]), 200)

    def test_two_in_one_photo(self):
        self.assertEqual(len(m.cut_out(photo([ring_tool(200), ring_tool(600)]))), 2)

    def test_upright(self):
        piece, = m.cut_out(photo([ring_tool(400)]))
        # The straight end is the tip: whichever way it lay, it ends on top.
        for quarter, tip in ((None, "up"), (cv2.ROTATE_90_CLOCKWISE, "right"), (cv2.ROTATE_180, "down"),
                             (cv2.ROTATE_90_COUNTERCLOCKWISE, "left")):
            lying = piece if quarter is None else cv2.rotate(piece, quarter)
            alpha = m.upright(lying, tip)[..., 3] > 128
            top, bottom = alpha[: len(alpha) // 4], alpha[-len(alpha) // 4:]
            self.assertLess(np.ptp(np.nonzero(top)[1]), np.ptp(np.nonzero(bottom)[1]), tip)


class Tray(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        tool = np.zeros((420, 40, 4), np.uint8)
        tool[..., :3] = 170
        tool[:, 8:32, 3] = 255
        self.kit = m.Kit.__new__(m.Kit)
        self.kit.instruments = {i: {"id": i, "name": i, "count": 1} for i in "abcde"}
        self.kit.pieces = {i: [tool] for i in "abcde"}

    def test_nothing_touches_and_truth_is_where_it_lies(self):
        for tidy, dirt in ((True, 0.0), (False, 0.8)):
            scene, truth = m.build(self.kit, list("abcde"), self.rng, tidy, dirt)
            self.assertEqual(scene.shape, (m.H, m.W, 3))
            self.assertEqual([i["id"] for i in truth], list("abcde"))
            self.assertFalse(any(i["in_pile"] for i in truth))
            for item in truth:
                x, y, w, h = item["box"]
                self.assertTrue(0 <= x and 0 <= y and x + w <= m.W and y + h <= m.H)

    def test_pile_is_marked(self):
        _, truth = m.build(self.kit, list("abcde"), self.rng, False, 0.5, pile=[["a", "b"]])
        piled = {i["id"] for i in truth if i["in_pile"]}
        self.assertLessEqual({"a", "b"}, piled)

    def test_too_many_is_said(self):
        with self.assertRaises(RuntimeError):
            m.arrange([np.full((900, 500, 4), 255, np.uint8)] * 9, True, self.rng)

    def test_blood_reddens_the_tip_and_keeps_the_outline(self):
        clean = self.kit.pieces["a"][0]
        used = m.soil(clean, 1.0, self.rng)
        self.assertTrue((used[..., 3] == clean[..., 3]).all())

        def redness(part):
            return float((part[..., 2].astype(int) - part[..., 1]).mean())

        self.assertGreater(redness(used[:100]), redness(used[-60:]) + 10)


class Truth(unittest.TestCase):
    def test_every_scenario_says_what_changes(self):
        import json

        kit = json.loads((m.HERE / "kit.json").read_text())
        known = {i["id"]: i.get("count", 1) for i in kit["instruments"]}
        pre = [i for i, n in known.items() for _ in range(n)]
        for s in kit["scenarios"]:
            post = m.post_items(pre, s)
            diff = m.expected_diff(pre, post)
            self.assertEqual(sum(diff["missing"].values()), len(s.get("remove", [])), s["id"])
            self.assertEqual(sum(diff["extra"].values()), len(s.get("add", [])), s["id"])
            self.assertLessEqual(set(post) | {i for p in s.get("pile", []) for i in p}, set(known))


class Marking(unittest.TestCase):
    truth = [{"id": "a", "box": [0, 0, 10, 100]}, {"id": "b", "box": [50, 0, 10, 100]}]

    def test_mark(self):
        got = r.mark(self.truth, [{"box": [1, 0, 10, 100], "best_guess": "a"}, {"box": [300, 0, 10, 10], "best_guess": "b"}])
        self.assertEqual((got["found"], got["named_right"], got["missed"], got["on_nothing"]), (1, 1, ["b"], 1))
        got = r.mark(self.truth, [{"box": [50, 0, 10, 100], "instrument_id": "a"}])
        self.assertEqual(got["named_wrong"], [["b", "a"]])

    def test_verdict(self):
        def reply(missing=None, extra=None, unverified=0, overlaps=0):
            missing, extra = missing or {}, extra or {}
            return {"diff": {"missing": missing, "extra": extra, "unverified": unverified, "overlaps": overlaps,
                             "balanced": not (missing or extra or unverified or overlaps)}}

        back = {"missing": {}, "extra": {}, "pile": False}
        gone = {"missing": {"a": 1}, "extra": {}, "pile": False}
        self.assertTrue(r.verdict(back, reply())[0])
        self.assertTrue(r.verdict(gone, reply(missing={"a": 1}))[0])
        self.assertFalse(r.verdict(back, reply(unverified=2))[0])
        # The dangerous one: something is gone, and the count says all is well.
        ok, why = r.verdict(gone, reply())
        self.assertFalse(ok)
        self.assertIn("ALL WAS WELL", why)
        self.assertFalse(r.verdict({**back, "pile": True}, reply())[0])
        # A swab left amber is no instrument; an instrument left amber is.
        self.assertTrue(r.verdict(back, reply(unverified=1), 0)[0])
        self.assertFalse(r.verdict(back, reply(missing={"a": 1}, unverified=1), 0)[0])


if __name__ == "__main__":
    unittest.main()
