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


if __name__ == "__main__":
    unittest.main()
