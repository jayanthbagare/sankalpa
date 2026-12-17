#!/usr/bin/env python3
"""The tracker's parts that need no model: python3 tests/test_tracker.py"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import tracker as t  # noqa: E402


class Parse(unittest.TestCase):
    def test_requests(self):
        cases = {
            "track the pen": ("track", ["pen"]),
            "Can you track the pen in the video stream on the screen?": ("track", ["pen"]),
            "follow my hand and the coffee mug": ("track", ["hand", "coffee mug"]),
            "track the red pen, the phone and a book really fast": ("track", ["red pen", "phone", "book"]),
            "Track the pen and the video stream and draw a bounding box around it.": ("track", ["pen"]),
            "If there's a blue pen in the video stream, track it.": ("track", ["blue pen"]),
            "If there's a blue pen and the video stream draw a bounding box around it and start tracking it.": (
                "track",
                ["blue pen"],
            ),
            "Do you see the cup? If so follow it": ("track", ["cup"]),
            "draw a box around the pen and keep tracking it": ("track", ["pen"]),
            "find my phone and the mug and track them": ("track", ["phone", "mug"]),
            "draw a bounding box around the pen": None,
            "what is this track called": None,
            "follow up on the email": None,
            "open Firefox and follow the first link": None,
            "stop tracking": ("stop", []),
            "please stop the tracker": ("stop", []),
            "open Firefox": None,
            "track it": None,
            "what is on the race track": None,
            "": None,
        }
        for text, want in cases.items():
            self.assertEqual(t.parse_request(text), want, text)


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
