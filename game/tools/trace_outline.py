"""Trace an instrument's outline from a top-down photo on a plain background.

  python trace_outline.py photos_dir shapes.json outlines.json

shapes.json gives, for each instrument, the tip and tail in the photo (pixels at 1600 wide). The outline is
written with the tip at (0, 0), the tail at (0, 1) and x across, so 1.0 is the instrument's length. The photos
stay out of the repository; only these outlines are needed to build the models.
"""
import json, sys
import cv2, numpy as np

def mask_of(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.int16)
    small = cv2.resize(lab.astype(np.uint8), None, fx=.1, fy=.1, interpolation=cv2.INTER_AREA)
    bg = cv2.resize(cv2.medianBlur(small, 101), (img.shape[1], img.shape[0])).astype(np.int16)
    m = (np.abs(lab - bg).max(axis=2) > 13).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(m)
    return (lab_ == 1 + st[1:, cv2.CC_STAT_AREA].argmax()).astype(np.uint8) * 255

def smooth(c, k):
    pad = np.vstack([c[-3 * k:], c, c[:3 * k]]).astype(float)
    g = np.exp(-.5 * (np.arange(-3 * k, 3 * k + 1) / k) ** 2); g /= g.sum()
    return np.stack([np.convolve(pad[:, i], g, 'valid') for i in (0, 1)], 1)

def to_local(p, tip, tail):
    d = np.subtract(tail, tip, dtype=float); L = np.hypot(*d); d /= L
    q = (np.asarray(p, float) - tip) / L
    return np.stack([q @ [-d[1], d[0]] * -1, q @ d], 1)

if __name__ == '__main__':
    photos, shapes, out = sys.argv[1], json.load(open(sys.argv[2])), {}
    for name, s in shapes.items():
        img = cv2.imread(f'{photos}/{name}.jpg'); f = 1600 / img.shape[1]
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        m = cv2.resize(mask_of(img), None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR); m = (m > 127).astype(np.uint8)
        x0, y0, x1, y1 = s.get('crop', [0, 0, 1600, 2000]); keep = np.zeros_like(m); keep[2 * y0:2 * y1, 2 * x0:2 * x1] = 1
        rings = []
        found = sorted(cv2.findContours(m * keep, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea, reverse=True)
        for c in found[:1 + s['holes']]:  # the outline and its real openings; anything smaller is glint on the steel
            c = smooth(c[:, 0, :], 14).astype(np.float32)
            c = cv2.approxPolyDP(c[:, None], .3, True)[:, 0] / 2
            rings.append(np.round(to_local(c, s['tip'], s['tail']), 5).tolist())
        lines = [np.round(to_local(l, s['tip'], s['tail']), 5).tolist() for l in s.get('lines', [])]
        out[name] = {'rings': rings, 'lines': lines}
        print(name, [len(r) for r in rings])
    json.dump(out, open(sys.argv[3], 'w'), separators=(',', ':'))
