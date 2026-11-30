# -*- coding: utf-8 -*-
"""
How much of the truth's local highlights does a render show? CPU.

Local highlights: pixels of the truth whose display value exceeds its surround (a Gaussian of sigma 3 px, inside the
object) by more than 0.08, on the test views of a display-referred data set. Printed: the mean excess over the surround
at those pixels in the truth, in the other-seed truth (noise ceiling) and in each render, as a share of the truth's.
painted_bound.py gives the same share for the best colour attached to the surface.

    python experiments/gloss_motion/local_highlights.py bunny__coat_r0.05__sweep60__tex "label=<dir of 00000.png ...>" ...
"""
import sys, json, numpy as np, imageio.v2 as imageio
from pathlib import Path
from scipy.ndimage import gaussian_filter
def load(p):
    return np.asarray(imageio.imread(p), np.float64) / 255.0
def hp(lum, alpha):
    return lum - gaussian_filter(lum * alpha, 3.0) / np.maximum(gaussian_filter(alpha, 3.0), 1e-6)
name = sys.argv[1]
d = Path("data/gloss_motion_png") / name
frames = json.loads((d / "transforms_test.json").read_text())["frames"]
T, A = [], []
for f in frames:
    x = load(d / (f["file_path"] + ".png")); T.append(x[..., :3].mean(-1)); A.append(x[..., 3])
sel = [(hp(t, a) > 0.08) & (a > 0.99) for t, a in zip(T, A)]
ht = np.concatenate([hp(t, a)[s] for t, a, s in zip(T, A, sel)])
print("%s: %.0f local-highlight pixels per frame, truth excess %.4f" % (name, np.mean([s.sum() for s in sel]), ht.mean()))
def score(label, imgs):
    h = np.concatenate([hp(r, a)[s] for r, a, s in zip(imgs, A, sel)])
    print("  %-34s excess at those pixels %.4f  share %.2f" % (label, h.mean(), h.mean() / ht.mean()))
s2 = d / "test_seed2"
if s2.exists():
    score("truth, other noise seed", [load(s2 / (Path(f["file_path"]).name + ".png"))[..., :3].mean(-1) for f in frames])
for spec in sys.argv[2:]:
    label, path = spec.split("=", 1)
    score(label, [load(Path(path) / ("%05d.png" % i))[..., :3].mean(-1) for i in range(len(frames))])
