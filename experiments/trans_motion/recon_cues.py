# -*- coding: utf-8 -*-
"""
Image cues to translucency in renders of a reconstruction, against the truth's test frames (fixed camera over time).
CPU. The measures are those of painted_trans.py, on the same display values (the 8-bit PNG copy of the data):

    mean, contrast  mean display value and SD / mean on the object: low shading contrast is a main cue to translucency
    sharpness       mean gradient magnitude
    dark 10%        10th percentile / mean: the shadow side fills in when light passes through
    change          mean |truth - render| / mean truth (the other noise seed gives the floor)

The object's pixels are those fully covered in the truth. With two data sets (opaque first) it also prints how far the
translucent render lies from the opaque truth in each cue: 0 = the cue of the opaque truth, 1 = of the translucent truth.

    python experiments/trans_motion/recon_cues.py bunny__sss_d0__sweep60__back "label=<dir of 00000.png ...>" ... \
        -- bunny__sss_d80__sweep60__back "label=<dir>" ...
"""

import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from scipy.ndimage import binary_erosion

ROOT = Path(__file__).resolve().parents[2]
PNG = ROOT / "data" / "trans_motion_png"
NAMES = ("mean", "contrast", "sharpness", "dark 10%")


def load(p):
    return np.asarray(imageio.imread(p), np.float64) / 255.0


def cues(img, obj):
    v = img[obj]
    gy, gx = np.gradient(img)
    return np.array([v.mean(), v.std() / v.mean(), np.hypot(gx, gy)[binary_erosion(obj, iterations=2)].mean(),
                     np.percentile(v, 10) / v.mean()])


def one(args):
    name, renders = args[0], [s.split("=", 1) for s in args[1:]]
    d = PNG / name
    frames = json.loads((d / "transforms_test.json").read_text())["frames"]
    T, O = [], []
    for f in frames:
        x = load(d / (f["file_path"] + ".png"))
        T.append(x[..., :3].mean(-1) * x[..., 3])
        O.append(x[..., 3] > 0.99)
    ref = np.mean([cues(t, o) for t, o in zip(T, O)], 0)
    print(f"{name}: {len(frames)} test frames")
    print(f"{'':28s} {'mean':>6} {'contrast':>9} {'sharpness':>10} {'dark 10%':>9} {'change':>7}")
    print(f"{'truth':28s} {ref[0]:6.3f} {ref[1]:9.3f} {ref[2]:10.4f} {ref[3]:9.3f}")
    rows = {}
    if (d / "test_seed2").exists():
        renders = [["truth, other noise seed", None]] + renders
    for lab, path in renders:
        if path is None:
            imgs = [(lambda x: x[..., :3].mean(-1) * x[..., 3])(load(d / "test_seed2" / (Path(f["file_path"]).name + ".png")))
                    for f in frames]
        else:
            imgs = [load(Path(path) / f"{i:05d}.png")[..., :3].mean(-1) for i in range(len(frames))]
        c = np.mean([cues(im, o) for im, o in zip(imgs, O)], 0)
        ch = np.mean([np.abs(im - t)[o].mean() / t[o].mean() for im, t, o in zip(imgs, T, O)])
        print(f"{lab:28s} {c[0]:6.3f} {c[1]:9.3f} {c[2]:10.4f} {c[3]:9.3f} {ch:7.3f}")
        rows[lab] = c
    return ref, rows


def main():
    groups, cur = [], []
    for s in sys.argv[1:]:
        if s == "--":
            groups.append(cur)
            cur = []
        else:
            cur.append(s)
    groups.append(cur)
    R = [one(g) for g in groups]
    if len(R) == 2:
        (o, orows), (t, trows) = R
        print("position between the truths (0 = opaque truth, 1 = translucent truth):")
        for which, rows in (("opaque", orows), ("translucent", trows)):
            for lab, c in rows.items():
                pos = (c - o) / (t - o)
                print(f"  {which + ', ' + lab:40s} " + ", ".join(f"{n} {p:5.2f}" for n, p in zip(NAMES[1:], pos[1:])))


if __name__ == "__main__":
    main()
