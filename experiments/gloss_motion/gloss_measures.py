# -*- coding: utf-8 -*-
"""
Gloss measures of renders against the truth's test views, chosen after looking at the clips (README, "Which metrics
notice missing gloss"): the eye forgives a highlight in a slightly wrong place but not a missing or dim one. CPU.

Local highlights: pixels on the object whose display value exceeds its surround (Gaussian, sigma 3 px) by > 0.08.

    at truth's places   excess over the surround at the truth's local highlights, share of the truth's (strict on
                        position)
    own highlights      local highlights found in the image itself, wherever they are: number of pixels, summed
                        excess and number of blobs, as shares of the truth's (tolerant of position)
    peak                99th and 99.9th percentile of the linear luminance on the object, shares of the truth's
    change              mean absolute frame-to-frame change of the excess image, share of the truth's (only for
                        sequences: --sequence)

It also prints the sizes of the truth's highlight blobs in pixels, which says what the image resolution leaves of them.

    python experiments/gloss_motion/gloss_measures.py blob1__coat_r0.05__sweep60 --sequence "label=<dir of 00000.png ...>" ...
    python experiments/gloss_motion/gloss_measures.py blob1__coat_r0.05 --png-root data/gloss_percept_png "label=<dir>"
"""

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from scipy.ndimage import gaussian_filter, label

ROOT = Path(__file__).resolve().parents[2]


def load(p):
    return np.asarray(imageio.imread(p), np.float64) / 255.0


def lin(d):
    return np.where(d <= 0.04045, d / 12.92, ((d + 0.055) / 1.055) ** 2.4)


def excess(im, a):
    return im - gaussian_filter(im, 3.0) / np.maximum(gaussian_filter(a, 3.0), 1e-6) * a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("renders", nargs="*")
    ap.add_argument("--png-root", default="data/gloss_motion_png")
    ap.add_argument("--sequence", action="store_true", help="the test views are one camera over time")
    a = ap.parse_args()
    d = ROOT / a.png_root / a.name
    frames = json.loads((d / "transforms_test.json").read_text())["frames"]
    T, A = [], []
    for f in frames:
        x = load(d / (f["file_path"] + ".png"))
        A.append(x[..., 3])
        T.append(x[..., :3].mean(-1) * x[..., 3])
    obj = [al > 0.99 for al in A]

    def stats(imgs):
        at, n, e, b, p99, p999, ch = [], [], [], [], [], [], []
        prev = None
        for im, al, o, t in zip(imgs, A, obj, T):
            h, ht = excess(im, al), excess(t, al)
            sel = (ht > 0.08) & o
            at.append(h[sel].sum())
            m = (h > 0.08) & o
            n.append(m.sum())
            e.append(h[m].sum())
            b.append(label(m)[1])
            L = lin(np.clip(im[o], 0, 1))
            p99.append(np.percentile(L, 99))
            p999.append(np.percentile(L, 99.9))
            if prev is not None:
                ch.append(np.abs(h * o - prev).sum())
            prev = h * o
        return np.array([np.sum(at), np.mean(n), np.mean(e), np.mean(b), np.mean(p99), np.mean(p999),
                         np.mean(ch) if ch else np.nan])

    ref = stats(T)
    sizes = np.concatenate([np.bincount(label((excess(t, al) > 0.08) & o)[0].ravel())[1:] for t, al, o in zip(T, A, obj)])
    w = np.sqrt(sizes)
    print(f"{a.name}: {len(frames)} test views of {T[0].shape[1]} px; object {np.mean([o.sum() for o in obj]):.0f} px; "
          f"the truth's local highlights: {ref[1]:.0f} px in {ref[3]:.0f} blobs per view")
    print(f"  blob size (sqrt of area, px): median {np.median(w):.1f}, quartiles {np.percentile(w, 25):.1f}-"
          f"{np.percentile(w, 75):.1f}; blobs of 1-2 px: {100 * (sizes <= 2).mean():.0f}%, "
          f"holding {100 * sizes[sizes <= 2].sum() / sizes.sum():.0f}% of the highlight pixels; of up to 9 px: "
          f"{100 * sizes[sizes <= 9].sum() / sizes.sum():.0f}%")
    print(f"{'':30s} {'at truth':>9} {'own: px':>8} {'excess':>7} {'blobs':>6} {'peak p99':>9} {'p99.9':>6}"
          + (f" {'change':>7}" if a.sequence else ""))
    rows = [("truth, other noise seed", d / "test_seed2")] if (d / "test_seed2").exists() else []
    rows += [tuple(s.split("=", 1)) for s in a.renders]
    for lab, path in rows:
        path = Path(path)
        if path == d / "test_seed2":
            imgs = [(lambda x: x[..., :3].mean(-1) * x[..., 3])(load(path / (Path(f["file_path"]).name + ".png"))) for f in frames]
        else:
            imgs = [load(path / f"{i:05d}.png")[..., :3].mean(-1) for i in range(len(frames))]
        s = stats(imgs) / ref
        print(f"{lab:30s} {s[0]:9.2f} {s[1]:8.2f} {s[2]:7.2f} {s[3]:6.2f} {s[4]:9.2f} {s[5]:6.2f}"
              + (f" {s[6]:7.2f}" if a.sequence else ""))


if __name__ == "__main__":
    main()
