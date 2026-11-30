# -*- coding: utf-8 -*-
"""
How far can highlights that are painted onto the surface go on a stimulus? CPU, from the truth alone.

The mesh's vertices are turned with the true rotation and projected into the test views (one fixed camera, 30 times).
Each visible vertex gets the truth's display value at its pixel, which gives a series over time per surface point. The
best colour attached to the surface is the mean of that series; what is left is the part that moves over the surface
(highlights sliding, shading changing as the surface turns under the light).

Printed, for the truth and for the best painted value:
    bright 5%      the mean inside the brightest 5% of the visible samples of each frame and on the rest (the
                   highlights of render_parts.py: mostly broad bright regions), and the share of the excess over the
                   rest that painting reaches
    local          the same for local highlights: samples whose display value exceeds its surround (a Gaussian of
                   sigma 3 px) by more than 0.08, as "found" in eval_gloss.py; here the values are the excess over
                   the surround (the series of each surface point is that excess, so painting = its mean over time)
    variance       the share of the variance over all samples that a painted colour explains
Compare with render_parts.py: a model whose render reaches only the painted value inside the highlights is at the limit
of painting.

    python experiments/gloss_motion/painted_bound.py bunny__coat_r0.05__sweep60__tex --mesh data/gloss_percept/mesh/bunny.ply
"""

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def rot_y(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--mesh", default="data/gloss_percept/mesh/bunny.ply")
    ap.add_argument("--png-root", default="data/gloss_motion_png")
    ap.add_argument("--amplitude", type=float, default=60.0)
    ap.add_argument("--windows", nargs="*", type=float, default=[60.0, 30.0, 10.0],
                    help="also: painted within a window of rotation (degrees) around each sample")
    a = ap.parse_args()
    from plyfile import PlyData
    m = PlyData.read(str(ROOT / a.mesh))["vertex"]
    V = np.stack([m["x"], m["y"], m["z"]], 1).astype(np.float64)
    N = np.stack([m["nx"], m["ny"], m["nz"]], 1).astype(np.float64)
    d = ROOT / a.png_root / a.name
    meta = json.loads((d / "transforms_test.json").read_text())
    frames = meta["frames"]
    Y = np.full((len(V), len(frames)), np.nan)
    Hp = np.full((len(V), len(frames)), np.nan)      # excess over the surround
    from scipy.ndimage import gaussian_filter
    times = []
    for k, f in enumerate(frames):
        img = np.asarray(imageio.imread(d / (f["file_path"] + ".png")), np.float64) / 255.0
        H, W = img.shape[:2]
        lum, alpha = img[..., :3].mean(-1), img[..., 3]
        c2w = np.asarray(f["transform_matrix"], np.float64)
        t = float(f["time"])
        times.append(t)
        R = rot_y(a.amplitude * (t - 0.5))
        Xw, Nw = V @ R.T, N @ R.T
        Xc = (Xw - c2w[:3, 3]) @ c2w[:3, :3]                  # camera frame: x right, y up, looks along -z
        focal = 0.5 * W / np.tan(0.5 * meta["camera_angle_x"])
        z = -Xc[:, 2]
        u = 0.5 * W + focal * Xc[:, 0] / z - 0.5
        v = 0.5 * H - focal * Xc[:, 1] / z - 0.5
        iu, iv = np.round(u).astype(int), np.round(v).astype(int)
        ok = (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H)
        front = ((Xw - c2w[:3, 3]) * Nw).sum(-1) < 0
        zbuf = np.full((H, W), np.inf)
        np.minimum.at(zbuf, (iv[ok], iu[ok]), z[ok])
        pad = np.pad(zbuf, 1, constant_values=np.inf)
        zmin = np.min([pad[i:i + H, j:j + W] for i in range(3) for j in range(3)], axis=0)
        vis = ok & front
        vis[ok] &= (z[ok] < zmin[iv[ok], iu[ok]] + 0.004) & (alpha[iv[ok], iu[ok]] > 0.99)
        Y[vis, k] = lum[iv[vis], iu[vis]]
        on = lum * alpha
        surround = gaussian_filter(on, 3.0) / np.maximum(gaussian_filter(alpha, 3.0), 1e-6)
        Hp[vis, k] = (lum - surround)[iv[vis], iu[vis]]
    times = np.asarray(times)
    seen = np.isfinite(Y)
    keep = seen.sum(1) >= 10
    Y, Hp, seen = Y[keep], Hp[keep], seen[keep]
    print(f"{a.name}: {keep.sum()} of {len(V)} vertices visible in 10+ of {len(frames)} test frames, "
          f"{seen.sum()} samples")
    hl = np.zeros_like(seen)
    for k in range(Y.shape[1]):
        thr = np.percentile(Y[seen[:, k], k], 95)
        hl[:, k] = seen[:, k] & (Y[:, k] >= thr)
    body = seen & ~hl
    tot = np.nanvar(Y[seen])
    loc = seen & (Hp > 0.08)
    print(f"{'colour attached to the surface over':34s} {'bright 5%: truth':>17} {'painted':>8} {'rest':>7} {'share':>6}"
          f" {'local: n/frame':>15} {'truth':>7} {'painted':>8} {'share':>6} {'variance':>9}")
    for w in a.windows:
        P = np.full_like(Y, np.nan)
        PH = np.full_like(Y, np.nan)
        for k in range(Y.shape[1]):
            sel = np.abs(times - times[k]) * a.amplitude <= w / 2 + 1e-9
            with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
                __import__("warnings").simplefilter("ignore")
                P[:, k] = np.nanmean(np.where(seen[:, sel], Y[:, sel], np.nan), axis=1)
                PH[:, k] = np.nanmean(np.where(seen[:, sel], Hp[:, sel], np.nan), axis=1)
        res = np.nanvar((Y - P)[seen])
        label = f"the whole sweep ({w:.0f} deg)" if w >= a.amplitude else f"a window of {w:.0f} deg"
        share = (P[hl].mean() - Y[body].mean()) / (Y[hl].mean() - Y[body].mean())
        print(f"{label:34s} {Y[hl].mean():17.4f} {P[hl].mean():8.4f} {Y[body].mean():7.4f} {share:6.2f}"
              f" {loc.sum() / Y.shape[1]:15.0f} {Hp[loc].mean():7.4f} {PH[loc].mean():8.4f} "
              f"{PH[loc].mean() / Hp[loc].mean():6.2f} {1 - res / tot:9.3f}")


if __name__ == "__main__":
    main()
