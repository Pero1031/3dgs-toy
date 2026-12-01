# -*- coding: utf-8 -*-
"""
A translucent object that turns under a fixed light: how much of its look can a colour attached to the surface keep?
CPU, from the truth alone (before any training).

A deformation-field 4DGS gives every Gaussian one colour (plus view dependence) that moves with the surface. When the
object turns under a fixed light, the light on each surface point changes, which such a model cannot follow. The best it
can do is the mean of each surface point over the sweep ("painted"). This script builds that image for every test frame
(one fixed camera) and compares it with the truth.

    painted image   the mesh's vertices are turned with the true rotation and projected into each frame; each visible
                    vertex gets the frame's display value, which gives a series over time per surface point. The painted
                    image is the frame minus (series - its mean over time) of the nearest visible vertex.
    display value   sRGB curve of linear luminance x EXPOSURE, clipped at 1 (what the observer sees)

Printed per data set (means over the test frames, on the pixels fully covered by the object):
    mean, contrast  mean display value and SD / mean: low shading contrast is a main image cue to translucency
    sharpness       mean gradient magnitude of the display value
    dark 10%        the 10th percentile of the display value / the mean: the shadow side fills in when light passes
                    through
    change          mean |truth - painted| / mean truth: what painting loses; "noise": the same between two noise seeds
    over time       SD over the sweep of a surface point's display value / its mean (mean over the points): how much the
                    light on the surface changes
With two data sets (opaque first), also the difference between the two materials, as the yardstick for "change".

    python experiments/trans_motion/painted_trans.py bunny__sss_d0__sweep60__back bunny__sss_d80__sweep60__back
    -> experiments/trans_motion/results/painted_<names>.gif (truth | painted, a row per data set), painted_<names>.txt
"""

import argparse
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from gs.dataset import read_pfm  # noqa: E402

EXPOSURE = 0.6
BG = 0.15


def rot_y(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def display(lin):
    x = np.clip(lin * EXPOSURE, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def load(d, split, frames):
    """display value of the object (straight, not premultiplied) and its coverage, per frame"""
    D, A = [], []
    for f in frames:
        name = Path(f["file_path"]).stem
        x = read_pfm(str(d / "raw" / split / f"{name}.pfm")).astype(np.float64).mean(-1)
        a = np.clip(read_pfm(str(d / "raw" / split / f"{name}_mask.pfm"))[..., 0].astype(np.float64), 0, 1)
        D.append(display(x / np.maximum(a, 1e-6)) * (a > 0))
        A.append(a)
    return D, A


def cues(img, obj):
    v = img[obj]
    gy, gx = np.gradient(img)
    inner = binary_erosion(obj, iterations=2)
    return np.array([v.mean(), v.std() / v.mean(), np.hypot(gx, gy)[inner].mean(), np.percentile(v, 10) / v.mean()])


def analyse(name, a, V, N):
    d = ROOT / a.root / name
    meta = json.loads((d / "transforms_test.json").read_text())
    amp = json.loads((d / "motion.json").read_text())["amplitude_deg"]
    frames = meta["frames"]
    D, A = load(d, "test", frames)
    D2 = load(d, "test_seed2", frames)[0] if (d / "raw" / "test_seed2" / "t_000.pfm").exists() else None
    H, W = D[0].shape
    Y = np.full((len(V), len(frames)), np.nan)
    pix = []
    for k, f in enumerate(frames):
        c2w = np.asarray(f["transform_matrix"], np.float64)
        R = rot_y(amp * (float(f["time"]) - 0.5))
        Xw, Nw = V @ R.T, N @ R.T
        Xc = (Xw - c2w[:3, 3]) @ c2w[:3, :3]
        focal = 0.5 * W / np.tan(0.5 * meta["camera_angle_x"])
        z = -Xc[:, 2]
        u = 0.5 * W + focal * Xc[:, 0] / z - 0.5
        v = 0.5 * H - focal * Xc[:, 1] / z - 0.5
        iu, iv = np.round(u).astype(int), np.round(v).astype(int)
        ok = (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H)
        vis = ok & (((Xw - c2w[:3, 3]) * Nw).sum(-1) < 0)
        zbuf = np.full((H, W), np.inf)
        np.minimum.at(zbuf, (iv[ok], iu[ok]), z[ok])
        vis[ok] &= (z[ok] < zbuf[iv[ok], iu[ok]] + 0.004) & (A[k][iv[ok], iu[ok]] > 0.99)
        Y[vis, k] = D[k][iv[vis], iu[vis]]
        pix.append((vis, u, v))
    seen = np.isfinite(Y)
    keep = seen.sum(1) >= 10
    with np.errstate(invalid="ignore"):
        P = np.where(keep, np.nanmean(np.where(keep[:, None], Y, np.nan), axis=1), np.nan)
        tsd = np.nanstd(Y[keep], axis=1) / np.nanmean(Y[keep], axis=1)
    painted, objs = [], []
    for k in range(len(frames)):
        vis, u, v = pix[k]
        use = vis & keep
        obj = A[k] > 0.99
        tree = cKDTree(np.stack([v[use], u[use]], 1))
        yy, xx = np.nonzero(obj)
        dist, idx = tree.query(np.stack([yy, xx], 1).astype(np.float64))
        res = (Y[use, k] - P[use])[idx]
        img = D[k].copy()
        img[yy, xx] -= np.where(dist < 3.0, res, 0.0)
        painted.append(np.clip(img, 0, 1))
        objs.append(obj)
    ct = np.mean([cues(D[k], objs[k]) for k in range(len(frames))], 0)
    cp = np.mean([cues(painted[k], objs[k]) for k in range(len(frames))], 0)
    change = np.mean([np.abs(D[k] - painted[k])[objs[k]].mean() / D[k][objs[k]].mean() for k in range(len(frames))])
    noise = (np.mean([np.abs(D[k] - D2[k])[objs[k]].mean() / D[k][objs[k]].mean() for k in range(len(frames))])
             if D2 is not None else np.nan)
    return {"name": name, "truth": D, "painted": painted, "alpha": A, "obj": objs, "cues_truth": ct, "cues_painted": cp,
            "change": change, "noise": noise, "over_time": float(np.mean(tsd)), "n_points": int(keep.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", help="data sets under --root; the opaque one first")
    ap.add_argument("--root", default="data/trans_motion")
    ap.add_argument("--mesh", default="data/gloss_percept/mesh/bunny.ply")
    ap.add_argument("--fps", type=float, default=10.0)
    a = ap.parse_args()
    from plyfile import PlyData
    m = PlyData.read(str(ROOT / a.mesh))["vertex"]
    V = np.stack([m["x"], m["y"], m["z"]], 1).astype(np.float64)
    N = np.stack([m["nx"], m["ny"], m["nz"]], 1).astype(np.float64)
    R = [analyse(n, a, V, N) for n in a.names]
    lines = [f"display: sRGB(linear x {EXPOSURE}); object pixels fully covered; means over the test frames",
             f"{'':34s} {'':8s} {'mean':>6} {'contrast':>9} {'sharpness':>10} {'dark 10%':>9} {'change':>7} {'noise':>6} {'over time':>10}"]
    for r in R:
        t, p = r["cues_truth"], r["cues_painted"]
        lines.append(f"{r['name']:34s} {'truth':8s} {t[0]:6.3f} {t[1]:9.3f} {t[2]:10.4f} {t[3]:9.3f} {'':>7} {r['noise']:6.3f} {r['over_time']:10.3f}")
        lines.append(f"{'':34s} {'painted':8s} {p[0]:6.3f} {p[1]:9.3f} {p[2]:10.4f} {p[3]:9.3f} {r['change']:7.3f}")
        lines.append(f"{'':34s} {'ratio':8s} {p[0] / t[0]:6.2f} {p[1] / t[1]:9.2f} {p[2] / t[2]:10.2f} {p[3] / t[3]:9.2f}")
    if len(R) >= 2:
        o = R[0]
        for r in R[1:]:
            both = [o["obj"][k] & r["obj"][k] for k in range(len(o["obj"]))]
            dm = np.mean([np.abs(r["truth"][k] - o["truth"][k])[both[k]].mean() / r["truth"][k][both[k]].mean() for k in range(len(both))])
            dp = np.mean([np.abs(r["painted"][k] - o["truth"][k])[both[k]].mean() / r["truth"][k][both[k]].mean() for k in range(len(both))])
            lines.append(f"{r['name']} against {o['name']} (truths, same pixels): mean |difference| / mean = {dm:.3f}; "
                         f"painted {r['name']} against the opaque truth: {dp:.3f}")
            lines.append(f"  cue ratios, truth of {r['name']} / truth of {o['name']}: contrast {r['cues_truth'][1] / o['cues_truth'][1]:.2f}, "
                         f"sharpness {r['cues_truth'][2] / o['cues_truth'][2]:.2f}, dark 10% {r['cues_truth'][3] / o['cues_truth'][3]:.2f}")
    print("\n".join(lines))
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    tag = "__".join([n.split("__")[1] for n in a.names] + [a.names[0].split("__")[2]])
    (out / f"painted_{tag}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def comp(img, al):
        return img * al + display(np.array(BG)) * (1 - al)

    gif = []
    for k in range(len(R[0]["truth"])):
        rows = [np.concatenate([comp(r["truth"][k], r["alpha"][k]), comp(r["painted"][k], r["alpha"][k])], 1) for r in R]
        gif.append((np.concatenate(rows, 0) * 255 + 0.5).astype(np.uint8))
    gif = gif + gif[-2:0:-1]                     # back and forth
    imageio.mimsave(out / f"painted_{tag}.gif", gif, duration=1000 / a.fps, loop=0)
    idx = [0, len(R[0]["truth"]) // 2, len(R[0]["truth"]) - 1]
    imageio.imwrite(out / f"painted_{tag}_frames.png", np.concatenate([gif[i] for i in idx], 1))
    print(f"-> {out / f'painted_{tag}.gif'} (left truth, right painted; rows: {', '.join(a.names)})")


if __name__ == "__main__":
    main()
