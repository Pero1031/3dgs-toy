# -*- coding: utf-8 -*-
"""
Which existing metrics notice surface detail that does not travel with the object? CPU, on test frames (fixed camera).

Per frame (what dynamic Gaussian papers report, and two perceptual ones):
    change      mean |truth - x| / mean truth on the object
    LPIPS       AlexNet LPIPS against the truth
    JOD         still-image visible difference (gloss_motion/vdp_loss.py: achromatic still pathway of ColorVideoVDP)
Temporal, of the kind used with dynamic Gaussians ("error of the frame-to-frame change"; they need the truth's video):
    dchange     mean |(x_k+1 - x_k) - (truth_k+1 - truth_k)| / mean |truth_k+1 - truth_k|
    tLP         mean |LPIPS(x_k, x_k+1) - LPIPS(truth_k, truth_k+1)|                      (Chu et al., TecoGAN)
    tOF         mean |flow(x_k, x_k+1) - flow(truth_k, truth_k+1)| in pixels, Farneback    (Chu et al., TecoGAN)
Temporal, self-consistency of the video along a flow (no truth needed; the truth's own value is the reference):
    warp, est.  mean |x_k - warp(x_k+1)| / mean, warped with the video's own Farneback flow   (after Lai et al. and
                StopThePop, which use RAFT and FLIP; neither is installed here)
    warp, true  the same along the true correspondences (the mesh turned with the true rotation)
Ours (detail_motion.py):
    r(1)        correlation of the high-pass detail between consecutive frames along the true correspondences
    f spread    10-90% range over the frame pairs of the speed at which the detail fits best (true speed = 1)

    python experiments/trans_motion/video_metrics.py bunny__sss_d80__sweep180__back "label=<dir of 00000.png ...>" ...
    -> experiments/trans_motion/results/video_metrics_<tag>.txt
"""

import json
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gloss_motion"))
import detail_motion as dm  # noqa: E402
from vdp_loss import VDPLoss  # noqa: E402

PNG, RAW = dm.PNG, dm.RAW


def farneback(a, b):
    return cv2.calcOpticalFlowFarneback((a * 255).astype(np.uint8), (b * 255).astype(np.uint8), None, 0.5, 4, 15, 3, 5, 1.2, 0)


def correspondences(name, V, N, A):
    """per consecutive pair: pixel positions (u, v) of the visible vertices in frame k and in frame k+1"""
    d = PNG / name
    meta = json.loads((d / "transforms_test.json").read_text())
    amp = json.loads((RAW / name / "motion.json").read_text())["amplitude_deg"]
    fr = meta["frames"]
    H, W = A[0].shape
    focal = 0.5 * W / np.tan(0.5 * meta["camera_angle_x"])
    out = []
    for k in range(len(fr) - 1):
        c0, c1 = (np.asarray(fr[i]["transform_matrix"], np.float64) for i in (k, k + 1))
        a0, a1 = (amp * (float(fr[i]["time"]) - 0.5) for i in (k, k + 1))
        X0, N0, X1, N1 = V @ dm.rot_y(a0).T, N @ dm.rot_y(a0).T, V @ dm.rot_y(a1).T, N @ dm.rot_y(a1).T
        u, v, z = dm.project(X0, c0, focal, W, H)
        u1, v1, _ = dm.project(X1, c1, focal, W, H)
        iu, iv = np.round(u).astype(int), np.round(v).astype(int)
        ok = (iu >= 1) & (iu < W - 1) & (iv >= 1) & (iv < H - 1)
        vis = ok & (((X0 - c0[:3, 3]) * N0).sum(-1) < 0) & (((X1 - c1[:3, 3]) * N1).sum(-1) < 0)
        zbuf = np.full((H, W), np.inf)
        np.minimum.at(zbuf, (iv[ok], iu[ok]), z[ok])
        vis[ok] &= (z[ok] < zbuf[iv[ok], iu[ok]] + 0.004) & (A[k][iv[ok], iu[ok]] > 0.99)
        j1u, j1v = np.clip(np.round(u1).astype(int), 0, W - 1), np.clip(np.round(v1).astype(int), 0, H - 1)
        vis &= A[k + 1][j1v, j1u] > 0.99
        out.append((u[vis], v[vis], u1[vis], v1[vis]))
    return out


def main():
    import lpips
    name, specs = sys.argv[1], [s.split("=", 1) for s in sys.argv[2:]]
    d = PNG / name
    frames = json.loads((d / "transforms_test.json").read_text())["frames"]
    n = len(frames)
    rgba = [np.asarray(imageio.imread(d / (f["file_path"] + ".png")), np.float64) / 255.0 for f in frames]
    A = [x[..., 3] for x in rgba]
    O = [a > 0.99 for a in A]
    T = [x[..., :3].mean(-1) * x[..., 3] for x in rgba]
    sets = {}
    if (d / "test_seed2").exists():
        sets["truth, other noise seed"] = [(lambda x: x[..., :3].mean(-1) * x[..., 3])(
            np.asarray(imageio.imread(d / "test_seed2" / (Path(f["file_path"]).name + ".png")), np.float64) / 255.0) for f in frames]
    for lab, p in specs:
        sets[lab] = dm.load_set(name, p, n)
    from plyfile import PlyData
    m = PlyData.read(str(dm.MESH))["vertex"]
    V = np.stack([m["x"], m["y"], m["z"]], 1).astype(np.float64)
    N = np.stack([m["nx"], m["ny"], m["nz"]], 1).astype(np.float64)
    corr = correspondences(name, V, N, A)
    R, _ = dm.curves(name, {"truth": T, **sets}, V, N)
    lp = lpips.LPIPS(net="alex", verbose=False)
    vdp = VDPLoss(size=T[0].shape[-1])

    def t3(x):                                   # grey image -> 1,3,H,W in -1..1 for LPIPS
        return torch.tensor(x, dtype=torch.float32)[None, None].repeat(1, 3, 1, 1) * 2 - 1

    def t1(x):
        return torch.tensor(x, dtype=torch.float32)[None, None].repeat(1, 3, 1, 1)

    def lpd(a, b):
        with torch.no_grad():
            return float(lp(t3(a), t3(b)))

    def warp_est(X):
        e = []
        for k in range(n - 1):
            fl = farneback(X[k], X[k + 1])
            yy, xx = np.mgrid[0:X[k].shape[0], 0:X[k].shape[1]].astype(np.float64)
            w = map_coordinates(X[k + 1], [yy + fl[..., 1], xx + fl[..., 0]], order=1, mode="nearest")
            e.append(np.abs(X[k] - w)[O[k]].mean() / X[k][O[k]].mean())
        return float(np.mean(e))

    def warp_true(X):
        e = []
        for k, (u, v, u1, v1) in enumerate(corr):
            a, b = dm.sample(X[k], u, v), dm.sample(X[k + 1], u1, v1)
            e.append(np.abs(a - b).mean() / a.mean())
        return float(np.mean(e))

    flowT = [farneback(T[k], T[k + 1]) for k in range(n - 1)]
    lpT = [lpd(T[k], T[k + 1]) for k in range(n - 1)]
    dT = np.mean([np.abs(T[k + 1] - T[k])[O[k] | O[k + 1]].mean() for k in range(n - 1)])
    cols = ["change", "LPIPS", "JOD", "dchange", "tLP", "tOF", "warp est", "warp true", "r(1)", "f spread"]
    lines = [f"{name}: {n} test frames; consecutive frames", f"{'':26s}" + "".join(f"{c:>11s}" for c in cols)]

    def row(lab, X, ref):
        fs = dm.FS[np.argmax(R[lab], 1)]
        r1 = R[lab].mean(0)[dm.FS == 1.0][0]
        spread = f"{np.percentile(fs, 10):.2f}-{np.percentile(fs, 90):.2f}"
        if ref:
            vals = ["", "", "", "", "", ""]
        else:
            ch = np.mean([np.abs(X[k] - T[k])[O[k]].mean() / T[k][O[k]].mean() for k in range(n)])
            lpf = np.mean([lpd(X[k], T[k]) for k in range(n)])
            with torch.no_grad():
                jod = 10 - np.mean([float(vdp(t1(X[k]), t1(T[k]), torch.tensor(A[k], dtype=torch.float32)[None, None])) for k in range(n)])
            dch = np.mean([np.abs((X[k + 1] - X[k]) - (T[k + 1] - T[k]))[O[k] | O[k + 1]].mean() for k in range(n - 1)]) / dT
            tlp = np.mean([abs(lpd(X[k], X[k + 1]) - lpT[k]) for k in range(n - 1)])
            tof = np.mean([np.hypot(*np.moveaxis(farneback(X[k], X[k + 1]) - flowT[k], -1, 0))[O[k]].mean() for k in range(n - 1)])
            vals = [f"{ch:.3f}", f"{lpf:.4f}", f"{jod:.2f}", f"{dch:.3f}", f"{tlp:.4f}", f"{tof:.3f}"]
        vals += [f"{warp_est(X):.4f}", f"{warp_true(X):.4f}", f"{r1:.3f}", spread]
        lines.append(f"{lab:26s}" + "".join(f"{v:>11s}" for v in vals))

    row("truth", T, True)
    for lab, X in sets.items():
        row(lab, X, False)
    print("\n".join(lines))
    tag = "__".join(name.split("__")[1:3])
    (HERE / "results" / f"video_metrics_{tag}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
