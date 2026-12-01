# -*- coding: utf-8 -*-
"""
Does the fine surface detail of a reconstruction travel with the object? CPU, from test frames (fixed camera over time).

In the truth the bumps are part of the turning shape. A deformation-field 4DGS whose Gaussians do not turn with the
object has to redraw the bumps frame by frame, and they seem to slide. Measured on consecutive test frames k, k+1:

    detail          display value minus its Gaussian blur (--sigma pixels): the bumps without the large-scale shading
    correspondence  the mesh's vertices visible in frame k, turned by the true angle of frame k and by that angle plus
                    f x (true step to frame k+1), projected into both frames. f = 1 is the true rigid motion.
    r(f)            correlation over those vertices between the detail of frame k and that of frame k+1

Printed per image set: r(1) (detail carried by the true motion), the f with the highest r (the speed at which the
detail seems to travel, as a fraction of the true one) and r there, and r(0) (detail that stays in the image).
The truth gives the ceiling: its detail also changes, because the light is fixed while the object turns.

    python experiments/trans_motion/detail_motion.py bunny__sss_d0__sweep180__back "label=<dir of 00000.png ...>" ... \
        [-- <another data set> "label=<dir>" ...] [--gap N: compare frames N apart] [--sigma px]
    -> experiments/trans_motion/results/detail_motion_<tag>.{txt,png}
"""

import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PNG = ROOT / "data" / "trans_motion_png"
RAW = ROOT / "data" / "trans_motion"
MESH = ROOT / "data" / "gloss_percept" / "mesh" / "bunny.ply"
SIGMA = 4.0
GAP = 1          # frames between the two images compared (--gap)
FS = np.round(np.arange(-0.2, 1.401, 0.05), 2)


def rot_y(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def project(X, c2w, focal, W, H):
    Xc = (X - c2w[:3, 3]) @ c2w[:3, :3]
    z = -Xc[:, 2]
    return 0.5 * W + focal * Xc[:, 0] / z - 0.5, 0.5 * H - focal * Xc[:, 1] / z - 0.5, z


def detail(img, obj):
    """high-pass of the image inside the object (normalised blur, so the outline does not leak in)"""
    w = gaussian_filter(obj.astype(np.float64), SIGMA)
    return img - gaussian_filter(img * obj, SIGMA) / np.maximum(w, 1e-6)


def sample(img, u, v):
    return map_coordinates(img, [v, u], order=1, mode="nearest")


def curves(name, sets, V, N):
    d = PNG / name
    meta = json.loads((d / "transforms_test.json").read_text())
    amp = json.loads((RAW / name / "motion.json").read_text())["amplitude_deg"]
    frames = meta["frames"]
    A = [np.asarray(imageio.imread(d / (f["file_path"] + ".png")), np.float64)[..., 3] / 255.0 for f in frames]
    H, W = A[0].shape
    focal = 0.5 * W / np.tan(0.5 * meta["camera_angle_x"])
    inner = [gaussian_filter((a > 0.99).astype(np.float64), SIGMA) > 0.95 for a in A]   # away from the outline
    out = {}
    for lab, imgs in sets.items():
        D = [detail(im, a > 0.99) for im, a in zip(imgs, A)]
        R = np.zeros((len(frames) - GAP, len(FS)))
        for k in range(len(frames) - GAP):
            c0 = np.asarray(frames[k]["transform_matrix"], np.float64)
            c1 = np.asarray(frames[k + GAP]["transform_matrix"], np.float64)
            a0 = amp * (float(frames[k]["time"]) - 0.5)
            a1 = amp * (float(frames[k + GAP]["time"]) - 0.5)
            X0, N0 = V @ rot_y(a0).T, N @ rot_y(a0).T
            u, v, z = project(X0, c0, focal, W, H)
            iu, iv = np.round(u).astype(int), np.round(v).astype(int)
            ok = (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H)
            vis = ok & (((X0 - c0[:3, 3]) * N0).sum(-1) < 0)
            zbuf = np.full((H, W), np.inf)
            np.minimum.at(zbuf, (iv[ok], iu[ok]), z[ok])
            vis[ok] &= (z[ok] < zbuf[iv[ok], iu[ok]] + 0.004) & inner[k][iv[ok], iu[ok]]
            # also facing the camera after the true step, so that the point is seen in both frames
            X1, N1 = V @ rot_y(a1).T, N @ rot_y(a1).T
            vis &= ((X1 - c1[:3, 3]) * N1).sum(-1) < 0
            d0 = sample(D[k], u[vis], v[vis])
            for j, f in enumerate(FS):
                Xf = V[vis] @ rot_y(a0 + f * (a1 - a0)).T
                uf, vf, _ = project(Xf, c1, focal, W, H)
                inside = (uf >= 0) & (uf < W - 1) & (vf >= 0) & (vf < H - 1)
                inside &= inner[k + GAP][np.clip(np.round(vf).astype(int), 0, H - 1), np.clip(np.round(uf).astype(int), 0, W - 1)]
                R[k, j] = np.corrcoef(d0[inside], sample(D[k + GAP], uf[inside], vf[inside]))[0, 1]
        out[lab] = R
    return out, abs(amp) / (len(frames) - 1) * GAP


def load_set(name, path, n):
    d = PNG / name
    frames = json.loads((d / "transforms_test.json").read_text())["frames"]
    if path == "truth":
        return [(lambda x: x[..., :3].mean(-1) * x[..., 3])(np.asarray(imageio.imread(d / (f["file_path"] + ".png")), np.float64) / 255.0)
                for f in frames]
    return [np.asarray(imageio.imread(Path(path) / f"{i:05d}.png"), np.float64)[..., :3].mean(-1) / 255.0 for i in range(n)]


def main():
    global SIGMA, GAP
    args = sys.argv[1:]
    if "--gap" in args:
        i = args.index("--gap")
        GAP = int(args[i + 1])
        del args[i:i + 2]
    if "--sigma" in args:
        i = args.index("--sigma")
        SIGMA = float(args[i + 1])
        del args[i:i + 2]
    groups, cur = [], []
    for s in args:
        if s == "--":
            groups.append(cur)
            cur = []
        else:
            cur.append(s)
    groups.append(cur)
    from plyfile import PlyData
    m = PlyData.read(str(MESH))["vertex"]
    V = np.stack([m["x"], m["y"], m["z"]], 1).astype(np.float64)
    N = np.stack([m["nx"], m["ny"], m["nz"]], 1).astype(np.float64)
    lines = [f"detail: display value minus its Gaussian blur (sigma {SIGMA:g} px); r(f): correlation of the detail of "
             f"consecutive test frames along the mesh turned at f x the true speed; means over the frame pairs"]
    res = []
    for g in groups:
        name = g[0]
        n = len(json.loads((PNG / name / "transforms_test.json").read_text())["frames"])
        sets = {"truth": load_set(name, "truth", n)}
        for s in g[1:]:
            lab, path = s.split("=", 1)
            sets[lab] = load_set(name, path, n)
        R, step = curves(name, sets, V, N)
        lines.append(f"{name}: {n} test frames, {step:.1f} degrees per step")
        lines.append(f"  {'':24s} {'r(1)':>6} {'best f':>7} {'r(best)':>8} {'r(0)':>6}   best f per frame pair: 10 / 50 / 90%")
        for lab, r in R.items():
            mean = r.mean(0)
            j = int(np.argmax(mean))
            per = FS[np.argmax(r, 1)]
            lines.append(f"  {lab:24s} {mean[FS == 1.0][0]:6.3f} {FS[j]:7.2f} {mean[j]:8.3f} {mean[FS == 0.0][0]:6.3f}   "
                         f"{np.percentile(per, 10):.2f} / {np.percentile(per, 50):.2f} / {np.percentile(per, 90):.2f}")
        res.append((name, R))
    print("\n".join(lines))
    out = HERE / "results"
    tag = "__".join([n.split("__")[1] for n, _ in res] + [res[0][0].split("__")[2]]) + (f"__gap{GAP}" if GAP != 1 else "")
    (out / f"detail_motion_{tag}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(res), figsize=(5.2 * len(res), 4.0), sharey=True, squeeze=False)
    for ax, (name, R) in zip(axes[0], res):
        for (lab, r), style in zip(R.items(), ["-", "--", ":", "-."]):   # line style tells the sets apart without colour
            ax.plot(FS, r.mean(0), "k" + style, lw=1.8, label=lab)
        ax.axvline(1.0, color="k", lw=0.8)                               # the true speed
        ax.set_title(name.split("__")[1] + ", " + name.split("__")[2], color="k")
        ax.set_xlabel("assumed speed of the surface / true speed", color="k")
        ax.grid(True, color="#b0b0b0", lw=0.8)
        ax.tick_params(colors="k")
        for sp in ax.spines.values():
            sp.set_color("k")
        ax.legend(frameon=False)
    axes[0][0].set_ylabel("correlation of the detail between consecutive frames", color="k")
    fig.tight_layout()
    fig.savefig(out / f"detail_motion_{tag}.png", dpi=150)
    print(f"-> {out / f'detail_motion_{tag}.png'}")


if __name__ == "__main__":
    main()
