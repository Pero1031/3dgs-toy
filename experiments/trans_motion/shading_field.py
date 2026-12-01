# -*- coding: utf-8 -*-
"""
With the true motion, how much of a turning object's look can a shading fixed in the world keep? CPU, from the truth
alone (before any training).

painted_trans.py showed what a colour attached to the surface loses when the object turns under a fixed light. Here the
display value of a surface point is instead a function of where the point is in the world and which way it faces
there; the light is fixed in the world, so such a function does not need time. Models, fitted on the even test frames
and judged on the odd ones (a surface point = a mesh vertex, turned with the true rotation):

    painted     the point's mean over the frames it is seen in (no dependence on the world)
    S(n)        a function of the world normal: what distant light on an opaque convex surface gives
    S(x)        a function of the world position
    S(x, n)     both: shadows cast by the object and light that passes through depend on the position as well
    S(x, n, p)  also the point's place on the object p (its position at the reference pose): an upper limit for "a
                colour that depends on the Gaussian and on the world", e.g. the thickness under the point

Each is a small MLP (S(n) also as degree-2 spherical harmonics, "SH2"). Printed per data set on the held-out frames:
the cues of painted_trans.py for the image rebuilt from the model, and change = mean |truth - model| / mean truth.

    python experiments/trans_motion/shading_field.py bunny__sss_d0__sweep180__back bunny__sss_d80__sweep180__back
    -> experiments/trans_motion/results/shading_field_<tag>.{txt,png}
"""

import argparse
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from painted_trans import BG, cues, display, load, rot_y  # noqa: E402


def sh2(n):
    x, y, z = n[:, 0], n[:, 1], n[:, 2]
    return np.stack([np.ones_like(x), x, y, z, x * y, y * z, 3 * z * z - 1, x * z, x * x - y * y], 1)


def enc(v, freqs):
    out = [v]
    for f in freqs:
        out += [np.sin(f * v), np.cos(f * v)]
    return np.concatenate(out, 1)


def fit_mlp(Xtr, ytr, Xall, steps=3000, seed=0):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], 128), torch.nn.ReLU(), torch.nn.Linear(128, 128), torch.nn.ReLU(),
                              torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, 1))
    X, y = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32)[:, None]
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, len(X), (16384,), generator=g)
        loss = (net(X[idx]) - y[idx]).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        return net(torch.tensor(Xall, dtype=torch.float32))[:, 0].numpy()


def analyse(name, a, V, N):
    d = ROOT / a.root / name
    meta = json.loads((d / "transforms_test.json").read_text())
    amp = json.loads((d / "motion.json").read_text())["amplitude_deg"]
    frames = meta["frames"]
    D, A = load(d, "test", frames)
    H, W = D[0].shape
    K = len(frames)
    scale = np.abs(V).max()
    rows = []                                   # per visible (vertex, frame): indices, value, world position and normal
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
        i = np.nonzero(vis)[0]
        rows.append(np.column_stack([i, np.full(len(i), k), D[k][iv[i], iu[i]], Xw[i] / scale, Nw[i], V[i] / scale]))
        pix.append((i, u[i], v[i]))
    T = np.concatenate(rows)
    vi, ki, y = T[:, 0].astype(int), T[:, 1].astype(int), T[:, 2]
    xw, nw, p = T[:, 3:6], T[:, 6:9], T[:, 9:12]
    tr = ki % 2 == 0
    fx, fn = (1.0, 2.0, 4.0, 8.0), (1.0, 2.0)
    pred = {}
    s, c = np.zeros(len(V)), np.zeros(len(V))                     # painted: the vertex's mean over the training frames
    np.add.at(s, vi[tr], y[tr])
    np.add.at(c, vi[tr], 1)
    pred["painted"] = np.where(c[vi] > 0, s[vi] / np.maximum(c[vi], 1), y[tr].mean())
    B = sh2(nw)
    pred["S(n), SH2"] = B @ np.linalg.lstsq(B[tr], y[tr], rcond=None)[0]
    feats = {"S(n)": enc(nw, fn), "S(x)": enc(xw, fx), "S(x, n)": np.concatenate([enc(xw, fx), enc(nw, fn)], 1),
             "S(x, n, p)": np.concatenate([enc(xw, fx), enc(nw, fn), enc(p, fx)], 1)}
    for lab, F in feats.items():
        pred[lab] = fit_mlp(F[tr], y[tr], F, a.steps)
    test = [k for k in range(K) if k % 2 == 1]
    objs = {k: A[k] > 0.99 for k in test}
    ct = np.mean([cues(D[k], objs[k]) for k in test], 0)
    out = {"name": name, "truth": ct, "models": {}, "images": {}, "frames": test, "D": D, "A": A}
    for lab, q in pred.items():
        imgs, cs, ch = {}, [], []
        for k in test:
            m = ki == k
            i, u, v = pix[k]
            tree = cKDTree(np.stack([v, u], 1))
            yy, xx = np.nonzero(objs[k])
            dist, idx = tree.query(np.stack([yy, xx], 1).astype(np.float64))
            img = D[k].copy()
            img[yy, xx] -= np.where(dist < 3.0, (y[m] - q[m])[idx], 0.0)
            img = np.clip(img, 0, 1)
            imgs[k] = img
            cs.append(cues(img, objs[k]))
            ch.append(np.abs(D[k] - img)[objs[k]].mean() / D[k][objs[k]].mean())
        out["models"][lab] = (np.mean(cs, 0), float(np.mean(ch)))
        out["images"][lab] = imgs
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--root", default="data/trans_motion")
    ap.add_argument("--mesh", default="data/gloss_percept/mesh/bunny.ply")
    ap.add_argument("--steps", type=int, default=3000)
    a = ap.parse_args()
    from plyfile import PlyData
    m = PlyData.read(str(ROOT / a.mesh))["vertex"]
    V = np.stack([m["x"], m["y"], m["z"]], 1).astype(np.float64)
    N = np.stack([m["nx"], m["ny"], m["nz"]], 1).astype(np.float64)
    R = [analyse(n, a, V, N) for n in a.names]
    lines = ["true motion; models fitted on the even test frames, judged on the odd ones; display values; object pixels",
             f"{'':34s} {'':12s} {'mean':>6} {'contrast':>9} {'sharpness':>10} {'dark 10%':>9} {'change':>7}"]
    for r in R:
        t = r["truth"]
        lines.append(f"{r['name']:34s} {'truth':12s} {t[0]:6.3f} {t[1]:9.3f} {t[2]:10.4f} {t[3]:9.3f}")
        for lab, (c, ch) in r["models"].items():
            lines.append(f"{'':34s} {lab:12s} {c[0]:6.3f} {c[1]:9.3f} {c[2]:10.4f} {c[3]:9.3f} {ch:7.3f}")
    print("\n".join(lines))
    out = HERE / "results"
    tag = "__".join([n.split("__")[1] for n in a.names] + [a.names[0].split("__")[2]])
    (out / f"shading_field_{tag}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    labs = ["painted", "S(n)", "S(x, n)", "S(x, n, p)"]
    sheet = []
    for r in R:
        ks = [r["frames"][0], r["frames"][len(r["frames"]) // 2], r["frames"][-1]]
        for k in ks:
            al = r["A"][k]
            row = [r["D"][k]] + [r["images"][lab][k] for lab in labs]
            sheet.append(np.concatenate([im * al + display(np.array(BG)) * (1 - al) for im in row], 1))
    imageio.imwrite(out / f"shading_field_{tag}.png", (np.concatenate(sheet, 0) * 255 + 0.5).astype(np.uint8))
    print(f"-> {out / f'shading_field_{tag}.png'} (columns: truth, {', '.join(labs)}; rows: 3 held-out frames per data set)")


if __name__ == "__main__":
    main()
