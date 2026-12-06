# -*- coding: utf-8 -*-
"""
Upper bound, from the truth alone, for two constraints on a reflection model. CPU; true mesh, true rotation.

The model fitted to the training views (150 times, one camera each) is the additive one of the appearance stage:

    value(p, t) = a(p) * D(n) + F(n.v) * E(r)        n, r: world normal and reflected view direction of point p at t
    a(p)   colour attached to surface point p (a mesh vertex)
    D      diffuse light, spherical harmonics of degree 2 in the world normal
    E      environment, a 1-degree map in the reflected direction;  F: Fresnel of the coat (Schlick, IOR 1.5)

1. "Highlights are added on top, and are sparse": a and D are fitted as a lower envelope instead of a mean. The fit
   is an expectile (--tau): residuals above the fit weigh tau, those below 1 - tau. tau = 0.5 is least squares, which
   is free to paint the highlights into a; a small tau keeps a * D under the series of each point, and the excess is
   left for E. Printed: how much of the highlights ends up in a * D and how much in F * E, and what the envelope costs
   on the rest of the object.
2. "Shading and highlights come from the same light": the diffuse light that follows from E (its cosine-weighted
   integral over the hemisphere of n) against the fitted D, over the normals seen. If they agree up to a factor, D
   could be tied to E. "uniform a": the same with D fitted under one colour for the whole object.

The fitted model is rendered on the test view (the fixed camera, 30 other times) and written as PNGs under --out, in
the layout that highlight_slip.py, vmaf_variants.py and local_highlights.py read with --models.

    python experiments/gloss_motion/envelope_bound.py blob1__coat_r0.05__sweep60 --mesh data/gloss_percept/mesh/blob1.ply \
        --out <dir> [--tau 0.5 0.2 0.05]
"""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from plyfile import PlyData
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]


def rot_y(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def lin(d):
    return np.where(d <= 0.04045, d / 12.92, ((d + 0.055) / 1.055) ** 2.4)


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def sh9(n):
    x, y, z = n[:, 0], n[:, 1], n[:, 2]
    return np.stack([np.ones_like(x), y, z, x, x * y, y * z, 3 * z * z - 1, x * z, x * x - y * y], 1)


def excess(img, alpha):
    return img - gaussian_filter(img * alpha, 3.0) / np.maximum(gaussian_filter(alpha, 3.0), 1e-6)


def env_bins(r):
    th = np.degrees(np.arccos(np.clip(r[:, 1], -1, 1)))                 # 0 = up
    ph = np.degrees(np.arctan2(r[:, 0], r[:, 2])) % 360
    return np.minimum(th.astype(int), 179), np.minimum(ph.astype(int), 359)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--png-root", default="data/gloss_motion_png")
    ap.add_argument("--tau", nargs="*", type=float, default=[0.5, 0.2, 0.05])
    ap.add_argument("--out", required=True, help="folder for the rendered test views")
    ap.add_argument("--thr", type=float, default=0.08)
    a = ap.parse_args()
    m = PlyData.read(str(ROOT / a.mesh))["vertex"]
    V = np.stack([m["x"], m["y"], m["z"]], 1).astype(np.float64)
    N = np.stack([m["nx"], m["ny"], m["nz"]], 1).astype(np.float64)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    d = ROOT / a.png_root / a.name

    def load(split):
        """per frame: vertex ids seen, their pixels, world normal, reflected direction, n.v, linear value; and images"""
        meta = json.loads((d / f"transforms_{split}.json").read_text())
        out = []
        for f in meta["frames"]:
            img = np.asarray(imageio.imread(d / (f["file_path"] + ".png")), np.float64) / 255.0
            H, W = img.shape[:2]
            lum, alpha = lin(img[..., :3]).mean(-1), img[..., 3]
            c2w = np.asarray(f["transform_matrix"], np.float64)
            R = rot_y(float(f["rotation_deg"]))
            Xw, Nw = V @ R.T, N @ R.T
            Xc = (Xw - c2w[:3, 3]) @ c2w[:3, :3]
            focal = 0.5 * W / np.tan(0.5 * meta["camera_angle_x"])
            z = -Xc[:, 2]
            iu = np.round(0.5 * W + focal * Xc[:, 0] / z - 0.5).astype(int)
            iv = np.round(0.5 * H - focal * Xc[:, 1] / z - 0.5).astype(int)
            ok = (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H)
            view = c2w[:3, 3] - Xw
            view /= np.linalg.norm(view, axis=1, keepdims=True)
            nv = (view * Nw).sum(-1)
            zbuf = np.full((H, W), np.inf)
            np.minimum.at(zbuf, (iv[ok], iu[ok]), z[ok])
            vis = ok & (nv > 0)
            vis[ok] &= (z[ok] < zbuf[iv[ok], iu[ok]] + 0.004) & (alpha[iv[ok], iu[ok]] > 0.99)
            idx = np.nonzero(vis)[0]
            refl = 2 * nv[idx, None] * Nw[idx] - view[idx]
            disp = img[..., :3].mean(-1) * alpha
            hl = (excess(disp, alpha) > a.thr) & (alpha > 0.99)
            out.append(dict(idx=idx, uv=np.stack([iu[idx], iv[idx]], 1), n=Nw[idx].astype(np.float32),
                            r=refl.astype(np.float32), nv=nv[idx], y=lum[iv[idx], iu[idx]], disp=disp, alpha=alpha,
                            hl=hl[iv[idx], iu[idx]]))
        return out

    train, test = load("train"), load("test")
    H, W = test[0]["alpha"].shape
    cat = lambda fr, k: np.concatenate([f[k] for f in fr])
    idx, n, r, nv, y, hl = (cat(train, k) for k in ("idx", "n", "r", "nv", "y", "hl"))
    B = sh9(n.astype(np.float64))
    F = 0.04 + 0.96 * (1 - nv) ** 5
    bt, bp = env_bins(r)
    nvert = len(V)
    cnt = np.bincount(idx, minlength=nvert)
    print(f"{a.name}: {len(y)} samples of {int((cnt >= 5).sum())} surface points in {len(train)} training views; "
          f"{hl.mean() * 100:.1f}% of them in local highlights (excess over the surround > {a.thr:g})")

    jj, ii = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    pix = np.stack([ii.ravel(), jj.ravel()], 1).astype(np.float64)

    def image(fr, val):
        acc, c = np.zeros((H, W)), np.zeros((H, W))
        np.add.at(acc, (fr["uv"][:, 1], fr["uv"][:, 0]), val)
        np.add.at(c, (fr["uv"][:, 1], fr["uv"][:, 0]), 1)
        M = np.where(c > 0, acc / np.maximum(c, 1), 0.0)
        empty = (c == 0) & (fr["alpha"] > 0.5)
        if empty.any():
            dist, nb = cKDTree(fr["uv"].astype(np.float64)).query(pix[empty.ravel()])
            M[empty] = np.where(dist < 2.5, val[nb], 0.0)
        return M * fr["alpha"]

    # the diffuse light that an environment gives: cosine-weighted integral over the hemisphere, on a set of normals
    tc, pc = np.radians(np.arange(180) + 0.5), np.radians(np.arange(360) + 0.5)
    dirs = np.stack([np.sin(tc)[:, None] * np.sin(pc)[None], np.cos(tc)[:, None] * np.ones((1, 360)),
                     np.sin(tc)[:, None] * np.cos(pc)[None]], -1).reshape(-1, 3)
    dom = (np.sin(tc)[:, None] * np.ones((1, 360))).ravel() * np.radians(1) ** 2
    rng = np.random.default_rng(0)
    probe = n[rng.choice(len(n), 3000, replace=False)].astype(np.float64)

    out_root = Path(a.out)
    rows = []
    for tau in a.tau:
        # ---- a(p) * D(n): alternating expectile fit
        coef = np.zeros(9)
        coef[0] = 1.0
        w = np.full(len(y), 0.5)
        for _ in range(25):
            D = np.maximum(B @ coef, 1e-3)
            av = np.bincount(idx, w * y * D, nvert) / np.maximum(np.bincount(idx, w * D * D, nvert), 1e-12)
            X = B * av[idx, None]
            coef = np.linalg.solve((X * w[:, None]).T @ X + 1e-9 * np.eye(9), (X * w[:, None]).T @ y)
            s = np.maximum(B @ coef, 1e-3).mean()
            coef /= s                                           # D has mean 1 over the samples; the scale goes into a
            res = y - av[idx] * np.maximum(B @ coef, 1e-3) * s
            w = np.where(res > 0, tau, 1 - tau)
        D = np.maximum(B @ coef, 1e-3)
        av = np.bincount(idx, w * y * D, nvert) / np.maximum(np.bincount(idx, w * D * D, nvert), 1e-12)
        base = av[idx] * D
        res = y - base
        # ---- E(r) from what is left
        num = np.zeros((180, 360))
        den = np.zeros((180, 360))
        np.add.at(num, (bt, bp), F * res)
        np.add.at(den, (bt, bp), F * F)
        k = lambda x: gaussian_filter(x, 0.7, mode=("nearest", "wrap"))
        E = k(num) / np.maximum(k(den), 1e-9)
        E[k(den) < 1e-6] = 0.0
        covered = (den > 0)
        refl = F * E[bt, bp]
        # ---- training samples: where the highlights went
        ex = y[hl].mean() - y[~hl].mean()
        row = dict(tau=tau, base_share=(base[hl].mean() - base[~hl].mean()) / ex,
                   refl_share=(refl[hl].mean() - refl[~hl].mean()) / ex,
                   body_left=np.abs(res[~hl]).mean() / y[~hl].mean(), body_bias=res[~hl].mean() / y[~hl].mean(),
                   body_after=np.abs(res - refl)[~hl].mean() / y[~hl].mean())
        # ---- the same light? diffuse light from E against D, on normals seen
        irr = (np.maximum(probe @ dirs.T, 0) * (E.ravel() * dom)[None]).sum(1)
        Dp = np.maximum(sh9(probe) @ coef, 1e-3)
        # the same with one colour for the whole object: a(p) free leaves D open along the axis of the turn (a point's
        # normal keeps its height, so any factor g(n_y) can move between a and D); a uniform a pins D
        cu, wu = np.linalg.lstsq(B, y, rcond=None)[0], np.full(len(y), 0.5)
        for _ in range(15):
            cu = np.linalg.solve((B * wu[:, None]).T @ B, (B * wu[:, None]).T @ y)
            wu = np.where(y - B @ cu > 0, tau, 1 - tau)
        row["light_corr_uniform"] = np.corrcoef(irr, sh9(probe) @ cu)[0, 1]
        up = dirs[:, 1] > 0
        cv = covered.ravel()
        row.update(light_corr=np.corrcoef(irr, Dp)[0, 1], covered=(dom[cv].sum() / dom.sum()),
                   up_over_down=(E.ravel()[up & cv] * dom[up & cv]).sum() / dom[up & cv].sum()
                   / max((E.ravel()[~up & cv] * dom[~up & cv]).sum() / max(dom[~up & cv].sum(), 1e-9), 1e-9))
        # ---- test view
        tag = f"tau{tau:g}"
        (out_root / tag).mkdir(parents=True, exist_ok=True)
        (out_root / (tag + "_base")).mkdir(parents=True, exist_ok=True)
        seen = np.bincount(idx, minlength=nvert) >= 5
        t_ex, p_ex, b_ex, ch, r_in = [], [], [], [], []
        for i, fr in enumerate(test):
            ok = seen[fr["idx"]]
            Dt = np.maximum(sh9(fr["n"].astype(np.float64)) @ coef, 1e-3)
            tb, tp = env_bins(fr["r"])
            b = np.where(ok, av[fr["idx"]] * Dt, np.nan)
            rf = (0.04 + 0.96 * (1 - fr["nv"]) ** 5) * E[tb, tp]
            sub = dict(uv=fr["uv"][ok], alpha=fr["alpha"])
            img_b, img_r = image(sub, b[ok]), image(sub, rf[ok])
            full, only = srgb(img_b + img_r) * (fr["alpha"] > 0), srgb(img_b) * (fr["alpha"] > 0)
            imageio.imwrite(out_root / tag / f"{i:05d}.png", (np.stack([full] * 3, -1) * 255 + 0.5).astype(np.uint8))
            imageio.imwrite(out_root / (tag + "_base") / f"{i:05d}.png", (np.stack([only] * 3, -1) * 255 + 0.5).astype(np.uint8))
            al = fr["alpha"]
            sel = (excess(fr["disp"], al) > a.thr) & (al > 0.99)
            t_ex.append(excess(fr["disp"], al)[sel]), p_ex.append(excess(full, al)[sel]), b_ex.append(excess(only, al)[sel])
            obj = al > 0.99
            ch.append(np.abs(fr["disp"] - full)[obj].mean() / fr["disp"][obj].mean())
            r_in.append(img_r[sel].mean() / max((img_b + img_r)[sel].mean(), 1e-9))
        te = np.concatenate(t_ex).mean()
        row.update(test_hl=np.concatenate(p_ex).mean() / te, test_hl_base=np.concatenate(b_ex).mean() / te,
                   test_change=float(np.mean(ch)), test_refl_in_hl=float(np.mean(r_in)))
        rows.append(row)

    print("training views: share of the highlights' excess (linear, over the rest of the object) that the fit puts into")
    print(f"  {'tau':>5} {'a*D':>6} {'F*E':>6} | rest of the object: {'|left by a*D|':>14} {'bias':>7} {'|left after E|':>15}"
          f" | D against the diffuse light of E: {'corr':>5} {'uniform a':>10} {'sky covered':>12} {'up / down':>10}")
    for r_ in rows:
        print(f"  {r_['tau']:5g} {r_['base_share']:6.2f} {r_['refl_share']:6.2f} | {'':20s}{r_['body_left']:14.3f} "
              f"{r_['body_bias']:7.3f} {r_['body_after']:15.3f} | {'':35s}{r_['light_corr']:5.2f} {r_['light_corr_uniform']:10.2f} {r_['covered']:12.2f} "
              f"{r_['up_over_down']:10.2f}")
    print("test view (fixed camera, other times), display values:")
    print(f"  {'tau':>5} {'local highlights, a*D + F*E':>28} {'a*D alone':>10} {'reflection part inside them':>28} {'change':>8}")
    for r_ in rows:
        print(f"  {r_['tau']:5g} {r_['test_hl']:28.2f} {r_['test_hl_base']:10.2f} {r_['test_refl_in_hl']:28.2f} {r_['test_change']:8.3f}")
    (out_root / "summary.json").write_text(json.dumps(rows, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
