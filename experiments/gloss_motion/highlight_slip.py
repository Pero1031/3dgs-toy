# -*- coding: utf-8 -*-
"""
Do the highlights of an image sequence travel like reflections or like paint? CPU, test frames (fixed camera over time).

A mirror-like highlight of a distant lamp sits where the surface normal is the half vector of lamp and view. When the
object turns, a point of the surface keeps its place on the object, but the highlight moves to the point whose normal
has become that half vector. Where it goes follows from the mesh and the rotation alone:

    lamp            for a highlight at vertex i in frame k: l = the view direction mirrored at the vertex's normal
    specular        the vertex j near i (--radius) whose normal, turned to frame k + gap, is closest to the half vector
                    of l and its own view direction; no prediction if the best is off by more than --tol degrees
    material        vertex i itself, turned to frame k + gap (what paint does)
    static          the same pixel as in frame k

    f               the specular step in the image, projected on the material step, as a share of it: 1 = the highlight
                    travels with the surface, 0 = it stays in the image, < 0 = it runs against the turn.
                    To first order f = 1 - sin(phi) / (kappa d): kappa the normal curvature along the turn, d the
                    distance from the axis, phi the angle between normal and axis.

For each image set, its own local highlights of frame k (excess over the surround, a Gaussian of sigma 3 px, above
--thr; one vertex per pixel) are followed to frame k + gap along the three correspondences, and the excess found there
(maximum of 3 x 3 pixels, in both frames) is given as a share of the excess in frame k. Only samples whose specular and material
targets are more than --sep pixels apart are counted. Reflections give a high specular and a low material share, paint
the reverse. "kept, all" is the material share over all highlights seen in both frames, whatever the prediction: how
much of a highlight is still on its surface point after the turn (1 for paint).

    python experiments/gloss_motion/highlight_slip.py blob1__coat_r0.05__sweep60 --mesh data/gloss_percept/mesh/blob1.ply \
        [--gap 2] [--models "label=<dir of 00000.png ...>" ...] [--out experiments/gloss_motion/results/slip_blob1]
"""

import argparse
import json
import warnings
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from plyfile import PlyData
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]


def rot_y(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def excess(img, alpha):
    """value minus its surround inside the object"""
    return img - gaussian_filter(img * alpha, 3.0) / np.maximum(gaussian_filter(alpha, 3.0), 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--amplitude", type=float, default=60.0)
    ap.add_argument("--png-root", default="data/gloss_motion_png")
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--gap", type=int, default=2, help="frames between the two images")
    ap.add_argument("--thr", type=float, default=0.08, help="excess over the surround that counts as a highlight")
    ap.add_argument("--radius", type=float, default=0.02, help="search radius for the specular target, metres per frame of gap")
    ap.add_argument("--neighbours", type=int, default=1500)
    ap.add_argument("--tol", type=float, default=1.5, help="largest angle between normal and half vector, degrees")
    ap.add_argument("--sep", type=float, default=2.5, help="least distance of specular and material target, pixels")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    m = PlyData.read(str(ROOT / a.mesh))["vertex"]
    V = np.stack([m["x"], m["y"], m["z"]], 1).astype(np.float64)
    N = unit(np.stack([m["nx"], m["ny"], m["nz"]], 1).astype(np.float64))
    tree = cKDTree(V)
    d = ROOT / a.png_root / a.name
    meta = json.loads((d / "transforms_test.json").read_text())
    frames = meta["frames"]
    n = len(frames)

    # ---- truth, and the surface points seen in each frame
    T, A, UV, VIS, ANG, CAM = [], [], [], [], [], []
    S = np.full((len(V), n), np.nan)
    for k, f in enumerate(frames):
        img = np.asarray(imageio.imread(d / (f["file_path"] + ".png")), np.float64) / 255.0
        H, W = img.shape[:2]
        lum, alpha = img[..., :3].mean(-1), img[..., 3]
        c2w = np.asarray(f["transform_matrix"], np.float64)
        ang = a.amplitude * (float(f["time"]) - 0.5)
        R = rot_y(ang)
        Xw, Nw = V @ R.T, N @ R.T
        Xc = (Xw - c2w[:3, 3]) @ c2w[:3, :3]
        focal = 0.5 * W / np.tan(0.5 * meta["camera_angle_x"])
        z = -Xc[:, 2]
        u = 0.5 * W + focal * Xc[:, 0] / z - 0.5
        v = 0.5 * H - focal * Xc[:, 1] / z - 0.5
        iu, iv = np.round(u).astype(int), np.round(v).astype(int)
        ok = (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H)
        front = ((Xw - c2w[:3, 3]) * Nw).sum(-1) < 0
        zbuf = np.full((H, W), np.inf)
        np.minimum.at(zbuf, (iv[ok], iu[ok]), z[ok])
        vis = ok & front
        vis[ok] &= (z[ok] < zbuf[iv[ok], iu[ok]] + 0.004) & (alpha[iv[ok], iu[ok]] > 0.99)
        S[vis, k] = lum[iv[vis], iu[vis]]
        T.append(lum * alpha), A.append(alpha), UV.append(np.stack([u, v], 1)), VIS.append(vis)
        ANG.append(ang), CAM.append(c2w)
    H, W = T[0].shape
    focal = 0.5 * W / np.tan(0.5 * meta["camera_angle_x"])

    def project(X, c2w):
        Xc = (X - c2w[:3, 3]) @ c2w[:3, :3]
        z = -Xc[:, 2]
        return np.stack([0.5 * W + focal * Xc[:, 0] / z - 0.5, 0.5 * H - focal * Xc[:, 1] / z - 0.5], 1)

    # ---- the painted picture: every surface point at its mean over the sweep (as in metric_table.py)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mean = np.nanmean(S, axis=1)
    painted = []
    jj, ii = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    pix = np.stack([ii.ravel(), jj.ravel()], 1).astype(np.float64)
    for k in range(n):
        idx = np.nonzero(VIS[k])[0]
        uv = np.round(UV[k][idx]).astype(int)
        dv = S[idx, k] - mean[idx]
        acc, cnt = np.zeros((H, W)), np.zeros((H, W))
        np.add.at(acc, (uv[:, 1], uv[:, 0]), dv)
        np.add.at(cnt, (uv[:, 1], uv[:, 0]), 1)
        M = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0.0)
        empty = (cnt == 0) & (A[k] > 0.5)
        if empty.any():
            dist, nb = cKDTree(uv.astype(np.float64)).query(pix[empty.ravel()])
            M[empty] = np.where(dist < 2.0, dv[nb], 0.0)
        painted.append(T[k] - M * A[k])

    sets = {"truth": T}
    s2 = d / "test_seed2"
    if s2.exists():
        sets["truth, other noise seed"] = [(lambda x: x[..., :3].mean(-1) * x[..., 3])(
            np.asarray(imageio.imread(s2 / (Path(f["file_path"]).name + ".png")), np.float64) / 255.0) for f in frames]
    sets["painted (truth's mean per surface point)"] = painted
    for spec in a.models:
        label, path = spec.split("=", 1)
        sets[label] = [(np.asarray(imageio.imread(Path(path) / f"{i:05d}.png"), np.float64) / 255.0)[..., :3].mean(-1)
                       for i in range(n)]

    Vp = np.concatenate([V, np.full((1, 3), 1e6)])          # dummy row for missing neighbours
    Np = np.concatenate([N, np.array([[0.0, 1.0, 0.0]])])
    radius = a.radius * a.gap
    cos_tol = np.cos(np.radians(a.tol))

    def follow(k, sel):
        """targets in frame k + gap of the highlights at vertices sel of frame k: material, specular, static (pixels),
        and which samples have a specular target that is seen"""
        k1 = k + a.gap
        R0, R1 = rot_y(ANG[k]), rot_y(ANG[k1])
        c0, c1 = CAM[k][:3, 3], CAM[k1][:3, 3]
        x0, n0 = V[sel] @ R0.T, N[sel] @ R0.T
        v0 = unit(c0 - x0)
        lamp = 2 * (n0 * v0).sum(-1, keepdims=True) * n0 - v0
        _, nb = tree.query(V[sel], k=a.neighbours, distance_upper_bound=radius)
        best = np.full(len(sel), -1)
        for s in range(0, len(sel), 256):                   # in chunks: neighbours x 3 doubles per sample
            j = nb[s:s + 256]
            xj, nj = Vp[j] @ R1.T, Np[j] @ R1.T
            hj = unit(lamp[s:s + 256, None, :] + unit(c1 - xj))
            cosang = (nj * hj).sum(-1)
            cosang[j == len(V)] = -1
            b = cosang.argmax(1)
            good = cosang[np.arange(len(b)), b] >= cos_tol
            best[s:s + 256] = np.where(good, j[np.arange(len(b)), b], -1)
        p_mat = project(V[sel] @ R1.T, CAM[k1])
        found = best >= 0
        p_spec = np.full_like(p_mat, np.nan)
        p_spec[found] = project(V[best[found]] @ R1.T, CAM[k1])
        seen = found.copy()
        seen[found] &= VIS[k1][best[found]]
        return p_mat, p_spec, UV[k][sel], found, seen & VIS[k1][sel], VIS[k1][sel]

    def at(img, p):
        return map_coordinates(img, [p[:, 1], p[:, 0]], order=1, mode="nearest")

    lines = [f"{a.name}: {n} test frames, {abs(a.amplitude) / n * a.gap:.1f} degrees between the frames compared "
             f"(gap {a.gap}); highlights: excess over the surround > {a.thr:g}; specular target within "
             f"{radius * 1000:.0f} mm and {a.tol:g} degrees; counted when specular and material targets are > {a.sep:g} px apart",
             f"  {'':42s} {'hl px':>6} {'no spec.':>8} {'counted':>8} {'f: 25 / 50 / 75%':>20} "
             f"{'excess':>7} {'specular':>9} {'material':>9} {'static':>7} {'index':>6} {'kept, all':>10}"]
    result = {}
    for lab, imgs in sets.items():
        E = [excess(im, al) for im, al in zip(imgs, A)]
        Emax = [maximum_filter(e, 3) for e in E]
        n_hl = n_nospec = 0
        fs, e0, es, em, e_st, a0, am = [], [], [], [], [], [], []
        for k in range(n - a.gap):
            idx = np.nonzero(VIS[k])[0]
            uv = np.round(UV[k][idx]).astype(int)
            hl = E[k][uv[:, 1], uv[:, 0]] > a.thr
            idx, uv = idx[hl], uv[hl]
            _, first = np.unique(uv[:, 1] * W + uv[:, 0], return_index=True)      # one vertex per pixel
            sel = idx[first]
            if len(sel) == 0:
                continue
            p_mat, p_spec, p0, found, ok, both = follow(k, sel)
            a0.append(at(Emax[k], p0[both]))
            am.append(at(Emax[k + a.gap], p_mat[both]))
            n_hl += len(sel)
            n_nospec += (~found).sum()
            step = p_mat - p0
            f = ((p_spec - p0) * step).sum(-1) / np.maximum((step ** 2).sum(-1), 1e-9)
            ok &= np.linalg.norm(p_spec - p_mat, axis=1) > a.sep
            ok &= (np.linalg.norm(step, axis=1) > 0.5)
            fs.append(f[ok])
            e0.append(at(Emax[k], p0[ok]))
            es.append(at(Emax[k + a.gap], p_spec[ok]))
            em.append(at(Emax[k + a.gap], p_mat[ok]))
            e_st.append(at(Emax[k + a.gap], p0[ok]))
        fs, e0, es, em, e_st, a0, am = (np.concatenate(x) if x else np.zeros(0) for x in (fs, e0, es, em, e_st, a0, am))
        kept = am.mean() / a0.mean() if len(a0) else float('nan')
        if len(e0) == 0:
            lines.append(f"  {lab:42s} {n_hl / (n - a.gap):6.0f}   (no samples)")
            continue
        q = np.percentile(fs, [25, 50, 75])
        sh = [x.mean() / e0.mean() for x in (es, em, e_st)]
        index = (sh[0] - sh[1]) / (abs(sh[0]) + abs(sh[1]) + 1e-9)
        lines.append(f"  {lab:42s} {n_hl / (n - a.gap):6.0f} {n_nospec / max(n_hl, 1):8.2f} {len(e0) / max(n_hl, 1):8.2f} "
                     f"{q[0]:6.2f} /{q[1]:6.2f} /{q[2]:6.2f} {e0.mean():7.3f} {sh[0]:9.2f} {sh[1]:9.2f} {sh[2]:7.2f} {index:6.2f} {kept:10.2f}")
        result[lab] = dict(highlight_pixels_per_frame=n_hl / (n - a.gap), no_specular_target=n_nospec / max(n_hl, 1),
                           counted=len(e0) / max(n_hl, 1), f_quartiles=q.tolist(), excess=float(e0.mean()),
                           share_specular=float(sh[0]), share_material=float(sh[1]), share_static=float(sh[2]),
                           index=float(index), kept_all=float(kept), f=fs.tolist() if lab == "truth" else None)
    print("\n".join(lines))
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        Path(str(out) + ".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        Path(str(out) + ".json").write_text(json.dumps(dict(name=a.name, gap=a.gap, sets=result)), encoding="utf-8")


if __name__ == "__main__":
    main()
