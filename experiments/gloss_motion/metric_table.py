# -*- coding: utf-8 -*-
"""
Which image metrics notice missing gloss? Controlled degradations of the truth, next to trained models. CPU.

Built from the truth's test views (one fixed camera, 30 times) and the mesh the stimulus was rendered from. The mesh's
vertices, turned with the true rotation, tie every pixel to a surface point, so each frame can be rebuilt from values
attached to the surface:

    moving a       truth - (1 - a) M, where M is the part of the frame that moves over the surface: the frame minus
                   "painted", each surface point's mean over the sweep (the best picture with everything attached to
                   the surface). a = 1 is the truth itself, a = 0 the painted picture: highlights do not slide at all.
                   Each surface point takes the value of the pixel it falls in, and a pixel the mean of its points
    peaks b        truth - (1 - b) max(truth - surround, 0), surround = Gaussian of sigma 3 px: local highlights dimmed
                   to b of their excess, nothing moved or blurred (a still-image loss of gloss)
    blur s         the truth blurred (sigma in pixels)
    other seed     the truth rendered with another noise seed
    models         renders given as label=dir (00000.png ... in the order of the test views)

Metrics against the truth, mean over the test frames, object on black:
    LPIPS (VGG)    the perceptual metric of the 3DGS papers (deep features), lower is better
    JOD            vdp_loss.py (contrast sensitivity and masking, still image), 10 = no visible difference
    PSNR           on the object's pixels; listed because the field reports it, not because it suits the question
    local hl       excess over the surround at the truth's local highlights, share of the truth's (local_highlights.py)
    peak           99.9th percentile of the linear luminance on the object, share of the truth's

    python experiments/gloss_motion/metric_table.py blob1__coat_r0.05__sweep60 --mesh data/gloss_percept/mesh/blob1.ply \
        --models "4DGS-DR=D:/3dgsdr_work/output/gm_blob1_r0.05_dr/test/ours_61000/renders/rgb" --out experiments/gloss_motion/results/metrics_blob1

Needs torch, scipy, plyfile and the LPIPS of the 3DGS-DR copy (--code): run with the environment of the official code.
Writes <out>.json, <out>_frames.png (truth and a few variants) and the variants as PNG under
data/gloss_motion_variants/<name>/.
"""

import argparse
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from plyfile import PlyData
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from vdp_loss import VDPLoss  # noqa: E402


def rot_y(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def lin(d):
    return np.where(d <= 0.04045, d / 12.92, ((d + 0.055) / 1.055) ** 2.4)


def subdivide(V, N, F):
    """each triangle into four (midpoints of the edges; the surface itself does not change)"""
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    uniq, inv = np.unique(e, axis=0, return_inverse=True)
    mid = len(V) + inv.reshape(3, -1).T                       # per face: midpoints of edges 01, 12, 20
    Vn = np.concatenate([V, 0.5 * (V[uniq[:, 0]] + V[uniq[:, 1]])])
    Nn = np.concatenate([N, N[uniq[:, 0]] + N[uniq[:, 1]]])
    Nn /= np.linalg.norm(Nn, axis=1, keepdims=True)
    a, b, c = F.T
    ab, bc, ca = mid.T
    return Vn, Nn, np.concatenate([np.stack(t, 1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--amplitude", type=float, default=60.0)
    ap.add_argument("--subdivide", type=int, default=0, help="times the mesh is subdivided (for coarse meshes)")
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--png-root", default="data/gloss_motion_png")
    ap.add_argument("--code", default=r"D:\3dgsdr_work\3DGS-DR-deform")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", nargs="*", type=int, default=[0, 10, 18, 29])
    a = ap.parse_args()

    ply = PlyData.read(str(ROOT / a.mesh))
    m = ply["vertex"]
    V = np.stack([m["x"], m["y"], m["z"]], 1).astype(np.float64)
    N = np.stack([m["nx"], m["ny"], m["nz"]], 1).astype(np.float64)
    F = np.stack(ply["face"]["vertex_indices"]).astype(np.int64)
    for _ in range(a.subdivide):
        V, N, F = subdivide(V, N, F)
    d = ROOT / a.png_root / a.name
    meta = json.loads((d / "transforms_test.json").read_text())
    frames = meta["frames"]
    n = len(frames)

    # ---- truth, and the surface points seen in each frame
    T, A, vis_idx, vis_uv = [], [], [], []
    S = np.full((len(V), n), np.nan)                           # truth's value at each surface point and frame
    for k, f in enumerate(frames):
        img = np.asarray(imageio.imread(d / (f["file_path"] + ".png")), np.float64) / 255.0
        H, W = img.shape[:2]
        lum, alpha = img[..., :3].mean(-1), img[..., 3]
        T.append(lum * alpha)
        A.append(alpha)
        c2w = np.asarray(f["transform_matrix"], np.float64)
        R = rot_y(a.amplitude * (float(f["time"]) - 0.5))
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
        vis = ok & front      # nearest in its own pixel (no neighbours: on slanted parts they are much nearer)
        vis[ok] &= (z[ok] < zbuf[iv[ok], iu[ok]] + 0.004) & (alpha[iv[ok], iu[ok]] > 0.5)
        idx = np.nonzero(vis)[0]
        S[idx, k] = lum[iv[idx], iu[idx]]
        vis_idx.append(idx)
        vis_uv.append(np.stack([iu[idx], iv[idx]], 1))
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            painted = np.nanmean(S, axis=1)
    H, W = T[0].shape
    jj, ii = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    pix = np.stack([ii.ravel(), jj.ravel()], 1).astype(np.float64)

    def moving_part(k):
        """M of frame k: per pixel, the mean over its surface points of (value in this frame - mean over the sweep);
        pixels without a point take the nearest point's (within 2 px), others 0"""
        idx, uv = vis_idx[k], vis_uv[k]
        dv = S[idx, k] - painted[idx]
        acc, cnt = np.zeros((H, W)), np.zeros((H, W))
        np.add.at(acc, (uv[:, 1], uv[:, 0]), dv)
        np.add.at(cnt, (uv[:, 1], uv[:, 0]), 1)
        M = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0.0)
        empty = (cnt == 0) & (A[k] > 0.5)
        if empty.any():
            dist, nb = cKDTree(uv.astype(np.float64)).query(pix[empty.ravel()])
            M[empty] = np.where(dist < 2.0, dv[nb], 0.0)
        return M * A[k], empty.sum()

    Ms, n_empty = zip(*[moving_part(k) for k in range(n)])
    rows = [("truth, other noise seed", None)]
    s2 = d / "test_seed2"
    seed2 = [np.asarray(imageio.imread(s2 / (Path(f["file_path"]).name + ".png")), np.float64) / 255.0 for f in frames] \
        if s2.exists() else None
    variants = {}
    if seed2:
        variants["truth, other noise seed"] = [x[..., :3].mean(-1) * x[..., 3] for x in seed2]
    for al in (0.75, 0.5, 0.25, 0.0):
        variants[f"moving part x {al:g}"] = [t - (1 - al) * M for t, M in zip(T, Ms)]
    for be in (0.8, 0.6, 0.4):
        vs = []
        for t, al in zip(T, A):
            sur = gaussian_filter(t, 3.0) / np.maximum(gaussian_filter(al, 3.0), 1e-6) * al
            vs.append(t - (1 - be) * np.maximum(t - sur, 0))
        variants[f"peaks x {be:g}"] = vs
    for sg in (0.5, 1.0, 2.0):
        variants[f"blur, sigma {sg:g} px"] = [gaussian_filter(t, sg) for t in T]
    for spec in a.models:
        label, path = spec.split("=", 1)
        variants[label] = [(np.asarray(imageio.imread(Path(path) / f"{i:05d}.png"), np.float64) / 255.0)[..., :3].mean(-1)
                           for i in range(n)]

    # ---- metrics
    sys.path.insert(0, a.code)
    from lpipsPyTorch import get_lpips_model
    lp = get_lpips_model(net_type="vgg")
    vdp = VDPLoss(size=W)

    def t3(x):
        return torch.from_numpy(np.clip(x, 0, 1).astype(np.float32))[None, None].repeat(1, 3, 1, 1)

    loc = []
    for t, al in zip(T, A):
        sur = gaussian_filter(t, 3.0) / np.maximum(gaussian_filter(al, 3.0), 1e-6)
        loc.append(((t - sur > 0.08) & (al > 0.99), sur))
    res = {}
    print(f"\n{a.name}: {n} test frames; {np.mean([len(i) for i in vis_idx]):.0f} surface points per frame "
          f"for {np.mean([(al > 0.5).sum() for al in A]):.0f} object pixels ({np.mean(n_empty):.0f} without a point)")
    print(f"{'':28s} {'LPIPS':>7} {'JOD':>6} {'PSNR':>6} {'local hl':>9} {'peak':>6}")
    for label, imgs in variants.items():
        l, j, p, h, pk = [], [], [], [], []
        for k in range(n):
            x, t, al = np.clip(imgs[k], 0, 1), T[k], A[k]
            obj = al > 0.99
            with torch.no_grad():
                l.append(float(lp(t3(x), t3(t))))
                j.append(10 - float(vdp(t3(x), t3(t), torch.from_numpy(al.astype(np.float32))[None, None])))
            p.append(-10 * np.log10(np.mean((x - t)[obj] ** 2) + 1e-12))
            sel, sur = loc[k]
            xs = gaussian_filter(x, 3.0) / np.maximum(gaussian_filter(al, 3.0), 1e-6)
            h.append(((x - xs)[sel].sum(), (t - sur)[sel].sum()))
            pk.append((np.percentile(lin(x[obj]), 99.9), np.percentile(lin(t[obj]), 99.9)))
        h, pk = np.asarray(h), np.asarray(pk)
        res[label] = {"lpips": float(np.mean(l)), "jod": float(np.mean(j)), "psnr": float(np.mean(p)),
                      "local_hl": float(h[:, 0].sum() / h[:, 1].sum()), "peak": float(pk[:, 0].mean() / pk[:, 1].mean())}
        r = res[label]
        print(f"{label:28s} {r['lpips']:7.4f} {r['jod']:6.2f} {r['psnr']:6.1f} {r['local_hl']:9.2f} {r['peak']:6.2f}")

    out = Path(a.out)
    out.with_suffix(".json").write_text(json.dumps({"name": a.name, "rows": res}, indent=1))
    vdir = ROOT / "data" / "gloss_motion_variants" / a.name
    for label, imgs in variants.items():
        sub = vdir / label.replace(",", "").replace(" ", "_").replace("(", "").replace(")", "")
        sub.mkdir(parents=True, exist_ok=True)
        for k, x in enumerate(imgs):
            g = np.round(np.clip(x, 0, 1) * 255).astype(np.uint8)
            imageio.imwrite(sub / f"{k:05d}.png", np.stack([g, g, g], -1))   # RGB, as the renders of the models
    show = [("truth", T)] + [(k, variants[k]) for k in ("moving part x 0", "peaks x 0.6") if k in variants] \
        + [(s.split("=", 1)[0], variants[s.split("=", 1)[0]]) for s in a.models]
    strip = np.concatenate([np.concatenate([np.clip(imgs[k], 0, 1) for k in a.frames], axis=1) for _, imgs in show], axis=0)
    imageio.imwrite(str(out) + "_frames.png", np.round(strip * 255).astype(np.uint8))
    print("rows of", str(out) + "_frames.png:", [s for s, _ in show])
    print("variants ->", vdir)


if __name__ == "__main__":
    main()
