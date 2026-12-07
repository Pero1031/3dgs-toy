# -*- coding: utf-8 -*-
"""
Highlights as critical points: persistence instead of a threshold, and the sign of the curvature they sit on. CPU.

1. Persistence. A highlight is a local maximum of the image. Lowering a level from the top, every maximum starts a
   component that dies where it merges into a brighter one; its persistence is peak minus merging level. This gives
   each highlight a height without a surround filter, and the diagram of (peak, merging level) does not contain the
   position. Printed per image set, as shares of the truth's:
       count          maxima with persistence above --thr
       total          summed persistence of those above --floor
       distance       1-Wasserstein distance between the diagram and the truth's (maxima above --floor; a point may be
                      matched to the diagonal at half its persistence), divided by the truth's distance to an empty
                      diagram: 0 = the same heights, 1 = as far as an image without highlights
2. Curvature (--mesh, smooth shapes only). A mirror-like highlight is a point whose normal is the half vector h of a
   lamp and the view: a preimage of h under the Gauss map. Camera and lamps are fixed here, so the set of h is fixed
   and the turning object moves its Gauss map under it. The number of preimages counted with the sign of the Gaussian
   curvature K is the degree of the Gauss map (1 for a shape like a sphere) and cannot change; highlights are born and
   die in pairs, one on K > 0 and one on K < 0, on the parabolic curves (K = 0) or at the outline (Koenderink & van
   Doorn 1980). Printed: highlights on K > 0 and K < 0 per frame, their sum and difference over the sweep, and the
   distance to the nearest parabolic curve of the highlights that appear or disappear against those that stay.

    python experiments/gloss_motion/highlight_topology.py blob1__coat_r0.05__sweep60 --mesh data/gloss_percept/mesh/blob1.ply \
        "label=<dir of 00000.png ...>" ...
"""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from plyfile import PlyData
from scipy.ndimage import binary_erosion
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def rot_y(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def maxima(img, mask):
    """0-dimensional persistence of the superlevel sets of img on mask (8-neighbours).
    Returns rows (peak value, merging level, row, column), the highest maximum merging at the lowest value on the mask"""
    H, W = img.shape
    idx = np.flatnonzero(mask.ravel())
    order = idx[np.argsort(-img.ravel()[idx], kind="stable")]
    val = img.ravel()
    parent = np.full(H * W, -1, np.int64)
    top = np.zeros(H * W, np.int64)                    # per root: the pixel of its maximum
    out = []

    def find(i):
        r = i
        while parent[r] != r:
            r = parent[r]
        while parent[i] != r:
            parent[i], i = r, parent[i]
        return r

    for p in order:
        parent[p], top[p] = p, p
        y, x = divmod(int(p), W)
        for dy, dx in NB:
            yy, xx = y + dy, x + dx
            if 0 <= yy < H and 0 <= xx < W and parent[yy * W + xx] >= 0:
                a, b = find(p), find(yy * W + xx)
                if a == b:
                    continue
                if val[top[a]] < val[top[b]]:
                    a, b = b, a                        # a keeps the higher maximum; b dies here
                if val[top[b]] > val[p]:
                    out.append((val[top[b]], val[p], top[b] // W, top[b] % W))
                parent[b] = a
    r = find(int(order[0]))
    out.append((val[top[r]], val[order[-1]], top[r] // W, top[r] % W))
    return np.array(out, np.float64).reshape(-1, 4)


def wasserstein(A, B):
    """1-Wasserstein distance of two diagrams (rows: peak, merging level), L-infinity ground distance"""
    n, m = len(A), len(B)
    if n + m == 0:
        return 0.0
    C = np.zeros((n + m, n + m))
    if n and m:
        C[:n, :m] = np.abs(A[:, None, :2] - B[None, :, :2]).max(-1)
    if n:
        C[:n, m:] = ((A[:, 0] - A[:, 1]) / 2)[:, None]
    if m:
        C[n:, :m] = ((B[:, 0] - B[:, 1]) / 2)[None, :]
    r, c = linear_sum_assignment(C)
    return float(C[r, c].sum())


def gauss_curvature(V, F, smooth=10):
    """angle defect per vertex area, smoothed over the one-ring `smooth` times"""
    K = np.full(len(V), 2 * np.pi)
    area = np.zeros(len(V))
    for i in range(3):
        a, b, c = V[F[:, i]], V[F[:, (i + 1) % 3]], V[F[:, (i + 2) % 3]]
        u, w = b - a, c - a
        ang = np.arccos(np.clip((u * w).sum(-1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1) + 1e-30), -1, 1))
        np.subtract.at(K, F[:, i], ang)
        np.add.at(area, F[:, i], 0.5 * np.linalg.norm(np.cross(u, w), axis=1) / 3)
    K /= np.maximum(area, 1e-30)
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    E = np.concatenate([E, E[:, ::-1]])
    deg = np.bincount(E[:, 0], minlength=len(V))
    for _ in range(smooth):
        K = 0.5 * K + 0.5 * np.bincount(E[:, 0], K[E[:, 1]], len(V)) / np.maximum(deg, 1)
    return K, E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("renders", nargs="*")
    ap.add_argument("--mesh")
    ap.add_argument("--png-root", default="data/gloss_motion_png")
    ap.add_argument("--thr", type=float, default=0.08, help="persistence that counts as a highlight")
    ap.add_argument("--floor", type=float, default=0.02, help="persistence below this is left out (noise)")
    ap.add_argument("--match", type=float, default=8.0, help="a highlight stays if one of its kind is within this many pixels in the next frame")
    ap.add_argument("--json")
    a = ap.parse_args()
    d = ROOT / a.png_root / a.name
    meta = json.loads((d / "transforms_test.json").read_text())
    frames = meta["frames"]
    load = lambda p: np.asarray(imageio.imread(p), np.float64) / 255.0
    T, A = [], []
    for f in frames:
        x = load(d / (f["file_path"] + ".png"))
        A.append(x[..., 3]), T.append(x[..., :3].mean(-1) * x[..., 3])
    obj = [al > 0.99 for al in A]
    H, W = T[0].shape
    sets = [("truth", T)]
    if (d / "test_seed2").exists():
        sets.append(("truth, other noise seed", [(lambda x: x[..., :3].mean(-1) * x[..., 3])(
            load(d / "test_seed2" / (Path(f["file_path"]).name + ".png"))) for f in frames]))
    for s in a.renders:
        lab, path = s.split("=", 1)
        sets.append((lab, [load(Path(path) / f"{i:05d}.png")[..., :3].mean(-1) for i in range(len(frames))]))

    # ------------------------------------------------------------------ 1. persistence
    diag = {lab: [maxima(im, o) for im, o in zip(imgs, obj)] for lab, imgs in sets}
    pers = lambda D: D[:, 0] - D[:, 1]
    keep = lambda D: D[pers(D) > a.floor]
    ref = diag["truth"]
    ref_n = np.mean([(pers(D) > a.thr).sum() for D in ref])
    ref_t = np.mean([pers(keep(D)).sum() for D in ref])
    ref_w = np.mean([wasserstein(keep(D), np.zeros((0, 4))) for D in ref])
    print(f"{a.name}: {len(frames)} test views; the truth has {ref_n:.1f} maxima with persistence > {a.thr:g} per view, "
          f"total persistence {ref_t:.2f}")
    print(f"{'':30s} {'count':>6} {'total':>6} {'distance':>9}")
    rows = {}
    for lab, _ in sets:
        D = diag[lab]
        n = np.mean([(pers(x) > a.thr).sum() for x in D]) / ref_n
        t = np.mean([pers(keep(x)).sum() for x in D]) / ref_t
        w = np.mean([wasserstein(keep(x), keep(y)) for x, y in zip(D, ref)]) / ref_w
        rows[lab] = dict(count=n, total=t, distance=w)
        print(f"{lab:30s} {n:6.2f} {t:6.2f} {w:9.2f}")

    # ------------------------------------------------------------------ 2. the sign of the curvature
    if a.mesh:
        ply = PlyData.read(str(ROOT / a.mesh))
        m = ply["vertex"]
        V = np.stack([m["x"], m["y"], m["z"]], 1).astype(np.float64)
        N = np.stack([m["nx"], m["ny"], m["nz"]], 1).astype(np.float64)
        F = np.stack(ply["face"].data["vertex_indices"]).astype(np.int64)
        K, E = gauss_curvature(V, F)
        par = np.zeros(len(V), bool)
        par[E[np.sign(K[E[:, 0]]) != np.sign(K[E[:, 1]]), 0]] = True
        dpar = cKDTree(V[par]).query(V)[0]
        print(f"\nmesh: K > 0 on {100 * (K > 0).mean():.0f}% of the vertices; distance to the nearest parabolic curve, "
              f"median {1e3 * np.median(dpar):.1f} mm")
        vis = []
        for f, al in zip(frames, A):
            c2w = np.asarray(f["transform_matrix"], np.float64)
            R = rot_y(float(f["rotation_deg"]))
            Xw, Nw = V @ R.T, N @ R.T
            Xc = (Xw - c2w[:3, 3]) @ c2w[:3, :3]
            focal = 0.5 * W / np.tan(0.5 * meta["camera_angle_x"])
            z = -Xc[:, 2]
            px = np.stack([0.5 * W + focal * Xc[:, 0] / z - 0.5, 0.5 * H - focal * Xc[:, 1] / z - 0.5], 1)
            front = ((c2w[:3, 3] - Xw) * Nw).sum(-1) > 0
            ids = np.flatnonzero(front)
            vis.append((ids, cKDTree(px[ids])))
        inner = [binary_erosion(o, iterations=5) for o in obj]
        px_mm = 1e3 * np.linalg.norm(np.asarray(frames[0]["transform_matrix"])[:3, 3]) / focal
        print(f"highlights (persistence > {a.thr:g}, more than 5 px inside the outline) by the sign of K where they sit; "
              f"mean over the views, and standard deviation over the sweep in brackets")
        print(f"{'':30s} {'K > 0':>12} {'K < 0':>12} {'sum':>12} {'difference':>12} | appear or disappear between views: "
              f"{'share':>6} {'mm to K = 0':>12}   stay: {'mm to K = 0':>12}")
        for lab, _ in sets:
            per = []
            for k, D in enumerate(diag[lab]):
                D = D[pers(D) > a.thr]
                D = D[inner[k][D[:, 2].astype(int), D[:, 3].astype(int)]]
                ids, tree = vis[k]
                v = ids[tree.query(D[:, [3, 2]])[1]] if len(D) else np.zeros(0, int)
                per.append((D[:, [3, 2]], K[v] > 0, dpar[v]))
            ne = np.array([p[1].sum() for p in per])
            nh = np.array([(~p[1]).sum() for p in per])
            moved, stayed = [], []
            for k in range(len(per)):
                xy, el, dp = per[k]
                gone = np.zeros(len(xy), bool)
                for other in (k - 1, k + 1):
                    if not 0 <= other < len(per):
                        continue
                    xo, eo, _ = per[other]
                    for kind in (True, False):
                        mine, theirs = np.flatnonzero(el == kind), xo[eo == kind]
                        if len(mine):
                            far = np.ones(len(mine), bool) if len(theirs) == 0 else cKDTree(theirs).query(xy[mine])[0] > a.match
                            gone[mine[far]] = True
                moved.append(dp[gone]), stayed.append(dp[~gone])
            moved, stayed = np.concatenate(moved), np.concatenate(stayed)
            share = len(moved) / max(len(moved) + len(stayed), 1)
            med = lambda x: 1e3 * np.median(x) if len(x) else float("nan")
            rng = np.random.default_rng(0)
            boot = [med(rng.choice(moved, len(moved))) for _ in range(1000)] if len(moved) else [float("nan")] * 2
            lo, hi = np.percentile(boot, [5, 95])
            rows[lab].update(elliptic=ne.mean(), hyperbolic=nh.mean(), sum_sd=(ne + nh).std(), diff_sd=(ne - nh).std(),
                             diff_mean=(ne - nh).mean(), event_share=share, event_mm=med(moved), stay_mm=med(stayed), event_n=len(moved), event_lo=lo, event_hi=hi,
                             corr=float(np.corrcoef(ne, nh)[0, 1]) if ne.std() > 0 and nh.std() > 0 else float("nan"))
            print(f"{lab:30s} {ne.mean():5.1f} ({ne.std():4.1f}) {nh.mean():5.1f} ({nh.std():4.1f}) "
                  f"{(ne + nh).mean():5.1f} ({(ne + nh).std():4.1f}) {(ne - nh).mean():5.1f} ({(ne - nh).std():4.1f}) | "
                  f"{'':36s}{share:6.2f} {med(moved):12.1f}   {'':6s}{med(stayed):12.1f}   "
                  f"[{lo:.1f}-{hi:.1f}, n = {len(moved)}]  corr(K>0, K<0) {rows[lab]['corr']:5.2f}")
        print(f"(one pixel is {px_mm:.2f} mm on the object)")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
