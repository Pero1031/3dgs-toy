# -*- coding: utf-8 -*-
"""
Is the reflection limited by the resolution, or by looking the environment up at one point per pixel?
CPU; true mesh, true rotation; an extension of envelope_bound.py (same additive model, same a * D stage).

A pixel integrates the light over its footprint (the stimuli use a 1-pixel box filter). Deferred shading blends the
normals of a pixel and looks the environment up once, in the direction reflected about the mean normal. Where the
normals inside one pixel spread over more than the lamps' size, the two differ. Three ways to form the reflection of
a pixel, each used both for fitting the environment E to the 150 training views and for rendering the test view:

    point    one lookup, reflected about the pixel's mean normal            (deferred shading)
    moments  the mean reflected direction and the 2 x 2 covariance of the reflected directions inside the pixel;
             E averaged over that Gaussian                                  (LEAN / Toksvig, what a splat could carry)
    full     E averaged over the reflected directions of all surface samples inside the pixel
                                                                            (the pixel's integral; the ceiling)

    pixel = sum_s w_s [ a(x_s) D(n_s) + F_s E(r_s) ] / sum_s w_s       s: surface samples in the pixel, w = n.v

The surface samples are drawn uniformly on the mesh (--spp per pixel footprint seen head-on) with interpolated
vertex normals, as Blender's smooth shading. a and D come from the vertex fit of envelope_bound.py; E (1-degree map)
is the least-squares solution over all training pixels with a first-difference smoothness term (--smooth).

    python experiments/gloss_motion/ndf_bound.py bunny__coat_r0.05__sweep60__tex --mesh data/gloss_percept/mesh/bunny.ply
"""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import scipy.sparse as sp
from plyfile import PlyData
from scipy.ndimage import gaussian_filter
from scipy.sparse.linalg import lsqr
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
NT, NP = 180, 360
K_MOM = 16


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


def env_bin(r):
    th = np.degrees(np.arccos(np.clip(r[:, 1], -1, 1)))
    ph = np.degrees(np.arctan2(r[:, 0], r[:, 2])) % 360
    return np.minimum(th.astype(np.int64), NT - 1) * NP + np.minimum(ph.astype(np.int64), NP - 1)


def fresnel(nv):
    return 0.04 + 0.96 * (1 - np.clip(nv, 0, 1)) ** 5


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def smooth_rows(lam):
    """first differences of the map along both angles (wrapping in azimuth), scaled by sqrt(lam)"""
    j = np.arange(NT * NP)
    t, p = j // NP, j % NP
    right = t * NP + (p + 1) % NP
    down = np.minimum(t + 1, NT - 1) * NP + p
    n = NT * NP
    Dh = sp.coo_matrix((np.r_[np.ones(n), -np.ones(n)], (np.r_[j, j], np.r_[j, right])), shape=(n, n))
    keep = t < NT - 1
    jv = j[keep]
    row = np.arange(len(jv))
    Dv = sp.coo_matrix((np.r_[np.ones(len(jv)), -np.ones(len(jv))], (np.r_[row, row], np.r_[jv, down[keep]])),
                       shape=(len(jv), n))
    return (np.sqrt(lam) * sp.vstack([Dh, Dv])).tocsr()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--png-root", default="data/gloss_motion_png")
    ap.add_argument("--tau", nargs="*", type=float, default=[0.5, 0.05])
    ap.add_argument("--spp", type=float, default=16, help="surface samples per pixel footprint seen head-on")
    ap.add_argument("--smooth", nargs="*", type=float, default=[0.003, 0.03])
    ap.add_argument("--thr", type=float, default=0.08)
    ap.add_argument("--out", help="folder for the rendered test views (optional)")
    ap.add_argument("--json")
    a = ap.parse_args()
    ply = PlyData.read(str(ROOT / a.mesh))
    m = ply["vertex"]
    V = np.stack([m["x"], m["y"], m["z"]], 1).astype(np.float64)
    N = unit(np.stack([m["nx"], m["ny"], m["nz"]], 1).astype(np.float64))
    Fc = np.stack(ply["face"].data["vertex_indices"]).astype(np.int64)
    d = ROOT / a.png_root / a.name
    nvert = len(V)
    rng = np.random.default_rng(0)

    def frames(split):
        meta = json.loads((d / f"transforms_{split}.json").read_text())
        for f in meta["frames"]:
            img = np.asarray(imageio.imread(d / (f["file_path"] + ".png")), np.float64) / 255.0
            H, W = img.shape[:2]
            yield dict(lum=lin(img[..., :3]).mean(-1), alpha=img[..., 3], disp=img[..., :3].mean(-1) * img[..., 3],
                       c2w=np.asarray(f["transform_matrix"], np.float64), R=rot_y(float(f["rotation_deg"])),
                       focal=0.5 * W / np.tan(0.5 * meta["camera_angle_x"]), H=H, W=W)

    def project(fr, X, Nrm):
        """visible points of X (object frame): indices, pixel (flat), world normal, view direction, n.v"""
        H, W = fr["H"], fr["W"]
        Xw, Nw = X @ fr["R"].T, Nrm @ fr["R"].T
        Xc = (Xw - fr["c2w"][:3, 3]) @ fr["c2w"][:3, :3]
        z = -Xc[:, 2]
        iu = np.floor(0.5 * W + fr["focal"] * Xc[:, 0] / z).astype(np.int64)
        iv = np.floor(0.5 * H - fr["focal"] * Xc[:, 1] / z).astype(np.int64)
        ok = (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H)
        view = unit(fr["c2w"][:3, 3] - Xw)
        nv = (view * Nw).sum(-1)
        zbuf = np.full((H, W), np.inf)
        np.minimum.at(zbuf, (iv[ok], iu[ok]), z[ok])
        vis = ok & (nv > 0)
        vis[ok] &= (z[ok] < zbuf[iv[ok], iu[ok]] + 0.004)
        idx = np.nonzero(vis)[0]
        return idx, iv[idx] * W + iu[idx], Nw[idx], view[idx], nv[idx]

    # ---------------------------------------------------------------- a(p) * D(n): the vertex fit of envelope_bound.py
    vi, vn, vy = [], [], []
    for fr in frames("train"):
        idx, pix, Nw, view, nv = project(fr, V, N)
        k = fr["alpha"].ravel()[pix] > 0.99
        vi.append(idx[k]), vn.append(Nw[k].astype(np.float32)), vy.append(fr["lum"].ravel()[pix[k]])
    idx, n, y = np.concatenate(vi), np.concatenate(vn).astype(np.float64), np.concatenate(vy)
    B = sh9(n)
    seen = np.bincount(idx, minlength=nvert) >= 5
    fits = {}
    for tau in a.tau:
        coef = np.zeros(9)
        coef[0] = 1.0
        w = np.full(len(y), 0.5)
        for _ in range(25):
            D = np.maximum(B @ coef, 1e-3)
            av = np.bincount(idx, w * y * D, nvert) / np.maximum(np.bincount(idx, w * D * D, nvert), 1e-12)
            X = B * av[idx, None]
            coef = np.linalg.solve((X * w[:, None]).T @ X + 1e-9 * np.eye(9), (X * w[:, None]).T @ y)
            coef /= np.maximum(B @ coef, 1e-3).mean()
            w = np.where(y - av[idx] * np.maximum(B @ coef, 1e-3) > 0, tau, 1 - tau)
        D = np.maximum(B @ coef, 1e-3)
        av = np.bincount(idx, w * y * D, nvert) / np.maximum(np.bincount(idx, w * D * D, nvert), 1e-12)
        fits[tau] = (av, coef)
    del vi, vn, vy, idx, n, y, B

    # ---------------------------------------------------------------- surface samples
    e1, e2 = V[Fc[:, 1]] - V[Fc[:, 0]], V[Fc[:, 2]] - V[Fc[:, 0]]
    area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    fr0 = next(frames("test"))
    dist = np.linalg.norm(fr0["c2w"][:3, 3])
    foot = (dist / fr0["focal"]) ** 2
    ns = int(a.spp * area.sum() / foot)
    fi = rng.choice(len(Fc), ns, p=area / area.sum())
    u, v = rng.random(ns), rng.random(ns)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    bary = np.stack([1 - u - v, u, v], 1)
    SX = (V[Fc[fi]] * bary[..., None]).sum(1)
    SN = unit((N[Fc[fi]] * bary[..., None]).sum(1))
    wseen = bary * seen[Fc[fi]]
    s_ok = wseen.sum(1) > 0.5
    s_a = {tau: (wseen * fits[tau][0][Fc[fi]]).sum(1) / np.maximum(wseen.sum(1), 1e-9) for tau in a.tau}
    print(f"{a.name}: mesh area {area.sum():.3f} m2, pixel footprint {np.sqrt(foot) * 1e3:.2f} mm, {ns} surface samples "
          f"({a.spp:g} per footprint), {len(V)} vertices ({area.sum() / foot / len(V):.2f} footprints per vertex)")

    u_k = (np.arange(K_MOM) + 0.5) / K_MOM
    rad, ang = np.sqrt(-2 * np.log(1 - u_k)), np.arange(K_MOM) * np.pi * (3 - np.sqrt(5))
    xi = np.stack([rad * np.cos(ang), rad * np.sin(ang)], 1)
    xi /= np.sqrt((xi ** 2).mean(0))                                      # unit variance on both axes

    def gather(split):
        """per frame: pixel list with value, base per tau, and the sparse rows of the three ways"""
        out = []
        for fr in frames(split):
            H, W = fr["H"], fr["W"]
            idx, pix, Nw, view, nv = project(fr, SX, SN)
            k = s_ok[idx]
            idx, pix, Nw, view, nv = idx[k], pix[k], Nw[k], view[k], nv[k]
            ids, inv = np.unique(pix, return_inverse=True)
            npx = len(ids)
            wsum = np.bincount(inv, nv, npx)
            mean = lambda x: np.stack([np.bincount(inv, nv * x[:, c], npx) for c in range(x.shape[1])], 1) / wsum[:, None]
            r = 2 * nv[:, None] * Nw - view
            F = fresnel(nv)
            # full
            key = inv * (NT * NP) + env_bin(r)
            kk, kinv = np.unique(key, return_inverse=True)
            full = (kk // (NT * NP), kk % (NT * NP), np.bincount(kinv, nv * F) / wsum[kk // (NT * NP)])
            # point: the mean normal, as blended in a normal buffer
            nbar, vbar = unit(mean(Nw)), unit(mean(view))
            nvb = (nbar * vbar).sum(-1)
            point = (np.arange(npx), env_bin(2 * nvb[:, None] * nbar - vbar), fresnel(nvb))
            # moments of the reflected directions
            rbar = unit(mean(r))
            helper = np.where(np.abs(rbar[:, 1:2]) < 0.9, np.array([[0.0, 1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
            t1 = unit(np.cross(helper, rbar))
            t2 = np.cross(rbar, t1)
            c1, c2 = (r * t1[inv]).sum(-1), (r * t2[inv]).sum(-1)
            m1, m2 = np.bincount(inv, nv * c1, npx) / wsum, np.bincount(inv, nv * c2, npx) / wsum
            s11 = np.bincount(inv, nv * c1 * c1, npx) / wsum - m1 * m1
            s22 = np.bincount(inv, nv * c2 * c2, npx) / wsum - m2 * m2
            s12 = np.bincount(inv, nv * c1 * c2, npx) / wsum - m1 * m2
            l11 = np.sqrt(np.maximum(s11, 0))
            l21 = s12 / np.maximum(l11, 1e-9)
            l22 = np.sqrt(np.maximum(s22 - l21 * l21, 0))
            dx = l11[:, None] * xi[None, :, 0]
            dy = l21[:, None] * xi[None, :, 0] + l22[:, None] * xi[None, :, 1]
            rk = unit(rbar[:, None] + t1[:, None] * dx[..., None] + t2[:, None] * dy[..., None]).reshape(-1, 3)
            Fbar = np.bincount(inv, nv * F, npx) / wsum
            key = np.repeat(np.arange(npx), K_MOM) * (NT * NP) + env_bin(rk)
            kk, kcnt = np.unique(key, return_counts=True)
            mom = (kk // (NT * NP), kk % (NT * NP), Fbar[kk // (NT * NP)] * kcnt / K_MOM)
            base = {tau: np.bincount(inv, nv * s_a[tau][idx] * np.maximum(sh9(Nw) @ fits[tau][1], 1e-3), npx) / wsum
                    for tau in a.tau}
            spread = np.degrees(np.sqrt(np.maximum(s11 + s22, 0)))        # rms angle of r about its mean, per pixel
            out.append(dict(ids=ids, y=fr["lum"].ravel()[ids], alpha=fr["alpha"], disp=fr["disp"], base=base,
                            rows=dict(point=point, moments=mom, full=full), spread=spread, count=np.bincount(inv, minlength=npx)))
        return out

    train, test = gather("train"), gather("test")
    H, W = test[0]["alpha"].shape

    def matrix(frs, way):
        off = np.cumsum([0] + [len(f["ids"]) for f in frs])
        rr = np.concatenate([f["rows"][way][0] + o for f, o in zip(frs, off)])
        cc = np.concatenate([f["rows"][way][1] for f in frs])
        vv = np.concatenate([f["rows"][way][2] for f in frs])
        return sp.csr_matrix((vv, (rr, cc)), shape=(off[-1], NT * NP))

    jj, ii = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    allpix = np.stack([ii.ravel(), jj.ravel()], 1).astype(np.float64)

    def image(fr, val):
        M = np.zeros(H * W)
        M[fr["ids"]] = val
        has = np.zeros(H * W, bool)
        has[fr["ids"]] = True
        empty = ~has & (fr["alpha"].ravel() > 0.5)
        if empty.any():
            dist_, nb = cKDTree(allpix[fr["ids"]]).query(allpix[empty])
            M[empty] = np.where(dist_ < 2.5, val[nb], 0.0)
        return M.reshape(H, W) * fr["alpha"]

    # ---------------------------------------------------------------- how far the reflected directions spread in a pixel
    sel_t = [((excess(f["disp"], f["alpha"]) > a.thr) & (f["alpha"] > 0.99)) for f in test]
    obj = np.concatenate([f["spread"][f["alpha"].ravel()[f["ids"]] > 0.99] for f in test])
    inh = np.concatenate([f["spread"][s.ravel()[f["ids"]]] for f, s in zip(test, sel_t)])
    cnt = np.concatenate([f["count"][f["alpha"].ravel()[f["ids"]] > 0.99] for f in test])
    q = lambda x: "{:.2f} / {:.2f} / {:.2f} / {:.2f}".format(*np.percentile(x, [25, 50, 75, 90]))
    print(f"test view: surface samples per pixel, median {np.median(cnt):.0f}")
    print("spread of the reflected directions inside one pixel (rms angle, degrees; quartiles and 90th percentile):")
    print(f"  all object pixels              {q(obj)}")
    print(f"  pixels in the truth's local highlights  {q(inh)}")

    # ---------------------------------------------------------------- fit E and render the test view
    A_tr = {w_: matrix(train, w_) for w_ in ("point", "moments", "full")}
    A_te = {w_: matrix(test, w_) for w_ in ("point", "moments", "full")}
    y_tr = np.concatenate([f["y"] for f in train])
    ok_tr = np.concatenate([f["alpha"].ravel()[f["ids"]] > 0.99 for f in train])
    off_te = np.cumsum([0] + [len(f["ids"]) for f in test])
    results = []
    print("test view (fixed camera, other times), display values:")
    print(f"  {'tau':>5} {'smooth':>7} {'way':>8} {'local highlights':>17} {'reflection inside':>18} {'change':>7} "
          f"{'peak p99.9':>11} {'max E':>7} {'train rms':>10}")
    for tau in a.tau:
        res = (y_tr - np.concatenate([f["base"][tau] for f in train]))[ok_tr]
        for lam in a.smooth:
            S = smooth_rows(lam)
            for way in ("point", "moments", "full"):
                A = A_tr[way][ok_tr]
                E = lsqr(sp.vstack([A, S]).tocsr(), np.r_[res, np.zeros(S.shape[0])], damp=1e-4, iter_lim=400)[0]
                rms = np.sqrt(np.mean((A @ E - res) ** 2))
                refl_all = A_te[way] @ E
                t_ex, p_ex, ch, r_in, pk_t, pk_p = [], [], [], [], [], []
                for i, fr in enumerate(test):
                    img_b = image(fr, fr["base"][tau])
                    img_r = image(fr, refl_all[off_te[i]:off_te[i + 1]])
                    al = fr["alpha"]
                    full = srgb(img_b + img_r) * (al > 0)
                    if a.out and lam == a.smooth[0]:
                        p = Path(a.out) / f"tau{tau:g}_{way}"
                        p.mkdir(parents=True, exist_ok=True)
                        imageio.imwrite(p / f"{i:05d}.png", (np.stack([full] * 3, -1) * 255 + 0.5).astype(np.uint8))
                    sel = sel_t[i]
                    t_ex.append(excess(fr["disp"], al)[sel]), p_ex.append(excess(full, al)[sel])
                    o = al > 0.99
                    ch.append(np.abs(fr["disp"] - full)[o].mean() / fr["disp"][o].mean())
                    r_in.append(img_r[sel].mean() / max((img_b + img_r)[sel].mean(), 1e-9))
                    pk_t.append(lin(fr["disp"][o])), pk_p.append((img_b + img_r)[o])
                row = dict(tau=tau, smooth=lam, way=way, test_hl=np.concatenate(p_ex).mean() / np.concatenate(t_ex).mean(),
                           refl_in_hl=float(np.mean(r_in)), change=float(np.mean(ch)),
                           peak=np.percentile(np.concatenate(pk_p), 99.9) / np.percentile(np.concatenate(pk_t), 99.9),
                           max_E=float(E.max()), train_rms=float(rms))
                results.append(row)
                print(f"  {tau:5g} {lam:7g} {way:>8} {row['test_hl']:17.2f} {row['refl_in_hl']:18.2f} {row['change']:7.3f} "
                      f"{row['peak']:11.2f} {row['max_E']:7.1f} {row['train_rms']:10.4f}")
    if a.json:
        Path(a.json).write_text(json.dumps(dict(name=a.name, spp=a.spp, spread_object=np.percentile(obj, [25, 50, 75, 90]).tolist(),
                                                spread_highlights=np.percentile(inh, [25, 50, 75, 90]).tolist(),
                                                rows=results), default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
