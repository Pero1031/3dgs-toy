# -*- coding: utf-8 -*-
"""
Does VMAF notice missing gloss? CPU. The controlled degradations of metric_table.py (moving part x a, peaks x b, blur)
and the models, as videos of the fixed test view against the truth.

Frames are display values on black, upscaled 4x (bicubic) to 1024 px as in trans_motion; VMAF v0.6.1 of the ffmpeg
that ships with imageio-ffmpeg. Printed: VMAF and its features (mean over the frames). Note what VMAF is made of: VIF
at four scales and the detail-loss measure ADM compare each frame with the frame of the truth; "motion" is the
frame-to-frame change of the truth alone and only weights them. Nothing in it compares the motion of the two videos.

    python experiments/gloss_motion/vmaf_variants.py blob1__coat_r0.05__sweep60 --mesh data/gloss_percept/mesh/blob1.ply \
        [--models "label=<dir of 00000.png ...>" ...] --out experiments/gloss_motion/results/vmaf_blob1
"""
import argparse
import json
import subprocess
import tempfile
import warnings
from pathlib import Path

import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
from PIL import Image
from plyfile import PlyData
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]


def rot_y(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--amplitude", type=float, default=60.0)
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--png-root", default="data/gloss_motion_png")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = PlyData.read(str(ROOT / a.mesh))["vertex"]
    V = np.stack([m["x"], m["y"], m["z"]], 1).astype(np.float64)
    N = np.stack([m["nx"], m["ny"], m["nz"]], 1).astype(np.float64)
    d = ROOT / a.png_root / a.name
    meta = json.loads((d / "transforms_test.json").read_text())
    frames = meta["frames"]
    n = len(frames)

    # ---- truth and the part of each frame that moves over the surface (as in metric_table.py)
    T, A, vis_idx, vis_uv = [], [], [], []
    S = np.full((len(V), n), np.nan)
    for k, f in enumerate(frames):
        img = np.asarray(imageio.imread(d / (f["file_path"] + ".png")), np.float64) / 255.0
        H, W = img.shape[:2]
        lum, alpha = img[..., :3].mean(-1), img[..., 3]
        T.append(lum * alpha), A.append(alpha)
        c2w = np.asarray(f["transform_matrix"], np.float64)
        R = rot_y(a.amplitude * (float(f["time"]) - 0.5))
        Xw, Nw = V @ R.T, N @ R.T
        Xc = (Xw - c2w[:3, 3]) @ c2w[:3, :3]
        focal = 0.5 * W / np.tan(0.5 * meta["camera_angle_x"])
        z = -Xc[:, 2]
        iu = np.round(0.5 * W + focal * Xc[:, 0] / z - 0.5).astype(int)
        iv = np.round(0.5 * H - focal * Xc[:, 1] / z - 0.5).astype(int)
        ok = (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H)
        zbuf = np.full((H, W), np.inf)
        np.minimum.at(zbuf, (iv[ok], iu[ok]), z[ok])
        vis = ok & (((Xw - c2w[:3, 3]) * Nw).sum(-1) < 0)
        vis[ok] &= (z[ok] < zbuf[iv[ok], iu[ok]] + 0.004) & (alpha[iv[ok], iu[ok]] > 0.5)
        idx = np.nonzero(vis)[0]
        S[idx, k] = lum[iv[idx], iu[idx]]
        vis_idx.append(idx), vis_uv.append(np.stack([iu[idx], iv[idx]], 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        painted = np.nanmean(S, axis=1)
    jj, ii = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    pix = np.stack([ii.ravel(), jj.ravel()], 1).astype(np.float64)
    Ms = []
    for k in range(n):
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
        Ms.append(M * A[k])

    def grey(x):
        return x[..., :3].mean(-1) * x[..., 3]

    variants = {}
    s2 = d / "test_seed2"
    if s2.exists():
        variants["truth, other noise seed"] = [
            grey(np.asarray(imageio.imread(s2 / (Path(f["file_path"]).name + ".png")), np.float64) / 255.0) for f in frames]
    for al in (0.75, 0.5, 0.25, 0.0):
        variants[f"moving part x {al:g}" + (" (painted)" if al == 0 else "")] = [t - (1 - al) * M for t, M in zip(T, Ms)]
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

    ff = imageio_ffmpeg.get_ffmpeg_exe()
    lines = [f"{a.name}: VMAF v0.6.1, {n} frames of the fixed test view, 4x bicubic to {4 * W} px",
             f"  {'':28s} {'VMAF':>6} {'VIF s0':>7} {'s1':>6} {'s2':>6} {'s3':>6} {'ADM':>6} {'motion':>7}"]
    res = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        def write(tag, imgs):
            (tmp / tag).mkdir()
            for i, x in enumerate(imgs):
                im = Image.fromarray((np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)).resize((4 * W, 4 * H), Image.BICUBIC)
                im.convert("RGB").save(tmp / tag / f"{i:05d}.png")

        write("ref", T)
        for j, (lab, imgs) in enumerate(variants.items()):
            write(f"v{j}", imgs)
            r = subprocess.run([ff, "-v", "error", "-framerate", "30", "-i", f"v{j}/%05d.png", "-framerate", "30", "-i",
                                "ref/%05d.png", "-lavfi",
                                f"[0:v][1:v]libvmaf=model=version=vmaf_v0.6.1:log_fmt=json:log_path=v{j}.json",
                                "-f", "null", "-"], cwd=tmp, capture_output=True, text=True)
            if r.returncode:
                raise SystemExit(r.stderr)
            pm = json.loads((tmp / f"v{j}.json").read_text())["pooled_metrics"]
            vals = [pm["vmaf"]["mean"]] + [pm[f"integer_vif_scale{s}"]["mean"] for s in range(4)] \
                + [pm["integer_adm2"]["mean"], pm["integer_motion2"]["mean"]]
            res[lab] = vals
            lines.append(f"  {lab:28s} {vals[0]:6.1f} {vals[1]:7.3f} {vals[2]:6.3f} {vals[3]:6.3f} {vals[4]:6.3f} {vals[5]:6.3f} {vals[6]:7.2f}")
    print("\n".join(lines))
    Path(a.out + ".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    Path(a.out + ".json").write_text(json.dumps(res), encoding="utf-8")


if __name__ == "__main__":
    main()
