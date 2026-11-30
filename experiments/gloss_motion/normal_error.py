# -*- coding: utf-8 -*-
"""
Are the normals of a trained dynamic model the surface's normals? (deform_rotation.py only asks whether they turn as the
truth turns.) CPU.

The Gaussians are moved to a time t with the trained deformation, taken back to the object's frame with the true
rotation (motion.json: -A/2 + A t about +y), and compared with the mesh the stimulus was rendered from: distance to
the nearest vertex and the angle between the Gaussian's normal (its shortest axis, either sign) and the vertex normal.
The mesh's normals are also averaged over a radius, which shows how much of the error is relief finer than that radius
(one pixel of the 256 px renders is about 2 mm on the object).

    python experiments/gloss_motion/normal_error.py D:/3dgsdr_work/output/gm_bunny_r0.05_tex_dr2 67000 \
        --mesh data/gloss_percept/mesh/bunny.ply

Needs the code's DeformNetwork, plyfile and scipy: run with the environment of the official code.
"""

import argparse
import os
import sys

import numpy as np
import torch
from plyfile import PlyData
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deform_rotation import quat_to_mat  # noqa: E402


def rot_y(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def angle(a, b):
    return np.degrees(np.arccos(np.clip(np.abs((a * b).sum(-1)), 0, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("iteration", type=int)
    ap.add_argument("--mesh", default="data/gloss_percept/mesh/bunny.ply")
    ap.add_argument("--code", default=r"D:\3dgsdr_work\3DGS-DR-deform")
    ap.add_argument("--amplitude", type=float, default=60.0)
    ap.add_argument("--radii-mm", nargs="*", type=float, default=[4.0, 8.0, 16.0])
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    from utils.time_utils import DeformNetwork

    m = PlyData.read(a.mesh)["vertex"]
    V = np.stack([m["x"], m["y"], m["z"]], 1).astype(np.float64)
    Nv = np.stack([m["nx"], m["ny"], m["nz"]], 1).astype(np.float64)
    Nv /= np.linalg.norm(Nv, axis=1, keepdims=True)
    tree = cKDTree(V)
    smooth = {}
    for r in a.radii_mm:
        nb = tree.query_ball_point(V, r / 1000.0)
        S = np.stack([Nv[i].sum(0) for i in nb])
        smooth[r] = S / np.linalg.norm(S, axis=1, keepdims=True)
    print(f"mesh: {len(V)} vertices, extent {np.ptp(V, 0).round(3)} m; relief = angle between a vertex normal and "
          "the mean normal within a radius:")
    for r in a.radii_mm:
        e = angle(Nv, smooth[r])
        print(f"  radius {r:4.0f} mm: median {np.median(e):5.1f}  p90 {np.percentile(e, 90):5.1f} degrees")

    v = PlyData.read(f"{a.model}/point_cloud/iteration_{a.iteration}/point_cloud.ply")["vertex"]
    X = torch.from_numpy(np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32))
    Q = torch.nn.functional.normalize(torch.from_numpy(np.stack([v[f"rot_{i}"] for i in range(4)], 1).astype(np.float32)), dim=-1)
    S = torch.from_numpy(np.exp(np.stack([v[f"scale_{i}"] for i in range(3)], 1)).astype(np.float32))
    op = 1 / (1 + np.exp(-np.asarray(v["opacity"], np.float64)))
    cfg = open(f"{a.model}/cfg_args").read() if os.path.exists(f"{a.model}/cfg_args") else ""
    fixed = "no_deform_scale=True" in cfg
    net = DeformNetwork(is_blender=True)
    net.load_state_dict(torch.load(f"{a.model}/deform/iteration_{a.iteration}/deform.pth", map_location="cpu"))
    net.eval()
    keep = op > 0.5
    size = np.sort(S.numpy(), 1)
    print(f"\nmodel: {len(X)} Gaussians, {keep.sum()} with opacity > 0.5; middle size median "
          f"{1000 * np.median(size[keep, 1]):.1f} mm, longest {1000 * np.median(size[keep, 2]):.1f} mm")
    print(f"{'t':>5} {'dist. to mesh (mm)':>20} {'normal error (degrees): vs vertex normal':>42}"
          + "".join(f"{'vs mean in ' + format(r, '.0f') + ' mm':>20}" for r in a.radii_mm))
    for t in (0.0, 0.5, 1.0):
        with torch.no_grad():
            dx, dq, ds = net(X, torch.full((len(X), 1), float(t)))
        s = S if fixed else S + ds
        R = quat_to_mat(Q + dq)
        n = R[torch.arange(len(R)), :, torch.argmin(s.abs(), -1)].numpy().astype(np.float64)
        x = (X + dx).numpy().astype(np.float64)
        back = rot_y(-(a.amplitude * (t - 0.5)))          # world at time t -> object frame
        xo, no = x @ back.T, n @ back.T
        d, i = tree.query(xo)
        k = keep & (d < 0.01)
        e = angle(no[k], Nv[i[k]])
        line = f"{t:5.2f} {1000 * np.median(d[keep]):9.2f} (p90 {1000 * np.percentile(d[keep], 90):5.2f})"
        line += f" {np.median(e):20.1f} (p25 {np.percentile(e, 25):4.1f}, p75 {np.percentile(e, 75):4.1f})"
        for r in a.radii_mm:
            es = angle(no[k], smooth[r][i[k]])
            line += f"{np.median(es):20.1f}"
        print(line)


if __name__ == "__main__":
    main()
