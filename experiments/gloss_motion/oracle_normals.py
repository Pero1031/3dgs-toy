# -*- coding: utf-8 -*-
"""
True normals for the Gaussians of a trained dynamic model, for an upper-bound test: does the model use its reflections
when the normals are right? CPU.

Each Gaussian is moved to t = 0.5 with the trained deformation (the object's frame: the true rotation is zero there) and
given the vertex normal of the nearest vertex of the mesh the stimulus was rendered from. The 4DGS-DR copy, run with
`--oracle_normals <file>`, turns these normals with the true rotation (-A/2 + A t about +y) instead of using the
Gaussians' shortest axes.

    python experiments/gloss_motion/oracle_normals.py D:/3dgsdr_work/output/gm_bunny_r0.05_tex_dr2 67000 \
        --out D:/3dgsdr_work/output/gm_bunny_r0.05_tex_dr2/oracle_normals_67000.pt
"""

import argparse
import sys

import numpy as np
import torch
from plyfile import PlyData
from scipy.spatial import cKDTree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("iteration", type=int)
    ap.add_argument("--mesh", default="data/gloss_percept/mesh/bunny.ply")
    ap.add_argument("--code", default=r"D:\3dgsdr_work\3DGS-DR-deform")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    from utils.time_utils import DeformNetwork

    m = PlyData.read(a.mesh)["vertex"]
    V = np.stack([m["x"], m["y"], m["z"]], 1).astype(np.float64)
    Nv = np.stack([m["nx"], m["ny"], m["nz"]], 1).astype(np.float64)
    Nv /= np.linalg.norm(Nv, axis=1, keepdims=True)
    v = PlyData.read(f"{a.model}/point_cloud/iteration_{a.iteration}/point_cloud.ply")["vertex"]
    X = torch.from_numpy(np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32))
    net = DeformNetwork(is_blender=True)
    net.load_state_dict(torch.load(f"{a.model}/deform/iteration_{a.iteration}/deform.pth", map_location="cpu"))
    net.eval()
    with torch.no_grad():
        dx, _, _ = net(X, torch.full((len(X), 1), 0.5))
    d, i = cKDTree(V).query((X + dx).numpy().astype(np.float64))
    torch.save(torch.from_numpy(Nv[i].astype(np.float32)), a.out)
    print(f"{len(X)} Gaussians; distance to the nearest vertex: median {1000 * np.median(d):.1f} mm, "
          f"p90 {1000 * np.percentile(d, 90):.1f} mm -> {a.out}")


if __name__ == "__main__":
    main()
