# -*- coding: utf-8 -*-
"""
Pixel-wise check of a dynamic 4DGS-DR model against the mesh the stimulus was rendered from, on the test views:

    depth        distance from the point of the rendered depth to the mesh (the point is taken back to the object's
                 frame with the true rotation)
    normals      angle to the mesh's vertex normal there, for (a) the normals of the rendered depth, the target of the
                 depth-normal loss, and (b) the rendered normal map (the Gaussians' shortest axes), which the
                 reflections use

It also validates the depth pass and depth_to_normal of the 4DGS-DR copy: wrong conventions would show as large
distances or errors near 90 degrees. Runs inside the copy (GPU, under a minute):

    D:\\3dgsdr_work\\run_deform.bat D:\\project\\3dgs-toy\\experiments\\gloss_motion\\depth_normal_check.py ^
        --model_path D:\\3dgsdr_work\\output\\gm_bunny_r0.05_tex_dr2 --iteration 67000
"""

import os
import sys
from argparse import ArgumentParser

import numpy as np
import torch
from plyfile import PlyData
from scipy.spatial import cKDTree

sys.path.insert(0, os.getcwd())
from arguments import ModelParams, PipelineParams, get_combined_args  # noqa: E402
from gaussian_renderer import GaussianModel, depth_to_normal, depth_to_points, render  # noqa: E402
from scene import Scene  # noqa: E402
from scene.deform_model import DeformModel  # noqa: E402


def rot_y(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def main():
    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--mesh", default=r"D:\project\3dgs-toy\data\gloss_percept\mesh\bunny.ply")
    parser.add_argument("--amplitude", type=float, default=60.0)
    parser.add_argument("--sh0", action="store_true")
    args = get_combined_args(parser)
    dataset, pipe = model.extract(args), pipeline.extract(args)
    gaussians = GaussianModel(dataset.sh_degree)
    gaussians.configure(dataset)
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    if args.sh0:
        gaussians._features_rest.data.zero_()
    bg = torch.zeros(3, device="cuda")
    deform = DeformModel(dataset.is_blender, False)
    deform.use_scale = not getattr(dataset, "no_deform_scale", False)
    deform.load_weights(dataset.model_path, scene.loaded_iter)

    m = PlyData.read(args.mesh)["vertex"]
    V = np.stack([m["x"], m["y"], m["z"]], 1).astype(np.float64)
    Nv = np.stack([m["nx"], m["ny"], m["nz"]], 1).astype(np.float64)
    Nv /= np.linalg.norm(Nv, axis=1, keepdims=True)
    tree = cKDTree(V)

    dist, e_depth, e_map, agree = [], [], [], []
    with torch.no_grad():
        for view in scene.getTestCameras():
            pkg = render(view, gaussians, pipe, bg, deform=deform, need_depth=True)
            n_d, covered = depth_to_normal(pkg["depth_map"], pkg["alpha_map"], view.HWK, view.R)
            P = (depth_to_points(pkg["depth_map"], view.HWK) - view.T) @ view.R.T          # world
            n_r = pkg["normal_map"].permute(1, 2, 0)
            back = torch.tensor(rot_y(-args.amplitude * (float(view.fid) - 0.5)), dtype=torch.float32, device="cuda")
            k = covered
            Po = (P[k] @ back.T).cpu().numpy().astype(np.float64)
            d, i = tree.query(Po)
            nt = Nv[i]
            for store, n in ((e_depth, n_d), (e_map, n_r)):
                no = (n[k] @ back.T).cpu().numpy().astype(np.float64)
                store.append(np.degrees(np.arccos(np.clip((no * nt).sum(-1), -1, 1))))
            agree.append(np.degrees(np.arccos(np.clip((n_d[k] * n_r[k]).sum(-1).cpu().numpy(), -1, 1))))
            dist.append(d)
    dist, e_depth, e_map, agree = (np.concatenate(x) for x in (dist, e_depth, e_map, agree))

    def q(x):
        return "median {:5.1f}  quartiles {:5.1f}-{:5.1f}  p90 {:5.1f}".format(
            np.median(x), np.percentile(x, 25), np.percentile(x, 75), np.percentile(x, 90))
    print("\n{} iteration {}: {} covered pixels on {} test views".format(
        os.path.basename(dataset.model_path), scene.loaded_iter, len(dist), len(scene.getTestCameras())))
    print("  depth point to the mesh (mm)            " + q(1000 * dist))
    print("  normals of the depth vs the mesh (deg)  " + q(e_depth))
    print("  rendered normal map vs the mesh (deg)   " + q(e_map))
    print("  normal map vs normals of the depth      " + q(agree))


if __name__ == "__main__":
    main()
