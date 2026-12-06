# -*- coding: utf-8 -*-
"""
Why are the highlights of the object-frame model dimmer than the truth's (peaks at 0.7-0.8)? Two candidates, separated
without training by rendering the trained model's test views three times:

    learned       as trained: normals = the Gaussians' shortest axes
    true_normals  each Gaussian's normal replaced by the vertex normal of the nearest vertex of the true mesh
                  (the Gaussians are in the object's frame already, so the normals are not turned)
    ceiling       learned normals, the looked-up environment replaced by 1: the brightest each pixel can get,
                  (1 - r) * base + r * 1, because the environment map is a sigmoid (display values <= 1) and r is a
                  property of the Gaussian, the same in every view

If true normals bring the peaks back, the normals were the cause. If the ceiling itself is below the truth, the cause
is the bounded environment map (cf. Spec-Gloss, which keeps values above 1).

Runs inside the 4DGS-DR copy (GPU, under a minute):

    D:\\3dgsdr_work\\run_deform.bat D:\\project\\3dgs-toy\\experiments\\gloss_motion\\true_normal_render.py ^
        --model_path D:\\3dgsdr_work\\output\\gm_blob1_r0.05_objframe --iteration 61000 ^
        --mesh D:\\project\\3dgs-toy\\data\\gloss_percept\\mesh\\blob1.ply --out D:\\3dgsdr_work\\output\\gm_blob1_r0.05_objframe\\normal_test
"""

import json
import os
import sys
from argparse import ArgumentParser

import numpy as np
import torch
import torchvision
from plyfile import PlyData
from scipy.spatial import cKDTree

sys.path.insert(0, os.getcwd())
from arguments import ModelParams, PipelineParams, get_combined_args  # noqa: E402
from gaussian_renderer import GaussianModel, render  # noqa: E402
from scene import Scene  # noqa: E402


def main():
    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--mesh", required=True)
    parser.add_argument("--out", required=True, help="folder; gets learned/, true_normals/, ceiling/ and stats.json")
    args = get_combined_args(parser)
    dataset, pipe = model.extract(args), pipeline.extract(args)
    assert not getattr(dataset, "deform", False), "for models trained in the object's frame (no deformation)"
    gaussians = GaussianModel(dataset.sh_degree)
    gaussians.configure(dataset)
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    bg = torch.zeros(3, device="cuda")

    m = PlyData.read(args.mesh)["vertex"]
    V = np.stack([m["x"], m["y"], m["z"]], 1).astype(np.float64)
    Nv = np.stack([m["nx"], m["ny"], m["nz"]], 1).astype(np.float64)
    Nv /= np.linalg.norm(Nv, axis=1, keepdims=True)
    X = gaussians.get_xyz.detach().cpu().numpy().astype(np.float64)
    dist, idx = cKDTree(V).query(X)
    true_n = torch.from_numpy(Nv[idx].astype(np.float32)).cuda()
    learned_n = gaussians.get_min_axis(torch.zeros(3, device="cuda")).detach()
    ang = torch.rad2deg(torch.acos((learned_n * true_n).sum(-1).abs().clamp(max=1))).cpu().numpy()
    print("{} Gaussians; distance to the mesh: median {:.1f} mm; learned normal against the mesh: median {:.1f} deg "
          "(quartiles {:.1f}-{:.1f})".format(len(X), 1000 * np.median(dist), np.median(ang),
                                              np.percentile(ang, 25), np.percentile(ang, 75)))

    for k in ("learned", "true_normals", "ceiling"):
        os.makedirs(os.path.join(args.out, k), exist_ok=True)
    acc = {k: [] for k in ("r", "base", "env_learned", "env_true", "truth", "learned", "true_normals", "ceiling")}
    env_max = 0.0
    with torch.no_grad():
        for i, view in enumerate(scene.getTestCameras()):
            gaussians.oracle_normals = None
            a = render(view, gaussians, pipe, bg)
            gaussians.oracle_normals, gaussians.oracle_amplitude = true_n, 0.0
            b = render(view, gaussians, pipe, bg)
            gaussians.oracle_normals = None
            r, base = a["refl_strength_map"], a["base_color_map"]
            imgs = {"learned": a["render"], "true_normals": b["render"], "ceiling": (1 - r) * base + r}
            for k, im in imgs.items():
                torchvision.utils.save_image(im.clamp(0, 1), os.path.join(args.out, k, "{:05d}.png".format(i)))
            # the truth's brightest 1% of the object: what the model has there
            gt = view.original_image[:3].cuda().mean(0)
            obj = view.gt_alpha_mask.cuda()[0] > 0.99
            h = obj & (gt >= torch.quantile(gt[obj], 0.99))
            acc["truth"].append(gt[h].mean().item())
            acc["r"].append(r[0][h].mean().item())
            acc["base"].append(base.mean(0)[h].mean().item())
            acc["env_learned"].append(a["refl_color_map"].mean(0)[h].mean().item())
            acc["env_true"].append(b["refl_color_map"].mean(0)[h].mean().item())
            for k, im in imgs.items():
                acc[k].append(im.mean(0)[h].mean().item())
            env_max = max(env_max, a["refl_color_map"].max().item(), b["refl_color_map"].max().item())
    res = {k: float(np.mean(v)) for k, v in acc.items()}
    res.update(env_max=env_max, normal_error_median_deg=float(np.median(ang)), views=len(acc["r"]))
    print("mean display value in the truth's brightest 1% of the object, {} test views:".format(res["views"]))
    for k in ("truth", "learned", "true_normals", "ceiling", "r", "base", "env_learned", "env_true"):
        print("  {:14s} {:.3f}".format(k, res[k]))
    print("  largest environment value looked up: {:.3f}".format(env_max))
    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
