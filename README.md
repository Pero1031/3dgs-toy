# 3DGS and 4DGS from scratch, and where they fail

3D Gaussian Splatting (Kerbl et al. 2023) and three dynamic (4DGS) representations, written in PyTorch with no
3DGS library. The differentiable tile rasterizer, which the official code writes in CUDA, is tensor code
differentiated by autograd.

On top of it are controlled experiments with known ground truth. Each one finds where Gaussian splatting fails,
tests the cause, and where possible tries a fix. Everything runs on one 8 GB GPU. A thread runs through the results:
image metrics such as PSNR and LPIPS miss failures a person would see, such as wrong motion, wrong colour and
shading that swims over a turning object.

![Truth, 4DGS-DR, 4DGS-DR with pinned motion and normals](experiments/gloss_motion/results/bunny_tex_r0.05.gif)

*Gloss in motion, fixed test view over time. Left to right: truth, 4DGS-DR as it was, with fixed sizes, flatness and
local rigidity.*

| Experiment | Result |
|---|---|
| **3DGS from scratch** | The rasterizer matches a naive per-pixel renderer to 1e-6, image and gradients. 37.9 dB on the toy scene |
| **[4DGS, three representations](experiments/dynamic/README.md)** | Deformation field, spacetime Gaussians and per-time trajectories in one code base. D-NeRF `jumpingjacks`: 34.7 dB, SSIM 0.987 |
| **[Motion](experiments/dynamic/README.md)** | High PSNR with wrong motion: on a uniformly coloured surface the deformation field slides along the surface (error 0.74 of the true displacement), and PSNR does not show it |
| **[Gloss](experiments/gloss_percept/README.md)** | SH cannot draw sharp, moving highlights: 3DGS keeps 11% of them. A CLIP perceptual loss only fools CLIP. A deferred-reflection model (3DGS-DR) brings back 91% |
| **[Gloss in motion](experiments/gloss_motion/README.md)** | A turning glossy object: the deformation field gets the normals wrong by 30°. Fixed sizes, flatness and local rigidity bring that to 7°. Yet the reflection model stays unused: the highlights are painted onto the surface. The cause is the learned deformation: in the object's own frame, as a still scene, the reflections are used and the highlights travel like reflections (0.90–0.92 at the specular target, truth 0.94–0.97). Published renders of a real data set (NeRF-DS) keep 28–65% of the fine bright detail on the moving object, 77–104% on the background |
| **[Colour](experiments/color/README.md)** | On wide-gamut scenes, the clamp of colour at 0 costs exactly what clipping the truth costs (Δu'v' 0.022). PSNR does not show it |
| **[Translucency](experiments/relight/README.md)** | A relightable method (R3DG) relights wax as if it were opaque: 2–3× the true shading contrast |
| **[Translucency in motion](docs/trans_motion.md)** | A translucent object turning under a fixed light: still frames keep the look, but the bumps swim, because the Gaussians turn 31–42° of 90° and redraw the shading. A shading fixed in the world, S(position, normal), keeps both when the motion is given, but a deformation field does not find the motion; one rigid pose per time, estimated in the order of time, does (within 0.1°). LPIPS and t-LPIPS prefer the swimming reconstruction |

[A gold statue against a diffuse one](experiments/gloss/README.md) and a
[literature survey of glossy 3DGS methods](experiments/gloss/reports/glossy_3dgs_literature_survey.md) are the
starting point of the gloss experiments.

![Truth, 4DGS, estimated rigid poses with a shading fixed in the world](experiments/trans_motion/results/poses_sf_sweep180.gif)

*Translucency in motion, fixed test view over time. Left to right: truth, 4DGS (the bumps swim), one estimated rigid
pose per time with the shading field.*

Notes: [translucency in motion](docs/trans_motion.md), the [problems found and what is still open](docs/problems.md),
and a [survey of dynamic Gaussian splatting](docs/4dgs_literature.md) (motion, appearance under motion, video quality).
Official code, trained models and tools are kept [outside the repository](docs/outside_the_repo.md).

## Implementation

| File | Contents |
|---|---|
| `gs/rasterize.py` | Projection (EWA, Eq. 5), tile binning and depth sorting with one sort, alpha blending |
| `gs/gaussians.py` | Parameters, densification (clone / split / prune) with the Adam state rebuilt, `.ply` export |
| `gs/render.py`, `gs/sh.py` | Activation → projection → SH colour → rasterization |
| `gs/deform.py`, `gs/spacetime.py`, `gs/trajectory.py` | The three dynamic representations (below) |
| `gs/color.py` | Colour modes: display values, or linear radiance in sRGB (clamped or not) or Rec.2020 |
| `train.py`, `train_dynamic.py`, `render_video.py` | Training and novel-view rendering |
| `tests/` | Rasterizer against a naive per-pixel renderer (image and gradients), `gradcheck` of the hand-written backward |

Differences from the official code:

- Only the forward pass is written. The exception is the transmittance cumulative sum: autograd's backward needs a
  float64 `atomicAdd`, which older GPUs (Maxwell) lack, so its adjoint is written by hand.
- All (pixel, Gaussian) pairs of a tile are one tensor, with no early termination. Tiles are 8 px (official 16 px),
  and above `--max-entries` they are processed in chunks with gradient checkpointing.
- The binning radius is cut where α falls below 1/255. The image is unchanged (tested); only the work shrinks.

| Dynamic flag | Representation | Simplified from |
|---|---|---|
| (default) | One canonical set; an MLP maps position and time to (δx, δq, δs) | Deformable 3D Gaussians (Yang et al., CVPR 2024) |
| `--spacetime` | Each Gaussian has a time, a temporal width and a velocity | Spacetime Gaussians (Li et al., CVPR 2024) |
| `--trajectory` | Fixed Gaussians with a position per time knot | Dynamic 3D Gaussians (Luiten et al., 3DV 2024) |

## Usage

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
.venv/Scripts/python -m pip install -r requirements.txt

.venv/Scripts/python tests/test_rasterize.py                                   # rasterizer check
.venv/Scripts/python make_toy_dataset.py --out data/toy_sphere                 # static toy scene
.venv/Scripts/python train.py --datadir data/toy_sphere --expname toy --iters 7000
.venv/Scripts/python make_toy_dynamic.py                                       # dynamic toy scene
.venv/Scripts/python train_dynamic.py --datadir data/toy_dynamic --expname dyn_toy --iters 7000 --warm-up 1000 --densify-until 5000 --init-extent 2.0
```

Input is the Blender / D-NeRF format (`transforms_*.json` + images). `point_cloud.ply` uses the official format
and opens in viewers such as SuperSplat.

## License

MIT
