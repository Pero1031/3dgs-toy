# Gloss in motion: a glossy object that turns under a fixed environment

2026-11-28. Stimuli rendered (blob, bunny). Vanilla Deformable 3D Gaussians and 4DGS-DR trained on the blob; 4DGS-DR
trained on the textured bunny, then with the motion and the normals pinned.

Where it stands:

- On a uniform, almost round blob the deformation field does not turn the object (two thirds of the true rotation,
  normals nearly fixed in the world). A textured, asymmetric object (the bunny) fixes the positions but not the
  normals: the deformation changes the sizes, so the shortest axis, which is the normal, switches with time.
- Fixed sizes over time, a flatness loss and a local-rigidity loss, all taken from existing methods, make the normals
  turn with the object (30° → 7° off the truth's turn) at the same PSNR, and the motion visibly improves.
- But the normals are not the surface's normals: against the mesh the Gaussians are off by 28° (median) and the
  rendered normal map by 12°. "7°" only says that they turn rigidly. With such normals no reflection model can place a
  highlight.
- Even with the mesh's normals given to the Gaussians (normal map 6° off) the highlights stay painted.
- What painting can do, measured from the truth alone: the broad bright regions, 54–78%, which every model renders
  exactly; the sharp highlights hardly (6–9% on the smooth shapes, 17–27% on the bunny). The models render 17–40% of
  the sharp highlights' excess. The stimuli already make the highlights slide; the model cannot follow them.
- In every dynamic run, including that one, the reflection component of 4DGS-DR carries almost nothing (at most 1% of
  the brightness of the highlights). The highlights are painted onto the surface as constant colour. What looked like
  "a reflection model with wrong normals" was a model that does not use its reflections.
- A visible-difference loss (the achromatic pathway of ColorVideoVDP) was written and validated on images. Added to
  the training of that model it changed nothing on test views; as long as the highlights are painted on, no image loss
  can make them slide.

The [gloss perception experiment](../gloss_percept/README.md) ended with a goal for a perceptual loss: not the exact
gloss of the truth, but a reconstruction that observers see as the same material. Gloss is judged on moving objects
as much as on still ones, and a reconstruction is meant to be looked at in motion, so the judgement is moved to a
dynamic scene: the object turns in front of a fixed environment.

## Why a turning object is a different problem

| | Static scene, moving camera (gloss_percept) | Turning object, fixed environment (here) |
|---|---|---|
| What moves the highlights | The view direction | The surface normals turn under a fixed environment |
| What the surface pattern does | Moves with the object in the image | Moves with the object; the highlights slide over it |
| What 3DGS / 4DGS has for it | View-dependent SH per Gaussian | The same SH, carried by the deformation: evaluated with the world-space view direction and never rotated |

In this repository's deformation-field 4DGS, a Gaussian keeps its SH coefficients while it moves. Seen from a fixed
camera, a point on a turning glossy object changes its radiance over time, but its SH evaluated in the same direction
cannot. The diffuse shading of a turning point also changes under a non-uniform environment, so a matte object is
the control.

## Stimuli ([`make_motion.py`](make_motion.py))

Everything except the motion is the static stimulus of gloss_percept (shapes, materials, `grace-new` luminance
environment, background 0.15, camera distance 1.3 m, field of view 30°, 256 px).

| Item | Details |
|---|---|
| Motion | A rotation about the vertical axis through the object's centre. `sweep`: −A/2 + A·t (constant speed); `swing`: (A/2)·sin 2πt. Default A = 60° |
| Training views | D-NeRF layout: 150 times evenly spaced in [0, 1], one view each, the camera at a random position in the elevation band of the static training rings (15–55°), 512 spp |
| Test views | One fixed camera (elevation 25°, azimuth 20°), the observer's view, at 30 intermediate times (k + 0.5)/30, 1024 spp. `test_seed2` repeats them with other seeds (noise floor) |
| Ground-truth motion | `rotation_deg` in every frame of `transforms_*.json`, and `motion.json` |
| Renderer | Blender 4.5 Cycles on the GPU ([`blender_render.py`](blender_render.py)), matched to GoLD_rayt (below). `--renderer gold` renders with GoLD_rayt |

### Checks of the rotation (`make_motion.py check`, `bcheck`)

- GoLD_rayt: a sphere turned by 40° renders like the unturned one (mean luminance difference on the object 0.059 of
  the mean, against 0.35 between two seeds at 64 spp), so positions and normals turn together. The blob turned by +40°
  seen from azimuth 20° has the silhouette of the unturned blob seen from azimuth −20° (IoU 1.000; 0.845 for +60°): a
  positive angle increases the azimuth of the object's points.
- Blender against GoLD_rayt, the blob turned by +40°: silhouette IoU 0.998 at 128 px, mean luminance ratio 0.999.

### Blender instead of GoLD_rayt (`bcompare`, `bcalib`, `btime`)

GoLD_rayt renders a training view in about 20 s on the CPU. Blender Cycles takes 2.3 s on the Quadro M4000 (CUDA;
OptiX 2.5 s, Blender's CPU 7.8 s), 512 spp at 256 px.

The two were compared on the static test views of gloss_percept (GoLD_rayt at 1024 spp and its second seed), on the
pixels fully covered by the object:

| | Mean luminance | Highlights (brightest 5%) | Peaks (0.5%) | Mean \|ΔY\| / mean Y | Same, two GoLD seeds |
|---|---|---|---|---|---|
| Matte blob | 1.000 | 0.99–1.00 | 0.97–0.99 | 0.02 | |
| Coated, Principled as it is | 1.59–1.95 | 1.11–1.34 | 1.01–1.15 | 0.60–0.95 | 0.03–0.13 |
| Coated, base colour 0.092 | 0.99–1.03 | 0.99–1.05 | 0.99–1.10 | 0.04–0.12 | 0.03–0.13 |

Ratios are Blender / GoLD_rayt; sphere and blob with coat 0.05 and blob with coat 0.15, two views each.

- Geometry, camera, environment orientation and intensity agree: the matte object matches.
- GoLD_rayt's coat sums the walks between coat and base exactly (pbrt-v4's LayeredBxDF), so light trapped under the
  coat darkens the base. Blender's Principled coat only scales the base by the coat's albedo, and the body comes out
  1.6–1.9 times too bright while the reflections match.
- Setting Principled's base colour to 0.092 (fitted per condition: 0.089–0.094) brings the difference to the level of
  GoLD_rayt's own noise. The fit is for this base (albedo 0.2) and coat (IOR 1.5, roughness 0.05–0.15).

### Data rendered

| Condition | Views | Time | Checks ([`check_data.py`](../gloss_percept/check_data.py) `--pattern "t_*[0-9].pfm"`) |
|---|---|---|---|
| blob1, coat 0.05, sweep 60° | 150 train, 30 test, 30 test_seed2 | 9.6 min (Blender, CUDA) | No non-finite or negative pixels. Fireflies 7.6–9.6 per view (GoLD_rayt's static data: 8.6–8.7). Test frame 18 is flagged as bright in both seeds: a lamp's reflection crosses the view in frames 15–21 |
| bunny, coat 0.05, sweep 60° | same | 7.4 min | No non-finite or negative pixels. Fireflies 12–15 per view, 76% of them at the same pixels in the other seed (blob1: 92%): mostly sparkles of the scan's fine bumps, not noise |
| bunny, coat 0.05, sweep 60°, textured base (`__tex`) | same | 7.5 min | As the plain bunny |

### The bunny (2026-11-28)

The blob turned out to give too few cues to its motion (below): it is smooth, almost round and uniform, so its surface
can slide over itself and still fit the images. The Stanford bunny is asymmetric in every direction, which pins the
rotation through the silhouette, and has curvatures from the ears to the back.

- Mesh ([`make_bunny.py`](make_bunny.py)): `bun_zipper.ply` of the Stanford 3D Scanning Repository (kept outside the
  repository), its five holes closed with fans, centred on its bounding box and scaled to the size of blob1 (largest
  side 0.43 m). The scan's fine bumps stay: they break the highlights into many small ones.
- Material: the same Blender parameters as the blob (coat roughness 0.05, IOR 1.5, Principled base 0.092). New
  conditions are not matched to GoLD_rayt: there is no GoLD_rayt data to compare them with.
- Textured base (`views --texture noise`): Blender's noise in object coordinates (scale 15 per metre, detail 2), its
  Fac mapped from 0.3–0.7 to base × 0.2–1.8. The pattern turns with the object and anchors the motion for the model
  and for observers. It is drawn by Blender only.

![Plain and textured bunny](results/bunny_stimuli.png)

*Test view, frames 0, 10, 18 and 29. Top: plain base; bottom: textured base.*

## Training on this data

`train_dynamic.py` now takes `--color-mode`, `--loss-knee` and `--bg` as `train.py` does, so the linear data is
trained and scored in the same encoding as the static gloss runs. It also writes `test_sequence.gif`, the fixed test
view in time order (truth | render).

Smoke test on blob1, coat 0.05 (`--color-mode linear-srgb --bg 0.15 0.15 0.15 --init-extent 0.3`, deformation from
iteration 1000 as in the earlier dynamic runs): 1,500 iterations in 4.6 min (185–320 ms per iteration, 2.9 GB),
test PSNR 30.3 dB, a blurred blob without highlights at this length. Loading, loss, evaluation and outputs work.
Starting the deformation at iteration 100 instead pushed every Gaussian out of view (median offset 3.7 m), the failure
already known from the 4DGS experiments: before a rough shape has formed, an empty image beats it.

### Official code: 4DGS-DR (3DGS-DR with the deformation field of Deformable 3D Gaussians)

The compiled rasterizers are far faster than this repository's PyTorch one, so the long runs use official code, kept
outside the repository (3DGS-DR has no licence file; the rasterizers carry the Inria research licence). Both codes are
already built for sm_52 in the conda environment of the R3DG experiment (Python 3.7, torch 1.12.1 + cu116).

- Data: `to_png.py ... --src-root data/gloss_motion --dst-root data/gloss_motion_png` writes the display-referred copy
  (as for 3DGS-DR in gloss_percept; Blender's premultiplied renders are divided by the coverage, `time` is kept).
- Vanilla dynamic baseline: the official Deformable 3D Gaussians (Yang et al., CVPR 2024), in `D:\dgs_work`.
- 4DGS-DR: a copy of 3DGS-DR (`D:\3dgsdr_work\3DGS-DR-deform`, run with `run_deform.bat`) with Yang et al.'s
  deformation network. With `--deform --is_blender`, the Gaussians are moved to each frame's time before rasterizing,
  and the normals (shortest axes) are taken from the moved Gaussians, so they turn with the object while the cube map
  stays fixed in the world. The first 3,000 iterations (3DGS-DR's vanilla stage) are the warm-up. The base colour is
  still per-Gaussian SH, so diffuse shading stays attached to the surface; only the reflection slides.
- Trial, 4,000 iterations: 40 it/s before the deformation starts and 8–15 it/s after it (Quadro M4000); saving and
  `eval.py` with the deformation work. At this length the render is still a blurred blob without highlights.

### Results on blob1, coat 0.05: vanilla Deformable 3DGS and 4DGS-DR

| | Deformable 3DGS (vanilla) | 4DGS-DR |
|---|---|---|
| Schedule | Official defaults: 40,000 iterations, deformation from 3,000 | 3DGS-DR's: 61,000 iterations, deformation from 3,000 |
| Time (Quadro M4000) | 1 h 36 min (9 it/s after the warm-up, with a test evaluation every 1,000 iterations) | 2 h 15 min (7 it/s after the warm-up) |
| Gaussians | 45,415 | 38,485 |
| Test PSNR, whole image on black | 30.9 (31.0 at 35–39k) | 30.3 (`eval.py`: SSIM 0.925, LPIPS 0.091; peak 30.7 at 30k) |
| Training PSNR | 34.6 | 35.6 |

Test views are the fixed observer camera at the 30 intermediate times. Both fit the training views (one per time)
better than the test view.

![Truth, Deformable 3DGS and 4DGS-DR](results/blob1_r0.05_frames.png)

*Fixed test view, frames 0, 10, 18 and 29. Rows: truth, vanilla Deformable 3DGS, 4DGS-DR. Over time:
[`results/blob1_r0.05.gif`](results/blob1_r0.05.gif).*

Gloss cues ([`eval_png.py`](../gloss_percept/eval_png.py), display values on black, [`results/png_blob1_r0.05.json`](results/png_blob1_r0.05.json)):

| | Truth | Other seed | Deformable 3DGS | 4DGS-DR | Static 3DGS-DR (gloss_percept) |
|---|---|---|---|---|---|
| Found | 1.00 | 1.00 | 0.77 | 0.77 | 0.91 |
| Blobs (render / truth) | 1.00 | 1.00 | 0.60 | 0.60 | 0.86 |
| Sharpness | 1.00 | 0.98 | 0.15 | 0.18 | 0.47 |
| Skew | 0.42 | 0.42 | −0.12 | −0.12 | 0.36 (truth 0.66) |
| p99 − median | 0.256 | 0.256 | 0.163 | 0.169 | 0.259 (truth 0.307) |
| Object PSNR (display) | | 43.1 | 25.8 | 25.3 | 28.6 |

The static column is a different data set (many views of a still object) and is only a reference.

- The reflection model brings nothing here: 4DGS-DR scores like the vanilla model on every cue, while on the still
  object 3DGS-DR had lifted "found" from 0.11 to 0.91 and the sharpness from 0.05 to 0.47.
- 4DGS-DR's cube map again holds the lamps of the probe, recovered from the reflections. The highlights on the object
  are faint and smeared in both models: the window's sharp reflection that slides over the left of the object in frames
  10–20 is missing, and the shape's relief is softened.

#### The deformation does not turn the object ([`deform_rotation.py`](deform_rotation.py))

The Gaussians are moved to each time with the trained network and compared with themselves at t = 0.5, where the truth
has turned by 60 (t − 0.5) degrees about the vertical axis ([`results/rotation_blob1_r0.05_dgs.txt`](results/rotation_blob1_r0.05_dgs.txt),
[`results/rotation_blob1_r0.05_dr.txt`](results/rotation_blob1_r0.05_dr.txt)):

| t | Truth | Positions: vanilla / DR | Orientations: vanilla / DR | Normals off the truth's turn: vanilla / DR |
|---|---|---|---|---|
| 0.0 | −30.0° | −19.9° / −19.0° | −2.2° / −6.0° | 26.5° / 22.2° |
| 0.2 | −18.0° | −12.1° / −11.2° | −1.5° / −3.5° | 14.9° / 12.9° |
| 0.8 | +18.0° | +12.3° / +11.6° | +2.1° / +3.5° | 14.5° / 12.9° |
| 1.0 | +30.0° | +20.6° / +19.2° | +3.9° / +7.1° | 25.5° / 21.7° |

- In both models the positions turn by about two thirds of the truth (64–68%), and the outer shell, which is the
  visible surface, least: at t = 1, 15–17° of 30° for the outermost tenth of the Gaussians that are off the axis,
  against 23–25° for the inner quarter.
- The orientations turn by 10% of the truth in the vanilla model and 22% in 4DGS-DR. The reflection pulls them a
  little, but the normals that 4DGS-DR reflects about stay almost fixed in the world.
- With a uniform base colour nothing in the images pins a point of the surface: the surface can slide over itself and
  the frames still fit (the aperture problem of an untextured object). Nothing ties the rotation of a Gaussian to the
  motion of its neighbours either: the network outputs dq independently of dx.
- The reflections are then computed with wrong normals, and the cube map and the per-Gaussian base colour absorb what
  they can. This is a failure of the motion, not of the reflection model, and it bounds what a perceptual loss on the
  images can do as long as the motion is left free.
- Added 2026-11-28: the split of the render into its parts (below, "Where the highlights are") shows that this model's
  reflection part is empty (0.0003 of 0.55 inside the highlights). The base colour did not absorb "what it can" but
  everything.

A low-spp preview of the test view (glossy and matte blob side by side) is written by `make_motion.py preview`
(24 frames at 192 px and 128 spp: 3.3 min).

## The textured bunny: pinning the motion and the normals (2026-11-28)

All runs: `bunny__coat_r0.05__sweep60__tex`, display-referred PNGs, 4DGS-DR (`D:\3dgsdr_work\3DGS-DR-deform`), Quadro
M4000.

### 4DGS-DR as it was: positions right, normals wrong

Run with 3DGS-DR's schedule (61,000 iterations, deformation from 3,000), stopped at 30,000 once the problem was clear.

| Iteration | Positions at t = 0 / 1 (truth ∓30°) | Orientations | Normals off the truth's turn | Test PSNR |
|---|---|---|---|---|
| 7,000 | about ∓29° | about ∓11° | 22° | |
| 15,000 | about ∓29° | about ∓11° | 27° | 29.6 (10k) |
| 30,000 | −29.0° / +28.9° | −10.8° / +12.4° | 30° | 31.6 |

- The texture and the silhouette pin the positions: they turn by 97% of the truth from 7,000 iterations on (the blob:
  two thirds).
- The orientations follow by about 40%, and the normal error grows during training.
- Cause: the deformation network also changes the sizes (median |Δsize| / size of 1.8, 1.1 and 1.1 on the three axes).
  3DGS-DR takes the shortest axis as the normal, and for 30% of the opaque Gaussians the shortest axis is a different
  one at t = 0 or 1 than at t = 0.5. The Gaussians are not flat either (shortest / middle size 0.36), so the shortest
  axis is weakly defined to begin with.

### What existing methods do

Collected before changing the code (see also [`literature.md`](literature.md)):

| Problem | Existing answer | Source |
|---|---|---|
| Sizes that change with time make the normal axis switch | Stated as a failure of rotation-only normal transport when the relative axis lengths change | SpectroMotion (Fan et al., CVPR 2025) |
| | Sizes constant over time | Dynamic 3D Gaussians (Luiten et al. 2024), Shape of Motion, MoSca, SC-GS (paper) |
| The shortest axis is not a normal unless the Gaussian is flat | A loss on the shortest size; or a fixed normal axis with zero thickness | PGSR, NeuSG (weight 100); Gaussian Surfels, 2DGS |
| Nothing ties a Gaussian's rotation to the motion of its neighbours | Local rigidity: the rotation must carry the offsets to the k nearest neighbours; or control points with skinning | Dynamic 3D Gaussians (k = 20, weights exp(−2000 d²), loss weight 4; without it the tracking error doubles); SC-GS |
| Reflections fitted before shape and motion exist | Reflections switched on late (9,000 iterations) | SpectroMotion, ReflFlow |

3DGS-DR itself has no loss on normals or flatness: its normals are shaped only by the gradient through the cube map.
No paper was found that treats the switching of the shortest axis directly.

### Changes to 4DGS-DR

Options added to the copy's `train.py` (the copy stays outside the repository):

| Option | What it does |
|---|---|
| `--no_deform_scale` | The deformation's size output is ignored: sizes, and with them the normal axis, are fixed over time |
| `--lambda_flat 100` | Mean shortest size as a loss, from iteration 3,000 |
| `--lambda_rigid 4` | Local rigidity between the canonical space and the frame's time (k = 20 canonical neighbours, 8,192 Gaussians per iteration; the canonical side is detached, so the loss ties the deformation's rotation output to its position output) |
| `--init_until_iter 9000 --longer_prop_iter 6000` | Reflections from 9,000 iterations; 3DGS-DR's normal propagation keeps its length (9,000–30,000), 67,000 iterations in all |
| `--stop_at`, `--finetune_from` | Stop with a checkpoint under the full run's schedules; continue from a saved model |

### Result

51 min to 15,000 iterations (trial), then 3 h 19 min to 67,000. 63k Gaussians.

| Iteration | Positions at t = 0 / 1 | Orientations | Normals off the truth's turn | Axis switches | Test PSNR |
|---|---|---|---|---|---|
| 7,000 | −29.6° / +25.0° | −24.1° / +20.2° | 6.1° / 8.3° | 0% | |
| 15,000 | −26.7° / +27.3° | −25.6° / +26.6° | 5.1° / 4.6° | 0% | 29.7 (10k) |
| 30,000 | −29.3° / +29.3° | −25.8° / +25.8° | 5.8° / 5.7° | 0% | 31.7 |
| 45,000 | −29.4° / +29.4° | −25.7° / +25.1° | 6.7° / 6.8° | 0% | 32.0 (40k) |
| 67,000 | −29.4° / +29.4° | −25.4° / +24.5° | 7.0° / 7.3° | 0% | 32.05 (SSIM 0.950, LPIPS 0.048) |

(7,000 and 15,000 were saved right after an opacity reset and are measured with `--min-opacity 0.0099`;
[`results/rotation_bunny_tex_dr2_*.txt`](results).)

- The orientations turn by 82–86% of the truth (before: about 40%) and the normal error is 5–7° (before: 30°), at
  the same or slightly better PSNR (32.05 against 31.60 at 30,000 before).
- The last 15% of the orientation did not close, and the normal error crept from 5° to 7° after 30,000.
- The flatness weight of 100 is stronger than needed: shortest / middle size falls to about 0.001 within 2,000
  iterations. It did not hurt the images, but the number of Gaussians peaked at 88k and the run slowed to 3.5–4.5 it/s.

![Truth, 4DGS-DR as it was, 4DGS-DR with pinned motion and normals](results/bunny_tex_r0.05_frames.png)

*Fixed test view, frames 0, 10, 18 and 29. Rows: truth; 4DGS-DR as it was (30,000 iterations); with the changes
(67,000). Over time: [`results/bunny_tex_r0.05.gif`](results/bunny_tex_r0.05.gif).*

Gloss cues ([`results/png_bunny_tex_r0.05.json`](results/png_bunny_tex_r0.05.json)):

| | Truth | Other seed | As it was (30k) | With the changes (67k) |
|---|---|---|---|---|
| Found | 1.00 | 0.97 | 0.79 | 0.83 |
| Blobs (render / truth) | 1.00 | 1.00 | 0.46 | 0.61 |
| Sharpness | 1.00 | 0.75 | 0.08 | 0.12 |
| p99 − median | 0.363 | 0.364 | 0.300 | 0.304 |

- In the GIF the change is clearly visible: the surface turns as one piece and the shading stays on the shape. The
  cues understate it.
- The truth carries fireflies and real sparkles of the scan's bumps (12–15 per view), which twinkle over time. The
  sharpness and the visible-difference score count them as sharp highlights, so both read worse than the renders look:
  even the truth with another noise seed reaches only 0.75 in sharpness. What remains by eye is a somewhat lower gloss.

### A visible-difference loss ([`vdp_loss.py`](vdp_loss.py))

Render and truth share shape, light and view. For such pairs a visible-difference predictor (HDR-VDP-3) predicted how
discriminable two glosses are (Cheeseman et al.; the image statistics and learned gloss predictors do not qualify, see
[`literature.md`](literature.md)). `vdp_loss.py` is the achromatic, still-image pathway of ColorVideoVDP (Mantiuk et
al. 2024, MIT; its package needs Python 3.9 and PyTorch 1.13), rewritten for PyTorch 1.12: display model, Laplacian
pyramid, contrast, castleCSF sensitivity, mutual masking, pooling to JOD. It pools over the object instead of the whole
image and pads by replication. Viewing: 24 inch full HD at 0.6 m (37.8 pixels per degree). The package's sensitivity
table and parameters are read from `D:\assets\cvvdp`.

Check on images (30 test views; JOD: 10 is no visible difference; [`results/vdp_bunny_tex_r0.05.json`](results/vdp_bunny_tex_r0.05.json)):

| Image against the truth | JOD | L1 |
|---|---|---|
| Truth, other noise seed | 8.88 | 0.0055 |
| Truth blurred, σ 0.5 px | 9.42 | 0.0081 |
| Truth blurred, σ 1 px | 8.36 | 0.0213 |
| Truth blurred, σ 2 px | 6.75 | 0.0349 |
| 4DGS-DR as it was (30k) | 7.56 | 0.0247 |
| With the changes (67k) | 7.74 | 0.0234 |

- The order follows the blur, and the renders sit between a blur of 1 and 2 px.
- Optimising the pixels of a render directly brings 10 − JOD from 1.93 to 0.03, and L1 falls with it; the gradients
  are finite, also at identical images. 48 ms per forward and backward on the CPU.
- Rendering noise alone costs 1.1 JOD, which is the ceiling for a model.

Fine-tuning the 67,000-iteration model with this loss added (`--finetune_from 67000 --lambda_vdp 0.0025`, the weight
at which its gradient on the image equals L1's) was stopped after 5,000 iterations: test JOD 7.743 → 7.744, sharpness
0.123 → 0.126, PSNR 32.05 → 31.99. In that run the loss was pooled over the whole image, not the object: the reader
composites the RGBA images and dropped the coverage (fixed afterwards in `utils/camera_utils.py`).

### Where the highlights are ([`render_parts.py`](render_parts.py))

The image of 4DGS-DR is (1 − r) · base + r · reflection. The base is split by rendering it again without the higher
SH coefficients. Mean display value inside the truth's highlights (the brightest 5% of the object in each view), test
views:

| Model | Truth | Render | Reflection | View-dependent colour | Constant colour | JOD test / train |
|---|---|---|---|---|---|---|
| Blob, 4DGS-DR (61k) | 0.642 | 0.549 | 0.0003 | 0.023 | 0.526 | 6.56 / 8.13 |
| Bunny, as it was (30k) | 0.725 | 0.646 | 0.0000 | 0.022 | 0.623 | 7.56 / 7.95 |
| Bunny, with the changes (67k) | 0.725 | 0.652 | 0.006 | 0.028 | 0.618 | 7.74 / 8.21 |

(JOD on 30 test views and 30 training views, both pooled over the object;
[`results/parts_*.json`](results).)

![Parts of the render](results/parts_bunny_tex_dr2_frames.png)

*Bunny with the changes, test frames 0, 10, 18 and 29. Rows: truth, render, reflection part, view-dependent colour
(× 4), constant colour.*

- The reflection part is empty in all three models: at most 1% of the highlights' brightness (3% on training views of
  the last model). The reflection strength starts at 0.001. Share of the opaque Gaussians above
  0.02, the level from which 3DGS-DR treats a Gaussian as reflective: static 3DGS-DR on the blob 24% at 7,000
  iterations and 58% at the end (mean strength 0.19); dynamic blob 7% at the end (0.018); bunny as it was 3% at
  30,000 (0.007); bunny with the changes 15% at 30,000 and 28% at 67,000 (0.075), still rising. With right normals the
  reflections start to be used, but far more slowly than on the still object. These "4DGS-DR" models are, in effect,
  vanilla dynamic models with a cube map they do not use, which is why 4DGS-DR scored like the vanilla model on the
  blob.
- The highlights are in the constant colour: bright patches attached to the surface where highlights are on average,
  with a small view-dependent correction (4%). Such highlights turn with the object instead of sliding over it, which
  is the look the literature calls matte in motion, and they are too dim (0.65 against 0.73).
- So the gain of the changes above is a gain in shape and motion, not in reflections, and the diagnosis written for
  the blob ("the reflections are computed with wrong normals") was incomplete: the reflections are hardly computed
  at all.
- A loss between images cannot move this. The representation has two ways to draw a highlight, and training takes the
  one that does not slide. On the still object 3DGS-DR did use its reflections (gloss_percept), so the question is
  what in the dynamic setting keeps the reflection strength at zero: one view per time, normals that are wrong while
  the motion forms, or a base colour that has already absorbed the highlights when the reflections start.

### An appearance-only stage does not move the highlights into the reflections

What the dynamic specular methods do instead of waiting for the reflection strength to grow: a view-independent base
colour, geometry and motion fixed first, and a stage that trains only the appearance (SpectroMotion, ReflFlow;
Ref-Gaussian re-initialises colour and reflection strength at its switch). 3DGS-DR itself relies on an SH-0 base for
its first 10,000 iterations and on perturbing the colours every 1,000 iterations (`dist_color`); delaying the
reflections to 9,000 above left only 1,000 of those iterations.

Stage tried on the 67,000-iteration model (`--finetune_from 67000 --appearance_only --dist_color_until 75000
--refl_floor 0.01`, 12,000 iterations, 20 min at 10 it/s): positions, sizes, rotations, opacities and the deformation
frozen; trained are the base colour at SH degree 0, the reflection strength (raised to at least 0.01) and the cube
map; colours perturbed every 1,000 iterations for the first 8,000.

| | Before (67k) | After the stage (79k) |
|---|---|---|
| Reflection part inside the truth's highlights, test / train views | 0.006 / 0.024 | 0.010 / 0.033 |
| Constant colour there, test views | 0.618 | 0.634 |
| Gaussians with reflection strength above 0.02 (mean strength) | 28% (0.075) | 39% (0.127) |
| JOD, test views | 7.74 | 7.49 (base colour without view dependence) |

([`results/parts_bunny_tex_dr2_app.json`](results/parts_bunny_tex_dr2_app.json).) The reflection strength rises, but
the reflection part of the image stays at 1–2% of the highlights: where the strength is high the cube map is dark, so
the reflection term is used to darken, not to draw highlights. After each perturbation the colours return to the
painted-on solution within the next 1,000 iterations. With geometry and motion right and frozen, the convex mix
(1 − r) · base + r · reflection with a cube map limited to 0–1 still does not take up the highlights: a clear coat is
a bright reflection added on top of a dark base, which this mix can only reach with a large r and an almost black
map.

### Additive shading does not either, and why: the normals are 28° off the surface

Shading replaced by the appearance model of the closest published setup (Hirai et al. 2026, a rigid object moved
under fixed light): image = albedo × diffuse light(normal) + reflection(reflected ray), with the diffuse light (SH of
degree 2) and the reflection (the cube map, softplus, not limited to 1) shared by all Gaussians and the gloss uniform
(`--shading additive`). Same stage as above, colours restarted from one grey and the cube map from zero
(`--reinit_appearance`), 12,000 iterations, 20 min.

| | Mix, 67k | Mix, appearance stage | Additive, appearance stage |
|---|---|---|---|
| Reflection part inside the truth's highlights, test / train views | 0.006 / 0.024 | 0.010 / 0.033 | 0.005 / 0.011 |
| Colour attached to the surface there, test views | 0.618 | 0.634 | 0.637 |
| JOD, test views | 7.74 | 7.49 | 7.37 |

([`results/parts_bunny_tex_dr2_add.json`](results/parts_bunny_tex_dr2_add.json).) Restarted from grey, the albedo
paints the highlights back within 4,000 iterations and the cube map goes dark.

The measurement that explains all three ([`normal_error.py`](normal_error.py)): the Gaussians, moved to a time and
taken back to the object's frame with the true rotation, against the mesh the stimulus was rendered from.

| Model | Distance to the mesh, median (p90) | Normal against the mesh's vertex normal, median (quartiles) |
|---|---|---|
| Bunny as it was (30k) | 6.8 mm (15 mm) | 57° (38–74°), close to random axes (60°) |
| Bunny with the changes (67k) | 6.3 mm (18 mm) | 27° (12–54°) |

- The same at t = 0, 0.5 and 1 (27–29°): the normals turn rigidly, which is all that `deform_rotation.py` measures,
  but they are not the surface's normals. A reflected ray is off by twice the normal's error.
- It is not the scan's fine relief: the mesh's normals differ from their mean within 4 mm (two pixels) by 1.3°
  (median), and the error is the same against the smoothed normals.
- The flatness loss makes the Gaussians flat but nothing orients the flat side along the surface. In static 3DGS-DR
  the reflections themselves pull the normals (normal propagation); here they never took hold. The methods for
  dynamic scenes add a loss between the Gaussians' normals and the normals of the rendered depth (SpectroMotion,
  ReflFlow, 2DGS), which was left out above because the rasterizer has no depth output.
- With these normals the painted-on highlights are the best the model can do, for any shading formula and any loss.

Pixel by pixel on the test views ([`depth_normal_check.py`](depth_normal_check.py)), where overlapping Gaussians
average: the rendered normal map is 12.2° off the mesh (quartiles 7–21°), the normals of the rendered depth 13.6°
(8–22°), and the depth itself lies on the mesh (2.9 mm from the nearest vertex, about the vertex spacing). At 256 px
one pixel is 2 mm on the object, so 1 mm of depth noise turns a finite-difference normal by about 14°: the depth-normal
loss (implemented as `--lambda_normal`, not yet used in a run) would pull the normals towards a target that is no
better than they are.

### Upper bound: true normals, and how much of a highlight can be painted

True normals ([`oracle_normals.py`](oracle_normals.py), `--oracle_normals`): each Gaussian gets the mesh's normal at its
place, turned with the true rotation. The rendered normal map is then 6.2° off the mesh (the Gaussians lie 6–7 mm
around the surface, and the comparison itself has a few degrees of slack). Same additive appearance stage:

| Additive appearance stage | Its own normals | True normals |
|---|---|---|
| Reflection part inside the truth's highlights, test / train views | 0.005 / 0.011 | 0.013 / 0.017 |
| Reflection part on the rest of the object, test views | 0.006 | 0.004 |
| Colour attached to the surface inside the highlights, test views | 0.637 | 0.631 |
| JOD, test views | 7.37 | 7.35 |

- With true normals the reflection lands on the highlights (three times the value on the rest) and does so on test
  views as on training views. Right normals are necessary.
- They are not sufficient: the reflection still carries 2% of the highlights; the albedo paints the rest.

How good painting can be, from the truth alone ([`painted_bound.py`](painted_bound.py),
[`results/painted_bound.txt`](results/painted_bound.txt)): the mesh's vertices are projected into the 30 test frames
with the true rotation, and each surface point gets its mean over the sweep, the best value that can be attached to
it. Two definitions of a highlight: the brightest 5% of the object in a frame (as in `render_parts.py`; mostly broad
bright regions), and local highlights, pixels that exceed their surround (Gaussian, σ 3 px) by more than 0.08 (as
"found" in `eval_gloss.py`; the lamps' sharp reflections). The share is the part of the excess (over the rest of the
object, or over the surround) that painting reaches. For the candidates only the test view was rendered
(`make_motion.py views ... --splits test`, 1.5–2 min each).

| Stimulus (plain base, coat 0.05) | Sweep | Bright 5%: share painted | Local highlights: share painted |
|---|---|---|---|
| Sphere | 60° | 0.62 | 0.06 |
| Blob1 | 60° | 0.66 | 0.07 |
| Blob1 | 120° | 0.62 | 0.06 |
| Blob1 | 180° | 0.54 | 0.06 |
| Blob2 (twice the relief) | 60° | 0.63 | 0.09 |
| Blob2 | 180° | 0.53 | 0.08 |
| Bunny | 60° | 0.66 | 0.23 |
| Bunny | 120° | 0.63 | 0.18 |
| Bunny | 180° | 0.60 | 0.17 |
| Bunny, textured | 60° | 0.78 | 0.27 |

What the trained models render at the truth's local highlights (excess over the surround, as a share of the truth's;
test views; [`local_highlights.py`](local_highlights.py)):

| | Painted limit | Vanilla / 4DGS-DR as it was | With pinned motion | Truth, other noise seed |
|---|---|---|---|---|
| Blob1, 60° | 0.07 | 0.17 / 0.17 | | 0.99 |
| Bunny, textured, 60° | 0.27 | 0.35 | 0.40 | 0.88 |

- The broad bright regions can be painted (54–78%), and the models render them at exactly the painted value (bright
  5%: 0.549 of a painted 0.556 on the blob, 0.644–0.652 of 0.660 on the textured bunny).
- The sharp highlights cannot: on the smooth shapes painting reaches 6–9% at any sweep, so they slide already at 60°.
  On the bunny 17–27% stays in place: its bumps and edges hold highlights, which makes it the stimulus on which
  painting works best, not worst. A wider sweep hardly changes the sharp highlights; it mainly makes the broad
  regions harder to paint.
- The models render 17% (blob) and 35–40% (bunny) of the sharp highlights' excess: a little above painting, through
  the view-dependent colour, and far below the truth. This, not a small remainder, is the missing gloss.
- Rendering noise and sparkles cost 12% on the bunny (other-seed truth 0.88) and 1% on the blob.
- Consequences: the stimuli need no change for the highlights to slide; the blob shows it best. What the model lacks
  is a reflection that follows 1–3 px highlights, which needs normals well below the 6° that the "true normal" test
  reached with these Gaussians (6–7 mm around the surface), so that test bounds this geometry, not the method.

### Which metrics notice missing gloss ([`metric_table.py`](metric_table.py))

Controlled degradations of the truth's test frames, scored like the models. "Moving part × a" keeps a of the part of
each frame that moves over the surface (a = 0: everything attached to the surface, the painted picture; a = 1: the
truth). "Peaks × b" dims the local highlights to b of their excess without moving or blurring anything. LPIPS is the
VGG version of the 3DGS codes (lower is better); JOD is `vdp_loss.py`; "local hl" and "peak" are shares of the truth's
(excess at the local highlights; 99.9th percentile of the linear luminance). PSNR is listed because the field reports
it. All are per frame: none looks at time.

| Blob1, sweep 60° | LPIPS | JOD | PSNR | Local hl | Peak |
|---|---|---|---|---|---|
| Truth, other noise seed | 0.003 | 9.66 | 43.4 | 0.99 | 1.00 |
| Moving part × 0.75 / 0.5 / 0.25 | 0.004 / 0.017 / 0.047 | 9.13 / 8.07 / 7.19 | 37.9 / 31.9 / 28.4 | 0.78 / 0.57 / 0.35 | 0.77 / 0.58 / 0.44 |
| Moving part × 0 (painted) | 0.099 | 6.57 | 25.9 | 0.13 | 0.39 |
| Peaks × 0.8 / 0.6 / 0.4 | 0.001 / 0.005 / 0.013 | 9.53 / 9.03 / 8.57 | 43.7 / 37.7 / 34.2 | 0.85 / 0.70 / 0.55 | 0.82 / 0.67 / 0.54 |
| Blur, σ 0.5 / 1 / 2 px | 0.008 / 0.065 / 0.137 | 9.58 / 8.63 / 7.40 | 40.3 / 31.7 / 27.6 | 0.81 / 0.45 / 0.11 | 0.81 / 0.58 / 0.44 |
| Deformable 3DGS (40k) | 0.083 | 6.70 | 26.0 | 0.14 | 0.54 |
| 4DGS-DR (61k) | 0.091 | 6.55 | 25.6 | 0.14 | 0.56 |

| Bunny, textured, sweep 60° | LPIPS | JOD | PSNR | Local hl | Peak |
|---|---|---|---|---|---|
| Truth, other noise seed | 0.014 | 8.88 | 30.8 | 0.88 | 1.00 |
| Moving part × 0.75 / 0.5 / 0.25 | 0.004 / 0.016 / 0.043 | 9.33 / 8.53 / 7.86 | 37.7 / 31.7 / 28.2 | 0.82 / 0.64 / 0.45 | 0.83 / 0.67 / 0.55 |
| Moving part × 0 (painted) | 0.076 | 7.34 | 25.7 | 0.27 | 0.49 |
| Peaks × 0.8 / 0.6 / 0.4 | 0.002 / 0.007 / 0.019 | 9.55 / 9.00 / 8.47 | 40.1 / 34.1 / 30.6 | 0.84 / 0.69 / 0.53 | 0.85 / 0.71 / 0.59 |
| Blur, σ 0.5 / 1 / 2 px | 0.011 / 0.087 / 0.159 | 9.42 / 8.35 / 6.74 | 35.5 / 27.9 / 24.8 | 0.77 / 0.40 / 0.14 | 0.80 / 0.58 / 0.49 |
| 4DGS-DR as it was (30k) | 0.058 | 7.56 | 25.9 | 0.33 | 0.61 |
| With pinned motion (67k) | 0.049 | 7.74 | 26.3 | 0.39 | 0.69 |

([`results/metrics_blob1.json`](results/metrics_blob1.json), [`results/metrics_bunny_tex.json`](results/metrics_bunny_tex.json);
over time: [`results/variants_blob1.gif`](results/variants_blob1.gif),
[`results/variants_bunny_tex.gif`](results/variants_bunny_tex.gif), columns truth, painted, moving part × 0.5,
peaks × 0.6, model.)

![Truth, painted, moving part x 0.5, peaks x 0.6 and 4DGS-DR on the blob](results/variants_blob1_frames.png)

*Blob, frames 0, 10, 18 and 29. Rows: truth; painted (moving part × 0); moving part × 0.5; peaks × 0.6; 4DGS-DR.*

- On the blob the trained models score like the painted picture on every measure (LPIPS 0.083–0.091 against 0.099,
  JOD 6.6–6.7 against 6.57, local highlights 0.14 against 0.13): what they render is the truth with the moving part
  removed. On the bunny they sit near "moving part × 0.25".
- All three image metrics follow the loss of the moving part. None of them rates dimmer peaks as a large difference:
  highlights at 60% (a clear loss of gloss to the eye) give LPIPS 0.005–0.007 and JOD 9.0, on the bunny less than
  the difference between two noise seeds of the truth (0.014, 8.88). The gloss measures (local highlights, peak)
  show it directly.
- The models lose both: the moving part (local highlights 0.14–0.39) and the peaks (0.54–0.69 of the truth's).

### How much is the image resolution? ([`gloss_measures.py`](gloss_measures.py))

The eye forgave a highlight in a slightly wrong place (the models look clearly glossier than the painted picture,
which the position-strict metrics rate the same) but not a dimmer one. `gloss_measures.py` therefore also counts the
local highlights an image has of its own, wherever they are, and the peaks of the linear luminance, as shares of the
truth's.

The truth's highlights are at the limit of 256 px: the median blob is 1 px, 67–75% of the blobs are 1–2 px, and the
blobs of up to 3 × 3 px hold 46–68% of the highlight pixels. The rasterizer adds 0.3 px² to every Gaussian's screen
covariance (`forward.cu`), a blur of σ = 0.55 px that no training can undo.

| | At the truth's places | Own highlights: pixels | Excess | Blobs | Peak p99 | Peak p99.9 | Change over time |
|---|---|---|---|---|---|---|---|
| **Static blob** (90 views of a still object) | | | | | | | |
| Truth blurred with σ 0.55 px (the rasterizer's floor) | 0.73 | 0.79 | 0.67 | 0.56 | 0.89 | 0.80 | |
| Static 3DGS-DR (61k) | 0.53 | 0.88 | 0.74 | 0.86 | 0.86 | 0.79 | |
| **Turning blob** (one view per time) | | | | | | | |
| Truth blurred with σ 0.55 px | 0.76 | 0.81 | 0.69 | 0.51 | 0.94 | 0.76 | |
| Deformable 3DGS (40k) | 0.14 | 0.50 | 0.37 | 0.62 | 0.72 | 0.54 | 0.61 |
| 4DGS-DR (61k) | 0.14 | 0.57 | 0.43 | 0.58 | 0.74 | 0.56 | 0.72 |
| **Turning textured bunny** | | | | | | | |
| Truth blurred with σ 0.55 px | 0.70 | 0.77 | 0.63 | 0.55 | 0.90 | 0.76 | |
| 4DGS-DR as it was (30k) | 0.34 | 0.66 | 0.48 | 0.40 | 0.82 | 0.61 | 0.71 |
| With pinned motion (67k) | 0.39 | 0.76 | 0.57 | 0.57 | 0.83 | 0.69 | 0.76 |

- On the still object 3DGS-DR is at the rasterizer's floor in the amount of highlights (excess 0.74 against 0.67)
  and in the peaks (0.79 against 0.80): what it loses there is what a 0.55 px blur takes from 1 px highlights. This
  part is the resolution, and it is the same for any Gaussian method at 256 px. At 512 px the same highlights are
  2 px and the same blur takes little.
- The turning object loses about as much again: excess 0.37–0.57 and peaks 0.54–0.69 against a floor of 0.63–0.69
  and 0.76. This part is not the resolution.
- With pinned motion the bunny model is close to the floor in the amount of highlights (pixels 0.76 against 0.77,
  excess 0.57 against 0.63); what it lacks most is their place (0.39 against 0.70) and their peaks.

### Reproduction

```
# 4DGS-DR with pinned motion and normals (inside D:\3dgsdr_work, r3dg environment)
run_deform.bat train.py -s <repo>\data\gloss_motion_png\bunny__coat_r0.05__sweep60__tex -m output\gm_bunny_r0.05_tex_dr2 ^
    --eval --iterations 61000 --deform --is_blender --no_deform_scale --lambda_flat 100 --lambda_rigid 4 ^
    --init_until_iter 9000 --longer_prop_iter 6000
run_deform.bat eval.py --model_path output\gm_bunny_r0.05_tex_dr2 --iteration 67000 --save_images
# motion and normals (CPU), parts (GPU, under a minute), visible difference and cues (CPU)
python experiments/gloss_motion/deform_rotation.py D:/3dgsdr_work/output/gm_bunny_r0.05_tex_dr2 67000
run_deform.bat <repo>\experiments\gloss_motion\render_parts.py --model_path output\gm_bunny_r0.05_tex_dr2 --iteration 67000 --out <prefix>
python experiments/gloss_motion/vdp_loss.py bunny__coat_r0.05__sweep60__tex "label=<render dir>" ...
python experiments/gloss_percept/eval_png.py bunny__coat_r0.05__sweep60__tex --dr "label=<render dir>" ... ^
    --png-root data/gloss_motion_png --src-root data/gloss_motion --out <json>
```

## Literature

[`literature.md`](literature.md) collects what gloss perception says a "same material in motion" reconstruction must
keep: highlights that slide over the surface, congruent with the shape and shading, with the specular flow that follows
from curvature, and contrast, coverage and sharpness. Image statistics such as skewness are not the cue, and the
learned predictors of gloss (all static) are blind to highlight congruence. No study measured how large errors of
highlight position or motion may be for two moving objects to look like the same material.

## Next

- The stimuli stay: sharp highlights already slide at a 60° sweep (painting reaches 6–9% on the blob), and wider
  sweeps add little. The textured blob would show sliding best; the bunny pins the motion best.
- The missing gloss is the sharp highlights (17–40% rendered). Following them needs normals to a few degrees at the
  pixel level; now 12° for the normal map, and the Gaussians lie 6–7 mm around the surface. Candidates from the
  literature: surfels with a depth-normal loss (2DGS; Ref-Gaussian reports 2° on static scenes), at a resolution where
  finite-difference normals are usable (at 256 px they are 14° off).
- `vdp_loss.py` (pooled over the object), the additive shading and the appearance stage are in place for when the
  geometry allows reflections.
- Evaluation: use the local-highlight share next to JOD; read scores against the other-seed truth (fireflies and
  sparkles cost 12% on the bunny).
- The tolerance for highlight errors in motion (how far from the truth still looks like the same material) is not in
  the literature and stays a question for an observer experiment.
