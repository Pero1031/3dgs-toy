# Translucency in motion: a translucent object that turns under a fixed light

Problems found and what is still open: [`problems.md`](problems.md). Literature: [`4dgs_literature.md`](4dgs_literature.md).

Does a deformation-field 4DGS keep the look of a translucent object that moves? Code in
[`experiments/trans_motion`](../experiments/trans_motion); stimuli are made with
[`experiments/gloss_motion/make_motion.py`](../experiments/gloss_motion/make_motion.py) (Blender, GPU).

## Key points

1. **Still frames keep the look; the motion does not.** With a turn of 180°, the reconstructions of an opaque and of a
   translucent bunny match the truth in shading contrast and shadow-side brightness, and the two materials stay
   apart. In the video the bumps of the surface swim.
2. **Why.** A Gaussian's colour is fixed over time, but under a fixed light the brightness of a surface point changes
   as the object turns. The image loss looks at each frame alone and never at where a surface point went, so the
   error of the missing shading flows into the only thing that can change over time: the positions. The Gaussians
   turn by 31–42° where the object turns by 90°, and the bumps are redrawn by other Gaussians from frame to frame.
3. **The bumps are a texture that does not last.** Their shading pattern stays on the surface over 6° (correlation
   0.85) but is half gone after 25°, because the lit and the shaded side of a bump swap. So a Gaussian of fixed
   colour can carry a bump for 20–25° and then has to hand it over.
4. **A shading fixed in the world removes the need to cheat.** Colour = the Gaussian's colour × S(world position,
   world normal), S a small MLP. With the true motion given, the look and the motion of the bumps both come closer to
   the truth than the free 4DGS. For a translucent object the normal alone is not enough (it makes the object look
   opaque); the position is needed.
5. **Learning the motion together with the shading does not work.** With S and a learned deformation the Gaussians
   still turn by 36–44°; a local-rigidity loss makes them turn less (26–30° at 20,000 iterations, stopped). The
   literature agrees: no method read learns free motion and shading together; rigid objects are solved with one pose
   per frame, estimated sequentially ([`4dgs_literature.md`](4dgs_literature.md)).
   With one rigid pose per time, estimated in the order of time with the object's mask and a smoothness term, the
   rotation comes out within 0.1° and the result reaches that of the true motion.
6. **The usual metrics miss it or point the wrong way.** On a pair with about the same per-frame error, LPIPS and
   t-LPIPS prefer the reconstruction whose detail swims; the flow error (tOF) and a visible-difference metric notice.

## Setup

- Stanford bunny, uniform white, lit from behind. Two materials: opaque (`sss_d0`) and translucent (`sss_d80`).
  The object turns about the vertical axis by 60° or 180° during the sequence; 150 training views (one camera per
  time), 30 test frames from one fixed camera, plus the test frames with another noise seed (the floor).
- Training: official Deformable 3D Gaussians (Yang et al., CVPR 2024), 40,000 iterations, Quadro M4000 8 GB.
- Display: sRGB(linear × 0.6). All measures are taken on display values, on the pixels the object fully covers.

Measures (chosen for the question; PSNR is not used):

| Measure | What it is | Why |
|---|---|---|
| contrast | SD / mean on the object | low shading contrast is a main image cue to translucency |
| dark 10% | 10th percentile / mean | the shadow side fills in when light passes through |
| sharpness | mean gradient magnitude | scattering blurs the shading of bumps |
| change | mean \|truth − x\| / mean truth | the other noise seed gives the floor |
| detail motion | see below | whether the bumps travel with the object |

## 1. Before training: what a colour attached to the surface would keep ([`painted_trans.py`](../experiments/trans_motion/painted_trans.py))

Each surface point (a mesh vertex, turned with the true rotation) gets its mean over the sweep. This is what the model
could do at best if its Gaussians followed the surface.

| 180° | contrast | dark 10% | sharpness | change |
|---|---|---|---|---|
| opaque, truth | 0.682 | 0.297 | 0.0285 | |
| opaque, painted | 0.483 | 0.409 | 0.0284 | 34.9% |
| translucent, truth | 0.526 | 0.374 | 0.0199 | |
| translucent, painted | 0.387 | 0.498 | 0.0200 | 25.5% |

The prediction was that the opaque object would come out looking translucent. It did not (next section): the Gaussians
do not follow the surface.

## 2. Reconstructions ([`recon_cues.py`](../experiments/trans_motion/recon_cues.py))

The official defaults collapsed in 3 of 4 runs: at iteration 3,000 the deformation network outputs a size change of
−0.25 to −0.35 against Gaussian sizes of about 0.012, the sizes become negative, nothing renders and no gradient
remains. The 180° runs therefore ignore the size output (`--no_deform_scale`); the 60° translucent run survived with
the defaults.

| 180°, 40,000 iterations | contrast | dark 10% | sharpness | change | noise |
|---|---|---|---|---|---|
| opaque, truth | 0.682 | 0.298 | 0.0285 | | 1.4% |
| opaque, 4DGS | 0.682 | 0.301 | 0.0280 | 8.6% | |
| translucent, truth | 0.526 | 0.374 | 0.0200 | | 2.5% |
| translucent, 4DGS | 0.527 | 0.368 | 0.0188 | 5.2% | |

On a scale from the opaque truth (0) to the translucent truth (1), contrast is 0.00 for the opaque and 0.99 for the
translucent reconstruction. At 60° the translucent reconstruction also matches (contrast 0.555 against 0.554, change
3.1% against a floor of 2.6%).

The Gaussians' positions turn by −41…+36° (translucent) and −42…+31° (opaque) where the truth turns by ∓90°; their
orientations by 6° at most ([`deform_rotation.py`](../experiments/gloss_motion/deform_rotation.py)).

![Truth and reconstruction, opaque and translucent](../experiments/trans_motion/results/recon_sweep180_frames.png)

*Rows: opaque truth, opaque 4DGS, translucent truth, translucent 4DGS. Video:
[`recon_sweep180.gif`](../experiments/trans_motion/results/recon_sweep180.gif) (left truth, right 4DGS).*

## 3. The bumps swim ([`detail_motion.py`](../experiments/trans_motion/detail_motion.py))

Detail = display value minus its Gaussian blur (σ 4 px). The mesh's visible vertices are turned at f × the true speed
and projected into two test frames; r(f) is the correlation of the detail between the frames along that
correspondence. f = 1 is the true rigid motion.

| consecutive frames (6.2°) | best f | best f per frame pair (10–90%) | r(1) |
|---|---|---|---|
| opaque, truth | 1.00 | 0.90–1.01 | 0.85 |
| opaque, 4DGS | 0.75 | 0.45–0.96 | 0.58 |
| translucent, truth | 0.95 | 0.80–1.00 | 0.78 |
| translucent, 4DGS | 0.75 | 0.55–0.90 | 0.62 |

Over longer spans the detail of the reconstruction is in the right place (best f 0.95–1.0 from 12° on): the bumps do
not lag as a whole, their motion from frame to frame is irregular and their shape is not kept.

How long the truth's own bump pattern stays on the surface (opaque): r(1) = 0.85 at 6°, 0.67 at 12°, 0.43 at 25°,
0.28 at 50°.

![Correlation of the detail against the assumed speed](../experiments/trans_motion/results/detail_motion_sss_d0__sss_d80__sweep180.png)

Whether this measure tracks how strong the artefact looks to observers has not been tested.

## 4. A shading fixed in the world

### Upper bound from the truth alone ([`shading_field.py`](../experiments/trans_motion/shading_field.py))

With the true motion, the display value of a surface point is fitted as a function of its world position x and world
normal n (small MLPs; fitted on the even test frames, judged on the odd ones).

| 180° | opaque: contrast | opaque: change | translucent: contrast | translucent: sharpness | translucent: change |
|---|---|---|---|---|---|
| truth | 0.685 | | 0.527 | 0.0200 | |
| painted (no dependence on the world) | 0.491 | 35.5% | 0.393 | 0.0231 | 26.1% |
| S(n) | 0.673 | 12.9% | 0.522 | 0.0354 | 17.8% |
| S(x) | 0.669 | 20.7% | 0.527 | 0.0219 | 14.1% |
| S(x, n) | 0.681 | 4.9% | 0.524 | 0.0222 | 4.5% |
| S(x, n, place on the object) | 0.682 | 4.0% | 0.525 | 0.0192 | 3.2% |

S(n), which is what shading from normals and distant light gives, makes the translucent object look opaque: the bumps
come out 1.8× too sharp. The opaque object needs the normal most, the translucent one the position.

This is an upper bound (true mesh normals, true motion); the held-out frames lie 6° from fitted ones and share their
camera.

### In the model: true motion + S(x, n)

Changes to the official code are in
[`patches/deformable3dgs.patch`](../experiments/trans_motion/patches/deformable3dgs.patch):

- `--shading_field`: colour = SH colour × exp(MLP(x, n)); x the deformed position, n the Gaussian's shortest axis,
  signed outward at the canonical pose; 3 × 128 units, frequencies 1–8 on x and 1–2 on n, starts at 1.
- `--oracle_amplitude A`: the deformation is replaced by the true turn, A (t − 0.5) degrees about +y, from the first
  iteration (no warm-up, as nothing about the motion is learned).
- `--no_deform_scale`: the deformation's size output is ignored.
- `--lambda_rigid`: the local-rigidity loss of Dynamic 3D Gaussians (used in the next section).

| translucent, 180°, 40,000 iterations | contrast | dark 10% | sharpness | change | detail: best f per pair | detail: r(1) |
|---|---|---|---|---|---|---|
| truth | 0.526 | 0.374 | 0.0200 | (noise 2.5%) | 0.80–1.00 | 0.78 |
| 4DGS (learned motion, fixed colour) | 0.527 | 0.368 | 0.0188 | 5.2% | 0.55–0.90 | 0.62 |
| true motion + S(x, n) | 0.527 | 0.371 | 0.0196 | 3.6% | 0.89–0.95 | 0.84 |

r(1) above the truth's is probably the truth's render noise, which the reconstruction does not have (not checked).

![Truth, 4DGS, true motion with the shading field](../experiments/trans_motion/results/oracle_sf_sweep180_frames.png)

*Columns: truth, 4DGS, true motion + S(x, n). Video:
[`oracle_sf_sweep180.gif`](../experiments/trans_motion/results/oracle_sf_sweep180.gif).*

### Learned motion + S(x, n), and a local-rigidity loss

| translucent, 180° | positions turn (truth 90°) | orientations | change | detail: best f per pair | detail: r(1) |
|---|---|---|---|---|---|
| 4DGS (fixed colour), 40k | 36–41° | ≤ 3° | 5.2% | 0.55–0.90 | 0.62 |
| + S(x, n), 40k | 36–44° | 2–13° | 5.0% | 0.55–0.95 | 0.64 |
| + S(x, n) + local rigidity, 7k | 12–16° | 11° | 13.0% | | |
| + S(x, n) + local rigidity, 20k (stopped) | 26–30° | 17° | 5.7% | | |
| true motion + S(x, n), 40k | 90° (given) | | 3.6% | 0.89–0.95 | 0.84 |

The local-rigidity loss is that of Dynamic 3D Gaussians (`--lambda_rigid 4`, 20 neighbours, weights exp(−2000 d²),
8,192 Gaussians per iteration), between the canonical space and the frame's time. It does what it says (positions
and orientations turn together) but in the direction of less motion: a solution that hardly moves satisfies it.

The representation of the shading is sufficient; what is missing is a pull towards the right motion. Likely causes
(not verified directly): the 3,000 static iterations build a canonical shape that is the average of all poses, and
the photometric loss only reaches as far as a Gaussian's footprint (3% of the object's width) while a turn of 90°
moves a point by the object's width.

### One rigid pose per time, estimated in the order of time (`train_rigid.py` in the patch)

Following the methods for rigid objects (Hirai et al. 2026, Yunus et al. 2026, Hampali et al. 2023): no deformation
field, one rotation vector and translation per training time. The shape is built on the 5 frames around t = 0.5; then
one frame is added on each side per round, its pose fitted alone (100 iterations, starting from its neighbours'
extrapolation) and then Gaussians, shading and all poses of the window together (200 iterations); 8,000 joint
iterations at the end. Colour = SH colour × S(x, n) as above, with the SH evaluated in the object's frame.

With the image loss alone the poses did not come out (first check, ±17 frames: −8°, −5°, −2° where the truth is −9°,
−8°, −7°; axis off by 8°; the object drifting). Two cues from that literature fixed it:

- the object's mask against the rendered coverage (weight 0.5): the shadow side of a back-lit object is as dark as
  the background, so the image hardly shows the outline there;
- the squared second difference of the poses over time (weight 10).

| translucent, 180° | rotation error (all 150 times) | axis off | contrast | sharpness | change | detail: best f per pair | detail: r(1) | tOF, px | VMAF |
|---|---|---|---|---|---|---|---|---|---|
| truth | | | 0.526 | 0.0200 | (noise 2.5%) | 0.80–1.00 | 0.78 | (noise 0.20) | (noise 94.4) |
| 4DGS (learned deformation, fixed colour) | 49–54° | | 0.527 | 0.0188 | 5.2% | 0.55–0.90 | 0.62 | 1.34 | 47.8 |
| estimated poses + S(x, n) | ≤ 0.1° | ≤ 0.06° | 0.529 | 0.0172 | 4.1% | 0.90–1.00 | 0.90 | 0.62 | 76.4 |
| true motion + S(x, n) | 0 (given) | | 0.527 | 0.0196 | 3.6% | 0.89–0.95 | 0.84 | 0.78 | 78.0 |

Rotation relative to the reference time; 1 h 16 min, 25,600 joint iterations, 98k Gaussians. The estimated poses reach
the result of the true motion. It is less sharp (0.86 of the truth's), with fewer joint iterations than the 40,000
of the other runs.

![Truth, 4DGS, estimated poses with the shading field](../experiments/trans_motion/results/poses_sf_sweep180_frames.png)

*Columns: truth, 4DGS, estimated poses + S(x, n). Video:
[`poses_sf_sweep180.gif`](../experiments/trans_motion/results/poses_sf_sweep180.gif).*

**What this does not show.** The motion is a turn at constant speed, which the smoothness term and the extrapolated
start fit exactly: after the first frames found the speed from the images (1.2° per step, starting from no motion),
the prior alone could carry the rest. A motion whose speed changes is needed to tell how far the images determine the
pose. The masks are the true ones. Rigid objects only.

## 5. Which metrics notice ([`video_metrics.py`](../experiments/trans_motion/video_metrics.py))

A pair with about the same per-frame error and different motion: A, the 4DGS at 40,000 iterations (detail swims);
B, true motion + S(x, n) at 7,000 iterations (still blurred, motion right).

| Metric | Kind | A | B | Noise only | Notices? |
|---|---|---|---|---|---|
| change | per frame | 0.052 | 0.045 | 0.025 | about equal |
| LPIPS (AlexNet) | per frame | 0.039 | 0.050 | 0.002 | wrong way |
| visible difference, JOD (higher is better) | per frame | 7.54 | 8.34 | 9.28 | yes |
| VMAF v0.6.1 (higher is better; true motion + S at 40k: 78.0) | video | 47.8 | 57.2 | 94.4 | yes |
| error of the frame-to-frame change | temporal | 0.46 | 0.35 | 0.23 | a little |
| t-LPIPS | temporal | 0.0033 | 0.0045 | 0.0006 | wrong way |
| tOF, px (Farnebäck) | temporal | 1.34 | 0.64 | 0.20 | yes, 2.1× |
| warp error along the video's own flow (truth 0.056) | temporal, no reference | 0.045 | 0.050 | 0.056 | blind |
| warp error along the true correspondences (truth 0.061) | temporal | 0.069 | 0.059 | 0.061 | yes |
| detail r(1) (truth 0.78) | temporal | 0.62 | 0.92 | 0.77 | yes |

LPIPS and t-LPIPS reward sharpness and so prefer A. The self-consistency along an estimated flow follows the swimming
pattern and rates A as more consistent than the truth. tOF needs only the truth's video, not the geometry.

VMAF: ffmpeg 7.1 with libvmaf (the build that ships with `imageio-ffmpeg`), frames upscaled 4× (bicubic) to 1024 px,
`[d][r]libvmaf=model=version=vmaf_v0.6.1`; the model is made for natural video at 1080p, so the absolute values
mean little here.

Caveats: one pair, one material; Farnebäck flow instead of RAFT; the video pathway of ColorVideoVDP and FLIP
are not installed; a test step is 6.2°, coarser than video metrics assume. Which of these agree with observers is
not known.

## Limits

See [`problems.md`](problems.md), section 3. In short: one method, one shape, one motion at constant speed, true masks,
the shading field and the poses on the translucent object only, no observer data.

Public data were considered for the metric comparison and set aside: the artefact needs a textureless object turning
far under a fixed light, and neither DyCheck's `paper-windmill` nor LumiMotion's benchmark has one. The loader in the
patch reads the DyCheck iPhone layout (`'iphone'` in the parent folder's name); no training was run on it.

## Literature

Full survey: [`4dgs_literature.md`](4dgs_literature.md).

- Yang et al., *Deformable 3D Gaussians*, CVPR 2024: the baseline.
- Kaleta et al., *LumiMotion*, CVPR 2026 ([arXiv 2604.10994](https://arxiv.org/abs/2604.10994)): dynamic 2DGS with a
  time-varying colour factor in the first stage and a surface BRDF with ray-traced visibility in the second; sizes
  and opacities are fixed over time so that Gaussians cannot appear and disappear; no translucency.
- Huang et al., *SC-GS*, CVPR 2024: sparse control points with an ARAP loss, a way to keep learned motion locally
  rigid.
- Dihlmann et al., *Subsurface Scattering for 3DGS*, NeurIPS 2024: static scenes only. No dynamic translucent
  Gaussian method was found.

## Reproduction

```
# stimuli (Blender, GPU) and 8-bit copies
python experiments/gloss_motion/make_motion.py --data trans_motion views bunny sss_d80 --light back --spp-scale 2 --amplitude 180
python experiments/gloss_percept/to_png.py bunny__sss_d80__sweep180__back --src-root data/trans_motion --dst-root data/trans_motion_png --exposure 0.6

# before training (CPU)
python experiments/trans_motion/painted_trans.py bunny__sss_d0__sweep180__back bunny__sss_d80__sweep180__back
python experiments/trans_motion/shading_field.py bunny__sss_d0__sweep180__back bunny__sss_d80__sweep180__back

# training: official Deformable 3D Gaussians with patches/deformable3dgs.patch applied
python train.py -s <data> -m output/<name> --eval --is_blender --no_deform_scale [--shading_field] [--oracle_amplitude 180] [--lambda_rigid 4]
python train_rigid.py -s <data> -m output/<name> --eval --is_blender --shading_field --truth_amplitude 180
python render.py -m output/<name> --iteration 40000 --skip_train --mode render

# measures (CPU)
python experiments/trans_motion/recon_cues.py <opaque data> "4DGS=<renders dir>" -- <translucent data> "4DGS=<renders dir>"
python experiments/trans_motion/detail_motion.py <data> "4DGS=<renders dir>" [--gap N]
python experiments/trans_motion/video_metrics.py <data> "4DGS=<renders dir>" ...
python experiments/gloss_motion/deform_rotation.py <model dir> 40000 --code <official code> --amplitude 180
```
