# Dynamic Gaussian splatting: what is known about motion, appearance under motion, and video quality

Survey of 2026-12-02 for [`trans_motion.md`](trans_motion.md): what already exists, so that the next steps do not
reinvent it. Papers were read through arXiv HTML and a summarising fetch tool, long ones only in part; **quotes and
numbers must be checked against the originals before they are cited.** "Not found" means not found in this search.

## Summary

| Our finding | Status in the literature |
|---|---|
| Images fit, motion is wrong | Known. GaussianFlow: "different Gaussian motions can lead to the same rendered color". DyCheck: high-quality rendering does not imply accurate correspondences |
| The canonical shape becomes the average of all poses | Known. Dynamic Gaussian Marbles: 4D Gaussians converge to a local minimum "averaging the static information over all frames" |
| A single canonical space is weak for large motion | Known, with numbers. 4DSurf (Chamfer 1.02 → 0.67 with overlapping time spans), SWinGS |
| A local-rigidity loss alone does not give the motion | Consistent. Dynamic 3D Gaussians needs 27 cameras; run monocular its 3D error goes from 13.7 to 56.0 cm (DynOMo's table) |
| Shading explained by moving the Gaussians | Known qualitatively, mostly for shadows (D-NeRF, NeRF-DS, LumiMotion, D²NeRF, MotionScale). No measurement of Gaussians staying with the light on a turning object was found |
| Colour × a shading fixed in the world | The form exists for rigid objects under fixed light: Hirai et al. 2026 and DIR (Yunus et al. 2026), both with a function of the world normal only |
| Normal-only shading makes a translucent object look opaque | Consistent with the SSS papers' numbers, not stated in perceptual terms |
| Moving translucent objects | Not found. All Gaussian SSS methods are static and most need one-light-at-a-time capture |
| Per-frame metrics miss the swimming detail | The gap is acknowledged; no temporal metric has been validated against observers for dynamic Gaussian reconstructions |

## 1. Getting the motion right

**No method was found that gets correct long-range motion from the photometric loss alone.** What the current methods
add:

- **Tracks and depth lifted to 3D, low-dimensional motion.** Shape of Motion (2407.13764): TAPIR tracks, monocular
  depth, 10 shared SE(3) bases initialised from the lifted tracks, no static warm-up; 3D tracking EPE 0.082 against
  0.151 for Deformable 3DGS (iPhone data). MoSca (2405.17421): a graph of 6-DoF nodes, fitted to tracks with ARAP
  before any photometric loss. HiMoR, DRoPS (2603.24770, canonical shape from a separate static capture), USplat4D.
  All state that they depend on trackers and depth estimators, which "may degrade in textureless regions or under
  large motions".
- **Optical flow.** GaussianFlow (2403.12365), MotionGS (2410.07707) and Gaussian Splatting Lucas-Kanade
  (2407.11309); the latter two are built on Deformable 3DGS. Both report that **flow added naively makes it worse**
  (23.61 → 23.37 and 24.82 → 23.94 dB): the camera's part of the flow has to be removed, or the velocity field
  derived analytically. Flow constrains relative motion between neighbouring frames only.
- **Fitting time step by time step.** Dynamic 3D Gaussians (first frame from 27 cameras, then 2,000 iterations per
  step from the previous one), DynOMo (monocular, with DINO features; "struggles" on little texture), 3DGStream.
  Reported costs: dependence on the first frame, drift, nothing that was unseen at the start.
- **Time spans with their own canonical space.** 4DSurf, SWinGS (shorter windows where the flow is larger).

**A rigid object is a different, better-supported problem: one SE(3) per frame instead of a deformation field.**
Hirai et al. 2026 (2603.26665; fixed cameras, a rigid object moved under fixed light), DIR (2607.09329; one fixed
camera), Hampali et al. 2023 (in-hand scanning), BundleSDF, GSGTrack agree on the procedure: build the shape at one
time, estimate each next pose starting from the previous one, alternate with refining the shape on the frames done
so far, optimise everything jointly only at the end. Joint optimisation from the start "is prone to fail" (Hampali).
Cues reported to work without texture: the silhouette (GSGTrack: a distance-transform loss, which has a gradient even
with little overlap), depth with ICP, and shading through an appearance model fixed in the world (Hirai). Uniformly
coloured objects are named as a limit by GSGTrack, Hampali and Shape of Motion.

Not found: an analysis of textureless surfaces as an aperture problem for dynamic Gaussians; the effect of the static
warm-up on the correctness of the motion (only on image quality); growing the time window from one reference time
with a single deformation MLP; our combination (one view per time, known cameras, rigid, textureless, fixed light;
Hirai et al. have four views per time).

Benchmarks: DyCheck (2210.13445) found most "monocular" data effectively multi-view and introduced a correspondence
metric (PCK-T). Liang et al. (2412.04457) compared the Gaussian methods on 50 scenes: brittle optimisation, ranking
not stable across data sets, "local, low-dimensional representations of motion perform better"; no evaluation of the
correctness of the motion.

## 2. Appearance that changes with the motion

- **Fixed per-Gaussian colour:** Deformable 3DGS, Dynamic 3D Gaussians (which notes that this is "not enough on its
  own to generate long-term persistent tracks, especially across areas … of near uniform colour").
- **Colour as a function of time:** 4D SH (Yang et al. 2310.10642), time features (Spacetime Gaussians), optional
  colour/opacity heads (4D-GS, whose appendix warns that they make tracking harder), a shadow scalar multiplied onto
  the colour (MD-Splatting), LumiMotion's Δc. SplitGaussian (2508.04224) argues the opposite: appearance residuals on
  dynamic Gaussians create "ambiguity between deformation and appearance" and their geometry "suffices to explain
  motion-induced illumination" (claimed, not measured; our result is a counter-example for a turning object).
- **Shading from the world:** Hirai et al.: colour = specular SH(reflected direction) + albedo × diffuse SH(world
  normal), shared by all Gaussians; object-attached SH gives "burned-in lighting" and corrupts the geometry. DIR and
  LumiMotion's second stage: rendering equation with a world-fixed environment and visibility per position. NeRF-DS:
  colour conditioned on world position and normal (NeRF). GS-IR: irradiance/occlusion volumes in world space
  (static). A learned S(position, normal) multiplied onto moving Gaussians was not found as such; the novelty is not
  the product but the dependence on position (needed for translucency) and learning it together with the motion.
- **How the ambiguity between motion and appearance is resolved in the methods read:** (1) rigid motion, 6 degrees of
  freedom; (2) motion first, then frozen, shading in a later stage; (3) cues that do not depend on colour (masks,
  silhouettes, flow, rigidity); (4) penalties or gates on the appearance (LumiMotion, D²NeRF, Lumina-4DGS); (5) no
  appearance change on dynamic Gaussians. **None learns shading and free motion together from the start.**
- **Translucency:** Subsurface Scattering for 3DGS (2408.12282), SSD-GS (2604.13333, dipole), VolS-GS (2610.04007,
  diffusion equation), NNS-GS (2611.30351), GTSR (2603.22036), RNG: all static, mostly with known point lights. The
  nearest dynamic case is relightable face avatars (learned radiance transfer, known light stage).

## 3. Video quality and its evaluation

- Temporal metrics used with dynamic Gaussians are almost all of the type "error of the frame-to-frame change":
  t-LPIPS/tLP and tOF (TecoGAN), tPSNR, TCC, a VGG flicker score. They need a reference video from the same camera.
  Our naive temporal-difference error is of this type and did not separate the cases better than the per-frame error.
- Warping error along estimated flow: Lai et al. (said by TecoGAN to be fooled by blur); StopThePop's FLIP after a
  RAFT warp over 1 and 7 frames, for popping in static 3DGS, backed by a user study (18 observers). This is the
  nearest existing measure to our detail-motion measure, which uses the true correspondences and the correlation of
  the high-pass detail.
- Tracking metrics (PCK-T, TAP-Vid-3D's APD/AJ, 3D EPE) measure the cause, not the look; in Shape of Motion's ablation
  the variant that tracks slightly better looks worse.
- **Validated against observers:** for novel-view videos of static scenes, FovVideoVDP and VMAF predict preferences
  best and video metrics beat per-frame ones (Liang et al. 2303.15206; pairwise comparison scaled to JOD). Two
  subjective data sets contain dynamic scenes (NVS-QA 2501.08072, GSQA 2407.14197); neither analyses temporal
  artefacts or tests temporal metrics. No study validating temporal metrics for dynamic Gaussian reconstructions was
  found, and none that names detail sliding over the surface.
- Vision science: features that slide over a turning surface are seen as gloss, and the judgement needs motion (at
  chance in still frames; Doerschner et al. 2011). So swimming detail may be perceived as a change of material, not
  only as an error. Perceived opacity depends on how luminance covaries with surface orientation (Marlow, Kim &
  Anderson 2017). No detection thresholds for shading sliding on a rigidly moving object were found.

## What this means for this project

1. **Motion: switch to per-frame rigid poses for the rigid stimuli**, estimated sequentially with silhouette and
   shading cues, instead of constraining a deformation field. This is the best-supported route and connects directly
   to our "true motion + S(x, n)" result. Deforming objects stay a separate problem, where tracks and depth are the
   state of the art and weak without texture.
2. **Appearance: keep S(position, normal)**; state the contribution as the position dependence for translucency, not
   as the product form.
3. **Evaluation: an open place.** Compute FovVideoVDP/ColorVideoVDP, VMAF, one tLP, a StopThePop-type warp error (with
   estimated and with true flow) next to the detail-motion measure, and test them against observers with still and
   moving conditions (pairwise, JOD). Ask about the material too, not only about the difference.

## Public data checked for the swimming artefact

The artefact needs an object without surface pattern that turns far under a fixed light. DyCheck iPhone
`paper-windmill` (Apache 2.0; held-out static cameras, so temporal metrics are possible): a patterned pinwheel in a
mostly static scene. LumiMotion's benchmark (CC BY 4.0, 3.7 GB on Zenodo; one view per time): clothed Mixamo characters
on a patterned floor in the published figures; the scene `spheres` was not seen. Neither fits; no data set made for
textureless moving objects was found.

## Closest public code

Deformable 3DGS (in use); MotionGS and Gaussian Splatting Lucas-Kanade (flow on Deformable 3DGS; availability to be
checked); Shape of Motion, MoSca (tracks and depth); Dynamic 3D Gaussians (sequential, multi-view); BundleSDF (rigid
pose and shape, RGB-D); GS-IR (world-space irradiance volumes); SSD-GS (static SSS). No code was found for Hirai et
al., DIR, DRoPS or GSGTrack; LumiMotion's is unconfirmed.
