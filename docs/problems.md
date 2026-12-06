# Problems found so far, and what is still open

Status of 2026-12-07. Problems of dynamic Gaussian splatting met in the experiments on a turning object
([`trans_motion.md`](trans_motion.md), [`../experiments/gloss_motion`](../experiments/gloss_motion/README.md)),
whether they are known ([`4dgs_literature.md`](4dgs_literature.md)), what was tried, and what has not been shown.
Numbers are for the back-lit bunny turning by 180°, translucent unless said otherwise.

## 1. In the method

| # | Problem | Evidence here | Known? | Tried | Status |
|---|---|---|---|---|---|
| 1 | **Shading that changes over time has nowhere to go.** A Gaussian's colour is fixed over time, but under a fixed light a surface point's brightness changes as the object turns. A colour attached to the surface loses the look | "Painted" limit from the truth: contrast 0.68 → 0.48 (opaque), 0.53 → 0.39 (translucent) | In part: "burned-in lighting" (Hirai et al. 2026) | Colour × S(world position, world normal) | Solved when the motion is right (change 3.6%, noise 2.5%) |
| 2 | **The error of the shading goes into the motion.** The per-frame image loss never looks at where a surface point went, so the Gaussians stay with the light instead of the surface and redraw the bumps frame by frame. Still frames match; the video swims | Gaussians turn 31–42° of 90°; detail kept between frames 0.62 (truth 0.78) | Qualitatively (D-NeRF, NeRF-DS, LumiMotion), mostly for shadows. Not measured on a turning object | See 3–5 | Explained; avoided for rigid objects (6) |
| 3 | **The bumps are a texture that does not last.** Their shading pattern stays on the surface for a few degrees only, so a Gaussian of fixed colour can carry a bump for 20–25° and then hands it over | Truth's own pattern: correlation 0.85 at 6°, 0.43 at 25° | Not found | – | Explains 2 |
| 4 | **Giving the model the shading does not give it the motion.** With S and a learned deformation the Gaussians still do not turn | 36–44° of 90°; all measures as without S | Consistent: no method read learns free motion and shading together | – | Open for non-rigid motion |
| 5 | **A local-rigidity loss alone makes it worse.** A solution that hardly moves satisfies it | 26–30° at 20,000 iterations (stopped) | Consistent: it is used with many cameras or with tracks | – | Not a fix by itself |
| 6 | **Likely causes of 4 and 5 (not verified directly):** the static warm-up builds a canonical shape that is the average of all poses; the image loss reaches only as far as a Gaussian's footprint (3% of the object's width) | Indirect: the numbers above | The first is reported (Dynamic Gaussian Marbles) | One rigid pose per time, estimated in the order of time, with the object's mask and a smoothness term | Rotation within 0.1° at all 150 times; reaches the result of the true motion (change 4.1%, detail kept 0.90, VMAF 76 against 48) |
| 7 | **The official defaults collapse.** At iteration 3,000 the deformation shrinks the sizes below zero; nothing renders, no gradient is left | 3 of 4 runs | Not found as such; fixed sizes are common practice | `--no_deform_scale` | Avoided |
| 8 | **Shading from the normal alone makes a translucent object look opaque.** | Upper bound from the truth: bumps 1.8× too sharp with S(normal); fine with S(position, normal) | Consistent with the SSS papers' numbers; not stated in perceptual terms | S(position, normal) | Avoided |
| 9 | **A reflection model is not used even when the motion and normals are right** (gloss): the highlights are painted onto the surface | At most 1% of the highlights' brightness is in the reflection part | Not found | Appearance-only stages, additive shading, true normals; then (2026-12-03) the object taken to its own frame and trained as a still scene, with the true rotation | Solved for a rigid object: without the deformation the reflections are used as on a still object (65% of the Gaussians reflective, highlights at the specular target 0.90–0.92 against the truth's 0.94–0.97). The poses can be estimated on that glossy blob (within 0.06° apart from a constant offset, 2026-12-07; constant speed, true masks). The peaks stay dim (0.7–0.8): about half of the gap is above what an environment map bounded at 1 can reach. Open for non-rigid motion ([gloss_motion](../experiments/gloss_motion/README.md)) |

## 2. In the evaluation

| # | Problem | Evidence here | Known? | Status |
|---|---|---|---|---|
| 10 | **Per-frame error does not show the swimming.** A reconstruction that swims and one that is blurred but moves rightly have about the same error | Change 5.2% against 4.5% | The gap is acknowledged; no study against observers for dynamic Gaussians | – |
| 11 | **LPIPS and t-LPIPS point the wrong way** on that pair: they reward sharpness | LPIPS 0.039 (swims) against 0.050; t-LPIPS 0.0033 against 0.0045 | Not found | To be tested against observers |
| 12 | **Self-consistency along an estimated flow is blind:** the flow follows the swimming pattern | 0.045 (swims) below the truth's own 0.056 | TecoGAN says the same of blur | – |
| 13 | **Metrics that do notice:** flow error tOF (1.34 against 0.64 px), VMAF (47.8 against 57.2), a visible-difference metric (JOD 7.54 against 8.34), and the detail-motion measure (0.62 against 0.92) | One pair, one material | Not found for this artefact | Which of them agree with observers is not known |
| 15 | **On real data the loss sits on the moving glossy object, and PSNR does not order it.** Published renders of SpectroMotion on NeRF-DS (nothing trained here) | Fine bright detail kept: 0.28–0.65 on the moving object, 0.77–1.04 on the static background; `press` has the second highest PSNR and keeps the least | Papers on this data report PSNR, SSIM and LPIPS only | One method, seven scenes; no observers |
| 14 | **Standard data do not contain the condition.** The swimming needs an object that turns far under a fixed light, without surface pattern, with shading as the main part of its look | Checked two candidates, both textured: DyCheck iPhone `paper-windmill` (a patterned pinwheel; downloaded, not trained on) and LumiMotion's synthetic benchmark (clothed characters on a patterned floor; figures only, not downloaded) | Textureless surfaces are named as a limit by several methods; no data set made for it was found. For gloss, NeRF-DS has textureless glossy objects that move (real, hand-held, reflections of nearby things; no true shape or motion), usable for measures on renders but not for finding causes | Own stimuli are needed for this artefact |

## 3. Not shown yet

- **Pose estimation beyond a constant turn.** The smoothness term and the extrapolated start fit a constant speed
  exactly; after the first frames found the speed from the images, the prior alone could have carried the rest. A
  motion whose speed changes would tell.
- **Masks.** The pose estimation uses the true masks.
- **Non-rigid motion.** Nothing here handles it; the state of the art relies on point tracks and depth, which their
  authors call weak without texture.
- **The opaque object** with the shading field and the estimated poses (only the translucent one was run).
- **Sharpness** of the estimated-pose result (0.86 of the truth's, with fewer joint iterations than the other runs).
- **Observers.** Every statement about "the look" rests on image statistics. Sliding detail may be seen as a change
  of material (gloss) rather than as an error (Doerschner et al. 2011).
- **Video metrics on proper video.** The test frames are 6.2° apart at 256 px; VMAF's absolute values mean little.
  The video pathway of ColorVideoVDP, FLIP and a RAFT flow have not been run.
- **Matched settings:** the 60° run uses the default size setting, the 180° runs the fixed sizes.

## 4. About the way of working

- A check after 5,000 and 7,000 iterations is needed: the first collapse cost 57 min because the run was only looked at
  when it ended.
- "Use public data" is not a goal: the data must satisfy the conditions of the effect under test. This was checked
  only after `paper-windmill` had been downloaded and its loader written.
- Tools may already be on the machine in a neighbouring project (VMAF was in `D:\project\raw\raw-video`).
