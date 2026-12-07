# What this project keeps outside the repository

State of 2026-12-07, on the one machine the experiments run on (Windows 10, Quadro M4000 8 GB, drive `D:`). Official
code stays outside the repository (licences); the repository holds the changes as patches. Nothing below is tracked by
git, so nothing here survives the loss of the disk except what a patch or a document reproduces.

## Environment

| What | Where | Notes |
|---|---|---|
| Python for the official code and all `experiments/` scripts | conda env `D:\miniconda3\envs\r3dg` (Python 3.7, torch 1.12.1 + cu116) | From bash: `E=/d/miniconda3/envs/r3dg; export PATH="$E:$E/Library/bin:$E/Scripts:$PATH" KMP_DUPLICATE_LIB_OK=TRUE`. Without `Library/bin` on the path numpy fails to import. `CUDA_VISIBLE_DEVICES=` keeps a CPU script off a busy GPU |
| The repository's own Python | `.venv/` in the repository (ignored) | For `gs/`, `train.py`, `train_dynamic.py` |
| Blender 4.5 (stimuli, GPU) | `D:\Blender` | Driven by `experiments/gloss_motion/blender_render.py` through `make_motion.py` |
| GoLD_rayt (the earlier renderer, CPU) | `D:\GoLD_rayt` | Replaced by Blender for new conditions |
| ffmpeg 7.1 with libvmaf | `C:\Users\kohinata\AppData\Local\Programs\Python\Python310\lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe` | VMAF: `-lavfi "[d][r]libvmaf=model=version=vmaf_v0.6.1:log_fmt=json:log_path=x.json"`; an example of its use is `D:\project\raw\raw-video\compress_video.py`. Not on the path; the r3dg env has no ffmpeg |
| ColorVideoVDP parameters and CSF table | `D:\assets\cvvdp` | Read by `experiments/gloss_motion/vdp_loss.py` (a rewrite of the still, achromatic pathway; the package needs Python 3.9) |
| Stanford bunny (original scan) | `D:\assets\stanford_bunny` | The mesh used is `data/gloss_percept/mesh/bunny.ply` |
| Boston Dynamics Spot, robot description (MJCF) | `D:\assets\mujoco_menagerie\boston_dynamics_spot` (43 MB) | From github.com/google-deepmind/mujoco_menagerie, folder `boston_dynamics_spot`, commit `fb36886b30` (in `COMMIT.txt`): `spot.xml`, `LICENSE`, `README.md` and the 18 visual meshes that `spot.xml` names. BSD 3-Clause, Clearpath Robotics; derived from the URDF of bdaiinstitute/spot_ros2. Read by `experiments/gloss_motion/make_spot.py`, which writes `data/gloss_percept/mesh/spot.ply` and `spot_model.npz` |

## Official code, built for this GPU (sm_52)

| Code | Where | Run with | Changes | Patch in the repository |
|---|---|---|---|---|
| Deformable 3D Gaussians (Yang et al., CVPR 2024; "the official 4DGS"), commit `ac42372` | `D:\dgs_work\Deformable-3D-Gaussians` | `D:\dgs_work\run_dgs.bat <script.py> <args>` | `--no_deform_scale`, `--oracle_amplitude`, `--shading_field`, `--lambda_rigid`, `--rigid_poses` with the new `train_rigid.py`, a loader branch for the DyCheck iPhone layout | [`experiments/trans_motion/patches/deformable3dgs.patch`](../experiments/trans_motion/patches/deformable3dgs.patch) (complete: `git apply` on that commit) |
| 3DGS-DR (Ye et al.), commit `4077f1d` | `D:\3dgsdr_work\3DGS-DR` | `D:\3dgsdr_work\run.bat` | one line in `utils/general_utils.py` | not saved |
| "4DGS-DR": a copy of 3DGS-DR with the deformation network of Deformable 3D Gaussians | `D:\3dgsdr_work\3DGS-DR-deform` | `D:\3dgsdr_work\run_deform.bat` | the options of [gloss_motion](../experiments/gloss_motion/README.md) (pinned motion and normals, flatness, rigidity, visible-difference loss, additive shading, ...) | [`experiments/gloss_motion/patches/3dgs_dr_deform.patch`](../experiments/gloss_motion/patches/3dgs_dr_deform.patch): the changes to 3DGS-DR's own files. Three files are added from Deformable 3D Gaussians and are **not** in the patch: `utils/time_utils.py` and `utils/rigid_utils.py` (unchanged copies) and `scene/deform_model.py` (one line differs from the original) |
| Real-capture and R3DG work (relight experiment) | `D:\3dgs_work` (5 GB; see its `SUMMARY.md`) | | | not saved |

From bash a run looks like
`cd /d/dgs_work && cmd //c "D:\\dgs_work\\run_dgs.bat train.py -s <data> -m output/<name> --eval --is_blender ..." > <name>.log 2>&1`.
`render.py -m output/<name> --iteration N --skip_train --mode render` writes `output/<name>/test/ours_N/{renders,gt,depth}`;
it loads the latest saved deformation, shading and poses whatever N is.

## Trained models and logs

Models are in `<code>\output\<name>`, the training logs next to the code as `D:\dgs_work\<name>.log` and
`D:\3dgsdr_work\<name>.log`.

| Model (`D:\dgs_work\Deformable-3D-Gaussians\output`) | What | Used in |
|---|---|---|
| `tm_bunny_d80_back` | translucent, 60°, official defaults | [trans_motion](trans_motion.md) §2 |
| `tm_bunny_d0_back180_ns`, `tm_bunny_d80_back180_ns` | opaque / translucent, 180°, `--no_deform_scale` ("4DGS") | §2, §3, §5 |
| `tm_bunny_d80_back180_oracle_sf` | true motion + S(x, n) | §4, §5 |
| `tm_bunny_d80_back180_sf` | learned deformation + S(x, n) | §4 |
| `tm_bunny_d80_back180_sf_rigid` | + local rigidity, stopped at 20,000 | §4 (numbers only) |
| `tm_bunny_d80_back180_pose` | estimated rigid poses + S(x, n) | §4 |
| `tm_bunny_d0_back`, `tm_bunny_d0_back180`, `tm_bunny_d80_back180` | collapsed runs (official defaults) | §2 (the collapse) |
| `gm_blob1_r0.05_pose` | estimated rigid poses on the glossy blob (2026-12-07) | gloss_motion |
| `smoke_sf`, `smoke_rigid`, `smoke_rigidpose` | short checks | – |
| `gm_blob1_r0.05`, `jj_r2_20k`, `trial_jj` | gloss_motion baseline; D-NeRF jumpingjacks | gloss_motion, README |

`D:\3dgsdr_work\output`: the `gm_*` and `gp_*` models of gloss_motion and gloss_percept; `gm_blob1_r0.05_objframe` is
the turning blob trained as a still object in its own frame (2026-12-03).

## Data (inside the repository folder, ignored by git)

`data/` (7.5 GB) is reproducible from the scripts except the downloads: `data/dnerf` (D-NeRF), `data/nerf_synthetic`,
`data/dycheck_iphone/paper-windmill` (DyCheck iPhone, official Google Drive, Apache 2.0; not used, see
[problems.md](problems.md) #14), `data/nerf_ds` (NeRF-DS, 7 scenes, 2.4 GB; release `v0.1-pre-release` of
github.com/JokerYan/NeRF-DS, zip in `data/nerf_ds_download`), `data/spectromotion_eval` (the NeRF-DS test renders
published by SpectroMotion's authors, 1.1 GB extracted; `eval_results.zip`, 3.6 GB, from the link in the README of
github.com/cdfan0627/SpectroMotion, in `data/spectromotion_eval_download`; its scripts were not run). Raw renders are linear PFM (`data/<experiment>/<name>/raw`, about 0.5 GB for a data set
of 150 + 30 + 30 frames); the `*_png` folders are the 8-bit copies the official code trains on.
`logs/` (1.1 GB) holds the runs of the repository's own trainer.

## Claude's notes

Standing instructions and pointers for the assistant are in
`C:\Users\kohinata\.claude\projects\D--project-3dgs-toy\memory\` (GPU permission, report in Japanese, no Co-Authored-By,
check long runs midway, research before training, ...).
