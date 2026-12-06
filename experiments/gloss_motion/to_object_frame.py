# -*- coding: utf-8 -*-
"""
A turning rigid object under a fixed environment, rewritten as a still object: every camera is taken to the object's
frame with the rotation of its time, so the object does not move and the environment turns instead. A static method
can then train on it; only its environment lookup has to turn the reflected direction back to the world
(`env_rotation_deg` in each frame; read by the patched 3DGS-DR, see patches/3dgs_dr_deform.patch).

    world point = R_y(rotation_deg) object point, so  camera-to-object = R_y(rotation_deg)^T camera-to-world

The images are not copied: `file_path` points into the source data set. The rotation is the true one of the stimulus
(`rotation_deg`), or estimated poses if a file is given later.

    python experiments/gloss_motion/to_object_frame.py blob1__coat_r0.05__sweep60 [--root data/gloss_motion_png]
    -> <root>/<name>__objframe/transforms_{train,test,test_seed2}.json, points3d.ply
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def rot_y(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--root", default="data/gloss_motion_png")
    a = ap.parse_args()
    src = ROOT / a.root / a.name
    dst = ROOT / a.root / (a.name + "__objframe")
    dst.mkdir(exist_ok=True)
    for f in sorted(src.glob("transforms_*.json")):
        meta = json.loads(f.read_text())
        for fr in meta["frames"]:
            M = np.asarray(fr["transform_matrix"], np.float64)
            R = rot_y(float(fr["rotation_deg"]))
            M[:3, :] = R.T @ M[:3, :]
            fr["transform_matrix"] = M.tolist()
            fr["env_rotation_deg"] = float(fr["rotation_deg"])
            fr["file_path"] = f"../{a.name}/{fr['file_path']}"
        f_out = dst / f.name
        f_out.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        print(f_out, len(meta["frames"]), "frames")
    if (src / "points3d.ply").exists():
        shutil.copy(src / "points3d.ply", dst / "points3d.ply")


if __name__ == "__main__":
    main()
