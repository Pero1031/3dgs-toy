# -*- coding: utf-8 -*-
"""
A public robot model as a stimulus: Boston Dynamics' Spot from MuJoCo Menagerie
(github.com/google-deepmind/mujoco_menagerie, folder boston_dynamics_spot; BSD 3-Clause, Clearpath Robotics; derived
from the public URDF of bdaiinstitute/spot_ros2). The files stay outside the repository (docs/outside_the_repo.md).
Read here: spot.xml (parts, joints, colours, the "home" pose) and the 18 visual meshes it names. CPU.

    python -I experiments/gloss_motion/make_spot.py mesh D:/assets/mujoco_menagerie/boston_dynamics_spot
    python -I experiments/gloss_motion/make_spot.py check
    python -I experiments/gloss_motion/make_spot.py look --out <png>

-> data/gloss_percept/mesh/spot.ply (the rest pose, with the description's normals) and spot_model.npz (articulated.py).
The robot is scaled so that its largest side in the rest pose is SIZE (as the other shapes) and centred on the origin.
The files carry one normal per face (3 mm facets on the real robot), which would render as facets. They are replaced
by smooth normals: at every vertex the area-weighted mean of the normals of the faces around it that lie within CREASE
degrees of the face in question, so edges sharper than that stay sharp (what Blender calls auto smooth).
"""
import argparse
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import articulated as ar  # noqa: E402

MESH_DIR = ROOT / "data" / "gloss_percept" / "mesh"
SIZE = 0.43                       # metres: the largest side of blob1
CREASE = 30.0                     # degrees
Z_UP_TO_Y_UP = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])     # (x, y, z) -> (x, z, -y)
TEST_VIEW, CAM_RADIUS, FOV = (25.0, 20.0), 1.3, 30.0                   # as make_motion.py / make_stimuli.py


def read_obj(path):
    v, vn, f = [], [], []
    for line in open(path, encoding="utf-8", errors="replace"):
        if line.startswith("v "):
            v.append(line.split()[1:4])
        elif line.startswith("vn "):
            vn.append(line.split()[1:4])
        elif line.startswith("f "):
            idx = [w.split("/") for w in line.split()[1:]]
            assert all(len(i) == 3 and i[0] == i[2] for i in idx), "expects v/vt/vn with the same index"
            ids = [int(i[0]) - 1 for i in idx]
            f += [[ids[0], ids[k], ids[k + 1]] for k in range(1, len(ids) - 1)]
    return np.array(v, np.float64), np.array(vn, np.float64), np.array(f, np.int64)


def smooth(v, f):
    """positions welded, then one vertex per (position, smooth normal): vertices, normals, faces"""
    _, inv = np.unique(np.round(v * 1e6).astype(np.int64), axis=0, return_inverse=True)
    w = inv.reshape(-1)[f]                                            # (F,3) welded vertex of every corner
    g = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])    # area-weighted face normals
    keep = np.linalg.norm(g, axis=1) > 1e-14
    f, w, g = f[keep], w[keep], g[keep]
    unit = g / np.linalg.norm(g, axis=1, keepdims=True)
    corner_v, corner_f = w.reshape(-1), np.repeat(np.arange(len(f)), 3)
    order = np.argsort(corner_v, kind="stable")
    cv, cf = corner_v[order], corner_f[order]
    start = np.flatnonzero(np.r_[True, cv[1:] != cv[:-1]])
    count = np.diff(np.r_[start, len(cv)])
    out = np.zeros((len(cv), 3))
    cos = math.cos(math.radians(CREASE))
    for k in np.unique(count):
        rows = start[count == k][:, None] + np.arange(k)[None]        # (groups, k) corners around one vertex
        fn, fg = unit[cf[rows]], g[cf[rows]]
        near = np.einsum("gic,gjc->gij", fn, fn) > cos
        out[rows] = np.einsum("gij,gjc->gic", near, fg)
    n = np.zeros((len(cv), 3))
    n[order] = out / np.linalg.norm(out, axis=1, keepdims=True)
    pos = v[f.reshape(-1)]                                            # corner positions, in the order of corner_v
    key = np.round(np.concatenate([pos * 1e6, n * 1e3], 1)).astype(np.int64)
    _, first, idx = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return pos[first], n[first], idx.reshape(-1, 3)


def cmd_mesh(a):
    src = Path(a.source)
    root = ET.parse(src / "spot.xml").getroot()
    colours = {m.get("name"): [float(x) for x in m.get("rgba").split()[:3]] for m in root.iter("material")}
    home = [float(x) for x in root.find("keyframe/key[@name='home']").get("qpos").split()]
    names, parent, pos, axis, geoms = [], [], [], [], []

    def walk(el, par):
        b = len(names)
        names.append(el.get("name"))
        parent.append(par)
        pos.append([float(x) for x in el.get("pos", "0 0 0").split()])
        j = el.find("joint")
        axis.append([float(x) for x in j.get("axis").split()] if j is not None else [0.0, 0.0, 0.0])
        for g in el.findall("geom"):
            if g.get("class") == "visual":
                geoms.append((b, g.get("mesh"), colours[g.get("material")]))
        for child in el.findall("body"):
            walk(child, b)

    walk(root.find("worldbody/body"), -1)
    assert len(names) == 13 and len(home) == 7 + 12 and len(geoms) == 18
    q_home = np.array([0.0] + home[7:])            # the joints follow the parts' order in the file
    loc, nrm, part, col, faces, n0 = [], [], [], [], [], 0
    for b, mesh, rgb in geoms:
        v, _, f = read_obj(src / "assets" / f"{mesh}.obj")
        v, vn, f = smooth(v, f)
        loc.append(v), nrm.append(vn), faces.append(f + n0)
        part.append(np.full(len(v), b, np.int16)), col.append(np.tile(rgb, (len(v), 1)))
        n0 += len(v)
    model = {"names": np.array(names), "parent": np.array(parent), "pos": np.array(pos), "axis": np.array(axis),
             "home": q_home, "base_height": home[2], "local": np.concatenate(loc).astype(np.float32),
             "local_normal": np.concatenate(nrm).astype(np.float32), "part": np.concatenate(part),
             "colour": np.concatenate(col).astype(np.float32), "faces": np.concatenate(faces).astype(np.int32),
             "to_world": np.eye(4)}
    P, _, _ = ar.rest(model)                       # in the description's world
    lo, hi = P.min(0), P.max(0)
    s = SIZE / (hi - lo).max()
    M = np.eye(4)
    M[:3, :3] = s * Z_UP_TO_Y_UP
    M[:3, 3] = -s * Z_UP_TO_Y_UP @ ((lo + hi) / 2)
    model["to_world"] = M
    model["scale"] = s
    model["source"] = "google-deepmind/mujoco_menagerie boston_dynamics_spot @ " + (src / "COMMIT.txt").read_text().strip()
    P, N, _ = ar.rest(model)
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(MESH_DIR / "spot_model.npz", **model)
    F = model["faces"]
    with open(MESH_DIR / "spot.ply", "wb") as fh:
        fh.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\n"
                  f"property float z\nproperty float nx\nproperty float ny\nproperty float nz\nelement face {len(F)}\n"
                  "property list uchar int vertex_indices\nend_header\n").encode("ascii"))
        fh.write(np.concatenate([P, N], 1).astype("<f4").tobytes())
        rec = np.empty(len(F), dtype=[("n", "u1"), ("v", "<i4", 3)])
        rec["n"], rec["v"] = 3, F
        fh.write(rec.tobytes())
    geo = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    agree = ((geo * (N[F[:, 0]] + N[F[:, 1]] + N[F[:, 2]])).sum(1) > 0).mean()
    print(f"spot: {len(names)} parts, {len(P)} vertices (from {sum(len(read_obj(src / 'assets' / (g[1] + '.obj'))[0]) for g in geoms)}"
          f" in the files), {len(F)} faces; scale {s:.4f}; box {np.ptp(P, 0).round(3)} m; "
          f"faces whose winding agrees with the normals {100 * agree:.1f}%")
    for c, n in zip(*np.unique(model["colour"].round(3), axis=0, return_counts=True)):
        print(f"  colour {c}: {100 * n / len(P):.0f}% of the vertices")
    print(f"-> {MESH_DIR / 'spot.ply'}, {MESH_DIR / 'spot_model.npz'}")


def load():
    return dict(np.load(MESH_DIR / "spot_model.npz", allow_pickle=False))


def cmd_check(a):
    m = load()
    P0, N0, _ = ar.rest(m)
    from plyfile import PlyData
    v = PlyData.read(str(MESH_DIR / "spot.ply"))["vertex"]
    print(f"rest pose against spot.ply: largest difference {np.abs(P0 - np.stack([v['x'], v['y'], v['z']], 1)).max():.1e} m")
    leg = np.array([str(n)[:2] in ar.LEG_PHASE for n in m["names"]])
    far, turn_leg, turn_body, low = 0.0, 0.0, 0.0, []
    T0 = ar.rest(m)[2]
    for t in np.linspace(0, 1, 33)[:-1]:
        P, N, T = ar.deform(m, t)
        # every part moves rigidly: distances inside a part are kept, and the normals stay unit and attached
        R = np.einsum("bij,bkj->bik", T[:, :3, :3], T0[:, :3, :3]) / float(m["scale"]) ** 2
        ang = np.degrees(np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)))
        turn_leg, turn_body = max(turn_leg, ang[leg].max()), max(turn_body, ang[~leg].max())
        far = max(far, np.abs(P).max())
        low.append([P[np.char.startswith(m["names"][m["part"]].astype(str), k) & np.char.endswith(m["names"][m["part"]].astype(str), "lleg"), 1].min()
                    for k in ("fl", "fr", "hl", "hr")])
    low = np.array(low)
    q, _ = ar.gait(m, 0.3)
    print(f"over one cycle: a leg part turns by up to {turn_leg:.1f} deg from the rest pose, the body by {turn_body:.1f}; "
          f"farthest coordinate {far:.3f} m (the view reaches {CAM_RADIUS * math.tan(math.radians(FOV / 2)):.3f} m to each side)")
    print(f"lowest point of each foot over the cycle (m): min {low.min(0).round(3)}, max {low.max(0).round(3)} "
          f"(the feet are not held on a floor: the walk is joint angles only)")
    print("joint angles at t = 0.3 (rad): " + ", ".join(f"{n} {x:.2f}" for n, x in zip(m["names"], q) if str(n) != "body"))


def cmd_look(a):
    import imageio.v2 as imageio
    m = load()
    e, az = math.radians(TEST_VIEW[0]), math.radians(TEST_VIEW[1])
    eye = CAM_RADIUS * np.array([math.cos(e) * math.sin(az), math.sin(e), math.cos(e) * math.cos(az)])
    z = eye / np.linalg.norm(eye)
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z], 1)
    size = a.size
    focal = 0.5 * size / math.tan(math.radians(FOV) / 2)
    light = np.array([0.4, 0.75, 0.5])
    light /= np.linalg.norm(light)
    F = m["faces"]
    rng = np.random.default_rng(0)
    w = rng.dirichlet([1, 1, 1], (len(F), a.per_face))                       # points inside the faces, to fill the splat
    panels = []
    for t in a.times:
        P, N, _ = ar.deform(m, t)
        X = np.einsum("fkc,fsk->fsc", P[F], w).reshape(-1, 3)
        Nn = np.einsum("fkc,fsk->fsc", N[F], w).reshape(-1, 3)
        C = np.einsum("fkc,fsk->fsc", m["colour"][F].astype(np.float64), w).reshape(-1, 3)
        Xc = (X - eye) @ R
        d = -Xc[:, 2]
        iu = np.floor(size / 2 + focal * Xc[:, 0] / d).astype(int)
        iv = np.floor(size / 2 - focal * Xc[:, 1] / d).astype(int)
        ok = (((eye - X) * Nn).sum(1) > 0) & (iu >= 0) & (iu < size) & (iv >= 0) & (iv < size)
        order = np.argsort(-d[ok])
        img = np.full((size, size, 3), 0.4)
        shade = 0.25 + 0.75 * np.clip(Nn[ok] @ light, 0, 1)
        img[iv[ok][order], iu[ok][order]] = (C[ok] * shade[:, None])[order]
        panels.append(img)
    imageio.imwrite(a.out, (np.clip(np.concatenate(panels, 1), 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8))
    print(f"t {a.times} -> {a.out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("mesh")
    g.add_argument("source", help="the folder boston_dynamics_spot of MuJoCo Menagerie")
    sub.add_parser("check")
    k = sub.add_parser("look")
    k.add_argument("--times", nargs="+", type=float, default=[0.0, 0.25, 0.5, 0.75])
    k.add_argument("--size", type=int, default=256)
    k.add_argument("--per-face", type=int, default=6)
    k.add_argument("--out", required=True)
    a = ap.parse_args()
    {"mesh": cmd_mesh, "check": cmd_check, "look": cmd_look}[a.cmd](a)


if __name__ == "__main__":
    main()
