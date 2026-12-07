# -*- coding: utf-8 -*-
"""
A robot made of rigid parts on joints, moved by its joint angles (numpy only: also imported by blender_render.py).

The model file (.npz, written by make_spot.py from a public robot description) holds the tree of parts and one mesh:

    parent (B,)     the part each part hangs from (-1: the base)
    pos (B,3)       the part's origin in its parent's frame, in the description's own frame and units
    axis (B,3)      the axis of the part's joint in its own frame (zeros: the base, which has no joint)
    home (B,)       the joint angles of the rest pose, radians; base_height: the base's height in the rest pose
    local (V,3), local_normal (V,3), part (V,), colour (V,3), faces (F,3)
                    every vertex in the frame of its part
    to_world (4,4)  the description's world (z up) -> the scene's world (y up, metres, the rest pose centred and scaled)

    world(t) = to_world  T_part(q(t))  local          T_child = T_parent  Translate(pos)  Rotate(axis, q)

The walk (gait): a trot on the spot, one cycle for t in [0, 1]; diagonal legs move together. Every leg has three
joints in the order of the description: hip sideways (kept at 0), hip forward, knee.
"""
import numpy as np

HIP_SWING, KNEE_SWING = 0.30, 0.35          # radians about the rest pose
BODY_PITCH, BODY_BOB = 0.035, 0.015         # radians; the description's units (metres of the real robot)
LEG_PHASE = {"fl": 0.0, "hr": 0.0, "fr": np.pi, "hl": np.pi}


def rot(axis, angle):
    a = np.asarray(axis, np.float64)
    n = np.linalg.norm(a)
    if n < 1e-12:
        return np.eye(3)
    a = a / n
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def gait(model, t):
    """joint angles (B,) and the base's pose (4,4) at time t"""
    w = 2 * np.pi * float(t)
    q = np.array(model["home"], np.float64)
    for b, name in enumerate(model["names"]):
        name = str(name)
        ph = LEG_PHASE.get(name[:2])
        if ph is None:
            continue
        if name.endswith("uleg"):
            q[b] += HIP_SWING * np.sin(w + ph)
        elif name.endswith("lleg"):
            q[b] += KNEE_SWING * np.sin(w + ph + np.pi / 2)
    base = np.eye(4)
    base[:3, :3] = rot([0, 1, 0], BODY_PITCH * np.sin(2 * w))
    base[2, 3] = float(model["base_height"]) + BODY_BOB * np.cos(2 * w)
    return q, base


def transforms(model, q, base):
    """(B,4,4): every part's frame in the description's world"""
    T = np.zeros((len(q), 4, 4))
    for b in range(len(q)):                       # parents come before their children
        M = np.eye(4)
        M[:3, :3] = rot(model["axis"][b], q[b])
        M[:3, 3] = model["pos"][b]
        p = int(model["parent"][b])
        T[b] = base if p < 0 else T[p] @ M
    return T


def deform(model, t=None, q=None, base=None):
    """positions (V,3) and unit normals (V,3) in the scene's world, and the parts' frames there (B,4,4)"""
    if q is None:
        q, base = gait(model, t)
    T = np.einsum("ij,bjk->bik", np.asarray(model["to_world"], np.float64), transforms(model, q, base))
    part = model["part"]
    R, o = T[part, :3, :3], T[part, :3, 3]
    P = np.einsum("vij,vj->vi", R, model["local"].astype(np.float64)) + o
    N = np.einsum("vij,vj->vi", R, model["local_normal"].astype(np.float64))
    return P, N / np.linalg.norm(N, axis=1, keepdims=True), T


def rest(model):
    q = np.array(model["home"], np.float64)
    base = np.eye(4)
    base[2, 3] = float(model["base_height"])
    return deform(model, q=q, base=base)
