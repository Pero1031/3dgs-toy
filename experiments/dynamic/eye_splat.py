# -*- coding: utf-8 -*-
"""
The eye as a camera that follows its gaze and integrates over time, written into the Gaussians' covariance.

The eye sums light over some tens of milliseconds, along the path of the gaze. With a Gaussian temporal response of
width sigma_e and a gaze that moves over the screen with velocity u, the image on the retina is

    P(xi, t) = integral  h(s) I(xi + u s, t + s) ds          h = N(0, sigma_e^2),  xi: position relative to the gaze

A spacetime Gaussian (gs/spacetime.py) is, on the screen, a Gaussian in (x, t): centre m + v (t - tau), footprint S,
temporal width sigma_t. Relative to the gaze its velocity is w = v - u, and the integral above adds sigma_e^2 to the
temporal variance of that 3D Gaussian. Conditioning on t again gives a Gaussian of the same kind, with

    kappa = sigma_t^2 / (sigma_t^2 + sigma_e^2)          rho = sigma_t^2 sigma_e^2 / (sigma_t^2 + sigma_e^2)
    centre      m + v dt - (1 - kappa) w dt              dt = t - tau
    footprint   S + rho w w^T                            (smeared along its motion relative to the gaze)
    lifetime    sqrt(sigma_t^2 + sigma_e^2)
    opacity     o * sqrt(kappa) / sqrt(1 + rho w^T S^-1 w)

("closed form"). It is exact for light that adds; alpha compositing is not linear, so it is compared here with the
integral itself: frames rendered at 13 times around t, shifted along the gaze and averaged ("brute force").

Two gazes: fixation (u = 0) and pursuit of the cube (u = the cube's velocity on the screen at t). CPU.

    python experiments/dynamic/eye_splat.py logs/dyn_orbit_st/ckpt_005000.pt --out <folder for images>
"""
import argparse
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import make_toy_dynamic as toy  # noqa: E402
from gs.camera import Camera  # noqa: E402
from gs.rasterize import conic_and_radius, covariance_3d, rasterize  # noqa: E402
from gs.sh import eval_sh  # noqa: E402
from gs.spacetime import SpacetimeModel  # noqa: E402


def project(model, cam, t):
    """screen centre, footprint (with the rasterizer's +0.3), screen velocity, depth, colour, opacity, dt, sigma_t"""
    p = model.params
    dt = float(t) - p["t_center"]
    means = p["means"] + p["velocity"] * dt
    pc = means @ cam.R.T + cam.t
    x, y, z = pc.unbind(-1)
    keep = z > 0.2
    lim_x, lim_y = 1.3 * 0.5 * cam.W / cam.fx, 1.3 * 0.5 * cam.H / cam.fy
    zs = z.clamp(min=0.2)
    tx, ty = (x / zs).clamp(-lim_x, lim_x) * zs, (y / zs).clamp(-lim_y, lim_y) * zs
    zero = torch.zeros_like(z)
    J = torch.stack([cam.fx / zs, zero, -cam.fx * tx / (zs * zs), zero, cam.fy / zs, -cam.fy * ty / (zs * zs)],
                    -1).reshape(-1, 2, 3)
    JW = J @ cam.R
    cov3d = covariance_3d(torch.exp(p["log_scales"]), F.normalize(p["quats"], dim=-1))
    cov2d = JW @ cov3d @ JW.transpose(1, 2) + 0.3 * torch.eye(2)
    means2d = torch.stack([cam.fx * x / zs + cam.cx, cam.fy * y / zs + cam.cy], -1)
    vel2d = (JW @ p["velocity"][..., None]).squeeze(-1)
    return dict(means2d=means2d, cov2d=cov2d, vel2d=vel2d, depth=z, keep=keep, means=means, dt=dt.squeeze(-1),
                sigma_t=model.t_scales.squeeze(-1), opacity=torch.sigmoid(p["opacity_logits"]).squeeze(-1))


def draw(model, cam, bg, sh_degree, g, means2d, cov2d, opacity):
    ids = torch.nonzero(g["keep"] & (opacity > 1.0 / 255.0)).squeeze(1)
    p = model.params
    n_coef = (sh_degree + 1) ** 2
    sh = torch.cat([p["sh0"][ids], p["shN"][ids, : n_coef - 1]], 1)
    color = (eval_sh(sh_degree, sh, F.normalize(g["means"][ids] - cam.center, dim=-1)) + 0.5).clamp(min=0.0)
    conic, _, tile_radius = conic_and_radius(cov2d[ids], opacity[ids])
    image, _, _ = rasterize(means2d[ids], conic, opacity[ids], color, tile_radius, g["depth"][ids], cam.W, cam.H, bg)
    return image


def plain(model, cam, bg, sh_degree, t):
    g = project(model, cam, t)
    w = torch.exp(-0.5 * (g["dt"] / g["sigma_t"]) ** 2)
    return draw(model, cam, bg, sh_degree, g, g["means2d"], g["cov2d"], g["opacity"] * w)


def eye_params(g, u, sigma_e, domain="alpha"):
    """the closed form: centre, footprint, opacity of every Gaussian as the eye receives it; and its attenuation.
    domain "alpha": the factor scales the opacity. "depth": it scales the optical depth -log(1 - opacity), which
    adds along a ray, so that a surface handed from one Gaussian to the next stays opaque"""
    st2, se2 = g["sigma_t"] ** 2, sigma_e ** 2
    kappa, rho = st2 / (st2 + se2), st2 * se2 / (st2 + se2)
    w = g["vel2d"] - u
    means2d = g["means2d"] - ((1 - kappa) * g["dt"])[:, None] * w
    cov2d = g["cov2d"] + rho[:, None, None] * w[:, :, None] * w[:, None, :]
    q = (w[:, None, :] @ torch.linalg.solve(g["cov2d"], w[:, :, None])).reshape(-1)      # w^T S^-1 w
    atten = torch.sqrt(kappa) / torch.sqrt(1 + rho * q)
    opacity = g["opacity"] * torch.exp(-0.5 * g["dt"] ** 2 / (st2 + se2)) * atten
    if domain == "depth":
        o_t = (g["opacity"] * torch.exp(-0.5 * g["dt"] ** 2 / st2)).clamp(max=0.99)
        c = torch.where(o_t > 1e-6, -torch.log1p(-o_t) / o_t.clamp(min=1e-6), torch.ones_like(o_t))
        opacity = 1 - torch.exp(-c * opacity)
    return means2d, cov2d, opacity, atten, torch.sqrt(rho * (w * w).sum(-1))


def closed(model, cam, bg, sh_degree, t, u, sigma_e, domain="alpha"):
    g = project(model, cam, t)
    m, c, o, _, _ = eye_params(g, u, sigma_e, domain)
    return draw(model, cam, bg, sh_degree, g, m, c, o)


def brute(model, cam, bg, sh_degree, t, u, sigma_e, k=13):
    s = torch.linspace(-3, 3, k) * sigma_e
    wts = torch.exp(-0.5 * (s / sigma_e) ** 2)
    wts /= wts.sum()
    acc = 0
    for si, wi in zip(s.tolist(), wts.tolist()):
        c = Camera(cam.R, cam.t, cam.fx, cam.fy, cam.cx - float(u[0]) * si, cam.cy - float(u[1]) * si, cam.W, cam.H)
        acc = acc + wi * plain(model, c, bg, sh_degree, t + si)
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--views", nargs="*", type=int, default=[2, 12])
    ap.add_argument("--times", nargs="*", type=float, default=[0.3, 0.6])
    ap.add_argument("--sigma-e", nargs="*", type=float, default=[0.005, 0.01, 0.02],
                    help="width of the eye's temporal response in units of the clip's length (20 ms of a 4 / 2 / 1 s clip)")
    ap.add_argument("--opacity-scale", type=float, default=1.0, help="check: scale all opacities (small = light adds)")
    ap.add_argument("--out")
    ap.add_argument("--json")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    ck = torch.load(ROOT / a.ckpt, map_location="cpu", weights_only=False)
    model = SpacetimeModel.from_state_dict(ck["model"], device="cpu")
    bg, sh_degree, args = ck["bg"].float(), ck["sh_degree"], ck["args"]
    if a.opacity_scale != 1.0:
        o = torch.sigmoid(model.params["opacity_logits"]) * a.opacity_scale
        model.params["opacity_logits"] = torch.log(o / (1 - o))
    orbit = "orbit" in args["datadir"]
    meta = json.loads((ROOT / args["datadir"] / "transforms_test.json").read_text())
    W, H, focal = ck["camera"]["W"], ck["camera"]["H"], ck["camera"]["focal"]
    st = model.t_scales.squeeze(-1)
    print(f"{a.ckpt}: {len(model)} Gaussians, {W}x{H}; temporal width sigma_t (units of the clip): "
          "quartiles {:.4f} / {:.4f} / {:.4f}".format(*np.percentile(st.numpy(), [25, 50, 75])))

    def cube_px(cam, t):
        b = torch.tensor(toy.scene(t, orbit)[2], dtype=torch.float32)
        pc = cam.R @ b + cam.t
        return torch.stack([cam.fx * pc[0] / pc[2] + cam.cx, cam.fy * pc[1] / pc[2] + cam.cy])

    rows = []
    print(f"{'view':>4} {'t':>5} {'gaze':>8} {'sigma_e':>8} | {'eye changes the frame by':>25} {'alpha: misses':>14} {'captured':>9} "
          f"{'depth: misses':>14} {'captured':>9} | visible Gaussians: {'median attenuation':>19} {'below 0.5':>10} {'median smear px':>16}")
    for vi in a.views:
        cam = Camera.from_blender(np.array(meta["frames"][vi]["transform_matrix"]), W, H, focal, device="cpu")
        for t in a.times:
            u_cube = (cube_px(cam, t + 1e-3) - cube_px(cam, t - 1e-3)) / 2e-3
            base = plain(model, cam, bg, sh_degree, t)
            g = project(model, cam, t)
            vis = g["keep"] & (g["opacity"] * torch.exp(-0.5 * (g["dt"] / g["sigma_t"]) ** 2) > 0.05)
            for gaze, u in (("fixate", torch.zeros(2)), ("pursue", u_cube)):
                for se in a.sigma_e:
                    ref = brute(model, cam, bg, sh_degree, t, u, se)
                    cf = closed(model, cam, bg, sh_degree, t, u, se)
                    cfd = closed(model, cam, bg, sh_degree, t, u, se, "depth")
                    d2 = (cfd - ref).abs().mean().item()
                    _, _, _, atten, smear = eye_params(g, u, se)
                    d0, d1 = (base - ref).abs().mean().item(), (cf - ref).abs().mean().item()
                    # inside the objects (7 px from any background pixel in the plain and the eye's frame) and the rest
                    fg = (((base - bg).abs().amax(-1) > 0.05) & ((ref - bg).abs().amax(-1) > 0.05)).float()
                    inside = -F.max_pool2d(-fg[None, None], 15, 1, 7)[0, 0] > 0.5
                    part = lambda x, m_: (x - ref).abs()[m_].sum().item()
                    cap_in = 1 - part(cf, inside) / max(part(base, inside), 1e-9)
                    cap_out = 1 - part(cf, ~inside) / max(part(base, ~inside), 1e-9)
                    share_in = part(base, inside) / max(part(base, inside) + part(base, ~inside), 1e-9)
                    row = dict(view=vi, t=t, gaze=gaze, sigma_e=se, eye_effect=d0, closed_error=d1, captured=1 - d1 / d0,
                               depth_error=d2, depth_captured=1 - d2 / d0,
                               captured_inside=cap_in, captured_edges=cap_out, effect_share_inside=share_in,
                               atten_median=atten[vis].median().item(), atten_below_half=(atten[vis] < 0.5).float().mean().item(),
                               smear_median=smear[vis].median().item(), gaze_speed=float(u.norm()))
                    rows.append(row)
                    print(f"{vi:4d} {t:5.2f} {gaze:>8} {se:8.3f} | {d0:25.4f} {d1:14.4f} {row['captured']:9.2f} "
                          f"{d2:14.4f} {row['depth_captured']:9.2f} | in {cap_in:5.2f} edge {cap_out:5.2f} (in = {share_in:4.2f} of effect) | "
                          f"{'':19s}{row['atten_median']:19.2f} {row['atten_below_half']:10.2f} {row['smear_median']:16.2f}",
                          flush=True)
                    if a.out and se == a.sigma_e[len(a.sigma_e) // 2]:
                        out = Path(a.out)
                        out.mkdir(parents=True, exist_ok=True)
                        strip = torch.cat([base, ref, cfd, (cfd - ref).abs() * 4, cf, (cf - ref).abs() * 4], 1).clamp(0, 1)
                        imageio.imwrite(out / f"v{vi}_t{t:g}_{gaze}.png", (strip.numpy() * 255 + 0.5).astype(np.uint8))
            print(f"     (cube moves at {float(u_cube.norm()):.0f} px per clip length on the screen)")
    if a.json:
        Path(a.json).write_text(json.dumps(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
