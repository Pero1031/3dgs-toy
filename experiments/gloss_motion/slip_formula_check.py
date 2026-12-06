# first-order formula (Weingarten map) against the direct search on the mesh, geometry only
import json, sys, numpy as np
from pathlib import Path
from plyfile import PlyData
from scipy.spatial import cKDTree
name, mesh, gap = sys.argv[1], sys.argv[2], int(sys.argv[3])
def rot_y(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg)); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
unit = lambda x: x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
m = PlyData.read(mesh)["vertex"]
V = np.stack([m["x"],m["y"],m["z"]],1).astype(float); N = unit(np.stack([m["nx"],m["ny"],m["nz"]],1).astype(float))
tree = cKDTree(V)
meta = json.loads((Path("data/gloss_motion_png")/name/"transforms_test.json").read_text()); fr = meta["frames"]
W = H = 256; focal = 0.5*W/np.tan(0.5*meta["camera_angle_x"])
def project(X, c2w):
    Xc = (X-c2w[:3,3])@c2w[:3,:3]; z=-Xc[:,2]; return np.stack([0.5*W+focal*Xc[:,0]/z-0.5, 0.5*H-focal*Xc[:,1]/z-0.5],1)
k=14; k1=k+gap
a0, a1 = 60*(fr[k]["time"]-0.5), 60*(fr[k1]["time"]-0.5)
R0, R1 = rot_y(a0), rot_y(a1); C0, C1 = np.asarray(fr[k]["transform_matrix"]), np.asarray(fr[k1]["transform_matrix"])
x0, n0 = V@R0.T, N@R0.T
facing = (unit(C0[:3,3]-x0)*n0).sum(-1) > 0.5
rng = np.random.default_rng(0); sel = rng.choice(np.nonzero(facing)[0], 3000, replace=False)
v0 = unit(C0[:3,3]-x0[sel]); lamp = 2*(n0[sel]*v0).sum(-1,keepdims=True)*n0[sel]-v0
# search
Vp = np.concatenate([V, np.full((1,3),1e6)]); Np = np.concatenate([N, [[0,1,0]]])
_, nb = tree.query(V[sel], k=1500, distance_upper_bound=0.02*gap)
best = np.zeros(len(sel), int); ang = np.zeros(len(sel))
for s in range(0,len(sel),256):
    j = nb[s:s+256]; xj, nj = Vp[j]@R1.T, Np[j]@R1.T
    c = (nj*unit(lamp[s:s+256,None,:]+unit(C1[:3,3]-xj))).sum(-1); c[j==len(V)] = -1
    b = c.argmax(1); best[s:s+256] = j[np.arange(len(b)),b]; ang[s:s+256] = np.degrees(np.arccos(np.clip(c[np.arange(len(b)),b],-1,1)))
# formula: Weingarten map from neighbours within r
r = float(sys.argv[4]) if len(sys.argv) > 4 else 0.006
f_form = np.full(len(sel), np.nan); kap = np.full(len(sel), np.nan)
for i, vi in enumerate(sel):
    nbr = tree.query_ball_point(V[vi], r)
    n = N[vi]; t1 = unit(np.cross(n, [0,1,0.0]) if abs(n[1])<0.95 else np.cross(n,[1,0,0.0])); t2 = np.cross(n, t1)
    dx = V[nbr]-V[vi]; dn = N[nbr]-n
    A = np.stack([dx@t1, dx@t2],1); B = np.stack([dn@t1, dn@t2],1)
    Wm, *_ = np.linalg.lstsq(A, B, rcond=None); Wm = Wm.T; Wm = 0.5*(Wm+Wm.T)
    h1 = unit(lamp[i]+unit(C1[:3,3]-V[vi]@R1.T)); dn_need = h1@R1 - n          # object frame
    d2 = np.array([dn_need@t1, dn_need@t2])
    if abs(np.linalg.det(Wm)) < 1e-6: continue
    du = np.linalg.solve(Wm, d2); xs = V[vi]+du[0]*t1+du[1]*t2
    p0 = project((V[vi]@R0.T)[None], C0)[0]; pm = project((V[vi]@R1.T)[None], C1)[0]; ps = project((xs@R1.T)[None], C1)[0]
    f_form[i] = ((ps-p0)@(pm-p0))/max(((pm-p0)**2).sum(),1e-9)
    # scalar version: 1 - sin(phi)/(kappa d), kappa the normal curvature along the turn
    tdir = unit(np.cross([0,1,0.0], n)); tt = np.array([tdir@t1, tdir@t2]); kap[i] = tt@Wm@tt
p0 = project(V[sel]@R0.T, C0); pm = project(V[sel]@R1.T, C1); ps = project(V[best]@R1.T, C1)
f_search = ((ps-p0)*(pm-p0)).sum(-1)/np.maximum(((pm-p0)**2).sum(-1),1e-9)
sinphi = np.sqrt(1-N[sel][:,1]**2); d = np.hypot(V[sel][:,0], V[sel][:,2])
f_scalar = 1 - sinphi/(kap*d)
ok = (ang < 1.5) & np.isfinite(f_form) & (np.linalg.norm(pm-p0,axis=1) > 1.0)
for lab, f in (("Weingarten map", f_form), ("scalar 1 - sin(phi)/(kappa d)", f_scalar)):
    g = ok & np.isfinite(f) & (np.abs(f) < 20)
    print(f"{name} gap {gap} r {r*1000:.0f} mm, {lab}: n {g.sum()} of {len(sel)}; search f quartiles {np.percentile(f_search[g],[25,50,75]).round(2)}; "
          f"formula {np.percentile(f[g],[25,50,75]).round(2)}; median |diff| {np.median(np.abs(f[g]-f_search[g])):.3f}; "
          f"Spearman {__import__('scipy.stats').stats.spearmanr(f[g], f_search[g])[0]:.3f}")
