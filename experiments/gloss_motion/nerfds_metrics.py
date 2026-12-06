# -*- coding: utf-8 -*-
"""
Do the gloss measures of this experiment judge published renders of a real data set differently from PSNR? CPU.

Data: NeRF-DS (Yan et al. 2023; real, hand-held glossy objects that move, two cameras: one trains, one tests) and the
test renders a method's authors published (a folder per scene with gt/ and renders/, e.g. SpectroMotion's
eval_results.zip). No model is trained here.

Per scene, on the test camera's frames:

    PSNR             whole frame, and inside the data set's mask of the moving part (object and hand)
    sharp highlights local highlights of the real image inside the mask (display value above its surround, Gaussian
                     sigma 3 px, by > 0.08): the render's excess at those places, share of the real image's
    own highlights   local highlights found in the render itself: pixels and summed excess, shares of the real image's
    peaks            99th and 99.9th percentile of the linear luminance inside the mask, shares of the real image's
    VMAF             v0.6.1 on the frames as a video, 4x bicubic to 1920 x 1080: whole frame, and with everything
                     outside the mask set to black in both videos

    python experiments/gloss_motion/nerfds_metrics.py --renders data/spectromotion_eval/eval_results/nerfds_dataset \
        --sub test/ours_40000 --label SpectroMotion --out experiments/gloss_motion/results/nerfds_spectromotion
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]


def load(p):
    return np.asarray(imageio.imread(p), np.float64)[..., :3] / 255.0


def lin(d):
    return np.where(d <= 0.04045, d / 12.92, ((d + 0.055) / 1.055) ** 2.4)


def psnr(a, b, m=None):
    e = ((a - b) ** 2).mean(-1)
    e = e[m].mean() if m is not None else e.mean()
    return 10 * np.log10(1.0 / max(e, 1e-12))


def vmaf(ff, dist, ref, n, tmp, tag):
    r = subprocess.run([ff, "-v", "error", "-framerate", "30", "-i", str(dist), "-framerate", "30", "-i", str(ref),
                        "-frames:v", str(n), "-lavfi",
                        "[0:v]scale=iw*4:ih*4:flags=bicubic[d];[1:v]scale=iw*4:ih*4:flags=bicubic[r];"
                        f"[d][r]libvmaf=model=version=vmaf_v0.6.1:log_fmt=json:log_path={tag}.json",
                        "-f", "null", "-"], cwd=tmp, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr)
    return json.loads((Path(tmp) / f"{tag}.json").read_text())["pooled_metrics"]["vmaf"]["mean"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--renders", required=True, help="folder with <scene>/<sub>/{gt,renders}/00000.png ...")
    ap.add_argument("--sub", default="test/ours_40000")
    ap.add_argument("--data", default="data/nerf_ds")
    ap.add_argument("--label", default="method")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    res, lines = {}, []
    head = (f"{a.label} on NeRF-DS, test camera. Shares are of the real image's value inside the mask of the moving part.\n"
            f"{'scene':8s} {'frames':>6} {'mask':>5} {'PSNR':>6} {'in mask':>8} {'sharp hl':>9} {'own px':>7} {'excess':>7} "
            f"{'p99':>5} {'p99.9':>6} {'VMAF':>6} {'in mask':>8}")
    print(head)
    for sd in sorted((ROOT / a.renders).iterdir()):
        scene = sd.name
        ids = json.loads((ROOT / a.data / scene / "dataset.json").read_text())["val_ids"]
        gdir, rdir = sd / a.sub / "gt", sd / a.sub / "renders"
        n = len(list(gdir.glob("*.png")))
        assert n == len(ids), (scene, n, len(ids))
        P, Pm, at, at_ref, npx, npx_ref, ex, ex_ref, p99, p999, share = [], [], [], [], [], [], [], [], [], [], []
        frame = []
        with tempfile.TemporaryDirectory() as tmp:
            for i, vid in enumerate(ids):
                g, r = load(gdir / f"{i:05d}.png"), load(rdir / f"{i:05d}.png")
                m = np.asarray(imageio.imread(ROOT / a.data / scene / "resized_mask" / "1x" / f"{vid}.png.png"))
                m = (m if m.ndim == 2 else m[..., 0]) < 128          # 0 marks the moving part
                yg, yr = g.mean(-1), r.mean(-1)
                hg, hr = yg - gaussian_filter(yg, 3.0), yr - gaussian_filter(yr, 3.0)
                sel, own = (hg > 0.08) & m, (hr > 0.08) & m
                P.append(psnr(g, r)); Pm.append(psnr(g, r, m)); share.append(m.mean())
                at.append(hr[sel].sum()); at_ref.append(hg[sel].sum())
                npx.append(own.sum()); npx_ref.append(sel.sum()); ex.append(hr[own].sum()); ex_ref.append(hg[sel].sum())
                lg, lr = lin(yg[m]), lin(yr[m])
                p99.append((np.percentile(lr, 99), np.percentile(lg, 99)))
                p999.append((np.percentile(lr, 99.9), np.percentile(lg, 99.9)))
                frame.append({"psnr": P[-1], "psnr_mask": Pm[-1], "hl_ref": float(at_ref[-1]), "hl_at": float(at[-1])})
                for im, k in ((g, "g"), (r, "r")):
                    imageio.imwrite(Path(tmp) / f"{k}{i:05d}.png", (np.clip(im * m[..., None], 0, 1) * 255 + 0.5).astype(np.uint8))
            v_all = vmaf(ff, rdir / "%05d.png", gdir / "%05d.png", n, tmp, "all")
            v_mask = vmaf(ff, "r%05d.png", "g%05d.png", n, tmp, "mask")
        p99, p999 = np.array(p99), np.array(p999)
        # within the scene: do the frames PSNR calls worst lose the most highlight?
        ok = np.array(at_ref) > 0
        rho = spearmanr(np.array(Pm)[ok], (np.array(at) / np.maximum(at_ref, 1e-9))[ok]).correlation
        s = {"frames": n, "mask_share": float(np.mean(share)), "psnr": float(np.mean(P)), "psnr_mask": float(np.mean(Pm)),
             "sharp_highlights": float(np.sum(at) / np.sum(at_ref)), "own_px": float(np.sum(npx) / np.sum(npx_ref)),
             "own_excess": float(np.sum(ex) / np.sum(ex_ref)), "peak_p99": float(p99[:, 0].mean() / p99[:, 1].mean()),
             "peak_p999": float(p999[:, 0].mean() / p999[:, 1].mean()), "vmaf": v_all, "vmaf_mask": v_mask,
             "highlight_px_per_frame": float(np.mean(npx_ref)), "frame_rank_corr_psnr_mask_vs_highlights": float(rho)}
        res[scene] = {**s, "per_frame": frame}
        line = (f"{scene.replace('_novel_view', ''):8s} {n:6d} {s['mask_share']:5.2f} {s['psnr']:6.2f} {s['psnr_mask']:8.2f} "
                f"{s['sharp_highlights']:9.2f} {s['own_px']:7.2f} {s['own_excess']:7.2f} {s['peak_p99']:5.2f} "
                f"{s['peak_p999']:6.2f} {s['vmaf']:6.1f} {s['vmaf_mask']:8.1f}")
        print(line, flush=True)
        lines.append(line)
    keys = ["psnr", "psnr_mask", "sharp_highlights", "own_excess", "peak_p999", "vmaf", "vmaf_mask"]
    M = np.array([[res[s][k] for k in keys] for s in res])
    tail = ["", "rank correlation across the scenes (Spearman):"]
    for j in range(1, len(keys)):
        tail.append(f"  PSNR vs {keys[j]:18s} {spearmanr(M[:, 0], M[:, j]).correlation:5.2f}    "
                    f"PSNR in mask vs {keys[j]:18s} {spearmanr(M[:, 1], M[:, j]).correlation:5.2f}")
    tail.append("truth's highlight pixels per frame, and within-scene rank correlation of the frames' PSNR in the mask "
                "with their share of sharp highlights:")
    for s in res:
        tail.append(f"  {s.replace('_novel_view', ''):8s} {res[s]['highlight_px_per_frame']:7.0f} px   "
                    f"{res[s]['frame_rank_corr_psnr_mask_vs_highlights']:5.2f}")
    print("\n".join(tail))
    out = ROOT / a.out
    out.with_suffix(".txt").write_text("\n".join([head] + lines + tail) + "\n", encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(res), encoding="utf-8")


if __name__ == "__main__":
    main()
