# -*- coding: utf-8 -*-
"""
Figure for highlight_slip.py: share of a highlight's excess found after a turn, along the specular and the material
correspondence, against the turn between the two frames. Reads results/slip_<tag>_gap<N>.json.

    python experiments/gloss_motion/slip_plot.py blob1 bunny_tex -> results/slip_shares.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(__file__).resolve().parent / "results"
GAPS = [1, 2, 4, 8]
tags = sys.argv[1:]
fig, axes = plt.subplots(1, len(tags), figsize=(5.6 * len(tags), 5.6), sharey=True, squeeze=False)
for ax, tag in zip(axes[0], tags):
    runs = [json.loads((RES / f"slip_{tag}_gap{g}.json").read_text()) for g in GAPS]
    deg = [2.0 * g for g in GAPS]
    labels = [k for k in runs[0]["sets"] if "other noise" not in k]
    # marker tells the image set apart, line style the correspondence; all black, so it prints and reads without colour
    for lab, mk in zip(labels, ["o", "s", "^", "D", "v"]):
        short = lab.split(" (")[0]
        ax.plot(deg, [r["sets"][lab]["share_specular"] for r in runs], "k-", marker=mk, ms=7, lw=1.6, label=f"{short}: specular")
        ax.plot(deg, [r["sets"][lab]["share_material"] for r in runs], "k--", marker=mk, ms=7, lw=1.6, mfc="white",
                label=f"{short}: material")
    ax.set_xscale("log", base=2)
    ax.set_xticks(deg, [f"{d:g}" for d in deg])
    ax.set_title(runs[0]["name"].split("__")[0] + (", textured" if tag.endswith("tex") else ""), color="k")
    ax.set_xlabel("turn between the two frames (degrees)", color="k")
    ax.grid(True, color="#b0b0b0", lw=0.8)
    ax.tick_params(colors="k")
    for sp in ax.spines.values():
        sp.set_color("k")
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16))
axes[0][0].set_ylabel("share of the highlight's excess found at the target", color="k")
axes[0][0].set_ylim(0, 1.2)
fig.tight_layout()
fig.savefig(RES / "slip_shares.png", dpi=150)
print(RES / "slip_shares.png")
