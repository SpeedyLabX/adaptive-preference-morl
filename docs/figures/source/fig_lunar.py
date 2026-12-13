"""Lunar-lander flight paths of the Stage-1A policies at four vertex preferences and the centre (illustrative)."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "lunar_illustration.json").read_text())
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LAWS = [
    ("uniform", "Uniform", "#257de0"),
    ("dirichlet_sparse", "Dirichlet(0.25)", "#f47230"),
    ("fixed_face_balanced", "Face-Balanced", "#00b894"),
]
PREFS = ["Landing only", "Shaping only", "Main fuel only", "Side fuel only", "Equal weights"]
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "pdf.fonttype": 42})
fig, axes = plt.subplots(3, 5, figsize=(7.0, 4.3), sharex=True, sharey=True, constrained_layout=True)
for r, (arm, lab, col) in enumerate(LAWS):
    for c, title in enumerate(PREFS):
        ax = axes[r, c]
        ax.plot([-0.2, 0.2], [0, 0], color=INK, lw=2.5, solid_capstyle="butt", zorder=3)  # landing pad
        ax.axhline(0, color=GRID, lw=0.6, zorder=0)
        landed = 0
        for s, paths in D["paths"][arm].items():
            p = np.asarray(paths[c])
            ax.plot(p[:, 0], p[:, 1], color=col, lw=0.9, alpha=0.75, zorder=2)
            ax.plot(*p[-1], "o", ms=2.5, color=col, mec="white", mew=0.3, zorder=4)
            landed += D["returns"][arm][s][c][0] > 0  # positive landing objective: landed rather than crashed
        ax.text(
            0.97,
            0.95,
            f"{landed}/{len(D['paths'][arm])}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7,
            color=INK2,
        )
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-0.1, 1.55)
        ax.set_xticks([])
        ax.set_yticks([])
        if r == 0:
            ax.set_title(title, fontsize=8, color=INK)
        if c == 0:
            ax.set_ylabel(lab, fontsize=8, color=INK)
fig.suptitle(
    "MO-Lunar-Lander: one flight per training seed at each preference (Stage 1A policies, greedy actions)",
    fontsize=8,
    color=INK2,
)
for ext in ("pdf", "png"):
    fig.savefig(HERE / f"fig_lunar_paths.{ext}", dpi=200)
print("ok")
