"""Minecart: where on the preference triangle each sampling law's policy falls short (illustrative).
Mean greedy signed gap (the frozen Minecart regret definition) over the 10 Stage-1A development seeds, against the
approximate reference of the frozen evaluation (vertex anchors and reference front), on a 120-point grid.
The reference is
approximate, so the gap can be negative where a policy beats it."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "minecart_illustration.json").read_text())
W, ref = np.asarray(D["grid"]), np.asarray(D["reference_utility"])
INK, INK2 = "#191919", "#666666"
LAWS = [("uniform", "Uniform"), ("dirichlet_sparse", "Dirichlet(0.25)"), ("fixed_face_balanced", "Face-Balanced")]
V = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])
XY = W @ V
tri = mtri.Triangulation(XY[:, 0], XY[:, 1])
reg = {a: np.mean([ref - np.asarray(u) for u in D["utility"][a].values()], axis=0) for a, _ in LAWS}
vmax = float(np.quantile(np.concatenate(list(reg.values())), 0.98))
CMAP = LinearSegmentedColormap.from_list("gap", ["#1b5fb0", "#8fbff0", "#eeeeee", "#f0a08a", "#d13a2f", "#7a1610"])
NORM = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55), constrained_layout=True)
for ax, (a, lab) in zip(axes, LAWS, strict=False):
    im = ax.tripcolor(tri, reg[a], cmap=CMAP, norm=NORM, shading="gouraud", rasterized=True)
    ax.plot(*np.vstack([V, V[:1]]).T, color=INK, lw=0.9)
    for v, name, off in zip(V, ["ore 1", "ore 2", "fuel"], [(-0.02, -0.07), (0.02, -0.07), (0, 0.04)], strict=False):
        ax.text(v[0] + off[0], v[1] + off[1], name, ha="center", va="center", fontsize=7.5, color=INK2)
    ax.set_title(f"{lab}\nmean gap {reg[a].mean():+.3f}", fontsize=8, color=INK)
    ax.set_aspect("equal")
    ax.axis("off")
cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
cb.set_label("gap to reference\n(red: falls short; blue: beats it)", color=INK2)
cb.outline.set_visible(False)
for ext in ("pdf", "png"):
    fig.savefig(HERE / f"fig_minecart_map.{ext}", dpi=200)
print({a: round(float(reg[a].mean()), 4) for a in reg}, "min", {a: round(float(reg[a].min()), 4) for a in reg})
