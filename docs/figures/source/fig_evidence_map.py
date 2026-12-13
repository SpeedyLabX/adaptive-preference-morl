"""Evidence map: every comparison of the boundary laws with uniform sampling (and with each other), all studies, on one
standardized scale (paired Cohen's d_z over seeds or tasks; approximate 95% interval d +- 1.96 sqrt(1/n + d^2/(2n))).
Values come from the paper's generated macros (gen/numbers.tex) and, for the exploratory Stage-1A Dirichlet rows,
from the
same digest-checked evidence files. Study 5 rows are added when its analysis exists."""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DRAFT = HERE.parent
DATA = HERE / "evidence_map_rows.json"
if not (DRAFT / "paper/gen/numbers.tex").exists():  # repository copy: redraw from the saved rows
    ROWS = [tuple(r) for r in json.loads(DATA.read_text())]
M = (
    {}
    if "ROWS" in globals()
    else {
        k: float(v.replace("$-$", "-").replace("$+$", ""))
        for k, v in re.findall(
            r"\\newcommand\{\\([A-Za-z]+)\}\{(\$[-+]\$[0-9.]+|[0-9.]+)\}", (DRAFT / "paper/gen/numbers.tex").read_text()
        )
    }
)
EV = HERE.parents[2] / "research/evidence"  # used only when rebuilding the rows from the paper sources


def dz_dev(env, arm_a, arm_b):
    if env == "fruit-tree-v0":
        c = json.loads((EV / "stage1a_cpu_exact_oracle_dev_v1.json").read_text())["groups"]["fruit_tree_d6"]["runs"]
        v = {
            a: {
                r["seed"]: r["modes"]["argmax"]["splits"]["non_vertex_face_cap"]["deployed_regret"]["mean_regret"]
                for r in c[a]
            }
            for a in (arm_a, arm_b)
        }
    else:
        g = json.loads((EV / "stage1a_gpu_dev_v1.json").read_text())["benchmarks"][env]["per_arm_seed_records"]
        v = {
            a: {
                s: r["modes"]["argmax"]["non_vertex_face_cap"]["deployed_regret"]["mean_signed_gap"]
                for s, r in g[a].items()
            }
            for a in (arm_a, arm_b)
        }
    x = np.array([v[arm_a][s] - v[arm_b][s] for s in sorted(v[arm_a])])
    return float(x.mean() / x.std(ddof=1))


def build():
    global ROWS
    # rows: (group, label, n, {contrast: (dz, registered_and_supported)})
    S = lambda k: M[k]  # noqa: E731
    ROWS = [
        (
            "Stage 1A (development)",
            "Fruit Tree, d=6",
            12,
            {
                "FU": (S("PUFTDz"), True),
                "DU": (dz_dev("fruit-tree-v0", "dirichlet_sparse", "uniform"), False),
                "FD": (S("PDFTDz"), False),
            },
        ),
        (
            "Stage 1A (development)",
            "Minecart, d=3",
            10,
            {
                "FU": (S("PUMCDz"), False),
                "DU": (dz_dev("minecart-v0", "dirichlet_sparse", "uniform"), False),
                "FD": (S("PDMCDz"), False),
            },
        ),
        (
            "Stage 1A (development)",
            "MO-Lunar-Lander, d=4",
            10,
            {
                "FU": (S("PULLDz"), False),
                "DU": (dz_dev("mo-lunar-lander-v3", "dirichlet_sparse", "uniform"), False),
                "FD": (S("PDLLDz"), False),
            },
        ),
        (
            "Study 2 (Fruit Tree, fresh seeds)",
            "multi-body network",
            24,
            {"FU": (S("StSecMbFBUDz"), False), "DU": (S("StSecMbDUDz"), False), "FD": (S("StSecMbFBDDz"), False)},
        ),
        (
            "Study 2 (Fruit Tree, fresh seeds)",
            "concatenated MLP",
            24,
            {"FU": (S("StBUnifDz"), True), "DU": (S("StSecCcDUDz"), False), "FD": (S("StBDirDz"), False)},
        ),
        (
            "Study 3 (Fruit Tree, fresh seeds)",
            "multi-body network",
            40,
            {"FU": (S("TrFBUDz"), True), "DU": (S("TrDUDz"), True), "FD": (S("TrFBDDz"), False)},
        ),
        (
            "Study 4 (60 random MDPs)",
            "sparse rewards",
            60,
            {"FU": (S("QuSpMCapDz"), True), "DU": (S("QuSpDCapDz"), True), "FD": (S("QuSpMDCapPoolDz"), False)},
        ),
        (
            "Study 4 (60 random MDPs)",
            "dense rewards",
            60,
            {"FU": (S("QuDeMCapDz"), True), "DU": (S("QuDeDCapDz"), True), "FD": (S("QuDeMDCapPoolDz"), False)},
        ),
    ]
    s5 = DRAFT / "study5/out/study5_amend1_analysis.json"
    if s5.exists():
        a = json.loads(s5.read_text())
        f, sec = a["primary_failure_as_worst"]["family_holm4"], a["primary_failure_as_worst"]["secondary_no_decision"]
        for env, lab in (("minecart-v0", "Minecart, d=3"), ("mo-lunar-lander-v3", "MO-Lunar-Lander, d=4")):
            r = {
                c: (f[f"{env}/{law}-uniform"]["dz"], f[f"{env}/{law}-uniform"]["benefit_supported"])
                for c, law in (("FU", "mixture"), ("DU", "dirichlet"))
            }
            r["FD"] = (sec[f"{env}/mixture-dirichlet/cap_regret"]["dz"], False)
            ROWS.append(("Study 5 (36 fresh seeds)", lab, 36, r))
    DATA.write_text(json.dumps(ROWS))


if "ROWS" not in globals():
    build()
COLS = [
    ("FU", "Face-Balanced\nminus Uniform"),
    ("DU", "Dirichlet(0.25)\nminus Uniform"),
    ("FD", "Face-Balanced\nminus Dirichlet(0.25)"),
]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "pdf.fonttype": 42})
ypos, labels, groups, y = [], [], [], 0
for i, (g, lab, n, _) in enumerate(ROWS):
    if i == 0 or g != ROWS[i - 1][0]:
        y += 0.9
        groups.append((y - 0.45, g))
    ypos.append(y)
    labels.append(f"{lab}  (n={n})")
    y += 1
fig, axes = plt.subplots(1, 3, figsize=(7.0, 0.24 * y + 0.9), sharey=True, constrained_layout=True)
for ax, (c, title) in zip(axes, COLS, strict=False):
    ax.axvline(0, color=INK2, lw=0.8)
    ax.xaxis.grid(True, color=GRID, lw=0.5)
    for yy, (_, _, n, r) in zip(ypos, ROWS, strict=False):
        d, sup = r[c]
        h = 1.96 * np.sqrt(1 / n + d * d / (2 * n))
        col = "#257de0" if d < 0 else "#f47230"
        ax.plot([d - h, d + h], [yy, yy], color=col, lw=1.4)
        ax.plot(d, yy, "o", ms=5.5, color=col if sup else "white", mec=col, mew=1.3)
    ax.set_title(title, fontsize=8, color=INK)
    ax.set_xlim(-4.3, 2.3)
    ax.set_xlabel("standardized effect $d_z$", color=INK2)
axes[0].set_yticks(ypos, labels)
axes[0].invert_yaxis()
for yy, g in groups:
    axes[0].annotate(
        g,
        (0, yy),
        xycoords=("axes fraction", "data"),
        xytext=(-150, 0),
        textcoords="offset points",
        fontsize=7.5,
        fontweight="bold",
        color=INK,
        va="center",
        annotation_clip=False,
    )
fig.text(
    0.5,
    -0.01,
    "Below 0: the first law has lower boundary regret. Filled: registered contrast whose benefit criteria were met. "
    "Bars: approximate 95% intervals.",
    ha="center",
    fontsize=7,
    color=INK2,
)
for ext in ("pdf", "png"):
    fig.savefig(HERE / f"fig_evidence_map.{ext}", dpi=200, bbox_inches="tight")
print("ok", len(ROWS))
