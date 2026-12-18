"""Draw the report figures from the committed metrics."""
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
mpl.rcParams.update({"font.family": ["DejaVu Sans", "Noto Sans CJK SC"], "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False,
                     "xtick.major.size": 0, "ytick.major.size": 0, "text.color": "#182f45",
                     "xtick.color": "#455e71", "ytick.color": "#182f45"})
navy, teal, rust, grey = "#234d78", "#08786f", "#b44a29", "#dfe6eb"


def export(fig, name):
    fig.savefig(OUT / name, dpi=240, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def paired():
    pairs = json.loads((DATA / "paired.json").read_bytes())
    labels = {"rag-closed": "V1 − 闭卷", "frozen-bm25": "原始 DPR − BM25",
              "rag-frozen": "V1 − 原始 DPR", "lsr-ensemble": "V2 − 原始 DPR 集成",
              "two-lsr": "固定两步 − V2", "adaptive-lsr": "V3 − V2"}
    intervals(pairs, labels, "paired.png", (-13, 43), [-10, 0, 10, 20, 30])


def confirmation():
    pairs = json.loads((DATA / "round2" / "paired.json").read_bytes())
    variant = next(k.split("_mean-")[0] for k in pairs if k.endswith("-lsr_mean"))
    labels = {"rag-frozen": "V1 − 原始 DPR（序列）",
              f"{variant}_mean-lsr_mean": "改进 LSR − 原 LSR",
              f"{variant}_mean-ensemble": "改进 LSR − 原始 DPR（集成）",
              "gated-adaptive": "加门槛 − 原路由",
              "gated-lsr": "加门槛 − 固定单步"}
    intervals(pairs, labels, "confirmation.png", (-6, 14), [-5, 0, 5, 10])


def intervals(pairs, labels, path, limits, ticks):
    fig, ax = plt.subplots(figsize=(8.8, len(labels) * 2.35 / 6))
    ax.set_xlim(*limits)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.set_xticks(ticks)
    ax.grid(axis="x", color=grey, zorder=0, lw=0.7)
    ax.axvline(0, lw=1, color="#60798d")
    for y, key in enumerate(reversed(labels)):
        em = pairs[key]["em"]
        low, high = em["CI95"]
        color = teal if low > 0 else rust if high < 0 else navy
        ax.plot([low, high], [y, y], color=color, lw=2.6, solid_capstyle="round")
        ax.scatter(em["delta"], y, color=color, s=42, zorder=3, edgecolor="white", lw=0.65)
        ax.text(limits[1] - 0.2, y, f"{em['delta']:+.2f}", color=color, fontweight="bold", ha="right", va="center")
    ax.set_yticks(range(len(labels)), labels=list(reversed(labels.values())))
    export(fig, path)


def routing():
    stats = json.loads((DATA / "routing.json").read_bytes())
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.8, 2.48), gridspec_kw={"wspace": 0.42})
    mat = np.array(stats["rows_best_cols_chosen"])
    routes = ["闭卷", "单步", "两步"]
    left.imshow(mat, cmap="Blues", aspect="auto", vmin=0, vmax=490)
    for i, j in np.ndindex(mat.shape):
        left.text(j, i, str(mat[i, j]), va="center", ha="center", fontsize=12,
                  color="white" if mat[i, j] > 245 else navy, fontweight="bold")
    left.set_yticks(range(3), labels=routes)
    left.set_xticks(range(3), labels=routes)
    left.set_title("事后标签（行）与预测路线（列）", fontsize=11, pad=10)
    outcomes = np.asarray(stats["versus_lsr_losses_ties_wins_by_route"])
    right.set_title("相对固定单步，答对题数的变化", fontsize=11, pad=10)
    for y, (lost, _, won) in enumerate(outcomes):
        right.barh(y, -lost, color=rust, height=0.32)
        right.barh(y, won, color=teal, height=0.32)
        right.text(-lost - 3, y, f"−{lost}" if lost else "0", va="center", ha="right", color=rust)
        right.text(won + 3, y, f"+{won}" if won else "0", va="center", color=teal)
    right.axvline(0, color="#7793a7", lw=0.8)
    right.set_yticks(range(3), labels=routes)
    right.set_xlim(-108, 25)
    right.set_xticks([-80, -40, 0])
    right.invert_yaxis()
    export(fig, "routing.png")


def overview():
    with (DATA / "summary.csv").open() as f:
        data = {r["method"]: r for r in csv.DictReader(f) if r["split"] == "test"}
    names = ["闭卷", "BM25", "原始 DPR", "V1 序列", "原始 DPR 集成", "V2 集成", "固定两步", "V3 路由"]
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.1), sharey=True)
    for ax, col, title, color in zip(axes, ["EM", "F1", "ms"], ["EM（%）", "F1（%）", "批均摊耗时（ms/题）"],
                                     [navy, teal, rust], strict=True):
        vals = [float(row[col]) for row in data.values()]
        ax.barh(range(8), vals, color=color, height=0.54)
        for y, val in enumerate(vals):
            ax.text(val + 0.65, y, f"{val:.2f}", va="center", fontsize=9.5)
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlim(0, max(vals) * 1.29)
        ax.set_xticks([])
    axes[0].set_yticks(range(8), labels=names)
    axes[0].invert_yaxis()
    export(fig, "overview.png")


if __name__ == "__main__":
    paired()
    routing()
    overview()
    if (DATA / "round2" / "paired.json").is_file():
        confirmation()
