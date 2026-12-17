"""Render the two result figures used in README.md (images/results_*.png).

Numbers are copied from data/evals/summary.jsonl (4 eval seeds 42/0/1/2 x 50 episodes;
mean ± sample std) and the per-epoch seed-0 evals recorded in OPTIMIZATION_PLAN.md §8.10/§8.11.
Run:  .venv/bin/python scripts/make_readme_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "images"

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
BLUE = "#257de0"     # categorical slot 1
ORANGE = "#f47230"   # categorical slot 2
GRAY = "#b3b3b3"     # baselines (not a series hue)

PAPER_MEAN, PAPER_STD = 96.0, 2.83

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2,
    "ytick.color": TEXT,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
})


def success_bars():
    # (label, per-seed success % for eval seeds 42/0/1/2, is_ours)
    rows = [
        ("v2-final  (pretrained, chain loss, old pipeline)", [94, 94, 94, 98], True),
        ("B  (pretrained, chain loss)", [94, 96, 90, 88], True),
        ("A  (from scratch, chain loss)", [92, 84, 90, 92], True),
        ("#1  (pretrained, no chain loss)", [88, 84, 80, 78], True),
        ("v1  (frozen encoder, 5 ep)", [4, 14, 8, 22], False),
        ("upstream recipe, 1 epoch", [10, 10, 8, 12], False),
        ("random policy", [8, 4, 6, 2], False),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 4.1), dpi=200)
    y = np.arange(len(rows))[::-1]
    for yi, (label, vals, ours) in zip(y, rows):
        m, s = np.mean(vals), np.std(vals, ddof=1)
        ax.barh(yi, m, height=0.56, color=BLUE if ours else GRAY, zorder=2)
        ax.errorbar(m, yi, xerr=s, fmt="none", ecolor=TEXT2, elinewidth=1.2, capsize=3, zorder=3)
        ax.text(104, yi, f"{m:.1f} ± {s:.1f}", va="center", ha="left", color=TEXT, fontsize=9)
    ax.axvspan(PAPER_MEAN - PAPER_STD, min(PAPER_MEAN + PAPER_STD, 100), color=GRID, alpha=0.6, zorder=0)
    ax.axvline(PAPER_MEAN, color=TEXT2, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.text(PAPER_MEAN, len(rows) - 0.35, f"paper  {PAPER_MEAN:.1f} ± {PAPER_STD}", ha="right",
            va="bottom", color=TEXT2, fontsize=9)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 120)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("PushT planning success rate (%)  ·  4 eval seeds × 50 episodes, mean ± std")
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "results_success.png", facecolor=SURFACE)
    plt.close(fig)


def per_epoch():
    ep = np.arange(1, 11)
    b = [82, 68, 86, 84, 86, 92, 94, 94, 96, 96]
    a = [28, 58, 72, 70, 74, 90, 84, 88, 90, 84]          # ep1-3 after precise-BN recalibration
    a_raw = [8, 46, 56]                                    # ep1-3 as saved (lagging BN running stats)
    fig, ax = plt.subplots(figsize=(8.6, 3.9), dpi=200)
    ax.axhspan(PAPER_MEAN - PAPER_STD, 100, color=GRID, alpha=0.6, zorder=0)
    ax.axhline(PAPER_MEAN, color=TEXT2, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.text(1.0, PAPER_MEAN - 3.6, f"paper  {PAPER_MEAN:.1f} ± {PAPER_STD}", color=TEXT2, fontsize=9, va="top")
    ax.plot(ep, b, color=BLUE, lw=2, marker="o", ms=5, zorder=4, label="B  pretrained encoder")
    ax.plot(ep, a, color=ORANGE, lw=2, marker="o", ms=5, zorder=4, label="A  from-scratch encoder")
    ax.plot(ep[:3], a_raw, ls="none", marker="o", ms=6, mfc=SURFACE, mec=ORANGE, mew=1.5, zorder=3,
            label="A  epochs 1–3 before BN recalibration")
    for x0, y0, y1 in zip(ep[:3], a_raw, a[:3]):
        ax.plot([x0, x0], [y0 + 2, y1 - 2], color=ORANGE, lw=0.8, alpha=0.5, zorder=2)
    for lbl, yv in (("B", b[-1]), ("A", a[-1])):
        ax.text(10.22, yv, lbl, color=TEXT, va="center", fontsize=10, fontweight="bold",
                bbox=dict(boxstyle="square,pad=0.15", fc=SURFACE, ec="none"), zorder=5)
    ax.set_xlim(0.6, 10.6)
    ax.set_ylim(0, 102)
    ax.set_xticks(ep)
    ax.set_xlabel("training epoch  (snapshot evaluated on eval seed 0, 50 episodes)")
    ax.set_ylabel("success rate (%)")
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(OUT / "results_per_epoch.png", facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    success_bars()
    per_epoch()
    print("wrote", OUT / "results_success.png", OUT / "results_per_epoch.png")
