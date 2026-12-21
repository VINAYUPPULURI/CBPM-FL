"""Render the README chart from the published round-20 summary."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
with (ROOT / "results/final_review/benchmark.csv").open() as source:
    controls = {"Plane", "Plane-M", "Reference", "ReferenceM"}
    rows = sorted((r for r in csv.DictReader(source) if r["method"] not in controls),
                  key=lambda r: -float(r["mean"]))

navy, teal, muted = "#102f47", "#007563", "#516a80"
fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
fig.subplots_adjust(left=.164, right=.92, top=.82, bottom=.11, wspace=.4)
fig.text(.025, .915, "Macro F1 by aggregation method", size=15, weight="bold", color=navy)
fig.text(.97, .92, "ROUND 20    /    MEAN SCORE (%)", ha="right", size=9, weight="bold", color=muted)
for ax, dataset, title, ticks in zip(
    axes, ["NB", "CIC"], ["N-BaIoT", "CICIoT2023"],
    [[99.54, 99.56, 99.58, 99.60, 99.62], [84, 84.5, 85, 85.5, 86]]
):
    ax.set_title(title, loc="left", color=navy, weight="bold", size=12, pad=7)
    ax.set_ylim(9.55, -.55)
    ax.set_xticks(ticks)
    step = ticks[1] - ticks[0]
    ax.set_xlim(ticks[0] - .25 * step, ticks[-1] + .25 * step)
    ax.set_yticks([])
    ax.tick_params(length=0, colors=muted, labelsize=9)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#dfe7ec", linewidth=.7)
    for i, row in enumerate(rows):
        name = row["method"]
        best = name == "Proposed"
        color = teal if best else navy
        weight = "bold" if best else "normal"
        score = float(row[dataset])
        if best:
            ax.axhspan(-.48, .48, color="#e2f6ef", zorder=0)
        if ax is axes[0]:
            ax.text(-.07, i, "CBPM-FL" if best else name, transform=ax.get_yaxis_transform(),
                    ha="right", va="center", color=color, weight=weight)
        ax.scatter(score, i, s=65 if best else 34, color=teal if best else muted, zorder=3)
        ax.text(1.04, i, f"{score:.3f}", transform=ax.get_yaxis_transform(),
                va="center", color=color, weight=weight)
fig.savefig(ROOT / "docs/assets/benchmark.png", dpi=180, facecolor="white")
