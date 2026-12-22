"""Plot accuracy, gold recall and evidence recall per category for both datasets.

Reads data/runs/<run>/analysis/per_task.jsonl and writes accuracy_by_category.png/.pdf next to it.
Usage: uv run --no-project --with matplotlib python scripts/plot_accuracy.py <run-name> [--accuracy-only]
With --accuracy-only it draws accuracy alone and writes accuracy_only_by_category.png/.pdf.
"""

import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

run = Path("data/runs") / sys.argv[1] / "analysis"
rows = [json.loads(line) for line in open(run / "per_task.jsonl")]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = [("Accuracy (judged correct)", "#257de0", lambda r: float(bool(r.get("correct")))),
          ("Gold recall", "#f47230", lambda r: r["gold_retrieved"]["recall"]),
          ("Evidence recall", "#00b894", lambda r: r["evidence_retrieved"]["recall"])]
ONLY = "--accuracy-only" in sys.argv
if ONLY:
    SERIES = SERIES[:1]
OUT = "accuracy_only_by_category" if ONLY else "accuracy_by_category"
PANELS = [("browsecomp_plus", "BrowseComp-Plus", "Number of gold documents",
           [(f"gold_docs_{i}", str(i)) for i in range(1, 10)]),
          ("synthcomp_en", "SynthComp-En", "Question category",
           [("bridge", "Bridge"), ("temporal", "Temporal"), ("star", "Star"), ("container", "Container")])]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "text.color": TEXT, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT, "ytick.color": MUTED})
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True, gridspec_kw={"width_ratios": [10, 5]})
width = 0.6 if ONLY else 0.26
for ax, (dataset, name, xlabel, cats) in zip(axes, PANELS):
    data = [r for r in rows if r["dataset"] == dataset]
    groups = [[r for r in data if r["category"] == key] for key, _ in cats] + [data]
    labels = [f"{label}\n(n={len(g)})" for (_, label), g in zip(cats, groups)] + [f"All\n(n={len(data)})"]
    xs = list(range(len(cats))) + [len(cats) + 0.4]
    for k, (series, color, fn) in enumerate(SERIES):
        values = [statistics.fmean(fn(r) for r in g) if g else 0 for g in groups]
        pos = [x + (k - (len(SERIES) - 1) / 2) * width for x in xs]
        ax.bar(pos, values, width - 0.03, color=color, label=series, linewidth=0)
        for x, v in zip(pos, values):
            ax.text(x, v + 0.012, f"{100 * v:.0f}", ha="center", va="bottom", fontsize=8 if ONLY else 6.5, color=TEXT)
    ax.axvline(len(cats) - 0.3, color=GRID, linewidth=1)
    ax.set_xticks(xs, labels)
    ax.set_xlabel(xlabel)
    ax.set_title(name, loc="left", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.yaxis.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
axes[0].set_ylabel("Accuracy" if ONLY else "Share")
if not ONLY:
    axes[1].legend(frameon=False, loc="upper right", fontsize=8)
title = (f"Accuracy by category, run {sys.argv[1]} (share of tasks the LLM judge marked correct; bar labels in %)"
         if ONLY else f"Accuracy and retrieval of labelled documents by category, run {sys.argv[1]} "
         "(recall = share of a task's documents returned by any search; bar labels in %)")
fig.suptitle(title,
             x=0.01, ha="left", fontsize=9, color=MUTED, y=1.0)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(run / f"{OUT}.{ext}", dpi=150, bbox_inches="tight")
print("wrote", run / f"{OUT}.png")
