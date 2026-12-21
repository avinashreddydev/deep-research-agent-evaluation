"""Plot gold and evidence documents per question, one panel per quantity.

Reads reports/query_hops.csv and writes to paper/figures/:
  gold_evidence_browsecomp_plus.pdf  three panels: gold, evidence, evidence minus gold
  gold_evidence_synthcomp_en.pdf     one panel: evidence chunks (gold is always one)
Usage: uv run --no-project --with matplotlib python scripts/plot_gold_evidence.py
"""

import collections
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

GOLD, EVIDENCE, SUPPORT = "#77AADD", "#EE8866", "#44BB99"  # pastel blue, orange and mint
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
OUT_DIR = Path("paper/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

rows = list(csv.DictReader(open("reports/query_hops.csv")))
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": MUTED,
                     "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED})


def panel(ax, counts, color, title, xlabel, ylabel=True):
    xs = list(range(min(counts), max(counts) + 1))
    ax.bar(xs, [counts[x] for x in xs], 0.7, color=color, zorder=3)
    for x in xs:
        if counts[x]:
            ax.annotate(str(counts[x]), (x, counts[x]), ha="center", va="bottom", fontsize=5.4,
                        xytext=(0, 1.5), textcoords="offset points")
    ax.set_title(title, loc="left", fontsize=8.5, fontweight="bold", pad=6)
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel("Questions")
    ax.set_xticks(xs)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.set_ylim(0, max(counts.values()) * 1.12)


def counts(dataset, column):
    return collections.Counter(int(r[column]) for r in rows if r["dataset"] == dataset)


# BrowseComp-Plus: (a) gold, (b) evidence and (c) evidence minus gold in separate panels.
fig, axes = plt.subplots(1, 3, figsize=(8.0, 2.5), gridspec_kw={"width_ratios": [8, 13, 13]})
panel(axes[0], counts("browsecomp-plus", "gold_docs"), GOLD, "(a) Gold documents", "Gold documents per question")
panel(axes[1], counts("browsecomp-plus", "evidence_docs"), EVIDENCE, "(b) Evidence documents",
      "Evidence documents per question", ylabel=False)
panel(axes[2], counts("browsecomp-plus", "evidence_minus_gold"), SUPPORT, "(c) Evidence minus gold",
      "Evidence documents that are not gold", ylabel=False)
fig.tight_layout(w_pad=1.2)
fig.savefig(OUT_DIR / "gold_evidence_browsecomp_plus.pdf", bbox_inches="tight")

# SynthComp-En: every question has exactly one gold chunk (stated in the caption), so only evidence is plotted.
fig, ax = plt.subplots(figsize=(3.6, 2.4))
panel(ax, counts("synthcomp-en", "evidence_docs"), EVIDENCE, "Evidence chunks", "Evidence chunks per question")
fig.tight_layout()
fig.savefig(OUT_DIR / "gold_evidence_synthcomp_en.pdf", bbox_inches="tight")
print("wrote 2 figures to", OUT_DIR)

# SynthComp-En categories: number and share of questions per category.
CATEGORY = "#BBAADD"  # pastel violet
NAMES = {"sg": "Bridge", "temporal": "Temporal", "star": "Star", "container": "Container"}
cats = collections.Counter(r["mechanism"] for r in rows if r["dataset"] == "synthcomp-en")
order = sorted(cats, key=cats.get)  # largest category at the top
total = sum(cats.values())
ys = list(range(len(order)))
fig, ax = plt.subplots(figsize=(3.4, 1.7))
ax.barh(ys, [cats[k] for k in order], 0.62, color=CATEGORY, zorder=3)
for y, k in zip(ys, order):
    ax.annotate(f"{cats[k]} ({100 * cats[k] / total:.1f}%)", (cats[k], y), ha="left", va="center", fontsize=7,
                xytext=(3, 0), textcoords="offset points")
ax.set_yticks(ys, [NAMES[k] for k in order])
ax.set_xlim(0, 250)
ax.set_xlabel("Questions")
ax.xaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
ax.set_axisbelow(True)
for side in ("top", "right", "bottom"):
    ax.spines[side].set_visible(False)
ax.tick_params(length=0)
ax.tick_params(axis="y", labelcolor=TEXT)
fig.tight_layout()
fig.savefig(OUT_DIR / "synthcomp_en_categories.pdf", bbox_inches="tight")
print("wrote", OUT_DIR / "synthcomp_en_categories.pdf")
