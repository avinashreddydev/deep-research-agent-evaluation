"""Plot gold and evidence documents per question, one panel per quantity.

Reads reports/query_hops.csv and writes to paper/figures/:
  gold_evidence_browsecomp_plus.pdf  three panels: gold, evidence, evidence minus gold
  gold_evidence_synthcomp_en.pdf     one panel: evidence chunks (gold is always one)
  synthcomp_en_categories.pdf        number and share of questions per category
Usage: uv run --no-project --with matplotlib python scripts/plot_gold_evidence.py
"""

import collections
import csv
from pathlib import Path

from paper_style import TEXT_WIDTH, clean, plt, save, setup

GOLD, EVIDENCE, SUPPORT, CATEGORY = "#77AADD", "#EE8866", "#44BB99", "#BBAADD"
OUT_DIR = Path("paper/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)
setup()
rows = list(csv.DictReader(open("reports/query_hops.csv")))


def panel(ax, counts, color, title, xlabel, yticks, ylabel=True, labels=False):
    xs = list(range(min(counts), max(counts) + 1))
    ax.bar(xs, [counts[x] for x in xs], 0.72, color=color, zorder=3)
    if labels:
        for x in xs:
            if counts[x]:
                ax.annotate(str(counts[x]), (x, counts[x]), ha="center", va="bottom", fontsize=7.5,
                            xytext=(0, 1.5), textcoords="offset points")
    ax.set_title(title, loc="left", pad=5)
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel("Questions")
    ax.set_xticks(xs)
    ax.set_yticks(yticks)
    ax.set_ylim(0, yticks[-1] * (1.08 if labels else 1.0))
    clean(ax)


def counts(dataset, column):
    return collections.Counter(int(r[column]) for r in rows if r["dataset"] == dataset)


# BrowseComp-Plus: (a) gold, (b) evidence and (c) evidence minus gold.
fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.05), gridspec_kw={"width_ratios": [9, 13, 13]})
panel(axes[0], counts("browsecomp-plus", "gold_docs"), GOLD, "(a) Gold documents", "Gold documents per question",
      [0, 100, 200, 300])
panel(axes[1], counts("browsecomp-plus", "evidence_docs"), EVIDENCE, "(b) Evidence documents",
      "Evidence documents per question", [0, 50, 100, 150], ylabel=False)
panel(axes[2], counts("browsecomp-plus", "evidence_minus_gold"), SUPPORT, "(c) Supporting documents",
      "Evidence documents that are not gold", [0, 50, 100, 150, 200], ylabel=False)
fig.tight_layout(pad=0.2, w_pad=1.0)
save(fig, OUT_DIR / "gold_evidence_browsecomp_plus.pdf")

# SynthComp-En: every question has exactly one gold chunk (stated in the caption), so only evidence is plotted.
fig, ax = plt.subplots(figsize=(0.45 * TEXT_WIDTH, 1.9))
panel(ax, counts("synthcomp-en", "evidence_docs"), EVIDENCE, "", "Evidence chunks per question", [0, 100, 200, 300],
      labels=True)
fig.tight_layout(pad=0.2)
save(fig, OUT_DIR / "gold_evidence_synthcomp_en.pdf")

# SynthComp-En categories: number and share of questions per category.
NAMES = {"sg": "Bridge", "temporal": "Temporal", "star": "Star", "container": "Container"}
cats = collections.Counter(r["mechanism"] for r in rows if r["dataset"] == "synthcomp-en")
order = sorted(cats, key=cats.get)  # largest category at the top
total = sum(cats.values())
ys = list(range(len(order)))
fig, ax = plt.subplots(figsize=(0.47 * TEXT_WIDTH, 1.55))
ax.barh(ys, [cats[k] for k in order], 0.62, color=CATEGORY, zorder=3)
for y, k in zip(ys, order):
    ax.annotate(f"{cats[k]} ({100 * cats[k] / total:.1f}%)", (cats[k], y), ha="left", va="center", fontsize=7.5,
                xytext=(3, 0), textcoords="offset points")
ax.set_yticks(ys, [NAMES[k] for k in order])
ax.set_xlim(0, 300)
ax.set_xticks([0, 100, 200, 300])
ax.set_xlabel("Questions")
clean(ax, grid="x")
fig.tight_layout(pad=0.2)
save(fig, OUT_DIR / "synthcomp_en_categories.pdf")
print("wrote 3 figures to", OUT_DIR)
