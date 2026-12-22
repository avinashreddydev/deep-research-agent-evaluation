"""Paper figures for an agent run (pastel palette of the paper).

Reads data/runs/<run>/analysis/per_task.jsonl and writes to paper/figures/:
  agent_results_browsecomp_plus.pdf  (a) accuracy, gold and evidence recall by number of gold documents
                                     (b) accuracy by how many of the gold documents were retrieved
  agent_results_synthcomp_en.pdf     the same two panels by question category
  agent_novelty.pdf                  search novelty and retrieved-document novelty by turn
Whiskers on accuracy are 95% Wilson intervals. PNG copies are written next to per_task.jsonl.
Usage: uv run --no-project --with matplotlib python scripts/plot_agent_results.py <run-name>
"""

import collections
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = Path("data/runs") / sys.argv[1] / "analysis"
OUT = Path("paper/figures")
rows = [json.loads(line) for line in open(RUN / "per_task.jsonl")]
GOLD, EVIDENCE, ACCURACY = "#77AADD", "#EE8866", "#BBAADD"  # as in the corpus figures; violet for accuracy
LINES = {"browsecomp_plus": ("#4477AA", "o", "BrowseComp-Plus"), "synthcomp_en": ("#EE6677", "s", "SynthComp-En")}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": MUTED, "text.color": TEXT,
                     "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": MUTED})


def wilson(k: int, n: int) -> tuple[float, float]:
    if not n:
        return 0.0, 0.0
    z, p = 1.96, k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def style(ax, title, xlabel, ylabel=None):
    ax.set_title(title, loc="left", fontsize=8.5, fontweight="bold", pad=6)
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.16)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100"])
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def accuracy_bars(ax, xs, groups, width, labels_above=True):
    """Accuracy bars with Wilson whiskers; returns nothing."""
    for x, g in zip(xs, groups):
        if not g:
            continue
        k = sum(bool(r["correct"]) for r in g)
        p = k / len(g)
        lo, hi = wilson(k, len(g))
        ax.bar(x, p, width, color=ACCURACY, zorder=3, linewidth=0)
        ax.plot([x, x], [lo, hi], color=MUTED, linewidth=0.8, zorder=4)
        ax.annotate(f"{100 * p:.0f}", (x, hi), ha="center", va="bottom", fontsize=6, xytext=(0, 1.5),
                    textcoords="offset points")


def results_figure(dataset, cats, xlabel, statuses, name, ratios):
    data = [r for r in rows if r["dataset"] == dataset]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.0, 2.6), gridspec_kw={"width_ratios": ratios})
    groups = [[r for r in data if r["category"] == key] for key, _ in cats] + [data]
    xs = list(range(len(cats))) + [len(cats) + 0.35]
    w = 0.27
    accuracy_bars(a, [x - w for x in xs], groups, w - 0.03)
    for offset, color, key in ((0, GOLD, "gold_retrieved"), (w, EVIDENCE, "evidence_retrieved")):
        values = [statistics.fmean(r[key]["recall"] for r in g) for g in groups]
        a.bar([x + offset for x in xs], values, w - 0.03, color=color, zorder=3, linewidth=0)
        for x, v in zip(xs, values):
            a.annotate(f"{100 * v:.0f}", (x + offset, v), ha="center", va="bottom", fontsize=6, xytext=(0, 1.5),
                       textcoords="offset points")
    a.axvline(len(cats) - 0.33, color=GRID, linewidth=0.8)
    a.set_xticks(xs, [f"{label}\n$n$={len(g)}" for (_, label), g in zip(cats, groups)] + [f"All\n$n$={len(data)}"])
    style(a, "(a) Accuracy and retrieval by category", xlabel, "Per cent")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (ACCURACY, GOLD, EVIDENCE)]
    a.legend(handles, ["Accuracy", "Gold recall", "Evidence recall"], frameon=False, fontsize=6.5, ncol=3,
             loc="upper left", bbox_to_anchor=(0, 1.02), handlelength=1.0, columnspacing=1.0, borderaxespad=0.1)

    sg = [[r for r in data if r["gold_retrieved"]["status"] == s] for s, _ in statuses]
    accuracy_bars(b, range(len(statuses)), sg, 0.6)
    b.set_xticks(range(len(statuses)), [f"{label}\n$n$={len(g)}" for (_, label), g in zip(statuses, sg)])
    style(b, "(b) Accuracy by gold retrieved", "Gold documents returned by search")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(RUN / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


results_figure("browsecomp_plus", [(f"gold_docs_{i}", str(i)) for i in range(1, 10)], "Number of gold documents",
               [("all", "All"), ("partial", "Some"), ("none", "None")], "agent_results_browsecomp_plus", [3.6, 1])
results_figure("synthcomp_en", [("bridge", "Bridge"), ("temporal", "Temporal"), ("star", "Star"), ("container", "Container")],
               "Question category", [("all", "Retrieved"), ("none", "Not retrieved")], "agent_results_synthcomp_en", [2.4, 1])

# Novelty by turn. The first search of a task is left out; a turn is drawn while >= MIN_TASKS tasks search in it.
MIN_TASKS = 30
PANELS = [("lexical_novelty", "(a) Search novelty, lexical"), ("semantic_novelty", "(b) Search novelty, semantic"),
          ("doc_novelty", "(c) Retrieved-document novelty")]
fig, axes = plt.subplots(1, 3, figsize=(8.0, 2.4), sharey=True)
for ax, (key, title) in zip(axes, PANELS):
    for dataset, (color, marker, label) in LINES.items():
        by_turn = collections.defaultdict(list)
        for r in rows:
            if r["dataset"] != dataset:
                continue
            per_turn = collections.defaultdict(list)
            for point in r["series"][1:]:
                if point[key] is not None:
                    per_turn[point["turn"]].append(point[key])
            for turn, values in per_turn.items():
                by_turn[turn].append(statistics.fmean(values))
        xs = [t for t in sorted(by_turn) if len(by_turn[t]) >= MIN_TASKS]
        means = [statistics.fmean(by_turn[t]) for t in xs]
        se = [statistics.stdev(by_turn[t]) / len(by_turn[t]) ** 0.5 for t in xs]
        ax.fill_between(xs, [m - 1.96 * s for m, s in zip(means, se)], [m + 1.96 * s for m, s in zip(means, se)],
                        color=color, alpha=0.15, linewidth=0)
        ax.plot(xs, means, color=color, linewidth=1.4, marker=marker, markersize=2.6, label=label)
    style(ax, title, "Turn", "Novelty" if ax is axes[0] else None)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlim(0.3, None)
    ax.set_xticks(range(1, 16, 2))
axes[1].legend(frameon=False, fontsize=7, loc="upper right")
fig.tight_layout(w_pad=1.2)
fig.savefig(OUT / "agent_novelty.pdf", bbox_inches="tight")
fig.savefig(RUN / "agent_novelty.png", dpi=200, bbox_inches="tight")
print("wrote 3 figures to", OUT, "and PNG copies to", RUN)
