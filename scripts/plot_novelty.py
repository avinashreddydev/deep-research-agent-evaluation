"""Plot search novelty and retrieved-document novelty over the agent's trajectory.

Reads data/runs/<run>/analysis/per_task.jsonl and writes novelty_over_trajectory.png/.pdf next to it.
x is the agent's turn (one turn is one model call, which may issue several searches). For each task
the searches of a turn are averaged; y is the mean of that over the tasks that searched in that turn.
The first search of a task is left out (nothing precedes it). A turn is shown only if at least
MIN_TASKS tasks searched in it.
Usage: uv run --no-project --with matplotlib python scripts/plot_novelty.py <run-name>
"""

import collections
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

run = Path("data/runs") / sys.argv[1] / "analysis"
rows = [json.loads(line) for line in open(run / "per_task.jsonl")]
MIN_TASKS = 8
COLORS = {"browsecomp_plus": "#257de0", "synthcomp_en": "#f47230"}  # categorical slots 1 and 2
NAMES = {"browsecomp_plus": "BrowseComp-Plus", "synthcomp_en": "SynthComp-En"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
PANELS = [
    ("lexical_novelty", "Search novelty (words)", "1 − highest word overlap with an earlier query"),
    ("semantic_novelty", "Search novelty (meaning)", "1 − highest embedding similarity to an earlier query"),
    ("doc_novelty", "Retrieved-document novelty", "share of results not returned by an earlier search"),
]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "text.color": TEXT, "axes.labelcolor": TEXT,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
for ax, (key, title, subtitle) in zip(axes, PANELS):
    for dataset, color in COLORS.items():
        by_pos = collections.defaultdict(list)
        for r in rows:
            if r["dataset"] != dataset:
                continue
            per_turn = collections.defaultdict(list)
            for point in r["series"][1:]:  # the 1st search has no past
                if point[key] is not None:
                    per_turn[point["turn"]].append(point[key])
            for turn, values in per_turn.items():
                by_pos[turn].append(statistics.fmean(values))
        xs = [i for i in sorted(by_pos) if len(by_pos[i]) >= MIN_TASKS]
        if not xs:
            continue
        means = [statistics.fmean(by_pos[i]) for i in xs]
        se = [statistics.stdev(by_pos[i]) / len(by_pos[i]) ** 0.5 if len(by_pos[i]) > 1 else 0 for i in xs]
        ax.fill_between(xs, [m - s for m, s in zip(means, se)], [m + s for m, s in zip(means, se)],
                        color=color, alpha=0.15, linewidth=0)
        ax.plot(xs, means, color=color, linewidth=2, label=NAMES[dataset])
    ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", pad=18)
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, fontsize=8, color=MUTED)
    ax.set_xlabel("Turn")
    ax.set_ylim(0, 1)
    ax.yaxis.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlim(left=0)
axes[0].set_ylabel("Novelty (1 = entirely new)")
axes[0].legend(frameon=False, loc="lower left", fontsize=8)
axes[1].legend(frameon=False, loc="upper right", fontsize=8)
axes[2].legend(frameon=False, loc="lower left", fontsize=8)
fig.suptitle(f"Novelty over the trajectory, run {sys.argv[1]} (mean over tasks, band = ±1 standard error; "
             f"turns in which at least {MIN_TASKS} tasks searched)", x=0.01, ha="left", fontsize=9, color=MUTED, y=1.02)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(run / f"novelty_over_trajectory.{ext}", dpi=150, bbox_inches="tight")
print("wrote", run / "novelty_over_trajectory.png")
