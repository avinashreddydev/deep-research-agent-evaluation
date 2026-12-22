"""Plot how many gold documents the agent retrieved per question against how many the question has.

Reads data/runs/<run>/analysis/per_task.jsonl (BrowseComp-Plus tasks) and writes
paper/figures/agent_gold_retrieved_browsecomp_plus.pdf and a PNG copy next to per_task.jsonl:
  (a) mean number of gold documents retrieved (filled) against the number annotated (outline)
  (b) distribution: share of questions in each group that retrieved 0, 1, 2, ... gold documents
Usage: uv run --no-project --with matplotlib python scripts/plot_gold_retrieved.py <run-name>
"""

import collections
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

RUN = Path("data/runs") / sys.argv[1] / "analysis"
rows = [json.loads(line) for line in open(RUN / "per_task.jsonl") if '"browsecomp_plus"' in line]
GOLD, TEXT, MUTED, GRID = "#77AADD", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": MUTED, "text.color": TEXT,
                     "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": MUTED})

groups = collections.defaultdict(list)  # gold documents annotated -> gold documents retrieved, per question
for r in rows:
    groups[r["gold_retrieved"]["total"]].append(r["gold_retrieved"]["found"])
ks = sorted(groups)

fig, (a, b) = plt.subplots(1, 2, figsize=(8.0, 2.9), gridspec_kw={"width_ratios": [1.15, 1]})
means = [statistics.fmean(groups[k]) for k in ks]
a.bar(ks, ks, 0.62, facecolor="none", edgecolor=MUTED, linewidth=0.8, linestyle=(0, (3, 2)), zorder=2)
a.bar(ks, means, 0.62, color=GOLD, zorder=3, linewidth=0)
for k, m in zip(ks, means):
    se = statistics.stdev(groups[k]) / len(groups[k]) ** 0.5 if len(groups[k]) > 1 else 0
    a.plot([k, k], [max(0, m - 1.96 * se), m + 1.96 * se], color=MUTED, linewidth=0.8, zorder=4)
    a.annotate(f"{m:.1f}", (k, m + 1.96 * se), ha="center", va="bottom", fontsize=6.5, xytext=(0, 1.5),
               textcoords="offset points", zorder=5)
a.set_xticks(ks, [f"{k}\n$n$={len(groups[k])}" for k in ks])
a.set_yticks(range(0, 10))
a.set_xlabel("Gold documents annotated for the question")
a.set_ylabel("Gold documents")
a.set_title("(a) Mean gold documents retrieved", loc="left", fontsize=8.5, fontweight="bold", pad=6)
a.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
a.set_axisbelow(True)
for side in ("top", "right", "left"):
    a.spines[side].set_visible(False)
a.tick_params(length=0)
a.legend([plt.Rectangle((0, 0), 1, 1, facecolor="none", edgecolor=MUTED, linestyle=(0, (3, 2)), linewidth=0.8),
          plt.Rectangle((0, 0), 1, 1, color=GOLD)], ["Annotated", "Retrieved (mean)"], frameon=False, fontsize=7,
         loc="upper left")

cmap = LinearSegmentedColormap.from_list("gold", ["#ffffff", GOLD, "#2B5F8E"])
top = max(ks)
grid = [[(sum(v == j for v in groups[k]) / len(groups[k]) if j <= k else float("nan")) for k in ks]
        for j in range(top + 1)]
b.imshow(grid, origin="lower", cmap=cmap, vmin=0, vmax=0.8, aspect="auto",
         extent=(ks[0] - 0.5, ks[-1] + 0.5, -0.5, top + 0.5))
for j in range(top + 1):
    for i, k in enumerate(ks):
        if j <= k and grid[j][i] > 0:
            b.text(k, j, f"{100 * grid[j][i]:.0f}", ha="center", va="center", fontsize=6,
                   color="white" if grid[j][i] > 0.5 else TEXT)
b.step([k - 0.5 for k in ks] + [ks[-1] + 0.5], [k + 0.5 for k in ks] + [ks[-1] + 0.5], where="post", color=MUTED,
       linewidth=0.6)
b.set_xticks(ks)
b.set_yticks(range(top + 1))
b.set_xlabel("Gold documents annotated for the question")
b.set_ylabel("Gold documents retrieved")
b.set_title("(b) Share of questions (%)", loc="left", fontsize=8.5, fontweight="bold", pad=6)
for side in ("top", "right"):
    b.spines[side].set_visible(False)
b.tick_params(length=0)
fig.tight_layout(w_pad=1.5)
fig.savefig("paper/figures/agent_gold_retrieved_browsecomp_plus.pdf", bbox_inches="tight")
fig.savefig(RUN / "agent_gold_retrieved_browsecomp_plus.png", dpi=200, bbox_inches="tight")
for k, m in zip(ks, means):
    print(f"annotated {k}: n={len(groups[k])}, mean retrieved {m:.2f}, all {sum(v == k for v in groups[k])}, none {sum(v == 0 for v in groups[k])}")
