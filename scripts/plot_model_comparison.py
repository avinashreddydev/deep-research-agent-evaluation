"""Paper figures and table comparing several agent models on the same tasks.

Usage: uv run --no-project --with matplotlib python scripts/plot_model_comparison.py
Reads data/runs/<run>/analysis/per_task.jsonl for every run in RUNS that has one and writes to paper/figures/:
  models_stages.pdf          share of tasks with a gold document retrieved, opened, and answered correctly
  models_accuracy.pdf        accuracy per category, one bar per model, both datasets
  models_gold_retrieved.pdf  (a,b) how often all/some/none of the gold documents are retrieved; (c,d) accuracy in each case
  models_novelty.pdf         search novelty and retrieved-document novelty by turn, per dataset
  models_query_types.pdf     (a,b) share of queries that are near-repeats, rewordings or new directions;
                             (c,d) share of new documents returned by each type of query
and paper/tables/models_summary.tex (the rows of the summary table). PNG copies go to data/runs/comparison/.
Whiskers are 95% Wilson intervals.
"""

import collections
import json
import statistics
from pathlib import Path

from paper_style import BLACK, GRID, TEXT_WIDTH, clean, plt, setup
from paper_style import save as save_figure

RUNS = [("luna-hybrid-v2", "GPT-6 Luna", "#4477AA", "o"), ("sonnet56-hybrid-v1", "Claude Sonnet 5.6", "#EE6677", "s"),
        ("gptoss20b-hybrid-v1", "gpt-oss-20b", "#228833", "^"), ("nemotron30b-hybrid-v1", "Nemotron Nano 3 30B", "#CCBB44", "D")]
SHORT = {"GPT-6 Luna": "Luna", "Claude Sonnet 5.6": "Sonnet 5.6", "gpt-oss-20b": "gpt-oss-20b", "Nemotron Nano 3 30B": "Nemotron"}
DATASETS = [("browsecomp_plus", "BrowseComp-Plus", "Gold documents of the question", [(f"gold_docs_{i}", str(i)) for i in range(1, 10)]),
            ("synthcomp_en", "SynthComp-En", "Question category",
             [("bridge", "Bridge"), ("temporal", "Temporal"), ("star", "Star"), ("container", "Container")])]
OUT, PNG, TAB = Path("paper/figures"), Path("data/runs/comparison"), Path("paper/tables")
for d in (OUT, PNG, TAB):
    d.mkdir(parents=True, exist_ok=True)
TEXT = BLACK
setup()

data = {}
for run, name, color, marker in RUNS:
    path = Path("data/runs") / run / "analysis" / "per_task.jsonl"
    if path.exists():
        data[name] = [json.loads(line) for line in open(path)]
models = [(name, color, marker) for _, name, color, marker in RUNS if name in data]
print("models:", {name: len(rows) for name, rows in data.items()})


def wilson(k, n):
    if not n:
        return 0.0, 0.0
    z, p = 1.96, k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def style(ax, title, xlabel=None, ylabel=None, percent=True):
    ax.set_title(title, loc="left", pad=5)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if percent:
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100"])
    clean(ax)


def grouped_accuracy(ax, groups_of, xs, label_values=False):
    """One bar per model at each x; groups_of(rows) returns the list of row groups aligned with xs."""
    w = 0.8 / len(models)
    for m, (name, color, _) in enumerate(models):
        for x, g in zip(xs, groups_of(data[name])):
            if not g:
                continue
            k = sum(bool(r.get("correct")) for r in g)
            lo, hi = wilson(k, len(g))
            pos = x + (m - (len(models) - 1) / 2) * w
            ax.bar(pos, k / len(g), w - 0.02, color=color, zorder=3, linewidth=0)
            ax.plot([pos, pos], [lo, hi], color=TEXT, linewidth=0.6, zorder=4)
            if label_values:
                ax.annotate(f"{100 * k / len(g):.0f}", (pos, hi), ha="center", va="bottom", fontsize=7,
                            xytext=(0, 1), textcoords="offset points")


def legend(fig, ncol=None, y=1.0):
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c, _ in models]
    fig.legend(handles, [n for n, _, _ in models], frameon=False, ncol=ncol or len(models),
               loc="lower center", bbox_to_anchor=(0.5, y), handlelength=1.1, columnspacing=1.6)


def save(fig, name):
    save_figure(fig, OUT / f"{name}.pdf", PNG / f"{name}.png")


# 0. Key figure: the three stages, as a share of all tasks.
STAGES = [("Gold document\nretrieved", lambda r: r["gold_retrieved"]["found"] > 0),
          ("Gold document\nopened", lambda r: r["gold_opened"]["found"] > 0),
          ("Answered\ncorrectly", lambda r: bool(r.get("correct")))]
fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.25), sharey=True)
for ax, (dataset, title, _, _) in zip(axes, DATASETS):
    w = 0.8 / len(models)
    for m, (name, color, _) in enumerate(models):
        rows = [r for r in data[name] if r["dataset"] == dataset]
        for x, (_, test) in enumerate(STAGES):
            v = sum(test(r) for r in rows) / len(rows)
            pos = x + (m - (len(models) - 1) / 2) * w
            ax.bar(pos, v, w - 0.02, color=color, zorder=3, linewidth=0)
            ax.annotate("<1" if 0 < v < 0.01 else f"{100 * v:.0f}", (pos, v), ha="center", va="bottom", fontsize=7.5, xytext=(0, 1),
                        textcoords="offset points")
        print("stages", dataset, name, [sum(test(r) for r in rows) for _, test in STAGES], len(rows))
    ax.set_xticks(range(len(STAGES)), [label for label, _ in STAGES])
    style(ax, f"({'ab'[ax is axes[1]]}) {title}", None, "Share of tasks (%)" if ax is axes[0] else None)
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", labelsize=8, length=0)
legend(fig, y=0.98)
fig.tight_layout(pad=0.2, w_pad=1.2)
save(fig, "models_stages")

# 1. Accuracy per category.
fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.2), sharey=True, gridspec_kw={"width_ratios": [9.6, 7.4]})
for ax, (dataset, title, xlabel, cats) in zip(axes, DATASETS):
    xs = list(range(len(cats))) + [len(cats) + 0.35]
    first = [r for r in next(iter(data.values())) if r["dataset"] == dataset]
    sizes = [sum(r["category"] == key for r in first) for key, _ in cats] + [len(first)]
    grouped_accuracy(ax, lambda rows, dataset=dataset, cats=cats: [
        [r for r in rows if r["dataset"] == dataset and r["category"] == key] for key, _ in cats
    ] + [[r for r in rows if r["dataset"] == dataset]], xs)
    ax.axvline(len(cats) - 0.33, color=GRID, linewidth=0.8)
    ax.set_xticks(xs, [label for _, label in cats] + ["All"])
    print("group sizes", dataset, sizes)
    style(ax, f"({'ab'[ax is axes[1]]}) {title}", xlabel, "Accuracy (%)" if ax is axes[0] else None)
    ax.tick_params(axis="x", length=0)
legend(fig, y=0.98)
fig.tight_layout(pad=0.2, w_pad=1.0)
save(fig, "models_accuracy")

# 2. Gold retrieval: how often, and accuracy given it.
STATUS = {"browsecomp_plus": [("all", "All"), ("partial", "Some"), ("none", "None")],
          "synthcomp_en": [("all", "Yes"), ("none", "No")]}
fig, axes = plt.subplots(1, 4, figsize=(TEXT_WIDTH, 2.3), sharey=True, gridspec_kw={"width_ratios": [3, 2.2, 3, 2.2]})
for col, kind in enumerate(("share", "accuracy")):
    for j, (dataset, title, _, _) in enumerate(DATASETS):
        ax = axes[2 * col + j]
        st = STATUS[dataset]
        xs = range(len(st))
        if kind == "accuracy":
            grouped_accuracy(ax, lambda rows, dataset=dataset, st=st: [
                [r for r in rows if r["dataset"] == dataset and r["gold_retrieved"]["status"] == s] for s, _ in st], xs)
        else:
            w = 0.8 / len(models)
            for m, (name, color, _) in enumerate(models):
                rows = [r for r in data[name] if r["dataset"] == dataset]
                for x, (s, _) in zip(xs, st):
                    k = sum(r["gold_retrieved"]["status"] == s for r in rows)
                    ax.bar(x + (m - (len(models) - 1) / 2) * w, k / len(rows), w - 0.02, color=color,
                           zorder=3, linewidth=0)
        ax.set_xticks(list(xs), [label for _, label in st])
        letter = "abcd"[2 * col + j]
        what = "Share of tasks" if kind == "share" else "Accuracy"
        style(ax, f"({letter}) {what},\n{title}", "Gold documents retrieved" if j == 0 else "Gold chunk retrieved",
              "Tasks (%)" if ax is axes[0] else None)
        ax.title.set_fontsize(8)
        ax.tick_params(axis="x", length=0)
legend(fig, y=0.98)
fig.tight_layout(pad=0.2, w_pad=0.8)
save(fig, "models_gold_retrieved")

# 3. Novelty by turn.
MIN_TASKS = 30
PANELS = [("lexical_novelty", "Search novelty, lexical"), ("semantic_novelty", "Search novelty, semantic"),
          ("doc_novelty", "Retrieved-document novelty")]
fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH, 3.7), sharey=True, sharex=True)
for i, (dataset, dtitle, _, _) in enumerate(DATASETS):
    for j, (key, title) in enumerate(PANELS):
        ax = axes[i][j]
        for name, color, marker in models:
            by_turn = collections.defaultdict(list)
            for r in data[name]:
                if r["dataset"] != dataset:
                    continue
                per_turn = collections.defaultdict(list)
                for point in r["series"][1:]:
                    if point[key] is not None:
                        per_turn[point["turn"]].append(point[key])
                for turn, values in per_turn.items():
                    by_turn[turn].append(statistics.fmean(values))
            xs = [t for t in sorted(by_turn) if len(by_turn[t]) >= MIN_TASKS and t <= 30]
            if not xs:
                continue
            means = [statistics.fmean(by_turn[t]) for t in xs]
            se = [statistics.stdev(by_turn[t]) / len(by_turn[t]) ** 0.5 for t in xs]
            ax.fill_between(xs, [a - 1.96 * s for a, s in zip(means, se)], [a + 1.96 * s for a, s in zip(means, se)],
                            color=color, alpha=0.13, linewidth=0)
            ax.plot(xs, means, color=color, linewidth=1.4, marker=marker, markersize=2.6)
        style(ax, title if i == 0 else "", "Turn" if i == 1 else None,
              f"{dtitle}\nnovelty" if j == 0 else None, percent=False)
        ax.xaxis.grid(True, color=GRID, linewidth=0.5, linestyle="--", zorder=0)
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
        ax.set_xlim(0.3, 30.7)
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
handles = [plt.Line2D([0], [0], color=c, marker=mk, markersize=3, linewidth=1.2) for _, c, mk in models]
fig.legend(handles, [n for n, _, _ in models], frameon=False, ncol=len(models), loc="lower center",
           bbox_to_anchor=(0.5, 0.98), columnspacing=1.6)
fig.tight_layout(pad=0.2, w_pad=1.0, h_pad=1.0)
save(fig, "models_novelty")


# 4. Query types: near-repeat, reworded, new direction.
TYPES = [("near_repeat", "Near-repeat", "#BBBBBB"), ("reworded", "Reworded", "#EEDD88"), ("new_direction", "New direction", "#77AADD")]
fig, axes = plt.subplots(1, 4, figsize=(TEXT_WIDTH, 2.35), gridspec_kw={"width_ratios": [1, 1, 1, 1]})
ys = list(range(len(models)))[::-1]
for j, (dataset, dtitle, _, _) in enumerate(DATASETS):
    ax, bx = axes[j], axes[2 + j]
    for y, (name, _, _) in zip(ys, models):
        pts = [p for r in data[name] if r["dataset"] == dataset for p in r["series"] if p.get("query_type")]
        left = 0.0
        for k, (key, _, color) in enumerate(TYPES):
            sel = [p for p in pts if p["query_type"] == key]
            share = len(sel) / len(pts) if pts else 0
            ax.barh(y, share, 0.62, left=left, color=color, zorder=3, linewidth=0)
            if share >= 0.08:
                ax.text(left + share / 2, y, f"{100 * share:.0f}", ha="center", va="center", fontsize=7.5)
            left += share
            docs = [p["doc_novelty"] for p in sel if p["doc_novelty"] is not None]
            if len(docs) >= 20:
                v = statistics.fmean(docs)
                bx.barh(y + (1 - k) * 0.27, v, 0.25, color=color, zorder=3, linewidth=0)
                bx.text(v + 0.02, y + (1 - k) * 0.27, f"{100 * v:.0f}", va="center", fontsize=7)
    for a, title in ((ax, f"({'ab'[j]}) Query types,\n{dtitle}"), (bx, f"({'cd'[j]}) New documents,\n{dtitle}")):
        a.set_title(title, loc="left", fontsize=8, pad=5)
        a.set_xlim(0, 1.0 if a is ax else 1.18)
        a.set_xticks([0, 0.5, 1], ["0", "50", "100"])
        a.set_yticks(ys, [SHORT[n] for n, _, _ in models] if a is axes[0] else [""] * len(models))
        a.set_xlabel("Queries (%)" if a is ax else "New documents (%)")
        clean(a, grid="x")
        a.tick_params(axis="y", length=0)
fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in TYPES], [t for _, t, _ in TYPES], frameon=False,
           ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.98), handlelength=1.1, columnspacing=1.6)
fig.tight_layout(pad=0.2, w_pad=0.8)
save(fig, "models_query_types")

# 5. Summary table rows and a plain-text summary.
def mean(rows, fn):
    values = [fn(r) for r in rows]
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else float("nan")


lines = []
for dataset, title, _, _ in DATASETS:
    for m, (name, _, _) in enumerate(models):
        rows = [r for r in data[name] if r["dataset"] == dataset]
        k = sum(bool(r.get("correct")) for r in rows)
        cells = [f"{100 * k / len(rows):.1f}", f"{100 * mean(rows, lambda r: r['gold_retrieved']['recall']):.1f}",
                 f"{100 * mean(rows, lambda r: r['evidence_retrieved']['recall']):.1f}",
                 f"{100 * mean(rows, lambda r: r['gold_opened']['recall']):.1f}",
                 f"{mean(rows, lambda r: r['num_turns']):.1f}", f"{mean(rows, lambda r: r['num_searches']):.1f}",
                 f"{mean(rows, lambda r: r['num_opens'] + r['num_finds']):.1f}",
                 f"{mean(rows, lambda r: r['search_semantic_novelty']):.2f}", f"{mean(rows, lambda r: r['doc_novelty_mean']):.2f}"]
        lines.append((f"{title} ($n$={len(rows)})" if m == 0 else "") + " & " + name + " & " + " & ".join(cells) + r" \\")
        print(f"{title:16s} {name:20s} n={len(rows)} correct={k} acc/goldR/evidR/goldOpen/turns/searches/reads/semNov/docNov:", cells,
              "| max turns", max(r["num_turns"] for r in rows), "| hit limit", sum(r["stop_reason"] == "max_turns" for r in rows))
    if dataset != DATASETS[-1][0]:
        lines.append(r"\midrule")
(TAB / "models_summary.tex").write_text("\n".join(lines) + "\n")
