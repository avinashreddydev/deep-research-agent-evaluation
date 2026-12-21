"""Group query ids by how many evidence documents they need (a proxy for hops).

Writes reports/query_hops.md and reports/query_hops.csv.
Usage: uv run python scripts/query_hops.py [data_dir]
"""

import collections
import csv
import json
import sys
from pathlib import Path

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
OUT = Path("reports")
rows = []  # (dataset, query_id, evidence_docs, gold_docs, mechanism)

with open(DATA / "browsecomp-plus/decrypted/browsecomp_plus_decrypted.jsonl", encoding="utf-8") as fh:
    for line in fh:
        r = json.loads(line)
        rows.append(("browsecomp-plus", r["query_id"], len({d["docid"] for d in r["evidence_docs"]}),
                     len({d["docid"] for d in r["gold_docs"]}), ""))


def qrels(path):
    mapping = collections.defaultdict(set)
    for line in open(path):
        parts = line.split()
        if len(parts) >= 3:
            mapping[parts[0]].add(parts[2])
    return mapping


base = DATA / "synthcomp/raw/En/benchmark/data/topics-qrels"
gold, evidence = qrels(base / "qrel_golds.txt"), qrels(base / "qrel_evidence.txt")
for qid in evidence:
    rows.append(("synthcomp-en", qid, len(evidence[qid]), len(gold[qid]), qid.rsplit("_", 1)[0]))

OUT.mkdir(exist_ok=True)
with open(OUT / "query_hops.csv", "w", newline="") as fh:
    writer = csv.writer(fh)
    writer.writerow(["dataset", "query_id", "evidence_docs", "gold_docs", "evidence_minus_gold", "hop_type", "mechanism"])
    for ds, qid, ev, g, mech in rows:
        writer.writerow([ds, qid, ev, g, ev - g, "multi-hop" if ev >= 2 else "single-hop", mech])


def order(qids):
    return ", ".join(sorted(qids, key=lambda q: (len(q), q)))


md = ["# Query ids by number of evidence documents\n",
      "A query is counted as **multi-hop** when it has two or more labelled evidence documents and "
      "**single-hop** when it has one. This is a proxy: the datasets label which documents are needed, "
      "not the number of reasoning steps. The same data is in `query_hops.csv`.\n"]
for ds, title in (("browsecomp-plus", "BrowseComp-Plus"), ("synthcomp-en", "SynthComp-En")):
    sub = [r for r in rows if r[0] == ds]
    groups = collections.defaultdict(list)
    for _, qid, ev, _, _ in sub:
        groups[ev].append(qid)
    single = groups.get(1, [])
    md.append(f"## {title} ({len(sub)} queries)\n")
    md.append(f"- Single-hop (1 evidence document): {len(single)}")
    md.append(f"- Multi-hop (2 or more): {len(sub) - len(single)}\n")
    md.append("| Evidence docs | Queries | Share |\n|---|---|---|")
    md += [f"| {k} | {len(groups[k])} | {100 * len(groups[k]) / len(sub):.1f}% |" for k in sorted(groups)]
    md.append(f"\n### Single-hop query ids ({len(single)})\n\n{order(single) or 'None.'}\n")
    md.append("### Multi-hop query ids, by evidence documents needed\n")
    for k in sorted(groups):
        if k >= 2:
            md.append(f"**{k} evidence documents ({len(groups[k])} queries)**\n\n{order(groups[k])}\n")
    if ds == "synthcomp-en":
        mech = collections.defaultdict(list)
        for _, qid, ev, _, m in sub:
            mech[m].append(ev)
        md.append("### By challenge mechanism (from the query id prefix)\n")
        md.append("| Mechanism | Queries | Mean evidence chunks | Range |\n|---|---|---|---|")
        md += [f"| {m} | {len(v)} | {sum(v) / len(v):.2f} | {min(v)}–{max(v)} |" for m, v in sorted(mech.items())]
        md.append("")
(OUT / "query_hops.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(l for l in md if l.startswith(("## ", "- ", "| "))))
