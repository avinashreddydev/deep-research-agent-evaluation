"""Measure how well the Meilisearch index retrieves gold and evidence documents.

For every benchmark question, searches with the question text in keyword, hybrid and
vector modes and reports recall of the annotated documents at several cut-offs.
Usage: uv run python scripts/eval_retrieval.py synthcomp_en
"""

import collections
import csv
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import meilisearch

from deepresearch_datasets.rewrite import load_dotenv

BENCHMARKS = {
    "synthcomp_en": {
        "queries": "data/synthcomp/decrypted/En/queries.tsv",
        "gold": "data/synthcomp/raw/En/benchmark/data/topics-qrels/qrel_golds.txt",
        "evidence": "data/synthcomp/raw/En/benchmark/data/topics-qrels/qrel_evidence.txt",
    },
}
MODES = {"keyword": 0.0, "hybrid": 0.5, "vector": 1.0}
CUTOFFS = (5, 10, 20, 100)


def qrels(path: str) -> dict[str, set[str]]:
    out = collections.defaultdict(set)
    for line in open(path):
        parts = line.split()
        if len(parts) >= 4 and parts[3] != "0":
            out[parts[0]].add(parts[2])
    return out


def main() -> None:
    slug = sys.argv[1]
    cfg = BENCHMARKS[slug]
    load_dotenv(Path(".env"))
    meili = meilisearch.Client(os.environ["MEILISEARCH_URL"], os.environ["MEILISEARCH_MASTER_KEY"])
    queries = [(r[0], r[1]) for r in csv.reader(open(cfg["queries"]), delimiter="\t") if len(r) >= 2]
    gold, evidence = qrels(cfg["gold"]), qrels(cfg["evidence"])
    queries = [q for q in queries if q[0] in evidence]
    print(f"{slug}: {len(queries)} questions")
    print(f"{'mode':8} " + " ".join(f"gold@{k:<4}" for k in CUTOFFS) + " " + " ".join(f"evid@{k:<4}" for k in CUTOFFS)
          + " all-evid@100")
    for mode, ratio in MODES.items():
        def run(q):
            params = {"limit": max(CUTOFFS), "attributesToRetrieve": ["id"]}
            if ratio > 0:
                params["hybrid"] = {"embedder": "default", "semanticRatio": ratio}
            return q[0], [str(h["id"]) for h in meili.index(slug).search(q[1], params)["hits"]]
        with ThreadPoolExecutor(8) as pool:
            results = dict(pool.map(run, queries))
        row = []
        for labels in (gold, evidence):
            for k in CUTOFFS:
                row.append(sum(len(labels[q] & set(results[q][:k])) / len(labels[q]) for q, _ in queries) / len(queries))
        complete = sum(evidence[q] <= set(results[q]) for q, _ in queries) / len(queries)
        print(f"{mode:8} " + " ".join(f"{100 * v:8.1f}" for v in row) + f" {100 * complete:11.1f}")


if __name__ == "__main__":
    main()
