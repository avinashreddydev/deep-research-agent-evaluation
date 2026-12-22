"""Measure how well the Meilisearch index retrieves gold and evidence documents.

For every benchmark question, searches with the question text in keyword, hybrid and
vector modes and reports recall of the annotated documents at several cut-offs.
Usage: uv run python scripts/eval_retrieval.py synthcomp_en|browsecomp_plus
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import meilisearch

from deepresearch_datasets.datasets_api import DATASETS, _load
from deepresearch_datasets.rewrite import load_dotenv

MODES = {"keyword": 0.0, "hybrid": 0.5, "vector": 1.0}
CUTOFFS = (5, 10, 20, 100)


def main() -> None:
    dataset = sys.argv[1]
    slug = DATASETS[dataset]["corpus"]
    load_dotenv(Path(".env"))
    meili = meilisearch.Client(os.environ["MEILISEARCH_URL"], os.environ["MEILISEARCH_MASTER_KEY"])
    questions = [q for q in _load(dataset).values() if q["evidence_docs"]]
    gold = {q["query_id"]: set(q["gold_docs"]) for q in questions}
    evidence = {q["query_id"]: set(q["evidence_docs"]) for q in questions}
    print(f"{dataset}: {len(questions)} questions")
    print(f"{'mode':8} " + " ".join(f"gold@{k:<4}" for k in CUTOFFS) + " " + " ".join(f"evid@{k:<4}" for k in CUTOFFS)
          + " all-evid@100")
    for mode, ratio in MODES.items():
        def run(q):
            params = {"limit": max(CUTOFFS), "attributesToRetrieve": ["id"]}
            if ratio > 0:
                params["hybrid"] = {"embedder": "default", "semanticRatio": ratio}
            return q["query_id"], [str(h["id"]) for h in meili.index(slug).search(q["query"], params)["hits"]]
        with ThreadPoolExecutor(8) as pool:
            results = dict(pool.map(run, questions))
        row = []
        for labels in (gold, evidence):
            for k in CUTOFFS:
                scored = [len(labels[q] & set(results[q][:k])) / len(labels[q]) for q in results if labels[q]]
                row.append(sum(scored) / len(scored))
        complete = sum(evidence[q] <= set(results[q]) for q in results) / len(results)
        print(f"{mode:8} " + " ".join(f"{100 * v:8.1f}" for v in row) + f" {100 * complete:11.1f}")


if __name__ == "__main__":
    main()
