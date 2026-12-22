"""Dataset API: the benchmark questions, grouped by category.

This is for the evaluation harness, not for the agent: it serves the decrypted
questions and, on request, their answers and relevance labels. It reads the
decrypted files under ``data/`` and is meant to stay on this machine.

  GET /datasets                                   datasets and their sizes
  GET /datasets/{dataset}/categories              categories with counts
                                                  synthcomp_en: challenge mechanism
                                                  browsecomp_plus: number of gold documents
  GET /datasets/{dataset}/questions               questions; filter with ?category=
  GET /datasets/{dataset}/questions/{query_id}    one question

Answers are returned only with ``include_answers=true``.
"""

from __future__ import annotations

import collections
import json
from functools import lru_cache

from fastapi import APIRouter, HTTPException, Query

from .corpus_store import data_dir

router = APIRouter(prefix="/datasets", tags=["datasets"])

# SynthComp encodes the category of a question in the prefix of its id.
SYNTHCOMP_CATEGORIES = {
    "bridge": {
        "prefix": "sg",
        "description": "Multi-hop linking: the chunks form a chain connected through shared entities "
        "or intermediate facts, and each must be found to reach the next.",
    },
    "temporal": {
        "prefix": "temporal",
        "description": "Time-dependent reasoning: the answer depends on dates, the order of events, "
        "a historical state or another temporal constraint.",
    },
    "star": {
        "prefix": "star",
        "description": "Intersection of constraints: several independent clues each point to the same "
        "target entity, which is the only entity that satisfies all of them.",
    },
    "container": {
        "prefix": "container",
        "description": "Candidate-set construction: a set of candidates must be collected or narrowed "
        "down, and the correct candidate identified.",
    },
}

DATASETS = {
    # Grouped by challenge mechanism (the prefix of the question id).
    "synthcomp_en": {
        "corpus": "synthcomp_en",
        "grouped_by": "challenge mechanism",
        "qa": "synthcomp/decrypted/En/synthcomp_en_qa_decrypted.jsonl",
        "gold": "synthcomp/raw/En/benchmark/data/topics-qrels/qrel_golds.txt",
        "evidence": "synthcomp/raw/En/benchmark/data/topics-qrels/qrel_evidence.txt",
        "categories": SYNTHCOMP_CATEGORIES,
    },
    # Grouped by the number of gold documents annotated for the question.
    "browsecomp_plus": {
        "corpus": "browsecomp_plus",
        "grouped_by": "number of gold documents",
        "qa": "browsecomp-plus/decrypted/browsecomp_plus_decrypted.jsonl",
        "slim": "browsecomp-plus/decrypted/questions_slim.jsonl",
    },
}


def gold_category(n: int) -> str:
    return f"gold_docs_{n}"


def _qrels(path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = collections.defaultdict(list)
    for line in open(path, encoding="utf-8"):
        parts = line.split()
        if len(parts) >= 4 and parts[3] != "0":
            out[parts[0]].append(parts[2])
    return out


def _synthcomp_category(dataset: str, query_id: str) -> str:
    prefix = query_id.rsplit("_", 1)[0]
    for name, info in DATASETS[dataset]["categories"].items():
        if info["prefix"] == prefix:
            return name
    return "unknown"


def _load_synthcomp(dataset: str) -> dict[str, dict]:
    cfg = DATASETS[dataset]
    root = data_dir()
    qa_path = root / cfg["qa"]
    if not qa_path.exists():
        raise HTTPException(503, f"{dataset}: decrypted questions not found at {qa_path}")
    gold, evidence = _qrels(root / cfg["gold"]), _qrels(root / cfg["evidence"])
    questions: dict[str, dict] = {}
    for line in open(qa_path, encoding="utf-8"):
        row = json.loads(line)
        qid = row["query_id"]
        questions[qid] = {
            "query_id": qid,
            "category": _synthcomp_category(dataset, qid),
            "query": row["query"],
            "answer": row.get("answer"),
            "gold_docs": gold.get(qid, []),
            "evidence_docs": evidence.get(qid, []),
        }
    return questions


def _load_browsecomp(dataset: str) -> dict[str, dict]:
    """The decrypted file embeds every document's text (about 2 GB), so the first
    load writes a slim copy with document ids only and later loads read that."""
    cfg = DATASETS[dataset]
    root = data_dir()
    slim, full = root / cfg["slim"], root / cfg["qa"]
    if not slim.exists():
        if not full.exists():
            raise HTTPException(503, f"{dataset}: decrypted questions not found at {full}")
        tmp = slim.with_suffix(".tmp")
        with open(full, encoding="utf-8") as src, open(tmp, "w", encoding="utf-8") as out:
            for line in src:
                row = json.loads(line)
                out.write(json.dumps({
                    "query_id": str(row["query_id"]),
                    "query": row["query"],
                    "answer": row.get("answer"),
                    "gold_docs": [str(d["docid"]) for d in row.get("gold_docs") or []],
                    "evidence_docs": [str(d["docid"]) for d in row.get("evidence_docs") or []],
                }, ensure_ascii=False) + "\n")
        tmp.replace(slim)
    questions: dict[str, dict] = {}
    for line in open(slim, encoding="utf-8"):
        row = json.loads(line)
        row["category"] = gold_category(len(row["gold_docs"]))
        questions[row["query_id"]] = row
    return questions


@lru_cache(maxsize=None)
def _load(dataset: str) -> dict[str, dict]:
    return _load_browsecomp(dataset) if dataset == "browsecomp_plus" else _load_synthcomp(dataset)


def _categories(dataset: str, questions: dict[str, dict]) -> dict[str, dict]:
    """Category name -> {description, ...} for a dataset, in display order."""
    if "categories" in DATASETS[dataset]:
        return DATASETS[dataset]["categories"]
    counts = sorted({len(q["gold_docs"]) for q in questions.values()})
    return {
        gold_category(n): {
            "gold_docs": n,
            "description": f"Questions annotated with {n} gold document{'s' if n != 1 else ''}.",
        }
        for n in counts
    }


def _require(dataset: str) -> dict[str, dict]:
    if dataset not in DATASETS:
        raise HTTPException(404, f"unknown dataset {dataset!r}; available: {sorted(DATASETS)}")
    return _load(dataset)


def _public(dataset: str, q: dict, include_answers: bool) -> dict:
    corpus = DATASETS[dataset]["corpus"]
    out = {
        "query_id": q["query_id"],
        "category": q["category"],
        "query": q["query"],
        "num_gold_docs": len(q["gold_docs"]),
        "num_evidence_docs": len(q["evidence_docs"]),
    }
    if include_answers:
        out["answer"] = q["answer"]
        out["gold_docs"] = [f"renux://{corpus}/{d}" for d in q["gold_docs"]]
        out["evidence_docs"] = [f"renux://{corpus}/{d}" for d in q["evidence_docs"]]
    return out


@router.get("")
def list_datasets() -> dict:
    out = {}
    for name in DATASETS:
        try:
            questions = _load(name)
        except HTTPException:
            out[name] = {"available": False}
            continue
        out[name] = {
            "available": True,
            "questions": len(questions),
            "categories": dict(collections.Counter(q["category"] for q in questions.values())),
        }
    return {"datasets": out}


@router.get("/{dataset}/categories")
def categories(dataset: str) -> dict:
    questions = _require(dataset)
    total = len(questions)
    out = []
    for name, info in _categories(dataset, questions).items():
        members = [q for q in questions.values() if q["category"] == name]
        evidence = [len(q["evidence_docs"]) for q in members]
        entry = {"category": name, "description": info["description"]}
        if "prefix" in info:
            entry["id_prefix"] = info["prefix"]
        if "gold_docs" in info:
            entry["gold_docs"] = info["gold_docs"]
        entry.update({
            "questions": len(members),
            "share": round(len(members) / total, 4) if total else 0.0,
            "evidence_docs_min": min(evidence, default=0),
            "evidence_docs_max": max(evidence, default=0),
            "evidence_docs_mean": round(sum(evidence) / len(evidence), 2) if evidence else 0.0,
        })
        out.append(entry)
    if "categories" in DATASETS[dataset]:
        out.sort(key=lambda c: -c["questions"])
    return {"dataset": dataset, "grouped_by": DATASETS[dataset]["grouped_by"], "questions": total, "categories": out}


@router.get("/{dataset}/questions")
def list_questions(
    dataset: str,
    category: str | None = Query(None, description="one of the dataset's categories"),
    gold_docs: int | None = Query(None, ge=0, description="shorthand for category=gold_docs_N (BrowseComp-Plus)"),
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=1000),
    include_answers: bool = Query(False, description="also return the answer and the gold/evidence documents"),
) -> dict:
    questions = _require(dataset)
    if gold_docs is not None and category is None:
        category = gold_category(gold_docs)
    known = _categories(dataset, questions)
    if category is not None and category not in known:
        raise HTTPException(404, f"unknown category {category!r}; available: {list(known)}")
    selected = [q for q in questions.values() if category is None or q["category"] == category]
    selected.sort(key=lambda q: (len(q["gold_docs"]) if dataset == "browsecomp_plus" else 0, q["category"],
                                 (len(q["query_id"]), q["query_id"])))
    return {
        "dataset": dataset,
        "category": category,
        "total": len(selected),
        "offset": offset,
        "questions": [_public(dataset, q, include_answers) for q in selected[offset : offset + limit]],
    }


@router.get("/{dataset}/questions/{query_id}")
def get_question(dataset: str, query_id: str, include_answers: bool = False) -> dict:
    questions = _require(dataset)
    if query_id not in questions:
        raise HTTPException(404, f"no question {query_id!r} in {dataset}")
    return _public(dataset, questions[query_id], include_answers)
