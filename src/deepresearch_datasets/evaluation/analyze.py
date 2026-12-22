"""Post-analysis of a deep research agent run.

    uv run eval-analyze --run-name pilot            # metrics + LLM judge
    uv run eval-analyze --run-name pilot --no-judge

For every trajectory it computes

  search novelty         how different each search query is from the queries before it
                         (lexical: 1 - highest word overlap; semantic: 1 - highest embedding similarity)
  retrieved-doc novelty  the share of each search's results that no earlier search returned
  gold / evidence        whether all, some or none of the labelled documents were retrieved
                         (returned by a search) and opened (read with open or find)
  correctness            an LLM judge compares the final answer with the reference answer

and writes, under data/runs/<run-name>/analysis/:

  per_task.jsonl   one record per task, including the per-search series over the trajectory
  per_task.csv     the same without the series, one row per task
  judgments.jsonl  the judge's verdict and reasoning per task (reused on later runs)
  summary.md       tables by dataset and category
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from openai import OpenAI

from ..rewrite import DEFAULT_MODEL, load_dotenv

WORD = re.compile(r"[a-z0-9]+")

# Query types, from the two search-novelty scores of a query (every query after the first of a task):
#   near_repeat    almost the same words as an earlier query      (lexical novelty  < NEAR_REPEAT_LEXICAL)
#   reworded       different words, close in meaning to an earlier query (semantic novelty < NEW_DIRECTION_SEMANTIC)
#   new_direction  not close in meaning to any earlier query      (semantic novelty >= NEW_DIRECTION_SEMANTIC)
NEAR_REPEAT_LEXICAL = 0.2
NEW_DIRECTION_SEMANTIC = 0.3


def query_type(lexical: float, semantic: float | None) -> str | None:
    if lexical < NEAR_REPEAT_LEXICAL:
        return "near_repeat"
    if semantic is None:
        return None
    return "new_direction" if semantic >= NEW_DIRECTION_SEMANTIC else "reworded"

JUDGE_PROMPT = """Judge whether the following [response] to [question] is correct or not based on the precise and \
unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

[correct_answer]: {correct_answer}

Reply with a JSON object and nothing else, with these keys:
"extracted_final_answer": the final exact answer extracted from the [response], or "None" if there is no exact, \
final answer to extract.
"reasoning": explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing \
only on whether there are meaningful differences between them. Do not comment on background to the problem, do \
not attempt to solve the problem, and do not argue for any answer different from [correct_answer].
"correct": "yes" if extracted_final_answer matches the [correct_answer] given above, or is within a small margin \
of error for numerical problems. "no" otherwise, i.e. if there is any inconsistency, ambiguity, non-equivalency, \
or if the extracted answer is incorrect.
"confidence": the confidence score between 0 and 100 stated in the [response], or 100 if none is stated."""


# -- trajectory metrics ----------------------------------------------------------


def words(text: str) -> set[str]:
    return set(WORD.findall(text.lower()))


def normalise(text: str) -> str:
    return " ".join(WORD.findall(text.lower()))


def coverage(labels: list[str], seen_at: dict[str, int]) -> dict:
    """All / partial / none of the labelled documents, and when they were reached."""
    found = [d for d in labels if d in seen_at]
    status = "none" if not found else ("all" if len(found) == len(labels) else "partial")
    turns = sorted(seen_at[d] for d in found)
    return {
        "status": status,
        "found": len(found),
        "total": len(labels),
        "recall": round(len(found) / len(labels), 4) if labels else None,
        "first_turn": turns[0] if turns else None,
        "all_by_turn": turns[-1] if status == "all" else None,
    }


def embed(texts: list[str], url: str, model: str, key: str | None) -> list[list[float]] | None:
    if not url or not texts:
        return None
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        out: list[list[float]] = []
        for i in range(0, len(texts), 64):
            r = httpx.post(url.rstrip("/") + "/embeddings", json={"model": model, "input": texts[i : i + 64]},
                           headers=headers, timeout=120)
            r.raise_for_status()
            out.extend(d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"]))
        return out
    except (httpx.HTTPError, KeyError, ValueError):
        return None


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = sum(x * x for x in a) ** 0.5, sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


def analyse(task: dict, tr: dict, embedder) -> dict:
    searches, opened_at, retrieved_at = [], {}, {}
    counts = {"search": 0, "open": 0, "find": 0, "tool_errors": 0}
    for turn in tr["turns"]:
        for call in turn["tool_calls"]:
            if call.get("error"):
                counts["tool_errors"] += 1
                continue
            counts[call["tool"]] = counts.get(call["tool"], 0) + 1
            if call["tool"] == "search":
                searches.append({"turn": turn["turn"], "query": call["query"],
                                 "docs": [r["doc_id"] for r in call["results"]]})
                for r in call["results"]:
                    retrieved_at.setdefault(r["doc_id"], turn["turn"])
            elif call["tool"] in ("open", "find"):
                opened_at.setdefault(call["doc_id"], turn["turn"])

    # Search novelty and retrieved-document novelty, search by search.
    vectors = embedder([s["query"] for s in searches]) if searches else None
    seen_words: set[str] = set()
    seen_queries: list[set[str]] = []
    seen_norm: set[str] = set()
    seen_docs: set[str] = set()
    series = []
    for i, s in enumerate(searches):
        w = words(s["query"])
        overlap = max((len(w & p) / len(w | p) for p in seen_queries if w | p), default=0.0)
        norm = normalise(s["query"])
        new_docs = [d for d in s["docs"] if d not in seen_docs]
        point = {
            "turn": s["turn"],
            "query": s["query"],
            "repeat": norm in seen_norm,
            "lexical_novelty": round(1 - overlap, 4),
            "new_term_ratio": round(len(w - seen_words) / len(w), 4) if w else 0.0,
            "semantic_novelty": None,
            "results": len(s["docs"]),
            "new_docs": len(new_docs),
            "doc_novelty": round(len(new_docs) / len(s["docs"]), 4) if s["docs"] else None,
            "cumulative_unique_docs": len(seen_docs) + len(new_docs),
            "gold_in_results": sum(d in task["gold_docs"] for d in s["docs"]),
            "evidence_in_results": sum(d in task["evidence_docs"] for d in s["docs"]),
        }
        if vectors:
            sim = max((cosine(vectors[i], vectors[j]) for j in range(i)), default=0.0)
            point["semantic_novelty"] = round(1 - sim, 4)
        point["query_type"] = query_type(point["lexical_novelty"], point["semantic_novelty"]) if i else None
        series.append(point)
        seen_queries.append(w)
        seen_words |= w
        seen_norm.add(norm)
        seen_docs.update(s["docs"])

    def mean(key: str, skip_first: bool = False) -> float | None:
        values = [p[key] for p in (series[1:] if skip_first else series) if p[key] is not None]
        return round(statistics.fmean(values), 4) if values else None

    total_results = sum(p["results"] for p in series)
    return {
        "dataset": task["dataset"], "category": task["category"], "query_id": task["query_id"],
        "stop_reason": tr.get("stop_reason"), "num_turns": tr.get("num_turns"),
        "num_searches": counts["search"], "num_opens": counts["open"], "num_finds": counts["find"],
        "tool_errors": counts["tool_errors"],
        "prompt_tokens": tr["usage"]["prompt_tokens"], "completion_tokens": tr["usage"]["completion_tokens"],
        "max_dropped_turns": tr.get("max_dropped_turns", 0), "seconds": tr.get("seconds"),
        # Search novelty. The first query has nothing before it, so means are over the later queries.
        "repeated_queries": sum(p["repeat"] for p in series),
        "search_lexical_novelty": mean("lexical_novelty", skip_first=True),
        "search_new_term_ratio": mean("new_term_ratio", skip_first=True),
        "search_semantic_novelty": mean("semantic_novelty", skip_first=True),
        # Mean of (lexical - semantic) novelty: how much the wording changes beyond the change in meaning.
        "rewording_gap": (round(statistics.fmean(p["lexical_novelty"] - p["semantic_novelty"] for p in series[1:]
                                                 if p["semantic_novelty"] is not None), 4)
                          if any(p["semantic_novelty"] is not None for p in series[1:]) else None),
        "query_types": {t: sum(p["query_type"] == t for p in series) for t in ("near_repeat", "reworded", "new_direction")},
        # Retrieved-document novelty.
        "unique_docs_retrieved": len(seen_docs),
        "total_results": total_results,
        "doc_novelty_overall": round(len(seen_docs) / total_results, 4) if total_results else None,
        "doc_novelty_mean": mean("doc_novelty", skip_first=True),
        "unique_docs_opened": len(opened_at),
        # Labelled documents.
        "gold_retrieved": coverage(task["gold_docs"], retrieved_at),
        "gold_opened": coverage(task["gold_docs"], opened_at),
        "evidence_retrieved": coverage(task["evidence_docs"], retrieved_at),
        "evidence_opened": coverage(task["evidence_docs"], opened_at),
        "series": series,
    }


# -- judge -------------------------------------------------------------------------


def judge(llm: OpenAI, model: str, task: dict, response: str) -> dict:
    if not (response or "").strip():
        return {"correct": False, "extracted_final_answer": "None", "reasoning": "The agent gave no final answer.",
                "confidence": None, "judge_model": None}
    prompt = JUDGE_PROMPT.format(question=task["query"], response=response, correct_answer=task["answer"])
    last = ""
    for _ in range(3):
        r = llm.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}],
                                        max_completion_tokens=2000, reasoning_effort="low")
        last = r.choices[0].message.content or ""
        start, end = last.find("{"), last.rfind("}")
        try:
            data = json.loads(last[start : end + 1])
            return {"correct": str(data.get("correct", "")).strip().lower() == "yes",
                    "extracted_final_answer": data.get("extracted_final_answer"),
                    "reasoning": data.get("reasoning"), "confidence": data.get("confidence"), "judge_model": model}
        except (ValueError, AttributeError):
            continue
    return {"correct": None, "extracted_final_answer": None, "reasoning": f"unparseable judge reply: {last[:300]}",
            "confidence": None, "judge_model": model}


# -- report ------------------------------------------------------------------------


def pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.0f}%" if whole else "–"


def avg(values: list) -> str:
    values = [v for v in values if v is not None]
    return f"{statistics.fmean(values):.2f}" if values else "–"


def status_cell(rows: list[dict], key: str) -> str:
    n = len(rows)
    return " / ".join(pct(sum(r[key]["status"] == s for r in rows), n) for s in ("all", "partial", "none"))


def summary(rows: list[dict], run: str, judged: bool) -> str:
    out = [f"# Agent run `{run}`: post-analysis", ""]
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        groups.setdefault((r["dataset"], "ALL"), []).append(r)
        groups.setdefault((r["dataset"], r["category"]), []).append(r)
    datasets = sorted({r["dataset"] for r in rows})

    def table(title: str, header: list[str], cells) -> None:
        out.extend([f"## {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)])
        for dataset in datasets:
            keys = [k for k in groups if k[0] == dataset]
            keys.sort(key=lambda k: (k[1] != "ALL", [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", k[1])]))
            for key in keys:
                g = groups[key]
                out.append("| " + " | ".join([dataset, key[1], str(len(g)), *cells(g)]) + " |")
        out.append("")

    table("Outcome", ["Dataset", "Category", "Tasks", "Correct" if judged else "Correct (not judged)", "Answered",
                      "Hit turn limit", "Mean turns", "Mean searches", "Mean opens", "Mean finds"],
          lambda g: [pct(sum(bool(r.get("correct")) for r in g), sum(r.get("correct") is not None for r in g)),
                     pct(sum(r["stop_reason"] == "answered" for r in g), len(g)),
                     pct(sum(r["stop_reason"] == "max_turns" for r in g), len(g)),
                     avg([r["num_turns"] for r in g]), avg([r["num_searches"] for r in g]),
                     avg([r["num_opens"] for r in g]), avg([r["num_finds"] for r in g])])
    table("Gold and evidence documents (all / partial / none of a task's labelled documents)",
          ["Dataset", "Category", "Tasks", "Gold retrieved", "Gold opened", "Evidence retrieved", "Evidence opened",
           "Mean gold recall", "Mean evidence recall"],
          lambda g: [status_cell(g, "gold_retrieved"), status_cell(g, "gold_opened"),
                     status_cell(g, "evidence_retrieved"), status_cell(g, "evidence_opened"),
                     avg([r["gold_retrieved"]["recall"] for r in g]), avg([r["evidence_retrieved"]["recall"] for r in g])])
    table("Novelty over the trajectory (1 = entirely new, 0 = repeats what came before)",
          ["Dataset", "Category", "Tasks", "Search novelty (lexical)", "Search novelty (semantic)", "New-term ratio",
           "Repeated queries", "Doc novelty per search", "Doc novelty overall", "Unique docs retrieved"],
          lambda g: [avg([r["search_lexical_novelty"] for r in g]), avg([r["search_semantic_novelty"] for r in g]),
                     avg([r["search_new_term_ratio"] for r in g]), avg([r["repeated_queries"] for r in g]),
                     avg([r["doc_novelty_mean"] for r in g]), avg([r["doc_novelty_overall"] for r in g]),
                     avg([r["unique_docs_retrieved"] for r in g])])
    if judged:
        out.extend(["## Correctness by retrieval of gold documents", "",
                    "| Dataset | Gold retrieved | Tasks | Correct |", "|---|---|---|---|"])
        for dataset in datasets:
            for status in ("all", "partial", "none"):
                g = [r for r in rows if r["dataset"] == dataset and r["gold_retrieved"]["status"] == status]
                out.append(f"| {dataset} | {status} | {len(g)} | "
                           f"{pct(sum(bool(r.get('correct')) for r in g), sum(r.get('correct') is not None for r in g))} |")
        out.append("")
    out.extend([
        "## Definitions", "",
        "- **Retrieved**: the document appeared in the results of at least one search. **Opened**: the agent read it "
        "with `open` or `find`.",
        "- **All / partial / none**: share of tasks where every, some or none of the task's labelled documents were reached.",
        "- **Search novelty (lexical)**: 1 minus the highest word overlap (Jaccard) between a query and any earlier "
        "query of the same task; averaged over the second and later queries.",
        "- **Search novelty (semantic)**: 1 minus the highest embedding similarity to any earlier query.",
        "- **New-term ratio**: share of a query's words that no earlier query used.",
        "- **Doc novelty per search**: share of a search's results that no earlier search of the task returned; "
        "**overall** is unique documents divided by all results returned.",
        "- **Correct**: verdict of the LLM judge comparing the final answer with the reference answer.", ""])
    return "\n".join(out)


def flat(row: dict) -> dict:
    out = {}
    for key, value in row.items():
        if key == "series":
            continue
        if isinstance(value, dict):
            for k, v in value.items():
                out[f"{key}_{k}"] = v
        else:
            out[key] = value
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-analysis of an agent run.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--out", default="data/runs")
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--judge-model", default=DEFAULT_MODEL)
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()
    load_dotenv(Path(".env"))

    run_dir = Path(args.out) / args.run_name
    tasks = [json.loads(line) for line in open(run_dir / "tasks.jsonl", encoding="utf-8")]
    out_dir = run_dir / "analysis"
    out_dir.mkdir(exist_ok=True)

    emb_url = os.environ.get("EMBEDDINGS_BASE_URL", "")
    emb_model = os.environ.get("EMBEDDINGS_MODEL", "Qwen/Qwen3-Embedding-0.6B")
    emb_key = os.environ.get("EMBEDDINGS_API_KEY")
    embedder = lambda texts: embed(texts, emb_url, emb_model, emb_key)  # noqa: E731
    if embed(["test"], emb_url, emb_model, emb_key) is None:
        print("embedding server not reachable: semantic search novelty will be empty")

    pairs = []
    for task in tasks:
        path = run_dir / "trajectories" / task["dataset"] / f"{task['query_id']}.json"
        if path.exists():
            pairs.append((task, json.loads(path.read_text())))
    print(f"{len(pairs)} of {len(tasks)} tasks have a trajectory")
    rows = [analyse(task, tr, embedder) for task, tr in pairs]

    judged = not args.no_judge
    if judged:
        judgments_path = out_dir / "judgments.jsonl"
        cache = {}
        if judgments_path.exists():
            for line in open(judgments_path, encoding="utf-8"):
                j = json.loads(line)
                cache[(j["dataset"], j["query_id"])] = j
        llm = OpenAI(timeout=300, max_retries=3)

        def one(pair):
            task, tr = pair
            key = (task["dataset"], task["query_id"])
            hit = cache.get(key)
            if hit and hit.get("response") == (tr.get("final_answer") or "") and hit.get("correct") is not None:
                return hit
            verdict = judge(llm, args.judge_model, task, tr.get("final_answer") or "")
            return {"dataset": task["dataset"], "query_id": task["query_id"], "category": task["category"],
                    "correct_answer": task["answer"], "response": tr.get("final_answer") or "", **verdict}

        with ThreadPoolExecutor(args.concurrency) as pool:
            judgments = list(pool.map(one, pairs))
        with open(judgments_path, "w", encoding="utf-8") as f:
            for j in judgments:
                f.write(json.dumps(j, ensure_ascii=False) + "\n")
        for row, j in zip(rows, judgments):
            row["correct"] = j["correct"]
            row["extracted_final_answer"] = j["extracted_final_answer"]

    with open(out_dir / "per_task.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    flat_rows = [flat(r) for r in rows]
    fields = list(dict.fromkeys(k for r in flat_rows for k in r))
    with open(out_dir / "per_task.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flat_rows)
    (out_dir / "summary.md").write_text(summary(rows, args.run_name, judged))
    print(f"wrote {out_dir}/summary.md, per_task.jsonl, per_task.csv" + (", judgments.jsonl" if judged else ""))


if __name__ == "__main__":
    main()
