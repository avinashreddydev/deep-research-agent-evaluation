"""Run the deep research agent on sampled benchmark tasks and save every trajectory.

    uv run eval-agent --run-name pilot                      # 10 tasks per category, both datasets
    uv run eval-agent --run-name pilot --datasets synthcomp_en --per-category 2

Output (under data/, which is gitignored because it holds decrypted questions and answers):

    data/runs/<run-name>/config.json
    data/runs/<run-name>/tasks.jsonl                         sampled tasks with answers and labels
    data/runs/<run-name>/trajectories/<dataset>/<query_id>.json

A run is resumable: tasks whose trajectory file exists are skipped.
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI
from renux import CorpusClient, DatasetClient

from ..rewrite import DEFAULT_MODEL, load_dotenv
from .agent import Agent, FatalLLMError
from .bedrock import ConverseLLM, is_converse_model

DATASETS = {"synthcomp_en": "synthcomp_en", "browsecomp_plus": "browsecomp_plus"}  # dataset -> corpus


def sample_tasks(api: str, datasets: list[str], per_category: int, seed: int) -> list[dict]:
    """Up to ``per_category`` tasks from every category of every dataset, with a fixed seed."""
    tasks = []
    for dataset in datasets:
        client = DatasetClient(dataset, api)
        for category in client.categories():
            pool = sorted(client.questions(category=category.name, include_answers=True), key=lambda q: q.query_id)
            chosen = random.Random(f"{seed}:{dataset}:{category.name}").sample(pool, min(per_category, len(pool)))
            for q in sorted(chosen, key=lambda q: q.query_id):
                tasks.append({
                    "dataset": dataset, "corpus": DATASETS[dataset], "category": category.name,
                    "query_id": q.query_id, "query": q.query, "answer": q.answer,
                    "gold_docs": [u.rsplit("/", 1)[-1] for u in q.gold_docs],
                    "evidence_docs": [u.rsplit("/", 1)[-1] for u in q.evidence_docs],
                })
        client.close()
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the deep research agent on sampled tasks.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--per-category", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-turns", type=int, default=200)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--reasoning-effort", default="auto",
                        help="auto: the lowest the model accepts (none; low for gpt-oss)")
    parser.add_argument("--max-context-tokens", type=int, default=128_000, help="sliding history window")
    parser.add_argument("--api", default="http://127.0.0.1:8090", help="corpus and dataset API")
    parser.add_argument("--semantic-ratio", type=float, default=0.5, help="0 keyword, 1 vector, between hybrid")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="run at most N tasks (for a quick test)")
    parser.add_argument("--out", default="data/runs")
    args = parser.parse_args()
    load_dotenv(Path(".env"))
    if args.reasoning_effort == "auto":
        args.reasoning_effort = "low" if "gpt-oss" in args.model else "none"

    run_dir = Path(args.out) / args.run_name
    (run_dir / "trajectories").mkdir(parents=True, exist_ok=True)
    tasks_path = run_dir / "tasks.jsonl"
    if tasks_path.exists():
        tasks = [json.loads(line) for line in open(tasks_path, encoding="utf-8")]
        print(f"resuming {run_dir}: {len(tasks)} tasks already sampled")
    else:
        tasks = sample_tasks(args.api, args.datasets, args.per_category, args.seed)
        with open(tasks_path, "w", encoding="utf-8") as f:
            for t in tasks:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
        (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    if args.limit:
        tasks = tasks[: args.limit]

    def path_of(task: dict) -> Path:
        return run_dir / "trajectories" / task["dataset"] / f"{task['query_id']}.json"

    todo = [t for t in tasks if not path_of(t).exists()]
    print(f"{len(tasks)} tasks, {len(todo)} to run | model {args.model} | max {args.max_turns} turns | "
          f"context window {args.max_context_tokens:,} tokens", flush=True)

    # Claude models are served by Bedrock's Converse API; the others by its OpenAI-compatible endpoint.
    llm = ConverseLLM() if is_converse_model(args.model) else OpenAI(timeout=300, max_retries=0)
    local = threading.local()
    stop = threading.Event()

    def run_one(task: dict) -> dict:
        if stop.is_set():
            return {}
        clients = getattr(local, "clients", None)
        if clients is None:
            clients = local.clients = {}
        corpus = clients.get(task["corpus"])
        if corpus is None:
            corpus = clients[task["corpus"]] = CorpusClient(task["corpus"], args.api, semantic_ratio=args.semantic_ratio)
        agent = Agent(llm, corpus, model=args.model, max_turns=args.max_turns,
                      max_context_tokens=args.max_context_tokens, reasoning_effort=args.reasoning_effort)
        trajectory = agent.run(task["query"])
        # The trajectory holds what the agent saw and did. Answers and labels stay in tasks.jsonl.
        trajectory.update(dataset=task["dataset"], category=task["category"], query_id=task["query_id"],
                          semantic_ratio=args.semantic_ratio)
        path = path_of(task)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(trajectory, ensure_ascii=False, indent=1))
        tmp.replace(path)
        return trajectory

    started, done = time.time(), 0
    with ThreadPoolExecutor(args.concurrency) as pool:
        futures = {pool.submit(run_one, t): t for t in todo}
        for future in as_completed(futures):
            task = futures[future]
            try:
                tr = future.result()
            except FatalLLMError as exc:
                stop.set()
                print(f"\nstopping: the model endpoint refused the request ({str(exc)[:160]}).\n"
                      "Refresh the key in .env and run the same command again to resume.", flush=True)
                for f in futures:
                    f.cancel()
                break
            except Exception as exc:  # noqa: BLE001
                print(f"  {task['dataset']}/{task['query_id']}: failed: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
                continue
            if not tr:
                continue
            done += 1
            searches = sum(c["tool"] == "search" for t in tr["turns"] for c in t["tool_calls"])
            print(f"  [{done}/{len(todo)}] {task['dataset']}/{task['category']}/{task['query_id']}: "
                  f"{tr['stop_reason']}, {tr['num_turns']} turns, {searches} searches, {tr['seconds']:.0f}s", flush=True)
    print(f"done: {done} trajectories in {time.time() - started:.0f}s -> {run_dir}")


if __name__ == "__main__":
    main()
