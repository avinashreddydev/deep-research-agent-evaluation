"""Push the enriched corpus into Meilisearch.

Mirrors how renux builds an index: Meilisearch holds only what search needs
(``id``, ``title``, the ``text`` description, ``keywords`` and a few filter
fields); the full body stays in the markdown files and is served by the API's
``open`` and ``find``.

Environment (same names as renux's ``.env``):
  MEILISEARCH_URL          default http://localhost:7700
  MEILISEARCH_MASTER_KEY   required
  EMBEDDINGS_BASE_URL      OpenAI-compatible base, e.g. http://localhost:8000/v1
  EMBEDDINGS_MODEL         default Qwen/Qwen3-Embedding-0.6B
  EMBEDDINGS_API_KEY       optional
  EMBEDDINGS_DIMENSIONS    default 1024
  MEILI_EMBEDDER_URL       optional: the embeddings URL as Meilisearch sees it
                           (e.g. http://host.docker.internal:8000/v1/embeddings
                           when Meilisearch runs in Docker)

Without EMBEDDINGS_BASE_URL (or with --no-embedder) the index is keyword-only.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import meilisearch

from .corpus_store import CORPORA, iter_documents
from .rewrite import load_dotenv

EMBEDDER_NAME = "default"
# Keyword search matches the generated keywords only.
SEARCHABLE = ["keywords"]
FILTERABLE = ["language", "date", "author"]
# Vector search embeds the generated title and description of each document.
DOCUMENT_TEMPLATE = "{{doc.title}}\n{{doc.text}}"


def client() -> meilisearch.Client:
    key = os.environ.get("MEILISEARCH_MASTER_KEY")
    if not key:
        sys.exit("MEILISEARCH_MASTER_KEY is not set (add it to .env)")
    return meilisearch.Client(os.environ.get("MEILISEARCH_URL", "http://localhost:7700"), key)


def embedder_config() -> dict | None:
    base = os.environ.get("EMBEDDINGS_BASE_URL", "").rstrip("/")
    if not base:
        return None
    url = os.environ.get("MEILI_EMBEDDER_URL") or (
        base if base.endswith("/embeddings") else f"{base}/embeddings"
    )
    config = {
        "source": "rest",
        "url": url,
        "dimensions": int(os.environ.get("EMBEDDINGS_DIMENSIONS", "1024")),
        "documentTemplate": DOCUMENT_TEMPLATE,
        "request": {
            "model": os.environ.get("EMBEDDINGS_MODEL", "Qwen/Qwen3-Embedding-0.6B"),
            "input": ["{{text}}", "{{..}}"],
        },
        "response": {"data": [{"embedding": "{{embedding}}"}, "{{..}}"]},
    }
    api_key = os.environ.get("EMBEDDINGS_API_KEY")
    if api_key and api_key != "not-needed":
        config["headers"] = {"Authorization": f"Bearer {api_key}"}
    return config


def has_embedder(meili: meilisearch.Client, slug: str) -> bool:
    try:
        return EMBEDDER_NAME in (meili.index(slug).get_settings().get("embedders") or {})
    except meilisearch.errors.MeilisearchApiError:
        return False


def build(slug: str, *, use_embedder: bool, batch_size: int, limit: int) -> None:
    meili = client()
    try:
        meili.get_index(slug)
    except meilisearch.errors.MeilisearchApiError:
        meili.wait_for_task(meili.create_index(slug, {"primaryKey": "id"}).task_uid)

    settings: dict = {
        "searchableAttributes": SEARCHABLE,
        "filterableAttributes": FILTERABLE,
        "displayedAttributes": ["*"],
        "pagination": {"maxTotalHits": 100_000},
    }
    embedder = embedder_config() if use_embedder else None
    if embedder:
        settings["embedders"] = {EMBEDDER_NAME: embedder}
        try:  # Meilisearch before v1.13 keeps vector search behind a feature switch
            meili.http.patch("experimental-features", {"vectorStore": True})
        except meilisearch.errors.MeilisearchApiError:
            pass  # newer versions have no such switch
    task = meili.wait_for_task(meili.index(slug).update_settings(settings).task_uid, timeout_in_ms=120_000)
    if task.status != "succeeded":
        sys.exit(f"applying settings failed: {task.error}")
    print(f"{slug}: settings applied ({'hybrid' if embedder else 'keyword-only'})")

    total, batch, last_task = 0, [], None
    started = time.time()
    for doc in iter_documents(slug):
        if not doc.meta.get("description"):
            continue  # not enriched yet
        batch.append(doc.index_record())
        total += 1
        if len(batch) >= batch_size:
            last_task = meili.index(slug).add_documents(batch).task_uid
            batch = []
            if total % (batch_size * 20) == 0:
                print(f"  queued {total:,} documents", flush=True)
        if limit and total >= limit:
            break
    if batch:
        last_task = meili.index(slug).add_documents(batch).task_uid
    print(f"{slug}: queued {total:,} documents in {time.time() - started:.0f}s; waiting for Meilisearch")
    if last_task is not None:
        task = meili.wait_for_task(last_task, timeout_in_ms=6 * 3600 * 1000, interval_in_ms=2000)
        if task.status != "succeeded":
            sys.exit(f"indexing failed: {task.error}")
    stats = meili.index(slug).get_stats()
    print(f"{slug}: {stats.number_of_documents:,} documents indexed")


def main() -> None:
    parser = argparse.ArgumentParser(description="Index the enriched corpus in Meilisearch.")
    parser.add_argument("corpus", choices=[*CORPORA, "all"])
    parser.add_argument("--no-embedder", action="store_true", help="keyword-only index")
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--limit", type=int, default=0, help="index at most N documents")
    args = parser.parse_args()
    load_dotenv(Path(".env"))
    for slug in CORPORA if args.corpus == "all" else [args.corpus]:
        build(slug, use_embedder=not args.no_embedder, batch_size=args.batch_size, limit=args.limit)


if __name__ == "__main__":
    main()
