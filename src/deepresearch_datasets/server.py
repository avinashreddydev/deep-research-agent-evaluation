"""FastAPI server exposing the three research-agent tools over the enriched corpus.

    POST /{corpus}/search   find documents: title, url, description, keywords
    POST /{corpus}/open     read one document in full
    POST /{corpus}/find     locate a string inside one document

The split follows renux's browser: Meilisearch answers ``search`` from the
generated description and keywords; ``open`` and ``find`` read the full text
from the local markdown files. Documents are addressed by a
``renux://<corpus>/<doc-id>`` handle (a bare doc id is accepted too).

Run:  uv run corpus-server            (http://localhost:8090, docs at /docs)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import meilisearch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from . import corpus_store
from .datasets_api import router as datasets_router
from .index import EMBEDDER_NAME, client, has_embedder
from .rewrite import load_dotenv

HANDLE_PREFIX = "renux://"

app = FastAPI(title="Corpus search tools", version="0.1.0")
app.include_router(datasets_router)
_state: dict = {}


def meili() -> meilisearch.Client:
    if "client" not in _state:
        if not os.environ.get("MEILISEARCH_MASTER_KEY"):
            raise HTTPException(503, "search is not configured: MEILISEARCH_MASTER_KEY is not set")
        _state["client"] = client()
    return _state["client"]


def make_handle(slug: str, docid: str) -> str:
    return f"{HANDLE_PREFIX}{slug}/{docid}"


def resolve(slug: str, handle: str) -> corpus_store.Document:
    """Turn a handle or bare id into a document, or raise 404."""
    docid = handle.strip()
    if docid.startswith(HANDLE_PREFIX):
        owner, _, docid = docid[len(HANDLE_PREFIX) :].partition("/")
        if owner != slug:
            raise HTTPException(404, f"handle belongs to corpus {owner!r}, not {slug!r}")
    doc = corpus_store.load(slug, docid)
    if doc is None:
        raise HTTPException(404, f"no document {handle!r} in {slug}")
    return doc


def require_corpus(slug: str) -> None:
    if slug not in corpus_store.CORPORA:
        raise HTTPException(404, f"unknown corpus {slug!r}; known: {', '.join(corpus_store.CORPORA)}")


class SearchRequest(BaseModel):
    query: str | list[str]
    topn: int = Field(5, ge=1, le=50)
    # 0 = keyword only, 1 = vector only, in between = hybrid.
    semantic_ratio: float = Field(0.5, ge=0.0, le=1.0)
    max_snippet_len: int | None = None


class OpenRequest(BaseModel):
    handle: str = ""
    url: str = ""  # existing harnesses post `url`; the value is the same handle
    max_chars: int | None = None
    line_numbers: bool = True

    @model_validator(mode="after")
    def _one_of(self) -> "OpenRequest":
        if not self.handle and not self.url:
            raise ValueError("one of 'handle' or 'url' is required")
        self.handle = self.handle or self.url
        return self


class FindRequest(BaseModel):
    handle: str = ""
    url: str = ""  # same value as `handle`
    txt: str = ""  # the string to look for
    query: str = ""  # same value as `txt`
    context_chars: int = Field(400, ge=0, le=4000)
    max_occurrences: int = Field(10, ge=1, le=100)

    @model_validator(mode="after")
    def _one_reference(self) -> "FindRequest":
        if not self.handle and not self.url:
            raise ValueError("one of 'url' or 'handle' is required")
        self.handle = self.handle or self.url
        if not self.txt and not self.query:
            raise ValueError("one of 'txt' or 'query' is required")
        self.query = self.query or self.txt
        return self


@app.get("/health")
def health() -> dict:
    try:
        search_ok = meili().is_healthy() and bool(meili().get_keys())
    except Exception:  # unreachable, unconfigured, or the key was rejected
        search_ok = False
    corpora = {}
    for slug in corpus_store.CORPORA:
        folder = corpus_store.corpus_dir(slug)
        corpora[slug] = {
            "documents_on_disk": sum(1 for _ in folder.glob("*.md")) if folder.is_dir() else 0,
            "vector_search": has_embedder(meili(), slug) if search_ok else False,
        }
    return {"meilisearch": search_ok, "corpora": corpora}


@app.post("/{corpus}/search")
def search(corpus: str, body: SearchRequest) -> dict:
    require_corpus(corpus)
    queries = [body.query] if isinstance(body.query, str) else body.query
    vector = has_embedder(meili(), corpus)
    params: dict = {"limit": body.topn, "showRankingScore": True}
    if vector and body.semantic_ratio > 0:
        params["hybrid"] = {"embedder": EMBEDDER_NAME, "semanticRatio": body.semantic_ratio}
    elif body.semantic_ratio >= 1:
        raise HTTPException(400, f"{corpus} has no embedder; vector-only search is unavailable")

    merged: dict[str, dict] = {}
    for query in queries:
        try:
            result = meili().index(corpus).search(query, params)
        except meilisearch.errors.MeilisearchApiError as exc:
            raise HTTPException(502, f"search failed: {exc}") from exc
        for hit in result.get("hits", []):
            docid = str(hit.get("id", ""))
            if not docid or docid in merged:
                continue
            snippet = str(hit.get("text") or "")
            if body.max_snippet_len:
                snippet = snippet[: body.max_snippet_len]
            merged[docid] = {
                "id": docid,
                "url": make_handle(corpus, docid),
                "handle": make_handle(corpus, docid),
                "title": hit.get("title") or docid,
                "snippet": snippet,
                "keywords": hit.get("keywords") or [],
                "source_url": hit.get("url"),
                "score": hit.get("_rankingScore"),
            }
    mode = "hybrid" if "hybrid" in params and body.semantic_ratio < 1 else ("vector" if "hybrid" in params else "keyword")
    return {"corpus": corpus, "mode": mode, "hits": list(merged.values())}


@app.post("/{corpus}/open")
def open_document(corpus: str, body: OpenRequest) -> dict:
    require_corpus(corpus)
    doc = resolve(corpus, body.handle)
    content = doc.body
    truncated = False
    if body.max_chars is not None and len(content) > body.max_chars:
        content, truncated = content[: body.max_chars], True
    total_lines = doc.body.count("\n") + 1
    if body.line_numbers:
        content = "\n".join(f"{i}: {line}" for i, line in enumerate(content.split("\n"), 1))
    return {
        "id": doc.id,
        "url": make_handle(corpus, doc.id),
        "handle": make_handle(corpus, doc.id),
        "title": doc.title,
        "source_url": doc.meta.get("url"),
        "description": doc.meta.get("description"),
        "keywords": doc.meta.get("keywords", []),
        "total_chars": len(doc.body),
        "total_lines": total_lines,
        "truncated": truncated,
        "content": content,
    }


@app.post("/{corpus}/find")
def find(corpus: str, body: FindRequest) -> dict:
    require_corpus(corpus)
    doc = resolve(corpus, body.handle)
    if not body.query:
        raise HTTPException(400, "query must not be empty")
    text, needle = doc.body, body.query.lower()
    lowered = text.lower()
    occurrences, start, total = [], 0, 0
    while (pos := lowered.find(needle, start)) != -1:
        total += 1
        if len(occurrences) < body.max_occurrences:
            lo = max(0, pos - body.context_chars)
            hi = min(len(text), pos + len(needle) + body.context_chars)
            occurrences.append({
                "line": text.count("\n", 0, pos) + 1,
                "offset": pos,
                "snippet": ("…" if lo else "") + text[lo:hi] + ("…" if hi < len(text) else ""),
            })
        start = pos + len(needle)
    return {
        "id": doc.id,
        "url": make_handle(corpus, doc.id),
        "handle": make_handle(corpus, doc.id),
        "title": doc.title,
        "txt": body.query,
        "query": body.query,
        "total_occurrences": total,
        "occurrences": occurrences,
    }


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Serve search/open/find over the enriched corpus.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("CORPUS_SERVER_PORT", "8090")))
    args = parser.parse_args()
    load_dotenv(Path(".env"))
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
