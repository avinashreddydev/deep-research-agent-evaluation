"""Rewrite corpus documents as clean Markdown with search-oriented frontmatter.

Each source document (a parquet row with ``docid``, ``text`` and optionally
``url``) becomes ``<output>/<docid>.md``:

    ---
    id: "5412"
    title: "..."
    description: "..."      # dense summary: vector / hybrid search
    keywords: ["...", ...]  # entities and terms: keyword search
    language: "en"
    url: "..."
    date: "..."             # carried over from the source frontmatter, if any
    author: "..."
    source_dataset: "browsecomp-plus"
    ---
    <markdown body>

In the default ``metadata`` mode the body is the source text, unchanged; in
``rewrite`` mode it is a faithful restructuring of the source as Markdown. The
frontmatter is written for Meilisearch, where ``title``/``keywords`` serve
keyword search and ``description`` is the text to embed for vector and hybrid
search.

Runs are resumable: documents whose output file already exists are skipped.
Each written document also appends a line to ``<output>/_manifest.jsonl`` with
its source and Markdown character counts and the tokens used to produce it.
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow.parquet as pq
from openai import AsyncOpenAI, AuthenticationError, PermissionDeniedError

DEFAULT_MODEL = "us.openai.gpt-6-luna"

# name -> (parquet glob, output dir), relative to the repo's data/ directory
PRESETS = {
    "browsecomp-plus": (
        "browsecomp-plus-corpus/raw/data/*.parquet",
        "browsecomp-plus-corpus/markdown",
    ),
    "synthcomp-en": (
        "synthcomp/raw/En/benchmark/data/corpus/*.parquet",
        "synthcomp/markdown/En",
    ),
}

REWRITE_SYSTEM = """\
You convert raw text scraped from a web page into clean, well-structured Markdown.

Rules:
- Be faithful. Keep every fact, name, number, date, quotation, list item and table \
row from the source. Do not summarise, shorten, paraphrase away detail, or add \
anything that is not in the source.
- Keep the source language. Do not translate.
- Improve structure only: headings (#, ##, ###), paragraphs, bullet and numbered \
lists, Markdown tables for tabular data, blockquotes for quotations, and \
[text](url) for links that appear in the source.
- Repair scraping damage: broken line wraps, stray whitespace, duplicated lines.
- Drop pure page chrome with no informational value: navigation menus, cookie \
banners, "share this" widgets, ad placeholders, login prompts.
- Output only the Markdown body. No frontmatter, no commentary, no surrounding \
code fence."""

METADATA_SYSTEM = """\
You write search metadata for a document that will be indexed in a search engine \
used for keyword search, vector (semantic) search and hybrid search.

Return a single JSON object with exactly these keys:
- "title": a concise, specific title for the document.
- "description": 2-4 sentences (50-90 words) stating what the document is, who or \
what it is about, and the most distinctive specifics it contains (people, \
organisations, places, dates, figures, events). It is embedded for semantic \
search, so make it self-contained and information-dense; do not start with \
"This document".
- "keywords": 10-20 search terms a person might type to find this document: named \
entities (people, organisations, places, works), topics, dates/years, and \
important alternate names or spellings. Short phrases, no duplicates, most \
distinctive first.
- "language": ISO 639-1 code of the document's main language.

Write title, description and keywords in the document's own language. Use only \
information present in the document. Output JSON only."""

_REASONING = re.compile(r"<reasoning>.*?</reasoning>", re.S)
_FENCE = re.compile(r"\A```(?:markdown|md)?\s*\n(.*?)\n```\s*\Z", re.S)
_SOURCE_FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?", re.S)


class LLMError(RuntimeError):
    pass


@dataclass
class Stats:
    done: int = 0
    skipped: int = 0
    failed: int = 0
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    started: float = field(default_factory=time.time)


def load_dotenv(path: Path) -> None:
    """Minimal .env loader: KEY=VALUE lines, existing environment wins."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.removeprefix("export ").strip()
        os.environ.setdefault(key, value.strip().strip("'\""))


def split_source_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Split off a leading ``--- key: value ---`` block if the source has one."""
    match = _SOURCE_FRONTMATTER.match(text)
    if not match:
        return {}, text
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        key, sep, value = line.partition(":")
        if sep and re.fullmatch(r"[A-Za-z_][\w-]*", key.strip()):
            value = value.strip().strip("'\"")
            if value and value.lower() not in {"null", "none", "~"}:
                meta[key.strip().lower()] = value
    if not meta:
        return {}, text
    return meta, text[match.end():]


def chunk_text(text: str, max_chars: int) -> list[str]:
    """Split text into pieces of at most ``max_chars``, preferring paragraph,
    then line, then hard boundaries."""
    if len(text) <= max_chars:
        return [text]

    pieces: list[str] = []
    for para in re.split(r"(?<=\n)\s*\n", text):
        if len(para) <= max_chars:
            pieces.append(para)
            continue
        for line in para.splitlines(keepends=True):
            if len(line) <= max_chars:
                pieces.append(line)
            else:
                pieces.extend(
                    line[i : i + max_chars] for i in range(0, len(line), max_chars)
                )

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) > max_chars:
            chunks.append(current)
            current = ""
        current += piece if piece.endswith("\n") else piece + "\n"
    if current.strip():
        chunks.append(current)
    return chunks


def clean_output(content: str | None) -> str:
    """Drop the model's inline reasoning block and any wrapping code fence."""
    content = content or ""
    if "<reasoning>" in content and "</reasoning>" not in content:
        raise LLMError("response ended inside the reasoning block")
    content = _REASONING.sub("", content).strip()
    fenced = _FENCE.match(content)
    return fenced.group(1).strip() if fenced else content


def clean_author(author: str | None) -> str | None:
    """Drop the Wikipedia footer text the source scrape mislabelled as an author."""
    if not author or author.lower().startswith("authority control"):
        return None
    return author


class Rewriter:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.client = AsyncOpenAI(max_retries=6, timeout=600)
        self.sem = asyncio.Semaphore(args.concurrency)
        self.stats = Stats()

    async def complete(self, system: str, user: str, usage: dict[str, int]) -> str:
        last: Exception | None = None
        for _ in range(3):
            async with self.sem:
                response = await self.client.chat.completions.create(
                    model=self.args.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    max_completion_tokens=self.args.max_tokens,
                    reasoning_effort="low",
                )
            self.stats.calls += 1
            if response.usage:
                self.stats.prompt_tokens += response.usage.prompt_tokens
                self.stats.completion_tokens += response.usage.completion_tokens
            choice = response.choices[0]
            try:
                if choice.finish_reason == "length":
                    raise LLMError("output hit max_tokens")
                text = clean_output(choice.message.content)
                if not text:
                    raise LLMError("empty response")
                # Per-document usage counts only the responses that were kept.
                if response.usage:
                    usage["input_tokens"] += response.usage.prompt_tokens
                    usage["output_tokens"] += response.usage.completion_tokens
                    details = response.usage.completion_tokens_details
                    usage["reasoning_tokens"] += (
                        getattr(details, "reasoning_tokens", 0) or 0
                    )
                return text
            except LLMError as exc:
                last = exc
        raise LLMError(str(last))

    async def rewrite_chunk(
        self, chunk: str, index: int, total: int, usage: dict[str, int]
    ) -> str:
        if total == 1:
            note = ""
        else:
            note = (
                f"This is part {index + 1} of {total} of one long document. "
                "Convert only this part; it will be joined with the others, so do "
                "not add an introduction, a conclusion or a repeated document "
                "title.\n\n"
            )
        out = await self.complete(
            REWRITE_SYSTEM, f"{note}<source>\n{chunk}\n</source>", usage
        )
        # A faithful conversion should be roughly as long as its source.
        if len(chunk) > 2000 and len(out) < self.args.min_ratio * len(chunk):
            raise LLMError(
                f"part {index + 1}/{total} shrank to {len(out)}/{len(chunk)} chars"
            )
        return out

    async def metadata(
        self, source_meta: dict[str, str], body: str, usage: dict[str, int]
    ) -> dict:
        budget = self.args.metadata_chars
        if len(body) > budget:
            head = int(budget * 0.8)
            excerpt = f"{body[:head]}\n\n[...]\n\n{body[-(budget - head):]}"
        else:
            excerpt = body
        hints = "".join(
            f"Known {k}: {source_meta[k]}\n"
            for k in ("title", "author", "date")
            if k in source_meta
        )
        raw = await self.complete(
            METADATA_SYSTEM, f"{hints}<document>\n{excerpt}\n</document>", usage
        )
        start, end = raw.find("{"), raw.rfind("}")
        if start < 0 or end < 0:
            raise LLMError("metadata response had no JSON object")
        try:
            data = json.loads(raw[start : end + 1])
        except json.JSONDecodeError as exc:
            raise LLMError(f"metadata JSON invalid: {exc}") from exc
        keywords = data.get("keywords") or []
        if isinstance(keywords, str):
            keywords = [k.strip() for k in keywords.split(",")]
        seen: set[str] = set()
        data["keywords"] = [
            k.strip()
            for k in map(str, keywords)
            if k.strip() and not (k.strip().lower() in seen or seen.add(k.strip().lower()))
        ]
        for key in ("title", "description", "language"):
            data[key] = " ".join(str(data.get(key) or "").split())
        if not data["description"] or not data["keywords"]:
            raise LLMError("metadata missing description or keywords")
        return data

    async def process(self, doc: dict, out_path: Path) -> dict:
        source_meta, body = split_source_frontmatter(doc["text"])
        body = body.strip()
        if not body:
            raise LLMError("empty document")
        chunks = chunk_text(body, self.args.chunk_chars)
        new_usage = lambda: {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
        rewrite_usage, metadata_usage = new_usage(), new_usage()
        if self.args.mode == "metadata":
            # Keep the source body exactly as it is; only generate frontmatter.
            chunks = []
            parts = [body]
            meta = await self.metadata(source_meta, body, metadata_usage)
        else:
            parts, meta = await asyncio.gather(
                asyncio.gather(
                    *(
                        self.rewrite_chunk(c, i, len(chunks), rewrite_usage)
                        for i, c in enumerate(chunks)
                    )
                ),
                self.metadata(source_meta, body, metadata_usage),
            )
        frontmatter = {
            "id": doc["docid"],
            "title": source_meta.get("title") or meta["title"],
            "description": meta["description"],
            "keywords": meta["keywords"],
            "language": meta["language"],
            "url": doc.get("url"),
            "date": source_meta.get("date"),
            "author": clean_author(source_meta.get("author")),
            "source_dataset": self.args.dataset,
        }
        markdown = "\n\n".join(p.strip() for p in parts).strip()
        text = render(frontmatter, markdown)
        tmp = out_path.with_suffix(".md.tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(out_path)
        return {
            "docid": doc["docid"],
            "model": self.args.model,
            "mode": self.args.mode,
            "chunks": len(chunks),
            "source_chars": len(body),
            "markdown_chars": len(markdown),
            "file_chars": len(text),
            "rewrite_input_tokens": rewrite_usage["input_tokens"],
            "rewrite_output_tokens": rewrite_usage["output_tokens"],
            "rewrite_reasoning_tokens": rewrite_usage["reasoning_tokens"],
            "metadata_input_tokens": metadata_usage["input_tokens"],
            "metadata_output_tokens": metadata_usage["output_tokens"],
            "metadata_reasoning_tokens": metadata_usage["reasoning_tokens"],
        }


def render(frontmatter: dict, body: str) -> str:
    """Serialise frontmatter as YAML (JSON scalars are valid YAML) plus body."""
    lines = ["---"]
    for key, value in frontmatter.items():
        if value in (None, "", []):
            continue
        if isinstance(value, list):
            lines.append(f"{key}:")
            lines.extend(f"  - {json.dumps(v, ensure_ascii=False)}" for v in value)
        else:
            lines.append(f"{key}: {json.dumps(str(value), ensure_ascii=False)}")
    lines.append("---")
    return "\n".join(lines) + "\n\n" + body.strip() + "\n"


def iter_docs(pattern: str):
    files = sorted(glob.glob(pattern))
    if not files:
        sys.exit(f"no parquet files match {pattern}")
    for path in files:
        parquet = pq.ParquetFile(path)
        columns = [c for c in ("docid", "text", "url") if c in parquet.schema.names]
        for batch in parquet.iter_batches(batch_size=64, columns=columns):
            yield from batch.to_pylist()


async def run(args: argparse.Namespace) -> None:
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    failures = out_dir / "_failures.jsonl"
    manifest = out_dir / "_manifest.jsonl"
    rewriter = Rewriter(args)
    stats = rewriter.stats
    wanted = set(args.docids.split(",")) if args.docids else None
    queue: asyncio.Queue = asyncio.Queue(maxsize=args.concurrency * 2)

    auth_error: list[str] = []

    async def worker() -> None:
        while (doc := await queue.get()) is not None:
            if auth_error:
                continue  # drain the queue without calling the API
            docid = doc["docid"]
            try:
                record = await rewriter.process(doc, out_dir / f"{docid}.md")
                with manifest.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record) + "\n")
                stats.done += 1
            except (AuthenticationError, PermissionDeniedError) as exc:
                # Credentials are bad or expired: every further call would fail too.
                if not auth_error:
                    auth_error.append(str(exc)[:200])
                    print(f"stopping: credentials rejected ({auth_error[0]})", file=sys.stderr)
                continue
            except Exception as exc:  # keep the run alive; record and move on
                stats.failed += 1
                with failures.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"docid": docid, "error": str(exc)[:500]}) + "\n")
                print(f"  failed {docid}: {str(exc)[:160]}", file=sys.stderr)
            finished = stats.done + stats.failed
            if finished % args.log_every == 0:
                rate = finished / max(time.time() - stats.started, 1e-9)
                print(
                    f"  {stats.done} written, {stats.failed} failed, "
                    f"{stats.skipped} skipped | {rate * 60:.1f} docs/min | "
                    f"tokens in {stats.prompt_tokens:,} out {stats.completion_tokens:,}",
                    flush=True,
                )

    workers = [asyncio.create_task(worker()) for _ in range(args.concurrency)]
    queued = 0
    for doc in iter_docs(args.input):
        docid = str(doc["docid"])
        doc["docid"] = docid
        if wanted is not None and docid not in wanted:
            continue
        if not re.fullmatch(r"[\w-]+", docid):
            print(f"  skipping unsafe docid {docid!r}", file=sys.stderr)
            continue
        if (out_dir / f"{docid}.md").exists() and not args.overwrite:
            stats.skipped += 1
            continue
        if args.max_doc_chars and len(doc["text"]) > args.max_doc_chars:
            stats.skipped += 1
            continue
        if auth_error:
            break
        await queue.put(doc)
        queued += 1
        if args.limit and queued >= args.limit:
            break
    for _ in workers:
        await queue.put(None)
    await asyncio.gather(*workers)

    print(
        f"done: {stats.done} written, {stats.failed} failed, {stats.skipped} skipped "
        f"in {time.time() - stats.started:.0f}s | {stats.calls} calls | "
        f"tokens in {stats.prompt_tokens:,} out {stats.completion_tokens:,}\n"
        f"output: {out_dir}"
    )
    if auth_error:
        sys.exit("stopped early: the API rejected the credentials; refresh them and re-run to resume")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dataset", help=f"preset ({', '.join(PRESETS)}) or a label when --input/--output are given")
    parser.add_argument("--data-dir", default="data", help="root holding the downloaded datasets")
    parser.add_argument("--input", help="parquet glob (overrides the preset)")
    parser.add_argument("--output", help="output directory (overrides the preset)")
    parser.add_argument(
        "--mode", choices=["metadata", "rewrite"], default="metadata",
        help="metadata: keep the body verbatim and add frontmatter (default); "
        "rewrite: also restructure the body as Markdown",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, default=0, help="rewrite at most N documents this run")
    parser.add_argument("--docids", help="comma-separated docids to rewrite")
    parser.add_argument("--concurrency", type=int, default=16, help="parallel LLM calls")
    parser.add_argument("--chunk-chars", type=int, default=12000, help="max source chars per rewrite call")
    parser.add_argument("--metadata-chars", type=int, default=24000, help="max source chars shown to the metadata call")
    parser.add_argument("--max-tokens", type=int, default=16000, help="max output tokens per call")
    parser.add_argument("--max-doc-chars", type=int, default=0, help="skip documents longer than this (0 = no cap)")
    parser.add_argument("--min-ratio", type=float, default=0.5, help="fail a part whose output is shorter than this fraction of its source")
    parser.add_argument("--overwrite", action="store_true", help="redo documents that already have output")
    parser.add_argument("--log-every", type=int, default=25)
    args = parser.parse_args()

    if args.dataset in PRESETS:
        pattern, out = PRESETS[args.dataset]
        args.input = args.input or str(Path(args.data_dir) / pattern)
        if args.mode == "metadata":
            out = out.replace("markdown", "with-metadata")
        args.output = args.output or str(Path(args.data_dir) / out)
    elif not (args.input and args.output):
        parser.error(f"unknown preset {args.dataset!r}: pass --input and --output")

    load_dotenv(Path(".env"))
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
