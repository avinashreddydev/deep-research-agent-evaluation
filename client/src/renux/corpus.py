"""The three agent tools: search, open and find."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import httpx

from .errors import ApiError, request

DEFAULT_BASE_URL = "http://127.0.0.1:8090"


@dataclass
class SearchHit:
    url: str
    title: str
    snippet: str
    keywords: list[str] = field(default_factory=list)
    score: float | None = None
    id: str = ""


@dataclass
class Document:
    url: str
    title: str
    content: str
    truncated: bool = False
    total_chars: int = 0
    total_lines: int = 0
    id: str = ""


@dataclass
class Occurrence:
    line: int
    snippet: str
    offset: int = 0


@dataclass
class FindResult:
    url: str
    txt: str
    total_occurrences: int
    occurrences: list[Occurrence] = field(default_factory=list)


class CorpusClient:
    """Search, open and find over one corpus.

        client = CorpusClient(corpus="synthcomp_en")
        hits = client.search("Tim Tebow Broncos quarterback")
        doc = client.open(hits[0].url)
        found = client.find(hits[0].url, "Tebow")
    """

    def __init__(
        self,
        corpus: str,
        base_url: str = DEFAULT_BASE_URL,
        *,
        semantic_ratio: float = 0.5,
        timeout: float = 60.0,
        http: httpx.Client | None = None,
    ) -> None:
        self.corpus = corpus
        self.semantic_ratio = semantic_ratio
        self._http = http or httpx.Client(base_url=base_url.rstrip("/") + "/", timeout=timeout)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "CorpusClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- tools ---------------------------------------------------------------

    def search(
        self,
        query: str | list[str],
        topn: int = 5,
        *,
        semantic_ratio: float | None = None,
        max_snippet_len: int | None = None,
    ) -> list[SearchHit]:
        """Top documents for the query. ``semantic_ratio``: 0 keyword, 1 vector, between hybrid."""
        body: dict = {
            "query": query,
            "topn": topn,
            "semantic_ratio": self.semantic_ratio if semantic_ratio is None else semantic_ratio,
        }
        if max_snippet_len is not None:
            body["max_snippet_len"] = max_snippet_len
        data = request(self._http, "POST", f"{self.corpus}/search", json=body)
        return [
            SearchHit(
                url=h["url"],
                title=h.get("title") or "",
                snippet=h.get("snippet") or "",
                keywords=list(h.get("keywords") or []),
                score=h.get("score"),
                id=str(h.get("id", "")),
            )
            for h in data.get("hits", [])
        ]

    def open(self, url: str, *, max_chars: int | None = None, line_numbers: bool = True) -> Document:
        """The full text of a document."""
        body: dict = {"url": url, "line_numbers": line_numbers}
        if max_chars is not None:
            body["max_chars"] = max_chars
        d = request(self._http, "POST", f"{self.corpus}/open", json=body)
        return Document(
            url=d["url"],
            title=d.get("title") or "",
            content=d.get("content") or "",
            truncated=bool(d.get("truncated")),
            total_chars=int(d.get("total_chars") or 0),
            total_lines=int(d.get("total_lines") or 0),
            id=str(d.get("id", "")),
        )

    def find(self, url: str, txt: str, *, context_chars: int = 400, max_occurrences: int = 10) -> FindResult:
        """Where ``txt`` occurs in a document, with the text around each match."""
        body = {"url": url, "txt": txt, "context_chars": context_chars, "max_occurrences": max_occurrences}
        d = request(self._http, "POST", f"{self.corpus}/find", json=body)
        return FindResult(
            url=d["url"],
            txt=txt,
            total_occurrences=int(d.get("total_occurrences") or 0),
            occurrences=[
                Occurrence(line=int(o.get("line") or 0), snippet=o.get("snippet") or "", offset=int(o.get("offset") or 0))
                for o in d.get("occurrences", [])
            ],
        )

    # -- for agent loops -------------------------------------------------------

    def call(self, name: str, arguments: dict | str) -> str:
        """Run a tool call from a model and return the result as text for the model.

        ``arguments`` is the dict (or JSON string) the model produced for one of ``TOOLS``.
        Errors come back as text too, so the model can correct itself.
        """
        try:
            args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments or {})
            if name == "search":
                return self.format_hits(self.search(args["query"], int(args.get("topn", 5))))
            if name == "open":
                doc = self.open(args["url"], max_chars=args.get("max_chars"))
                tail = "\n[truncated]" if doc.truncated else ""
                return f"{doc.title}\n{doc.url}\n\n{doc.content}{tail}"
            if name == "find":
                return self.format_find(self.find(args["url"], args["txt"]))
            return f"error: unknown tool {name!r}; available: search, open, find"
        except KeyError as exc:
            return f"error: missing argument {exc.args[0]!r} for {name}"
        except (ApiError, ValueError, TypeError) as exc:
            return f"error: {exc}"

    @staticmethod
    def format_hits(hits: list[SearchHit]) -> str:
        if not hits:
            return "No results."
        return "\n\n".join(
            f"[{i}] {h.title}\n{h.url}\n{h.snippet}" + (f"\nKeywords: {', '.join(h.keywords)}" if h.keywords else "")
            for i, h in enumerate(hits, 1)
        )

    @staticmethod
    def format_find(result: FindResult) -> str:
        if not result.occurrences:
            return f"No occurrence of {result.txt!r} in {result.url}."
        head = f"{result.total_occurrences} occurrence(s) of {result.txt!r} in {result.url}"
        return head + "\n\n" + "\n\n".join(f"[line {o.line}] {o.snippet}" for o in result.occurrences)
