"""The benchmark questions, grouped by category. For evaluation harnesses, not for the agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import httpx

from .corpus import DEFAULT_BASE_URL
from .errors import request


@dataclass
class Category:
    name: str
    description: str
    questions: int
    share: float
    evidence_docs_min: int = 0
    evidence_docs_max: int = 0
    evidence_docs_mean: float = 0.0
    gold_docs: int | None = None  # BrowseComp-Plus: the number of gold documents of this group


@dataclass
class Question:
    query_id: str
    category: str
    query: str
    num_gold_docs: int = 0
    num_evidence_docs: int = 0
    # Filled only when asked for with include_answers=True.
    answer: str | None = None
    gold_docs: list[str] = field(default_factory=list)
    evidence_docs: list[str] = field(default_factory=list)


def _question(d: dict) -> Question:
    return Question(
        query_id=str(d["query_id"]),
        category=d.get("category") or "",
        query=d.get("query") or "",
        num_gold_docs=int(d.get("num_gold_docs") or 0),
        num_evidence_docs=int(d.get("num_evidence_docs") or 0),
        answer=d.get("answer"),
        gold_docs=list(d.get("gold_docs") or []),
        evidence_docs=list(d.get("evidence_docs") or []),
    )


class DatasetClient:
    """Questions of one benchmark.

        data = DatasetClient("synthcomp_en")
        data.categories()                                   # bridge, temporal, star, container
        for q in data.questions(category="bridge"): ...

        bcp = DatasetClient("browsecomp_plus")
        for q in bcp.questions(gold_docs=3, include_answers=True): ...
    """

    def __init__(
        self,
        dataset: str,
        base_url: str = DEFAULT_BASE_URL,
        *,
        timeout: float = 120.0,
        http: httpx.Client | None = None,
    ) -> None:
        self.dataset = dataset
        self._http = http or httpx.Client(base_url=base_url.rstrip("/") + "/", timeout=timeout)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "DatasetClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def categories(self) -> list[Category]:
        d = request(self._http, "GET", f"datasets/{self.dataset}/categories")
        return [
            Category(
                name=c["category"],
                description=c.get("description") or "",
                questions=int(c.get("questions") or 0),
                share=float(c.get("share") or 0.0),
                evidence_docs_min=int(c.get("evidence_docs_min") or 0),
                evidence_docs_max=int(c.get("evidence_docs_max") or 0),
                evidence_docs_mean=float(c.get("evidence_docs_mean") or 0.0),
                gold_docs=c.get("gold_docs"),
            )
            for c in d.get("categories", [])
        ]

    def questions(
        self,
        category: str | None = None,
        *,
        gold_docs: int | None = None,
        include_answers: bool = False,
        page_size: int = 200,
    ) -> Iterator[Question]:
        """All questions, or those of one group; pages through the server for you."""
        offset = 0
        while True:
            params: dict = {"offset": offset, "limit": page_size, "include_answers": str(include_answers).lower()}
            if category is not None:
                params["category"] = category
            if gold_docs is not None:
                params["gold_docs"] = gold_docs
            d = request(self._http, "GET", f"datasets/{self.dataset}/questions", params=params)
            batch = d.get("questions", [])
            for q in batch:
                yield _question(q)
            offset += len(batch)
            if not batch or offset >= int(d.get("total") or 0):
                return

    def question(self, query_id: str, *, include_answers: bool = False) -> Question:
        params = {"include_answers": str(include_answers).lower()}
        return _question(request(self._http, "GET", f"datasets/{self.dataset}/questions/{query_id}", params=params))
