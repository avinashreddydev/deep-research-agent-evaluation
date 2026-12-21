"""Read the enriched corpus: one ``<docid>.md`` per document, frontmatter + body.

Shared by the Meilisearch indexer and the search/open/find server. The
frontmatter is the format ``rewrite.py`` writes: JSON-quoted scalars and block
lists of JSON-quoted strings.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

# slug (also the Meilisearch index uid) -> folder under the data directory
CORPORA = {
    "browsecomp_plus": "browsecomp-plus-corpus/with-metadata",
    "synthcomp_en": "synthcomp/with-metadata/En",
}

_SAFE_ID = re.compile(r"[\w-]+")


@dataclass
class Document:
    id: str
    meta: dict
    body: str

    @property
    def title(self) -> str:
        return str(self.meta.get("title") or self.id)

    def index_record(self) -> dict:
        """What Meilisearch needs: the searchable fields, not the full body."""
        record = {
            "id": self.id,
            "title": self.title,
            "text": self.meta.get("description", ""),
            "keywords": self.meta.get("keywords", []),
        }
        for key in ("url", "date", "author", "language"):
            if self.meta.get(key):
                record[key] = self.meta[key]
        return record


def data_dir() -> Path:
    return Path(os.environ.get("DATA_DIR", "data"))


def corpus_dir(slug: str) -> Path:
    if slug not in CORPORA:
        raise KeyError(f"unknown corpus {slug!r}; known: {', '.join(CORPORA)}")
    return data_dir() / CORPORA[slug]


def _value(raw: str):
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw.strip("'\"")


def parse(text: str, docid: str) -> Document:
    meta: dict = {}
    body = text
    if text.startswith("---\n"):
        end = text.find("\n---\n", 4)
        if end != -1:
            body = text[end + 5 :]
            current = None
            for line in text[4:end].splitlines():
                if line.startswith("  - ") and current:
                    meta.setdefault(current, []).append(_value(line[4:]))
                    continue
                key, sep, value = line.partition(":")
                if not sep:
                    continue
                current = key.strip()
                if value.strip():
                    meta[current] = _value(value)
                else:
                    meta[current] = []
    return Document(id=str(meta.get("id") or docid), meta=meta, body=body.strip("\n"))


def load(slug: str, docid: str) -> Document | None:
    """Load one document, or None if the id is unknown or unsafe."""
    if not _SAFE_ID.fullmatch(docid):
        return None
    path = corpus_dir(slug) / f"{docid}.md"
    if not path.is_file():
        return None
    return parse(path.read_text(encoding="utf-8"), docid)


def iter_documents(slug: str) -> Iterator[Document]:
    for path in sorted(corpus_dir(slug).glob("*.md")):
        yield parse(path.read_text(encoding="utf-8"), path.stem)
