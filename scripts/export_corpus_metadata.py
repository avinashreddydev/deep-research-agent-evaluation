"""Export the generated metadata of a corpus (no document text) to one parquet file.

Usage: uv run python scripts/export_corpus_metadata.py synthcomp_en out/synthcomp_en.parquet
"""

import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from deepresearch_datasets.corpus_store import iter_documents

FIELDS = ("title", "description", "language", "url", "date", "author", "source_dataset")


def main() -> None:
    slug, out = sys.argv[1], Path(sys.argv[2])
    rows = []
    for doc in iter_documents(slug):
        row = {"docid": str(doc.id), "keywords": [str(k) for k in doc.meta.get("keywords") or []]}
        for field in FIELDS:
            value = doc.meta.get(field)
            row[field] = str(value) if value not in (None, "") else None
        rows.append(row)
    rows.sort(key=lambda r: (len(r["docid"]), r["docid"]))
    schema = pa.schema([("docid", pa.string()), *[(f, pa.string()) for f in FIELDS[:2]],
                        ("keywords", pa.list_(pa.string())), *[(f, pa.string()) for f in FIELDS[2:]]])
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), out, compression="zstd")
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
