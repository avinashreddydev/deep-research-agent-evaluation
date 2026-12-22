"""Build the Hugging Face upload for BrowseComp-Plus: the corpus in its original layout plus metadata.

Reads the original shards (data/train-0000i-of-0000n.parquet: docid, text, url) and writes shards with
the same names and row order, adding the generated title, description and keywords and the language,
date and author of each document. Document text is copied unchanged.

Usage: uv run python scripts/build_hf_browsecomp_plus.py <output-dir>
"""

import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from deepresearch_datasets.corpus_store import iter_documents

RAW = Path("data/browsecomp-plus-corpus/raw/data")
ADDED = ("title", "description", "language", "date", "author")


def main() -> None:
    out = Path(sys.argv[1]) / "data"
    out.mkdir(parents=True, exist_ok=True)
    meta = {str(d.id): d.meta for d in iter_documents("browsecomp_plus")}
    print(f"metadata for {len(meta):,} documents")
    schema = pa.schema([
        ("docid", pa.string()), ("text", pa.string()), ("url", pa.string()),
        ("title", pa.string()), ("description", pa.string()), ("keywords", pa.list_(pa.string())),
        ("language", pa.string()), ("date", pa.string()), ("author", pa.string()),
    ])
    total = missing = 0
    for shard in sorted(RAW.glob("*.parquet")):
        rows = pq.read_table(shard).to_pylist()
        for row in rows:
            m = meta.get(str(row["docid"]))
            if m is None or not m.get("description"):
                missing += 1
                m = {}
            for key in ADDED:
                value = m.get(key)
                row[key] = str(value) if value not in (None, "") else None
            row["keywords"] = [str(k) for k in m.get("keywords") or []]
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), out / shard.name, compression="zstd")
        total += len(rows)
        print(f"  {shard.name}: {len(rows):,} rows", flush=True)
    print(f"{total:,} rows written; {missing} without metadata")
    if missing:
        sys.exit("some documents have no metadata; not ready to upload")


if __name__ == "__main__":
    main()
