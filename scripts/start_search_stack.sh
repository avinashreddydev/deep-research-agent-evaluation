#!/usr/bin/env bash
# Start the local search stack: Meilisearch on :7701 and the embedding server on :8011.
# Reads MEILISEARCH_MASTER_KEY from .env. Logs and data live under data/services/ (gitignored).
set -euo pipefail
cd "$(dirname "$0")/.."
key=$(grep -E '^MEILISEARCH_MASTER_KEY=' .env | cut -d= -f2-)
mkdir -p data/services/meili-data data/services/hf-cache
MEILI_MASTER_KEY="$key" MEILI_NO_ANALYTICS=true nohup data/services/meilisearch \
  --http-addr 127.0.0.1:7701 --db-path data/services/meili-data --env production \
  > data/services/meilisearch.log 2>&1 &
echo "meilisearch pid $!"
HF_HOME="$PWD/data/services/hf-cache" nohup uv run --with sentence-transformers \
  python scripts/embedding_server.py --port 8011 > data/services/embedding.log 2>&1 &
echo "embedding server pid $!"
