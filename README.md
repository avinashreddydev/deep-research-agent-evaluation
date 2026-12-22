# deep-research-agent-evaluation

## Search infrastructure

The corpus metadata is indexed in Meilisearch with hybrid (keyword + vector) search. The setup is adapted from `ehr-analysis`.

```bash
cp .env.example .env                 # fill in the keys
docker compose up -d --wait          # Meilisearch on 127.0.0.1:7711
scripts/model-up.sh                  # Qwen3-Embedding-0.6B with vLLM on 127.0.0.1:8012 (GPU)
uv run index-corpus synthcomp_en     # build the index
uv run corpus-server                 # search / open / find API on 127.0.0.1:8090
```

`scripts/model-up.sh down` and `docker compose down` stop it. If Docker needs `sudo`, run `DOCKER='sudo docker' scripts/model-up.sh` and `sudo docker compose ...`.

Without Docker, `scripts/start_search_stack.sh` runs a Meilisearch binary and a small embedding server as local processes (see the commented block in `.env.example`).
