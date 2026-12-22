#!/usr/bin/env bash
# Serve the embedding model with vLLM in Docker (OpenAI-compatible API).
# Adapted from ehr-analysis/scripts/model-up.sh.
#
#   embed  Qwen/Qwen3-Embedding-0.6B  127.0.0.1:8012  vectors for Meilisearch
#
#   scripts/model-up.sh          start it and wait until it is ready
#   scripts/model-up.sh status   show the container + health
#   scripts/model-up.sh logs     follow the container's logs
#   scripts/model-up.sh down     stop and remove
#
# The endpoint is published on 127.0.0.1 only and requires VLLM_API_KEY.
# Settings come from the repo .env. Start Meilisearch first: docker compose up -d --wait
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT/.env"
  set +a
fi

IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:latest}"
DOCKER="${DOCKER:-docker}"

EMBED_NAME="${EMBED_CONTAINER:-deepresearch-embed}"
EMBED_MODEL="${EMBEDDINGS_MODEL:-Qwen/Qwen3-Embedding-0.6B}"
EMBED_PORT="${EMBED_PORT:-8012}"
# The GPU is shared with other models: keep the embedding model's share small.
EMBED_GPU="${EMBED_GPU_MEMORY_UTILIZATION:-0.10}"
# Meilisearch (docker compose) reaches the embedding model over this network.
NETWORK="${COMPOSE_NETWORK:-deepresearch_default}"
HF_VOLUME="${HF_CACHE_VOLUME:-deepresearch-hf-cache}"

die() { echo "error: $*" >&2; exit 1; }

check_docker() {
  command -v "${DOCKER%% *}" >/dev/null || die "docker is not installed"
  if ! $DOCKER info >/dev/null 2>&1; then
    die "cannot reach the Docker daemon. Add yourself to the docker group
       (sudo usermod -aG docker \$USER, then log out and in) or run: DOCKER='sudo docker' $0"
  fi
}

check_gpu() {
  [[ -n "${VLLM_API_KEY:-}" ]] || die "VLLM_API_KEY is not set in $ROOT/.env"
  $DOCKER info 2>/dev/null | grep -qi nvidia ||
    die "Docker has no NVIDIA runtime. Install nvidia-container-toolkit, then:
       sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker"
}

running() { $DOCKER ps --format '{{.Names}}' | grep -qx "$1"; }
health() { curl -fsS -o /dev/null --max-time 3 "http://127.0.0.1:$1/health"; }

wait_ready() {
  echo "waiting for $EMBED_MODEL (the first run downloads the weights) ..."
  for _ in $(seq 1 720); do # up to 1 hour
    if health "$EMBED_PORT"; then
      echo "ready: http://127.0.0.1:$EMBED_PORT/v1  (model: $EMBED_MODEL)"
      return 0
    fi
    if ! running "$EMBED_NAME"; then
      $DOCKER logs --tail 40 "$EMBED_NAME" >&2 || true
      die "the container $EMBED_NAME exited; see the log above"
    fi
    sleep 5
  done
  die "timed out; check: $0 logs"
}

up() {
  if running "$EMBED_NAME"; then
    echo "$EMBED_NAME is already running"
  else
    $DOCKER network inspect "$NETWORK" >/dev/null 2>&1 ||
      die "Docker network $NETWORK not found. Run 'docker compose up -d --wait' first."
    $DOCKER rm "$EMBED_NAME" >/dev/null 2>&1 || true
    echo "starting $EMBED_MODEL on 127.0.0.1:$EMBED_PORT ..."
    $DOCKER run -d \
      --name "$EMBED_NAME" \
      --gpus all \
      --ipc=host \
      --restart unless-stopped \
      --network "$NETWORK" \
      -p "127.0.0.1:${EMBED_PORT}:8000" \
      -v "$HF_VOLUME":/root/.cache/huggingface \
      -e VLLM_API_KEY \
      -e HF_TOKEN \
      "$IMAGE" \
      --model "$EMBED_MODEL" \
      --runner pooling \
      --max-model-len 8192 \
      --gpu-memory-utilization "$EMBED_GPU" \
      >/dev/null
  fi
  wait_ready
}

case "${1:-up}" in
  up)
    check_docker
    check_gpu
    up
    ;;
  down)
    check_docker
    $DOCKER rm -f "$EMBED_NAME" >/dev/null 2>&1 && echo "stopped $EMBED_NAME" || echo "$EMBED_NAME was not running"
    ;;
  logs)
    check_docker
    exec $DOCKER logs -f --tail 100 "$EMBED_NAME"
    ;;
  status)
    check_docker
    $DOCKER ps -a --filter "name=^$EMBED_NAME$" --format '{{.Names}}\t{{.Status}}'
    if health "$EMBED_PORT"; then echo "  health: ok"; else echo "  health: not ready"; fi
    ;;
  *) die "usage: $0 [up|down|logs|status]" ;;
esac
