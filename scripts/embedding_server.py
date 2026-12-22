"""Serve Qwen3-Embedding-0.6B behind an OpenAI-compatible /v1/embeddings endpoint.

Meilisearch calls this endpoint to embed documents when indexing and queries when searching.
Usage: uv run --with sentence-transformers python scripts/embedding_server.py [--port 8011]
"""

import argparse
import os
import threading

import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

MODEL_NAME = os.environ.get("EMBEDDINGS_MODEL", "Qwen/Qwen3-Embedding-0.6B")
app = FastAPI(title="embedding server")
model: SentenceTransformer | None = None
BATCH_SIZE = int(os.environ.get("EMBEDDINGS_BATCH_SIZE", "32"))
LOCK = threading.Lock()  # one batch on the GPU at a time: the card is shared with other models


class EmbeddingRequest(BaseModel):
    input: str | list[str]
    model: str | None = None


@app.get("/health")
def health() -> dict:
    return {"model": MODEL_NAME, "device": str(model.device), "dimensions": model.get_embedding_dimension()}


@app.post("/v1/embeddings")
def embeddings(body: EmbeddingRequest) -> dict:
    texts = [body.input] if isinstance(body.input, str) else body.input
    with LOCK, torch.inference_mode():
        vectors = model.encode(texts, batch_size=BATCH_SIZE, normalize_embeddings=True, convert_to_numpy=True)
    return {
        "object": "list",
        "model": MODEL_NAME,
        "data": [{"object": "embedding", "index": i, "embedding": v.tolist()} for i, v in enumerate(vectors)],
    }


def main() -> None:
    global model
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(MODEL_NAME, device=device,
                                model_kwargs={"torch_dtype": torch.float16 if device == "cuda" else torch.float32})
    model.max_seq_length = args.max_tokens
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
