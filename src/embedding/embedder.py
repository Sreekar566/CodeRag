# Code-specialized embedding model (not a general-purpose text model) —
# see project_log.md for the reasoning: retrieval quality for code questions
# should benefit from a model actually trained on code.
# Originally jinaai/jina-embeddings-v2-base-code, but its trust_remote_code
# custom loading path deadlocked on this machine with no diagnosable error
# (see project_log.md) — switched to a standard-architecture code model
# that sentence-transformers loads natively, no custom remote code needed.
from __future__ import annotations

import threading
from typing import Any, Protocol
from sentence_transformers import SentenceTransformer
from src.config import get_settings
from src.ingestion.chunker import detect_language

DEFAULT_EMBEDDING_MODEL = "flax-sentence-embeddings/st-codesearch-distilroberta-base"


class EmbeddingModel(Protocol):
    """Protocol for embedding backends supporting batched or single-text encoding."""

    def encode(self, sentences: Any, *args: Any, **kwargs: Any) -> Any:
        ...


def get_embedding_model_name() -> str:
    """Resolve configured embedding model identifier from platform Settings."""
    try:
        return get_settings().embedding_model
    except Exception:
        return DEFAULT_EMBEDDING_MODEL


_model: SentenceTransformer | None = None
_loaded_model_name: str | None = None
_model_lock = threading.Lock()


def _to_float_list(embedding: Any) -> list[float]:
    """Convert a numpy array or sequence embedding into a JSON-serializable list."""
    return embedding.tolist() if hasattr(embedding, "tolist") else list(embedding)


def get_model(model_name: str | None = None) -> SentenceTransformer:
    """
    Lazily load the SentenceTransformer model to avoid expensive downloads/loads
    at module import time. Caches the loaded model instance in a thread-safe manner.
    """
    global _model, _loaded_model_name
    if model_name is not None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("Embedding model name must be a non-empty string.")
        target_name = model_name.strip()
    else:
        target_name = get_embedding_model_name()

    with _model_lock:
        if _model is None or _loaded_model_name != target_name:
            _model = SentenceTransformer(target_name)
            _loaded_model_name = target_name
        return _model


def embed_chunks(
    chunks: list[dict[str, Any]],
    model: EmbeddingModel | None = None,
) -> list[dict[str, Any]]:
    """
    Takes the chunk dicts produced by chunk_text() and adds an "embedding"
    vector to each one, in place. Also ensures each chunk has "language" metadata.

    This is the swappable interface: any other embedding backend (a hosted
    API, a different local model) should implement the same signature —
    take chunks in, return the same chunks with "embedding" added.
    """
    if not chunks:
        return chunks

    texts: list[str] = []
    for i, chunk in enumerate(chunks):
        text = chunk.get("text")
        if not isinstance(text, str):
            raise ValueError(f"Chunk at index {i} must contain a string 'text' field.")
        texts.append(text)

    # Ensure language metadata is attached to every chunk after validation succeeds
    for c in chunks:
        if "language" not in c and isinstance(c.get("path"), str):
            c["language"] = detect_language(c["path"])

    # step 1: run the validated batch through the model in one call for throughput.
    active_model: EmbeddingModel = model if model is not None else get_model()
    embeddings = active_model.encode(texts)
    embedding_list = list(embeddings)
    if len(embedding_list) != len(chunks):
        raise ValueError(
            f"Embedding count mismatch: expected {len(chunks)}, got {len(embedding_list)}."
        )

    # step 2: attach each embedding back onto its corresponding chunk dict.
    # careful: model.encode() returns numpy arrays, not plain Python lists —
    # numpy arrays aren't JSON-serializable, which will matter once these
    # chunks get written to a vector database. Convert with .tolist().
    for chunk, embedding in zip(chunks, embedding_list):
        chunk["embedding"] = _to_float_list(embedding)

    return chunks


def embed_query(query: str, model: EmbeddingModel | None = None) -> list[float]:
    """
    Generate an embedding vector for a single query string.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query string cannot be empty.")
    active_model: EmbeddingModel = model if model is not None else get_model()
    embedding = active_model.encode(query.strip())
    return _to_float_list(embedding)


def embed_texts(texts: list[str], model: EmbeddingModel | None = None) -> list[list[float]]:
    """
    Generate embedding vectors for a batch of text strings.
    """
    if not texts:
        return []
    for i, text in enumerate(texts):
        if not isinstance(text, str):
            raise ValueError(f"Text at index {i} must be a string.")
    active_model: EmbeddingModel = model if model is not None else get_model()
    embeddings = list(active_model.encode(texts))
    if len(embeddings) != len(texts):
        raise ValueError(
            f"Embedding count mismatch: expected {len(texts)}, got {len(embeddings)}."
        )
    return [_to_float_list(emb) for emb in embeddings]


def __getattr__(name: str) -> Any:
    """Support accessing embedder attributes lazily without breaking backwards compatibility."""
    if name == "model":
        return get_model()
    if name == "MODEL_NAME":
        return get_embedding_model_name()
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
