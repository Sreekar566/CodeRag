"""
Unit and integration tests for collection endpoints (src/api/routes/collections.py).
Covers ChromaVectorStore sample retrieval, truncation/limit enforcement, exact vs.
sanitized name resolution, and graceful error handling paths.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.dependencies import get_storage
from src.api.routes.collections import _get_sample_chunks
from src.storage.chroma_store import ChromaVectorStore
from src.storage.memory_store import InMemoryVectorStore


def _make_client(storage) -> TestClient:
    """Create a FastAPI TestClient wired to the given VectorStore backend."""
    app = create_app()
    app.dependency_overrides[get_storage] = lambda: storage
    return TestClient(app)


@pytest.fixture
def chroma_store(tmp_path):
    """Isolated persistent ChromaVectorStore stored under a temporary directory."""
    return ChromaVectorStore(
        persist_directory=str(tmp_path / "chroma_collections"),
        default_collection="default_col",
    )


def _sample_chunks(count: int, text_len: int = 40) -> list[dict]:
    """Generate deterministic code chunks with precomputed embeddings."""
    return [
        {
            "id": f"app/mod_{i}.py:{i}-{i + 5}",
            "path": f"app/mod_{i}.py",
            "start_line": i,
            "end_line": i + 5,
            "text": ("x" * text_len) if text_len else "",
            "language": "python",
            "embedding": [float(i + 1), 0.1, 0.2],
        }
        for i in range(count)
    ]


# ============================================================================
# ChromaVectorStore Integration Tests
# ============================================================================


def test_chroma_collections_list_detail_and_delete(chroma_store):
    """Verify list, detail (with sample chunks, limit=5, 200-char truncation), and delete on Chroma."""
    col_name = "acme_widget"
    chroma_store.add_chunks(_sample_chunks(7, text_len=260), collection_name=col_name)

    client = _make_client(chroma_store)
    try:
        # List collections reports accurate chunk count
        list_res = client.get("/collections")
        assert list_res.status_code == 200
        list_data = list_res.json()
        assert list_data["total"] == 1
        assert list_data["collections"] == [{"name": col_name, "chunk_count": 7}]

        # Detail endpoint returns at most 5 sample chunks truncated to 200 chars
        detail_res = client.get(f"/collections/{col_name}")
        assert detail_res.status_code == 200
        detail = detail_res.json()
        assert detail["name"] == col_name
        assert detail["chunk_count"] == 7
        assert len(detail["sample_chunks"]) == 5

        sample = detail["sample_chunks"][0]
        assert len(sample["text"]) == 200
        assert sample["path"].startswith("app/mod_")
        assert sample["language"] == "python"
        assert isinstance(sample["start_line"], int)
        assert isinstance(sample["end_line"], int)
        assert sample["metadata"]["path"] == sample["path"]

        # Lookup by owner/repo resolves to the sanitized collection name
        slash_res = client.get("/collections/acme/widget")
        assert slash_res.status_code == 200
        assert slash_res.json()["name"] == col_name

        # Delete removes the collection cleanly
        del_res = client.delete("/collections/acme/widget")
        assert del_res.status_code == 200
        assert del_res.json() == {
            "success": True,
            "message": f"Collection '{col_name}' deleted.",
            "target": col_name,
        }
        assert client.get(f"/collections/{col_name}").status_code == 404
    finally:
        client.app.dependency_overrides.clear()


def test_chroma_sample_chunks_empty_and_missing_fields(chroma_store):
    """Verify _get_sample_chunks handles empty collections and null documents/metadatas."""
    chroma_store.get_or_create_collection("empty_col")
    assert _get_sample_chunks(chroma_store, "empty_col") == []

    fake_col = MagicMock()
    fake_col.get.return_value = {
        "ids": ["c1", "c2"],
        "documents": None,
        "metadatas": None,
    }
    with patch.object(chroma_store, "get_or_create_collection", return_value=fake_col):
        samples = _get_sample_chunks(chroma_store, "sparse_col", limit=5)

    assert len(samples) == 2
    assert samples[0] == {
        "id": "c1",
        "text": "",
        "path": None,
        "start_line": None,
        "end_line": None,
        "language": None,
        "metadata": {},
    }


def test_chroma_sample_chunks_handles_none_metadata_element(chroma_store):
    """Verify _get_sample_chunks handles None entries inside metadatas/documents lists."""
    fake_col = MagicMock()
    fake_col.get.return_value = {
        "ids": ["c1"],
        "documents": [None],
        "metadatas": [None],
    }
    with patch.object(chroma_store, "get_or_create_collection", return_value=fake_col):
        samples = _get_sample_chunks(chroma_store, "null_meta_col", limit=5)

    assert len(samples) == 1
    assert samples[0]["id"] == "c1"
    assert samples[0]["text"] == ""
    assert samples[0]["metadata"] == {}


def test_chroma_sample_chunks_exception_returns_empty(chroma_store, caplog):
    """Verify _get_sample_chunks logs a warning and returns [] if Chroma raises."""
    with patch.object(
        chroma_store,
        "get_or_create_collection",
        side_effect=RuntimeError("chroma read failure"),
    ):
        with caplog.at_level("WARNING"):
            samples = _get_sample_chunks(chroma_store, "broken_col")

    assert samples == []
    assert "Could not retrieve sample chunks for broken_col" in caplog.text


# ============================================================================
# Error Handling & Edge Cases
# ============================================================================


def test_list_collections_count_error_falls_back_to_zero():
    """Verify list_collections returns chunk_count=0 for a collection whose count() fails."""
    storage = InMemoryVectorStore()
    storage.add_chunks(_sample_chunks(2), collection_name="healthy_col")
    storage.add_chunks(_sample_chunks(3), collection_name="flaky_col")

    orig_count = storage.count

    def _flaky_count(collection_name=None):
        if collection_name == "flaky_col":
            raise RuntimeError("count failed")
        return orig_count(collection_name)

    client = _make_client(storage)
    try:
        with patch.object(storage, "count", side_effect=_flaky_count):
            res = client.get("/collections")

        assert res.status_code == 200
        data = res.json()
        assert data["total"] == 2
        by_name = {c["name"]: c["chunk_count"] for c in data["collections"]}
        assert by_name["healthy_col"] == 2
        assert by_name["flaky_col"] == 0
    finally:
        client.app.dependency_overrides.clear()


def test_delete_collection_storage_error_returns_500():
    """Verify delete_collection returns HTTP 500 when storage.clear() raises."""
    storage = InMemoryVectorStore()
    storage.add_chunks(_sample_chunks(1), collection_name="locked_col")

    client = _make_client(storage)
    try:
        with patch.object(storage, "clear", side_effect=RuntimeError("disk locked")):
            res = client.delete("/collections/locked_col")

        assert res.status_code == 500
        assert "Failed to clear collection 'locked_col'" in res.json()["detail"]
        assert "disk locked" in res.json()["detail"]
    finally:
        client.app.dependency_overrides.clear()


def test_in_memory_sample_chunks_respects_limit_and_truncation():
    """Verify InMemoryVectorStore sample retrieval enforces limit and 200-char text cap."""
    storage = InMemoryVectorStore()
    storage.add_chunks(_sample_chunks(6, text_len=250), collection_name="mem_col")

    samples = _get_sample_chunks(storage, "mem_col", limit=3)
    assert len(samples) == 3
    assert all(len(s["text"]) == 200 for s in samples)
