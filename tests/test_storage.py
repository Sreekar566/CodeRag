from unittest.mock import MagicMock
import pytest

from src.storage.base import sanitize_collection_name, validate_top_k
from src.storage.chroma_store import ChromaVectorStore, get_vector_store
from src.storage.memory_store import InMemoryVectorStore


def test_sanitize_collection_name():
    assert sanitize_collection_name("miguelgrinberg/microblog") == "miguelgrinberg_microblog"
    assert sanitize_collection_name("valid_name-123") == "valid_name-123"
    assert sanitize_collection_name("a/b") == "a_b"
    assert sanitize_collection_name("---") == "col"
    assert sanitize_collection_name("...test...") == "test"
    # Over 63 chars
    long_name = "a" * 100
    sanitized = sanitize_collection_name(long_name)
    assert len(sanitized) <= 63
    assert sanitized == "a" * 63
    # Name where 63-char truncation followed by stripping leaves < 3 chars
    edge_long = "ab" + "_" * 65 + "c"
    edge_sanitized = sanitize_collection_name(edge_long)
    assert 3 <= len(edge_sanitized) <= 63
    assert edge_sanitized.isalnum() or edge_sanitized.replace("_", "").isalnum()
    # Edge cases: None, empty string, whitespace-only
    assert sanitize_collection_name(None) == "codebase"
    assert sanitize_collection_name("") == "codebase"
    assert sanitize_collection_name("   ") == "codebase"


def test_chroma_store_basic_operations():
    # Use ephemeral in-memory chroma client (persist_directory=None)
    store = ChromaVectorStore(persist_directory=None, default_collection="test_basic")
    store.clear("test_basic")

    assert store.count("test_basic") == 0
    assert store.query("empty", collection_name="test_basic") == []

    # Add chunks with precomputed embeddings
    chunks = [
        {
            "id": "app/auth.py:1-20",
            "path": "app/auth.py",
            "start_line": 1,
            "end_line": 20,
            "text": "def login(): pass",
            "language": "python",
            "embedding": [1.0, 0.0, 0.0],
        },
        {
            "id": "app/models.py:1-30",
            "path": "app/models.py",
            "start_line": 1,
            "end_line": 30,
            "text": "class User(db.Model): pass",
            "language": "python",
            "embedding": [0.0, 1.0, 0.0],
        },
        {
            "id": "src/index.ts:1-15",
            "path": "src/index.ts",
            "start_line": 1,
            "end_line": 15,
            "text": "console.log('hello');",
            "language": "typescript",
            "embedding": [0.0, 0.0, 1.0],
        },
    ]

    added = store.add_chunks(chunks, collection_name="test_basic")
    assert added == 3
    assert store.count("test_basic") == 3

    # Test get by ID
    retrieved = store.get(["app/auth.py:1-20"], collection_name="test_basic")
    assert len(retrieved) == 1
    assert retrieved[0]["id"] == "app/auth.py:1-20"
    assert retrieved[0]["path"] == "app/auth.py"
    assert retrieved[0]["language"] == "python"
    assert retrieved[0]["text"] == "def login(): pass"

    # Test query by embedding closest to auth chunk
    results = store.query_by_embedding([0.9, 0.1, 0.0], top_k=2, collection_name="test_basic")
    assert len(results) == 2
    assert results[0]["id"] == "app/auth.py:1-20"
    assert results[0]["similarity"] > 0.9

    # Test query with custom embed_fn
    mock_embed = MagicMock(return_value=[0.0, 0.9, 0.1])
    store_with_embed = ChromaVectorStore(
        persist_directory=None,
        default_collection="test_basic",
        embed_fn=mock_embed,
        client=store._client,
    )
    query_results = store_with_embed.query("find user model", top_k=1, collection_name="test_basic")
    assert len(query_results) == 1
    assert query_results[0]["id"] == "app/models.py:1-30"

    # Test where filtering
    ts_results = store.query_by_embedding(
        [0.0, 0.0, 1.0],
        top_k=5,
        collection_name="test_basic",
        where={"language": "typescript"},
    )
    assert len(ts_results) == 1
    assert ts_results[0]["language"] == "typescript"

    # Test delete
    store.delete(ids=["src/index.ts:1-15"], collection_name="test_basic")
    assert store.count("test_basic") == 2

    # Test clear
    store.clear("test_basic")
    assert store.count("test_basic") == 0


def test_chroma_store_auto_id_and_auto_embedding():
    mock_embed = MagicMock(return_value=[0.5, 0.5])
    store = ChromaVectorStore(persist_directory=None, default_collection="test_auto", embed_fn=mock_embed)

    # Chunks without ID or embedding
    chunks = [
        {
            "path": "test/sample.py",
            "start_line": 5,
            "end_line": 15,
            "text": "x = 42",
            "language": "python",
        }
    ]

    added = store.add_chunks(chunks, collection_name="test_auto")
    assert added == 1
    mock_embed.assert_called_once_with("x = 42")

    items = store.get(["test/sample.py:5-15"], collection_name="test_auto")
    assert len(items) == 1
    assert items[0]["start_line"] == 5
    assert items[0]["end_line"] == 15


def test_in_memory_vector_store():
    store = InMemoryVectorStore(default_collection="test_mem")
    assert store.count("test_mem") == 0
    assert store.query("empty", collection_name="test_mem") == []

    chunks = [
        {
            "id": "c1",
            "path": "auth.py",
            "start_line": 1,
            "end_line": 10,
            "text": "login function",
            "language": "python",
            "embedding": [1.0, 0.0],
        },
        {
            "id": "c2",
            "path": "search.py",
            "start_line": 1,
            "end_line": 10,
            "text": "search function",
            "language": "python",
            "embedding": [0.0, 1.0],
        },
    ]
    added = store.add_chunks(chunks, collection_name="test_mem")
    assert added == 2
    assert store.count("test_mem") == 2

    # Query closest to c2
    results = store.query_by_embedding([0.1, 0.9], top_k=1, collection_name="test_mem")
    assert len(results) == 1
    assert results[0]["id"] == "c2"

    # Get
    item = store.get(["c1"], collection_name="test_mem")
    assert len(item) == 1
    assert item[0]["id"] == "c1"

    # Delete
    store.delete(ids=["c1"], collection_name="test_mem")
    assert store.count("test_mem") == 1

    # Clear
    store.clear("test_mem")
    assert store.count("test_mem") == 0


def test_factory_get_vector_store():
    store = get_vector_store(persist_directory=None, default_collection="factory_test")
    assert isinstance(store, ChromaVectorStore)
    assert store.default_collection == "factory_test"


@pytest.mark.parametrize("bad_top_k", [0, -1, -100, True, False, 1.5, "5"])
def test_validate_top_k_rejects_invalid_values(bad_top_k):
    with pytest.raises(ValueError, match="top_k must be a positive integer"):
        validate_top_k(bad_top_k)


@pytest.mark.parametrize("bad_batch_size", [0, -5, True, False, 2.5, "10"])
def test_chroma_store_rejects_invalid_batch_size(bad_batch_size):
    with pytest.raises(ValueError, match="batch_size must be >= 1"):
        ChromaVectorStore(persist_directory=None, batch_size=bad_batch_size)


def test_chroma_store_query_input_validation():
    mock_embed = MagicMock(return_value=[1.0, 0.0])
    store = ChromaVectorStore(
        persist_directory=None,
        default_collection="test_validation",
        embed_fn=mock_embed,
    )
    store.add_chunks(
        [
            {
                "id": "c1",
                "path": "a.py",
                "start_line": 1,
                "end_line": 2,
                "text": "def a(): pass",
                "embedding": [1.0, 0.0],
            }
        ],
        collection_name="test_validation",
    )

    # Whitespace-only query returns empty without calling embedder
    assert store.query("   \t\n  ", collection_name="test_validation") == []
    mock_embed.assert_not_called()

    # Empty embedding vector returns empty safely
    assert store.query_by_embedding([], top_k=3, collection_name="test_validation") == []

    # Invalid top_k raises ValueError before calling embedder or ChromaDB
    for bad_k in (0, -1, True):
        with pytest.raises(ValueError, match="top_k must be a positive integer"):
            store.query("valid", top_k=bad_k, collection_name="test_validation")
        with pytest.raises(ValueError, match="top_k must be a positive integer"):
            store.query_by_embedding([1.0, 0.0], top_k=bad_k, collection_name="test_validation")
    mock_embed.assert_not_called()


def test_in_memory_store_query_input_validation():
    mock_embed = MagicMock(return_value=[1.0, 0.0])
    store = InMemoryVectorStore(default_collection="test_mem_validation", embed_fn=mock_embed)
    store.add_chunks(
        [
            {"id": "c1", "path": "a.py", "text": "alpha", "embedding": [1.0, 0.0]},
            {"id": "c2", "path": "b.py", "text": "beta", "embedding": [0.0, 1.0]},
        ],
        collection_name="test_mem_validation",
    )

    # Whitespace-only query returns empty without calling embedder
    assert store.query("   ", collection_name="test_mem_validation") == []
    mock_embed.assert_not_called()

    # Empty embedding vector returns empty safely
    assert store.query_by_embedding([], top_k=2, collection_name="test_mem_validation") == []

    # Negative/zero/bool top_k raises ValueError (prevents candidates[:-1] slice bug)
    for bad_k in (0, -1, False):
        with pytest.raises(ValueError, match="top_k must be a positive integer"):
            store.query("alpha", top_k=bad_k, collection_name="test_mem_validation")
        with pytest.raises(ValueError, match="top_k must be a positive integer"):
            store.query_by_embedding([1.0, 0.0], top_k=bad_k, collection_name="test_mem_validation")
    mock_embed.assert_not_called()


def test_rag_engine_rejects_invalid_top_k():
    from src.llm.fake import FakeLLMProvider
    from src.rag.engine import RAGEngine

    mock_store = MagicMock()
    engine = RAGEngine(vector_store=mock_store, llm_provider=FakeLLMProvider())
    for bad_k in (0, -3, True):
        with pytest.raises(ValueError, match="top_k must be a positive integer"):
            engine.answer_question("Where is login?", top_k=bad_k)
    mock_store.query.assert_not_called()


def test_store_add_chunks_missing_text_with_embed_fn():
    mock_embed = MagicMock(return_value=[1.0, 0.0])

    mem = InMemoryVectorStore(default_collection="test_missing_text", embed_fn=mock_embed)
    assert mem.add_chunks([{"id": "m1", "path": "a.py"}], collection_name="test_missing_text") == 1
    mock_embed.assert_called_once_with("")

    mock_embed.reset_mock()
    chroma = ChromaVectorStore(
        persist_directory=None,
        default_collection="test_missing_text",
        embed_fn=mock_embed,
    )
    assert chroma.add_chunks([{"id": "c1", "path": "a.py"}], collection_name="test_missing_text") == 1
    mock_embed.assert_called_once_with("")
