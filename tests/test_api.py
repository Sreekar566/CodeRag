"""
Comprehensive unit tests for FastAPI backend API endpoints.
Tests run fully offline using InMemoryVectorStore, FakeLLMProvider, and mocked GitHub API.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch
import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.dependencies import get_registry, get_storage, get_llm
from src.storage.memory_store import InMemoryVectorStore
from src.registry.registry import RepoRegistry
from src.llm.fake import FakeLLMProvider


@pytest.fixture
def mock_embedder():
    """Mock the embedding functions to return deterministic unit vectors offline."""
    dummy_vec = [0.1] * 768
    with patch("src.embedding.embedder.embed_chunks") as mock_chunks, \
         patch("src.embedding.embedder.embed_query") as mock_query, \
         patch("src.embedding.embedder.embed_texts") as mock_texts, \
         patch("src.registry.incremental.embed_chunks") as mock_incr_chunks, \
         patch("src.storage.indexer.embed_chunks") as mock_idx_chunks:

        def _fake_embed_chunks(chunks, *args, **kwargs):
            return [{**c, "embedding": list(dummy_vec)} for c in chunks]

        mock_chunks.side_effect = _fake_embed_chunks
        mock_incr_chunks.side_effect = _fake_embed_chunks
        mock_idx_chunks.side_effect = _fake_embed_chunks
        mock_query.return_value = list(dummy_vec)
        mock_texts.return_value = [list(dummy_vec)]
        yield mock_chunks, mock_query, mock_texts


@pytest.fixture
def api_client(tmp_path, mock_embedder):
    """
    Constructs a TestClient with isolated in-memory dependencies and temporary storage.
    """
    registry_file = str(tmp_path / "test_api_registry.json")
    registry = RepoRegistry(storage_path=registry_file)
    storage = InMemoryVectorStore(
        default_collection="test_default",
        embed_fn=lambda q: [0.1] * 768,
    )
    fake_llm = FakeLLMProvider(
        canned_response="Authentication is handled by login() in app/auth.py:10-25."
    )

    app = create_app()
    app.dependency_overrides[get_registry] = lambda: registry
    app.dependency_overrides[get_storage] = lambda: storage
    app.dependency_overrides[get_llm] = lambda: fake_llm

    client = TestClient(app)
    client.app_registry = registry
    client.app_storage = storage
    client.app_llm = fake_llm

    yield client

    app.dependency_overrides.clear()


@pytest.fixture
def mock_github():
    """Mock GitHub client functions for indexing."""
    with patch("src.registry.incremental.get_latest_commit_sha") as mock_sha, \
         patch("src.registry.incremental.get_repo_tree") as mock_tree, \
         patch("src.registry.incremental.filter_files") as mock_filter, \
         patch("src.registry.incremental.get_file_content") as mock_content, \
         patch("src.ingestion.github_client.get_default_branch") as mock_branch, \
         patch("src.api.routes.repos.get_latest_commit_sha") as mock_route_sha, \
         patch("src.api.routes.repos.get_repo_tree") as mock_route_tree, \
         patch("src.api.routes.repos.filter_files") as mock_route_filter:

        mock_sha.return_value = "commit_sha_123"
        mock_route_sha.return_value = "commit_sha_123"
        mock_branch.return_value = "main"

        sample_tree = [
            {"path": "app/auth.py", "type": "blob", "sha": "sha_auth_1"},
            {"path": "app/routes.py", "type": "blob", "sha": "sha_routes_1"},
        ]
        mock_tree.return_value = sample_tree
        mock_filter.return_value = sample_tree
        mock_route_tree.return_value = sample_tree
        mock_route_filter.return_value = sample_tree

        def _get_content(owner, repo, path, token=None, ref=None):
            if path == "app/auth.py":
                return (
                    "# Auth module\n"
                    "def login(username, password):\n"
                    "    \"\"\"Authenticate user.\"\"\"\n"
                    "    if username == 'admin':\n"
                    "        return True\n"
                    "    return False\n"
                )
            return "def index():\n    return 'Hello World'\n"

        mock_content.side_effect = _get_content

        yield {
            "sha": mock_sha,
            "tree": mock_tree,
            "filter": mock_filter,
            "content": mock_content,
        }


# ============================================================================
# Root and Health Tests
# ============================================================================

def test_api_root(api_client):
    response = api_client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "documentation" in data
    assert "/health" in data["endpoints"].values()


def test_api_health(api_client):
    response = api_client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["version"] == "0.1.0"
    assert data["vector_store_type"] == "InMemoryVectorStore"
    assert data["llm_provider"] == "FakeLLMProvider"
    assert data["indexed_repos_count"] == 0
    assert data["collections_count"] == 0


# ============================================================================
# Repository CRUD Tests
# ============================================================================

def test_repos_list_empty(api_client):
    response = api_client.get("/repos")
    assert response.status_code == 200
    data = response.json()
    assert data["repos"] == []
    assert data["total"] == 0


def test_get_repo_not_found(api_client):
    response = api_client.get("/repos/octocat/hello-world")
    assert response.status_code == 404
    assert "not registered" in response.json()["detail"].lower()


def test_delete_repo_not_found(api_client):
    response = api_client.delete("/repos/octocat/hello-world")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


# ============================================================================
# Indexing Endpoint Tests
# ============================================================================

def test_index_repo_sync(api_client, mock_github):
    payload = {
        "owner": "testorg",
        "repo": "testrepo",
        "branch": "main",
    }
    response = api_client.post("/index", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert data["owner"] == "testorg"
    assert data["repo"] == "testrepo"
    assert data["status"] == "created"
    assert data["files_processed"] == 2
    assert data["chunks_stored"] > 0
    assert data["commit_sha"] == "commit_sha_123"
    assert data["background_task"] is False

    # Verify repository was registered
    repo_res = api_client.get("/repos/testorg/testrepo")
    assert repo_res.status_code == 200
    repo_data = repo_res.json()
    assert repo_data["owner"] == "testorg"
    assert repo_data["file_count"] == 2
    assert repo_data["chunk_count"] > 0
    assert repo_data["status"] == "ready"

    # Verify list repos
    list_res = api_client.get("/repos")
    assert list_res.status_code == 200
    assert list_res.json()["total"] == 1

    # Verify collection exists in storage
    cols_res = api_client.get("/collections")
    assert cols_res.status_code == 200
    assert cols_res.json()["total"] >= 1


def test_index_repo_unchanged(api_client, mock_github):
    # Index once
    api_client.post("/index", json={"owner": "testorg", "repo": "testrepo"})

    # Index second time with unchanged commit SHA
    response = api_client.post("/index", json={"owner": "testorg", "repo": "testrepo"})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "unchanged"
    assert data["files_processed"] == 0
    assert data["chunks_stored"] == 0


def test_index_repo_force(api_client, mock_github):
    # Index once
    api_client.post("/index", json={"owner": "testorg", "repo": "testrepo"})

    # Index again with force=True
    response = api_client.post(
        "/index",
        json={"owner": "testorg", "repo": "testrepo", "force": True},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ("created", "updated")
    assert data["files_processed"] == 2


def test_index_repo_validation_error(api_client):
    # Empty owner
    response = api_client.post("/index", json={"owner": "", "repo": "valid"})
    assert response.status_code == 422

    # Whitespace-only owner
    response = api_client.post("/index", json={"owner": "   ", "repo": "valid"})
    assert response.status_code == 422
    assert "cannot be empty or whitespace" in str(response.json())

    # Missing repo
    response = api_client.post("/index", json={"owner": "valid"})
    assert response.status_code == 422

    # Whitespace-only repo
    response = api_client.post("/index", json={"owner": "valid", "repo": "   "})
    assert response.status_code == 422
    assert "cannot be empty or whitespace" in str(response.json())

    # Owner containing slashes
    response = api_client.post("/index", json={"owner": "owner/repo", "repo": "valid"})
    assert response.status_code == 422
    assert "must not contain slashes" in str(response.json())

    # Repo containing slashes
    response = api_client.post("/index", json={"owner": "owner", "repo": "repo/sub"})
    assert response.status_code == 422
    assert "must not contain slashes" in str(response.json())

    # Owner containing invalid special characters
    response = api_client.post("/index", json={"owner": "bad name!", "repo": "valid"})
    assert response.status_code == 422

    # Invalid custom collection name
    response = api_client.post("/index", json={"owner": "valid", "repo": "valid", "collection_name": "invalid col!"})
    assert response.status_code == 422


def test_index_repo_conflict(api_client):
    # Simulate an active indexing lock
    locked = api_client.app_registry.acquire_repo_lock("testorg", "lockedrepo", blocking=False)
    assert locked is True

    try:
        response = api_client.post(
            "/index",
            json={"owner": "testorg", "repo": "lockedrepo"},
        )
        assert response.status_code == 409
        assert "currently being indexed" in response.json()["detail"]
    finally:
        api_client.app_registry.release_repo_lock("testorg", "lockedrepo")


def test_index_repo_not_found_on_github(api_client):
    with patch("src.registry.incremental.get_repo_tree", side_effect=Exception("404 Client Error: Not Found")):
        response = api_client.post(
            "/index",
            json={"owner": "nonexistent", "repo": "ghostrepo"},
        )
        assert response.status_code == 404
        assert "not found on github" in response.json()["detail"].lower()


def test_index_repo_background(api_client, mock_github):
    payload = {
        "owner": "testorg",
        "repo": "bgrepo",
        "background": True,
    }
    response = api_client.post("/index", json=payload)
    assert response.status_code == 202
    data = response.json()
    assert data["background_task"] is True
    assert data["status"] == "indexing"
    assert "initiated in the background" in data["message"]


def test_index_repo_background_holds_lock_until_completion(api_client):
    """
    Regression test: background POST /index must keep the repo lock held between
    returning 202 and the background task finishing (including on failure) so
    concurrent requests receive 409 Conflict instead of queuing duplicate jobs.
    """
    from fastapi import BackgroundTasks, Response
    from src.api.models import IndexRequest
    from src.api.routes.index import index_repository
    from src.registry.incremental import IncrementalIndexer

    registry = api_client.app_registry
    indexer = IncrementalIndexer(vector_store=api_client.app_storage, registry=registry)
    bg_tasks = BackgroundTasks()
    req = IndexRequest(owner="testorg", repo="bglockrepo", background=True)
    resp = Response()

    result = index_repository(
        request=req,
        response=resp,
        background_tasks=bg_tasks,
        indexer=indexer,
        registry=registry,
    )
    assert resp.status_code == 202
    assert result.status == "indexing"

    # Before the background task runs, the lock must still be held -> 409 Conflict
    conflict_res = api_client.post(
        "/index",
        json={"owner": "testorg", "repo": "bglockrepo", "background": True},
    )
    assert conflict_res.status_code == 409

    # Executing the queued background task releases the lock even if indexing raises
    with patch.object(indexer, "index_repository", side_effect=RuntimeError("boom")) as mock_idx:
        for task in bg_tasks.tasks:
            task.func(*task.args, **task.kwargs)
        mock_idx.assert_called_once()
        assert mock_idx.call_args.kwargs.get("lock_already_held") is True

    # After background task completes, the lock must be released
    assert registry.acquire_repo_lock("testorg", "bglockrepo", blocking=False) is True
    registry.release_repo_lock("testorg", "bglockrepo")


def test_index_repo_background_releases_lock_if_scheduling_fails(api_client):
    """Lock must not leak if scheduling a background task raises before execution."""
    from fastapi import BackgroundTasks, Response
    from src.api.models import IndexRequest
    from src.api.routes.index import index_repository
    from src.registry.incremental import IncrementalIndexer

    registry = api_client.app_registry
    indexer = IncrementalIndexer(vector_store=api_client.app_storage, registry=registry)
    bg_tasks = BackgroundTasks()
    req = IndexRequest(owner="testorg", repo="schedfail", background=True)

    with patch.object(bg_tasks, "add_task", side_effect=RuntimeError("queue full")):
        with pytest.raises(RuntimeError, match="queue full"):
            index_repository(
                request=req,
                response=Response(),
                background_tasks=bg_tasks,
                indexer=indexer,
                registry=registry,
            )

    assert registry.acquire_repo_lock("testorg", "schedfail", blocking=False) is True
    registry.release_repo_lock("testorg", "schedfail")


def test_index_repo_sync_holds_lock_during_execution(api_client, mock_github):
    """Concurrent POST /index during sync indexing must get 409 instead of blocking."""
    import threading
    from src.api.dependencies import get_indexer
    from src.registry.incremental import IncrementalIndexer

    entered = threading.Event()
    proceed = threading.Event()
    real_indexer = IncrementalIndexer(
        vector_store=api_client.app_storage,
        registry=api_client.app_registry,
    )
    original_index = real_indexer.index_repository

    def _blocking_index(*args, **kwargs):
        assert kwargs.get("lock_already_held") is True
        entered.set()
        assert proceed.wait(timeout=5)
        return original_index(*args, **kwargs)

    api_client.app.dependency_overrides[get_indexer] = lambda: real_indexer
    first_response: dict[str, object] = {}

    try:
        with patch.object(real_indexer, "index_repository", side_effect=_blocking_index):
            t = threading.Thread(
                target=lambda: first_response.update(
                    status=api_client.post(
                        "/index",
                        json={"owner": "testorg", "repo": "synclock"},
                    ).status_code
                )
            )
            t.start()
            assert entered.wait(timeout=5)

            # Second request while first holds the lock must fail fast with 409
            conflict = api_client.post(
                "/index",
                json={"owner": "testorg", "repo": "synclock"},
            )
            assert conflict.status_code == 409

            proceed.set()
            t.join(timeout=5)
            assert first_response.get("status") == 200
    finally:
        api_client.app.dependency_overrides.pop(get_indexer, None)

    assert api_client.app_registry.acquire_repo_lock("testorg", "synclock", blocking=False) is True
    api_client.app_registry.release_repo_lock("testorg", "synclock")


# ============================================================================
# Query Endpoint Tests
# ============================================================================

def test_query_codebase(api_client, mock_github):
    # Index repo first
    api_client.post("/index", json={"owner": "testorg", "repo": "testrepo"})

    query_payload = {
        "question": "How does login authentication work?",
        "repo": "testorg/testrepo",
        "top_k": 5,
        "rerank": True,
    }
    response = api_client.post("/query", json=query_payload)
    assert response.status_code == 200
    data = response.json()

    assert data["query"] == "How does login authentication work?"
    assert "login" in data["answer"].lower()
    assert "Citations:" in data["formatted_answer"]
    assert len(data["citations"]) >= 1
    assert data["citations"][0]["path"] == "app/auth.py"
    assert data["citations"][0]["start_line"] == 10
    assert len(data["sources"]) >= 1
    assert data["model"] == "fake-model"
    assert "context_tokens" in data["metadata"]


def test_query_multi_repo(api_client, mock_github):
    # Index two repositories
    api_client.post("/index", json={"owner": "org1", "repo": "repo1"})
    api_client.post("/index", json={"owner": "org2", "repo": "repo2"})

    query_payload = {
        "question": "Where is user authentication defined?",
        "repos": ["org1/repo1", "org2/repo2"],
        "top_k": 5,
    }
    response = api_client.post("/query", json=query_payload)
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] != ""
    assert len(data["sources"]) >= 1


def test_query_request_validation(api_client, mock_github):
    # Index repo first
    api_client.post("/index", json={"owner": "testorg", "repo": "testrepo"})

    # Leading/trailing whitespace in repo should be trimmed cleanly
    res1 = api_client.post(
        "/query",
        json={"question": "How does auth work?", "repo": "  testorg/testrepo  "},
    )
    assert res1.status_code == 200

    # Invalid repo format with too many slashes
    res2 = api_client.post(
        "/query",
        json={"question": "How does auth work?", "repo": "owner/repo/extra"},
    )
    assert res2.status_code == 422
    assert "Invalid repository specifier" in str(res2.json())

    # Repos list with empty strings and duplicate entries normalized
    res3 = api_client.post(
        "/query",
        json={
            "question": "Where is login?",
            "repos": ["  testorg/testrepo  ", "   ", "", "testorg/testrepo"],
        },
    )
    assert res3.status_code == 200

    # Collections list with whitespace and duplicate entries normalized
    res4 = api_client.post(
        "/query",
        json={
            "question": "Where is login?",
            "collections": ["testorg_testrepo", "   ", "", "testorg_testrepo"],
        },
    )
    assert res4.status_code == 200


def test_query_empty_question(api_client):
    response = api_client.post("/query", json={"question": "   "})
    assert response.status_code == 400
    assert "cannot be empty" in response.json()["detail"].lower()


def test_query_unindexed_repo(api_client):
    response = api_client.post(
        "/query",
        json={"question": "How does this work?", "repo": "unindexed/repo"},
    )
    assert response.status_code == 200
    data = response.json()
    assert "No relevant code context was found" in data["answer"]
    assert data["citations"] == []
    assert data["sources"] == []


# ============================================================================
# Collections & Changeset Endpoint Tests
# ============================================================================

def test_collections_crud(api_client, mock_github):
    # Index a repository to populate a collection
    api_client.post("/index", json={"owner": "testorg", "repo": "testrepo"})
    col_name = "testorg_testrepo"

    # List collections
    list_res = api_client.get("/collections")
    assert list_res.status_code == 200
    collections = list_res.json()["collections"]
    assert any(c["name"] == col_name for c in collections)

    # Get collection details
    detail_res = api_client.get(f"/collections/{col_name}")
    assert detail_res.status_code == 200
    detail_data = detail_res.json()
    assert detail_data["name"] == col_name
    assert detail_data["chunk_count"] > 0
    assert len(detail_data["sample_chunks"]) > 0

    # Get collection details using repository identifier with slash
    slash_res = api_client.get("/collections/testorg/testrepo")
    assert slash_res.status_code == 200
    assert slash_res.json()["name"] == col_name

    # Get nonexistent collection
    missing_res = api_client.get("/collections/nonexistent_col")
    assert missing_res.status_code == 404

    # Delete collection using repository identifier with slash
    del_res = api_client.delete("/collections/testorg/testrepo")
    assert del_res.status_code == 200
    assert del_res.json()["success"] is True

    # Delete nonexistent collection
    del_missing = api_client.delete("/collections/nonexistent_col")
    assert del_missing.status_code == 404


def test_preview_repo_changes(api_client, mock_github):
    # Index repo first
    api_client.post("/index", json={"owner": "testorg", "repo": "testrepo"})

    # Preview changes
    res = api_client.get("/repos/testorg/testrepo/changes")
    assert res.status_code == 200
    data = res.json()
    assert data["owner"] == "testorg"
    assert data["repo"] == "testrepo"
    assert data["has_changes"] is False
    assert len(data["unchanged_files"]) == 2

    # Preview changes with branch="auto"
    res_auto = api_client.get("/repos/testorg/testrepo/changes?branch=auto")
    assert res_auto.status_code == 200
    data_auto = res_auto.json()
    assert data_auto["branch"] == "main"
    assert data_auto["has_changes"] is False


def test_delete_repository(api_client, mock_github):
    # Index repo
    api_client.post("/index", json={"owner": "testorg", "repo": "testrepo"})
    assert api_client.app_registry.exists("testorg", "testrepo")

    # Delete repo
    del_res = api_client.delete("/repos/testorg/testrepo")
    assert del_res.status_code == 200
    assert del_res.json()["success"] is True
    assert "testorg/testrepo" in del_res.json()["message"]

    # Verify repo no longer exists
    assert not api_client.app_registry.exists("testorg", "testrepo")
    get_res = api_client.get("/repos/testorg/testrepo")
    assert get_res.status_code == 404


def test_cors_preflight(api_client):
    headers = {
        "Origin": "http://localhost:8501",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    }
    response = api_client.options("/query", headers=headers)
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:8501"
