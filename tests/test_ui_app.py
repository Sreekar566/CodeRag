"""
Comprehensive AppTest unit and integration tests for the Streamlit web application (src/ui/app.py).
Exercises sidebar health/config, chat Q&A, repository ingestion/actions, vector collections,
observability & audit dashboard, error handling, and end-to-end UI->FastAPI integration.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from src.api.app import create_app
from src.api.dependencies import get_llm, get_registry, get_storage
from src.llm.fake import FakeLLMProvider
from src.registry.models import RepositoryMetadata
from src.registry.registry import RepoRegistry
from src.storage.memory_store import InMemoryVectorStore
from src.ui.client import ApiClient, ApiClientError, ApiConnectionError

APP_FILE = str(Path(__file__).resolve().parent.parent / "src" / "ui" / "app.py")


@pytest.fixture(autouse=True)
def _isolate_ui_env(monkeypatch):
    """Ensure local .env credentials or URLs do not leak into offline UI tests."""
    monkeypatch.delenv("API_BASE_URL", raising=False)
    monkeypatch.setenv("GITHUB_TOKEN", "")


def _make_mock_client(
    *,
    healthy: bool = True,
    repos: list[dict[str, Any]] | None = None,
    collections: list[dict[str, Any]] | None = None,
) -> MagicMock:
    client = MagicMock(spec=ApiClient)
    client.base_url = "http://localhost:8000"

    if healthy:
        client.health.return_value = {
            "status": "ok",
            "indexed_repos_count": len(repos or []),
            "collections_count": len(collections or []),
            "vector_store_type": "InMemoryVectorStore",
            "llm_provider": "FakeLLMProvider",
        }
    else:
        client.health.side_effect = ApiConnectionError("Connection refused")

    client.list_repos.return_value = repos if repos is not None else []
    client.list_collections.return_value = collections if collections is not None else []
    client.get_collection.return_value = {
        "name": (collections[0]["name"] if collections else "org_repo"),
        "chunk_count": 3,
        "sample_chunks": [
            {
                "id": "app/auth.py:1-10",
                "path": "app/auth.py",
                "start_line": 1,
                "end_line": 10,
                "language": "python",
                "text": "def login():\n    return True",
                "metadata": {},
            }
        ],
    }
    client.get_metrics.return_value = {
        "total_queries": 2,
        "failed_queries": 0,
        "total_tokens": 250,
        "prompt_tokens": 150,
        "completion_tokens": 100,
        "total_cost_usd": 0.00025,
        "avg_total_latency_ms": 42.5,
        "p50_latency_ms": 40.0,
        "p95_latency_ms": 55.0,
        "p99_latency_ms": 55.0,
        "avg_stage_latencies_ms": {
            "retrieval": 10.0,
            "assembly_rerank": 5.0,
            "generation": 25.0,
            "citations": 2.5,
        },
    }
    client.get_recent_queries.return_value = [
        {
            "timestamp": "2026-11-16T12:00:00Z",
            "question": "How does auth work?",
            "model": "fake-model",
            "total_duration_ms": 42.5,
            "total_tokens": 250,
            "cost_usd": 0.00025,
            "citations_count": 1,
        }
    ]
    client.get_repo_audit.return_value = {
        "repo_id": "testorg/testrepo",
        "branch": "main",
        "commit_sha": "abc1234",
        "timestamp": "2026-11-16T12:00:00Z",
        "total_scanned": 5,
        "total_kept": 4,
        "total_filtered": 1,
        "reason_counts": {"binary_or_lockfile": 1},
        "kept_files": ["app/auth.py"],
        "filtered_files": [
            {
                "path": "package-lock.json",
                "reason": "binary_or_lockfile",
                "rule_match": "package-lock.json",
                "size_bytes": 1024,
            }
        ],
    }
    client.query.return_value = {
        "query": "How does auth work?",
        "answer": "Auth uses login() in app/auth.py:1-10.",
        "formatted_answer": "Auth uses login() in app/auth.py:1-10.\n\n**Citations:**\n- `app/auth.py:1-10`",
        "citations": [{"path": "app/auth.py", "start_line": 1, "end_line": 10}],
        "sources": [
            {
                "path": "app/auth.py",
                "start_line": 1,
                "end_line": 10,
                "language": "python",
                "similarity": 0.92,
                "text": "def login():\n    return True",
            }
        ],
        "metadata": {"context_tokens": 45, "total_duration_ms": 18.0},
    }
    return client


def _sample_repo() -> dict[str, Any]:
    return {
        "owner": "testorg",
        "repo": "testrepo",
        "branch": "main",
        "commit_sha": "abcdef1234567",
        "chunk_count": 12,
        "file_count": 4,
        "status": "ready",
        "indexed_at": "2026-11-16T12:00:00Z",
    }


def _find_button(at: AppTest, label_substring: str):
    for btn in at.button:
        if label_substring in btn.label:
            return btn
    raise AssertionError(f"Button containing {label_substring!r} not found in {[b.label for b in at.button]}")


def _find_text_input(at: AppTest, label_substring: str):
    for ti in at.text_input:
        if label_substring in ti.label:
            return ti
    raise AssertionError(f"TextInput containing {label_substring!r} not found in {[t.label for t in at.text_input]}")


# ============================================================================
# Offline & Empty States
# ============================================================================


def test_app_offline_state_and_guards(monkeypatch):
    """Verify sidebar offline banner and action guards across tabs when backend is unreachable."""
    monkeypatch.delenv("API_BASE_URL", raising=False)
    mock_client = _make_mock_client(healthy=False)

    with patch("src.ui.client.ApiClient", return_value=mock_client):
        at = AppTest.from_file(APP_FILE).run()
        assert not at.exception

        error_texts = [e.value for e in at.error]
        warning_texts = [w.value for w in at.warning]
        assert any("Backend Offline" in t for t in error_texts)
        assert any("Connect to the backend to view indexed repositories." in t for t in warning_texts)
        assert any("Connect to the backend to view vector store collections." in t for t in warning_texts)
        assert any("Connect to the FastAPI backend to view telemetry" in t for t in warning_texts)

        # Submitting chat prompt while offline shows error without calling client.query
        at.chat_input[0].set_value("Where is auth?").run()
        assert any("backend server is offline" in e.value for e in at.error)
        mock_client.query.assert_not_called()

        # Submitting index form while offline shows error without calling client.index_repo
        _find_button(at, "Start Ingestion").click().run()
        assert any("Backend server is not running." in e.value for e in at.error)
        mock_client.index_repo.assert_not_called()


def test_app_online_empty_state(monkeypatch):
    """Verify online UI renders cleanly with empty repos, collections, and about tab."""
    monkeypatch.delenv("API_BASE_URL", raising=False)
    mock_client = _make_mock_client(healthy=True, repos=[], collections=[])

    with patch("src.ui.client.ApiClient", return_value=mock_client):
        at = AppTest.from_file(APP_FILE).run()
        assert not at.exception
        assert any("Backend Connected" in s.value for s in at.success)

        info_texts = [i.value for i in at.info]
        assert any("No repositories indexed yet." in t for t in info_texts)
        assert any("No vector collections found in storage." in t for t in info_texts)
        assert any("No repositories indexed yet to inspect audit logs." in t for t in info_texts)

        # Architecture & About tab renders all 5 tabs
        tab_labels = [t.label for t in at.tabs]
        assert len(tab_labels) == 5
        assert any("Architecture & About" in lbl for lbl in tab_labels)


# ============================================================================
# Sidebar Connection Settings & GitHub Token
# ============================================================================


def test_app_sidebar_url_change_and_github_token(monkeypatch):
    """Verify updating API URL and GitHub token in sidebar updates session state and client."""
    monkeypatch.delenv("API_BASE_URL", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    created_urls: list[str] = []

    def _client_factory(base_url: str = "http://localhost:8000", **kwargs: Any) -> MagicMock:
        created_urls.append(base_url)
        c = _make_mock_client(healthy=True, repos=[_sample_repo()], collections=[{"name": "testorg_testrepo", "chunk_count": 12}])
        c.base_url = base_url.rstrip("/")
        return c

    with patch("src.ui.client.ApiClient", side_effect=_client_factory):
        at = AppTest.from_file(APP_FILE).run()
        assert not at.exception
        assert at.session_state["api_base_url"] == "http://localhost:8000"

        # Change API base URL in sidebar expander
        api_input = _find_text_input(at, "Backend API URL")
        api_input.input("http://custom-backend:9000").run()
        assert not at.exception
        assert at.session_state["api_base_url"] == "http://custom-backend:9000"
        assert "http://custom-backend:9000" in created_urls

        # Set GitHub token in sidebar
        token_input = _find_text_input(at, "GitHub Token")
        token_input.input("ghp_secret123").run()
        assert at.session_state["github_token"] == "ghp_secret123"


# ============================================================================
# Tab 1: Codebase Chat
# ============================================================================


def test_app_chat_submit_history_and_clear(monkeypatch):
    """Verify submitting a chat question, rendering history, and clearing conversation."""
    monkeypatch.delenv("API_BASE_URL", raising=False)
    mock_client = _make_mock_client(
        healthy=True,
        repos=[_sample_repo()],
        collections=[{"name": "testorg_testrepo", "chunk_count": 12}],
    )

    with patch("src.ui.client.ApiClient", return_value=mock_client):
        at = AppTest.from_file(APP_FILE).run()

        # Submit prompt via chat_input
        at.chat_input[0].set_value("How does login work?").run()
        assert not at.exception
        mock_client.query.assert_called_once_with(
            question="How does login work?",
            repo=None,
            repos=None,
            top_k=10,
            max_context_tokens=2048,
            rerank=True,
            merge_overlapping=True,
            temperature=0.2,
        )

        msgs = at.session_state["messages"]
        assert len(msgs) == 2
        assert msgs[0]["role"] == "user"
        assert msgs[1]["role"] == "assistant"
        assert len(msgs[1]["citations"]) == 1

        # Trigger another run so history loop re-renders stored assistant messages
        _find_button(at, "Refresh").click().run()
        assert not at.exception
        assert len(at.session_state["messages"]) == 2

        # Clear conversation history
        _find_button(at, "Clear Conversation History").click().run()
        assert not at.exception
        assert at.session_state["messages"] == []


def test_app_chat_suggested_prompts_scope_and_settings(monkeypatch):
    """Verify scope selection, retrieval sliders, and suggested prompt buttons."""
    monkeypatch.delenv("API_BASE_URL", raising=False)
    mock_client = _make_mock_client(
        healthy=True,
        repos=[_sample_repo()],
        collections=[{"name": "testorg_testrepo", "chunk_count": 12}],
    )

    with patch("src.ui.client.ApiClient", return_value=mock_client):
        at = AppTest.from_file(APP_FILE).run()

        # Select specific repo scope and adjust retrieval settings
        scope_sb = next(sb for sb in at.selectbox if "Target Codebase Scope" in sb.label)
        scope_sb.select("testorg/testrepo")
        top_k_slider = next(s for s in at.slider if "Candidate Chunks" in s.label)
        top_k_slider.set_value(5)
        rerank_cb = next(c for c in at.checkbox if "Multi-signal Re-ranking" in c.label)
        rerank_cb.uncheck()

        # Click suggested prompt 1
        _find_button(at, "How is authentication implemented?").click().run()
        assert not at.exception
        assert mock_client.query.call_args.kwargs["repo"] == "testorg/testrepo"
        assert mock_client.query.call_args.kwargs["top_k"] == 5
        assert mock_client.query.call_args.kwargs["rerank"] is False
        assert "authentication implemented" in mock_client.query.call_args.kwargs["question"]

        # Click suggested prompt 2 and 3
        _find_button(at, "What API routes or endpoints exist?").click().run()
        assert "API routes or endpoints" in mock_client.query.call_args.kwargs["question"]

        _find_button(at, "Explain the high-level architecture").click().run()
        assert "high-level architecture" in mock_client.query.call_args.kwargs["question"]


def test_app_chat_api_error_and_repo_fetch_warning(monkeypatch):
    """Verify ApiClientError during chat query and list_repos failure in chat tab."""
    monkeypatch.delenv("API_BASE_URL", raising=False)
    mock_client = _make_mock_client(healthy=True)
    mock_client.list_repos.side_effect = RuntimeError("Registry timeout")
    mock_client.query.side_effect = ApiClientError("LLM quota exceeded", status_code=429)

    with patch("src.ui.client.ApiClient", return_value=mock_client):
        at = AppTest.from_file(APP_FILE).run()
        assert any("Failed to fetch repositories" in w.value for w in at.warning)

        at.chat_input[0].set_value("Explain architecture").run()
        assert not at.exception
        assert any("Query Error:" in e.value and "LLM quota exceeded" in e.value for e in at.error)
        assert len(at.session_state["messages"]) == 2
        assert "LLM quota exceeded" in at.session_state["messages"][1]["content"]


# ============================================================================
# Tab 2: Repositories & Ingestion
# ============================================================================


def test_app_repo_ingestion_form_variants(monkeypatch):
    """Verify validation, sync, unchanged, background, and error paths of index_repo_form."""
    monkeypatch.delenv("API_BASE_URL", raising=False)
    mock_client = _make_mock_client(healthy=True, repos=[], collections=[])

    with patch("src.ui.client.ApiClient", return_value=mock_client):
        at = AppTest.from_file(APP_FILE).run()

        # 1. Empty owner triggers warning
        _find_text_input(at, "Repository Owner").input("   ")
        _find_button(at, "Start Ingestion").click().run()
        assert any("Please provide both repository owner and name." in w.value for w in at.warning)
        mock_client.index_repo.assert_not_called()

        # 2. Valid sync ingestion
        mock_client.index_repo.return_value = {
            "status": "created",
            "commit_sha": "deadbeef123",
            "chunks_stored": 25,
            "files_processed": 7,
        }
        _find_text_input(at, "Repository Owner").input("octocat")
        _find_text_input(at, "Repository Name").input("hello-world")
        _find_text_input(at, "Branch (optional)").input("main")
        _find_button(at, "Start Ingestion").click().run()
        assert not at.exception
        mock_client.index_repo.assert_called_with(
            owner="octocat",
            repo="hello-world",
            branch="main",
            token=None,
            force=False,
            background=False,
        )

        # 3. Unchanged status branch
        mock_client.index_repo.return_value = {
            "status": "unchanged",
            "commit_sha": "deadbeef123",
            "chunks_stored": 0,
            "files_processed": 0,
        }
        _find_button(at, "Start Ingestion").click().run()
        assert not at.exception

        # 4. Background indexing branch
        bg_cb = next(c for c in at.checkbox if "Run in background" in c.label)
        bg_cb.check()
        _find_button(at, "Start Ingestion").click().run()
        assert mock_client.index_repo.call_args.kwargs["background"] is True

        # 5. ApiClientError during ingestion
        mock_client.index_repo.side_effect = ApiClientError("Repo not found", status_code=404)
        _find_button(at, "Start Ingestion").click().run()
        assert any("Indexing failed:" in e.value for e in at.error)


def test_app_repo_item_actions_and_error_handling(monkeypatch):
    """Verify Check Git Changes, Sync/Re-index, Filter Audit, and Delete Repository buttons."""
    monkeypatch.delenv("API_BASE_URL", raising=False)
    mock_client = _make_mock_client(
        healthy=True,
        repos=[_sample_repo()],
        collections=[{"name": "testorg_testrepo", "chunk_count": 12}],
    )
    mock_client.get_repo_changes.return_value = {
        "owner": "testorg",
        "repo": "testrepo",
        "branch": "main",
        "has_changes": True,
        "added_files": ["new.py"],
        "modified_files": [],
        "deleted_files": [],
        "unchanged_files": ["app/auth.py"],
    }
    mock_client.index_repo.return_value = {"status": "updated", "chunks_stored": 3}

    with patch("src.ui.client.ApiClient", return_value=mock_client):
        at = AppTest.from_file(APP_FILE).run()

        # Check Git Changes (success + error)
        _find_button(at, "Check Git Changes").click().run()
        assert not at.exception
        mock_client.get_repo_changes.assert_called_once()

        mock_client.get_repo_changes.side_effect = ApiClientError("GitHub rate limited", status_code=403)
        _find_button(at, "Check Git Changes").click().run()
        assert any("Diff check failed: GitHub rate limited" in e.value for e in at.error)

        # Filter Audit (success + error)
        _find_button(at, "Filter Audit").click().run()
        assert not at.exception
        mock_client.get_repo_audit.assert_any_call("testorg", "testrepo")

        mock_client.get_repo_audit.side_effect = ApiClientError("Audit missing", status_code=404)
        _find_button(at, "Filter Audit").click().run()
        assert any("Audit log unavailable: Audit missing" in e.value for e in at.error)

        # Sync / Re-index (success + error)
        _find_button(at, "Sync / Re-index").click().run()
        assert not at.exception
        mock_client.index_repo.assert_called_with("testorg", "testrepo", branch="main", token=None)

        mock_client.index_repo.side_effect = ApiClientError("Sync conflict", status_code=409)
        _find_button(at, "Sync / Re-index").click().run()
        assert any("Sync failed: Sync conflict" in e.value for e in at.error)

        # Delete Repository (success + error)
        _find_button(at, "Delete Repository").click().run()
        assert not at.exception
        mock_client.delete_repo.assert_called_with("testorg", "testrepo")

        mock_client.delete_repo.side_effect = ApiClientError("Delete error", status_code=500)
        _find_button(at, "Delete Repository").click().run()
        assert any("Deletion failed: Delete error" in e.value for e in at.error)


# ============================================================================
# Tab 3: Vector Collections
# ============================================================================


def test_app_collections_inspection_empty_samples_and_purge(monkeypatch):
    """Verify Vector Collections tab metrics, sample chunks, empty samples, and purge."""
    monkeypatch.delenv("API_BASE_URL", raising=False)
    mock_client = _make_mock_client(
        healthy=True,
        repos=[_sample_repo()],
        collections=[{"name": "testorg_testrepo", "chunk_count": 12}],
    )

    with patch("src.ui.client.ApiClient", return_value=mock_client):
        at = AppTest.from_file(APP_FILE).run()
        assert not at.exception
        mock_client.get_collection.assert_called_with("testorg_testrepo")
        assert any("def login():" in c.value for c in at.code)

        # Empty sample_chunks branch
        mock_client.get_collection.return_value = {
            "name": "testorg_testrepo",
            "chunk_count": 0,
            "sample_chunks": [],
        }
        _find_button(at, "Refresh").click().run()
        assert any("No sample chunks available." in cap.value for cap in at.caption)

        # Purge Collection (success + error)
        _find_button(at, "Purge Collection").click().run()
        assert not at.exception
        mock_client.delete_collection.assert_called_with("testorg_testrepo")

        mock_client.delete_collection.side_effect = ApiClientError("Cannot purge", status_code=500)
        _find_button(at, "Purge Collection").click().run()
        assert any("Purge failed: Cannot purge" in e.value for e in at.error)

        # Error listing collections
        mock_client.list_collections.side_effect = RuntimeError("Vector DB down")
        _find_button(at, "Refresh").click().run()
        assert any("Error loading vector collections: Vector DB down" in e.value for e in at.error)


# ============================================================================
# Tab 4: Observability & Costs
# ============================================================================


def test_app_observability_reset_and_error_paths(monkeypatch):
    """Verify Observability tab reset button, audit errors, and metrics fetch errors."""
    monkeypatch.delenv("API_BASE_URL", raising=False)
    mock_client = _make_mock_client(
        healthy=True,
        repos=[_sample_repo()],
        collections=[{"name": "testorg_testrepo", "chunk_count": 12}],
    )

    with patch("src.ui.client.ApiClient", return_value=mock_client):
        at = AppTest.from_file(APP_FILE).run()
        assert not at.exception
        mock_client.get_metrics.assert_called()
        mock_client.get_recent_queries.assert_called_with(limit=50)

        # Reset metrics (success + error)
        _find_button(at, "Reset").click().run()
        assert not at.exception
        mock_client.reset_metrics.assert_called_once()

        mock_client.reset_metrics.side_effect = RuntimeError("Reset refused")
        _find_button(at, "Reset").click().run()
        assert any("Reset failed: Reset refused" in e.value for e in at.error)

        # Audit error inside Observability tab
        mock_client.get_repo_audit.side_effect = ApiClientError("Audit disabled", status_code=404)
        _find_button(at, "Refresh").click().run()
        assert any("Failed to load audit log for `testorg/testrepo`: Audit disabled" in e.value for e in at.error)

        # Metrics fetch error
        mock_client.get_metrics.side_effect = RuntimeError("Metrics endpoint failed")
        _find_button(at, "Refresh").click().run()
        assert any("Error fetching observability metrics: Metrics endpoint failed" in e.value for e in at.error)


# ============================================================================
# Integration Test: Streamlit App -> ApiClient -> FastAPI TestClient
# ============================================================================


def test_app_end_to_end_with_fastapi_backend(tmp_path, monkeypatch):
    """
    Integration test wiring Streamlit AppTest -> real ApiClient -> FastAPI TestClient
    backed by InMemoryVectorStore, RepoRegistry, and FakeLLMProvider.
    """
    monkeypatch.delenv("API_BASE_URL", raising=False)

    registry = RepoRegistry(storage_path=str(tmp_path / "ui_int_registry.json"))
    dummy_vec = [0.2] * 768
    storage = InMemoryVectorStore(default_collection="codebase", embed_fn=lambda _: list(dummy_vec))
    storage.add_chunks(
        [
            {
                "id": "app/auth.py:10-25",
                "path": "app/auth.py",
                "start_line": 10,
                "end_line": 25,
                "language": "python",
                "text": "def authenticate(user, pw):\n    return check_hash(user, pw)",
                "embedding": list(dummy_vec),
            }
        ],
        collection_name="testorg_testrepo",
    )
    registry.register(
        RepositoryMetadata(
            owner="testorg",
            repo="testrepo",
            collection_name="testorg_testrepo",
            branch="main",
            commit_sha="1234567890abcdef",
            file_count=1,
            chunk_count=1,
            file_shas={"app/auth.py": "sha1"},
            status="ready",
        )
    )
    fake_llm = FakeLLMProvider(
        canned_response="Authentication uses authenticate() in app/auth.py:10-25."
    )

    fastapi_app = create_app()
    fastapi_app.dependency_overrides[get_registry] = lambda: registry
    fastapi_app.dependency_overrides[get_storage] = lambda: storage
    fastapi_app.dependency_overrides[get_llm] = lambda: fake_llm
    test_client = TestClient(fastapi_app)

    def _make_real_client(base_url: str = "http://testserver", **kwargs: Any) -> ApiClient:
        cli = ApiClient(base_url="http://testserver")
        cli.session = test_client  # type: ignore[assignment]
        return cli

    try:
        with patch("src.ui.client.ApiClient", side_effect=_make_real_client):
            at = AppTest.from_file(APP_FILE).run()
            assert not at.exception
            assert any("Backend Connected" in s.value for s in at.success)

            # Scope to the registered repo and submit a chat query through FastAPI /query
            scope_sb = next(sb for sb in at.selectbox if "Target Codebase Scope" in sb.label)
            scope_sb.select("testorg/testrepo")
            at.chat_input[0].set_value("How does authentication work?").run()
            assert not at.exception

            msgs = at.session_state["messages"]
            assert len(msgs) == 2
            assert "authenticate()" in msgs[1]["content"]
            assert msgs[1]["citations"][0]["path"] == "app/auth.py"
            assert msgs[1]["citations"][0]["start_line"] == 10
    finally:
        fastapi_app.dependency_overrides.clear()
