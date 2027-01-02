"""
Unit tests for centralized configuration management and Pydantic Settings validation.
Tests verify default values, type coercion, environment overrides, and validator constraints.
"""
from __future__ import annotations

import os
import pytest
from pydantic import ValidationError
from fastapi import FastAPI, Depends
from fastapi.testclient import TestClient

from src.config import Settings, get_settings


def test_default_settings():
    """Verify default settings values and types."""
    settings = Settings()
    assert settings.app_name == "AI Codebase Intelligence Platform"
    assert settings.app_version == "0.1.0"
    assert settings.host == "0.0.0.0"
    assert settings.port == 8000
    assert settings.reload is False
    assert settings.workers == 1
    assert settings.api_base_url == "http://localhost:8000"

    assert settings.chroma_persist_directory == "./data/chroma"
    assert settings.registry_path == "./data/registry.json"
    assert settings.default_collection_name == "codebase"
    assert settings.storage_batch_size == 500
    assert settings.embedding_model == "flax-sentence-embeddings/st-codesearch-distilroberta-base"

    assert settings.gemini_model == "gemini-3.8-flash"
    assert settings.github_api_base == "https://api.github.com"

    assert settings.log_level == "INFO"
    assert settings.log_format == "text"

    assert settings.chunk_size == 400
    assert settings.chunk_overlap == 50
    assert settings.boundary_search_window == 5
    assert settings.max_context_tokens == 2048


def test_env_var_overrides(monkeypatch):
    """Verify settings correctly parse and normalize environment variables."""
    monkeypatch.setenv("PORT", "9090")
    monkeypatch.setenv("API_HOST", "127.0.0.1")
    monkeypatch.setenv("WORKERS", "4")
    monkeypatch.setenv("RELOAD", "true")
    monkeypatch.setenv("API_BASE_URL", "http://myapi:9090/")
    monkeypatch.setenv("CHROMA_PERSIST_DIRECTORY", "/custom/chroma")
    monkeypatch.setenv("REGISTRY_PATH", "/custom/registry.json")
    monkeypatch.setenv("LOG_LEVEL", "debug")
    monkeypatch.setenv("LOG_FORMAT", "JSON")
    monkeypatch.setenv("LLM_PROVIDER", "FAKE")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_secrettoken")
    monkeypatch.setenv("CHUNK_SIZE", "500")
    monkeypatch.setenv("CHUNK_OVERLAP", "100")
    monkeypatch.setenv("EMBEDDING_MODEL", "custom-model/code-embed")

    settings = get_settings()

    assert settings.port == 9090
    assert settings.host == "127.0.0.1"
    assert settings.workers == 4
    assert settings.reload is True
    assert settings.api_base_url == "http://myapi:9090/"
    assert settings.chroma_persist_directory == "/custom/chroma"
    assert settings.registry_path == "/custom/registry.json"
    assert settings.log_level == "DEBUG"
    assert settings.log_format == "json"
    assert settings.llm_provider == "fake"
    assert settings.gemini_api_key == "test-key-123"
    assert settings.github_token == "ghp_secrettoken"
    assert settings.chunk_size == 500
    assert settings.chunk_overlap == 100
    assert settings.embedding_model == "custom-model/code-embed"


def test_invalid_port_validation():
    """Verify port bounds validation (1-65535)."""
    with pytest.raises(ValidationError) as exc:
        Settings(port=0)
    assert "Port must be between 1 and 65535" in str(exc.value)

    with pytest.raises(ValidationError) as exc:
        Settings(port=70000)
    assert "Port must be between 1 and 65535" in str(exc.value)


def test_invalid_workers_validation():
    """Verify workers must be >= 1."""
    with pytest.raises(ValidationError) as exc:
        Settings(workers=0)
    assert "Workers must be at least 1" in str(exc.value)


def test_invalid_log_level_validation():
    """Verify log_level validation and error reporting."""
    with pytest.raises(ValidationError) as exc:
        Settings(log_level="VERBOSE")
    assert "Invalid log_level 'VERBOSE'" in str(exc.value)


def test_invalid_log_format_validation():
    """Verify log_format must be 'text' or 'json'."""
    with pytest.raises(ValidationError) as exc:
        Settings(log_format="yaml")
    assert "Invalid log_format 'yaml'" in str(exc.value)


def test_invalid_llm_provider_validation():
    """Verify unsupported LLM provider raises ValidationError."""
    with pytest.raises(ValidationError) as exc:
        Settings(llm_provider="openai")
    assert "Unsupported LLM provider: 'openai'" in str(exc.value)


def test_chunk_constraints_validation():
    """Verify chunk size and overlap constraints."""
    with pytest.raises(ValidationError) as exc:
        Settings(chunk_size=30)
    assert "chunk_size must be >= 50" in str(exc.value)

    with pytest.raises(ValidationError) as exc:
        Settings(chunk_overlap=-5)
    assert "chunk_overlap must be >= 0" in str(exc.value)

    # Overlap >= size
    with pytest.raises(ValidationError) as exc:
        Settings(chunk_size=400, chunk_overlap=400)
    assert "must be less than chunk_size" in str(exc.value)


def test_context_budget_validation():
    """Verify max_context_tokens constraint (>= 64)."""
    with pytest.raises(ValidationError) as exc:
        Settings(max_context_tokens=32)
    assert "max_context_tokens must be >= 64" in str(exc.value)


def test_storage_batch_size_validation():
    """Verify storage_batch_size must be >= 1."""
    with pytest.raises(ValidationError) as exc:
        Settings(storage_batch_size=0)
    assert "storage_batch_size must be >= 1" in str(exc.value)


def test_effective_llm_provider_resolution():
    """Verify resolution hierarchy: explicit provider > gemini_key > fake fallback."""
    # 1. Explicit fake provider
    s1 = Settings(llm_provider="fake", gemini_api_key="key")
    assert s1.effective_llm_provider == "fake"

    # 2. Explicit gemini provider
    s2 = Settings(llm_provider="gemini", gemini_api_key="key")
    assert s2.effective_llm_provider == "gemini"

    # 3. Inferred gemini from API key
    s3 = Settings(llm_provider=None, gemini_api_key="some-key")
    assert s3.effective_llm_provider == "gemini"

    # 4. Default fallback to fake when no key and no provider
    s4 = Settings(llm_provider=None, gemini_api_key=None)
    assert s4.effective_llm_provider == "fake"


def test_helper_properties():
    """Verify boolean availability helper properties."""
    s_empty = Settings(gemini_api_key=None, github_token=None)
    assert s_empty.is_gemini_available is False
    assert s_empty.is_github_token_available is False

    s_configured = Settings(gemini_api_key="valid_key", github_token="valid_token")
    assert s_configured.is_gemini_available is True
    assert s_configured.is_github_token_available is True


def test_fastapi_dependency_injection():
    """Verify get_settings acts as a valid FastAPI dependency."""
    app = FastAPI()

    @app.get("/config")
    def read_config(settings: Settings = Depends(get_settings)):
        return {"app": settings.app_name, "version": settings.app_version}

    client = TestClient(app)
    resp = client.get("/config")
    assert resp.status_code == 200
    assert resp.json()["version"] == "0.1.0"


def test_empty_env_strings_normalized_to_none():
    """Verify empty or whitespace-only env values for credentials and provider normalize to None."""
    s = Settings(
        llm_provider="",
        gemini_api_key="   ",
        github_token="",
    )
    assert s.llm_provider is None
    assert s.gemini_api_key is None
    assert s.github_token is None
    assert s.effective_llm_provider == "fake"
    assert s.is_gemini_available is False
    assert s.is_github_token_available is False


def test_github_api_base_validation():
    """Verify github_api_base scheme validation and trailing slash normalization."""
    # Trailing slash should be stripped
    s1 = Settings(github_api_base="https://api.github.com/")
    assert s1.github_api_base == "https://api.github.com"

    s2 = Settings(github_api_base="http://localhost:8080/v1/")
    assert s2.github_api_base == "http://localhost:8080/v1"

    # Invalid scheme
    with pytest.raises(ValidationError) as exc:
        Settings(github_api_base="ftp://api.github.com")
    assert "Must start with 'http://' or 'https://'" in str(exc.value)

    with pytest.raises(ValidationError) as exc:
        Settings(github_api_base="not-a-url")
    assert "Must start with 'http://' or 'https://'" in str(exc.value)


def test_api_base_url_validation():
    """Verify api_base_url requires http:// or https:// scheme."""
    s = Settings(api_base_url="https://api.coderag.dev")
    assert s.api_base_url == "https://api.coderag.dev"

    with pytest.raises(ValidationError) as exc:
        Settings(api_base_url="ws://localhost:8000")
    assert "Must start with 'http://' or 'https://'" in str(exc.value)


def test_default_collection_name_validation():
    """Verify default_collection_name enforces length (3-63) and character restrictions."""
    # Valid collection names
    s1 = Settings(default_collection_name="codebase-v2")
    assert s1.default_collection_name == "codebase-v2"

    s2 = Settings(default_collection_name="col_123")
    assert s2.default_collection_name == "col_123"

    # Too short (< 3)
    with pytest.raises(ValidationError) as exc:
        Settings(default_collection_name="ab")
    assert "length must be between 3 and 63 characters" in str(exc.value)

    # Empty
    with pytest.raises(ValidationError) as exc:
        Settings(default_collection_name="   ")
    assert "default_collection_name cannot be empty or whitespace" in str(exc.value)

    # Invalid characters (spaces, special chars)
    with pytest.raises(ValidationError) as exc:
        Settings(default_collection_name="invalid col name!")
    assert "contains invalid characters" in str(exc.value)


def test_registry_path_validation():
    """Verify registry_path must not be empty and must have a .json extension."""
    with pytest.raises(ValidationError) as exc:
        Settings(registry_path="   ")
    assert "registry_path cannot be empty or whitespace" in str(exc.value)

    with pytest.raises(ValidationError) as exc:
        Settings(registry_path="./data/registry.yaml")
    assert "must have a .json file extension" in str(exc.value)


def test_chroma_persist_directory_validation():
    """Verify chroma_persist_directory must not be empty or whitespace."""
    with pytest.raises(ValidationError) as exc:
        Settings(chroma_persist_directory="   ")
    assert "chroma_persist_directory cannot be empty or whitespace" in str(exc.value)


def test_host_and_gemini_model_validation():
    """Verify host and gemini_model reject empty strings."""
    with pytest.raises(ValidationError) as exc:
        Settings(host="  ")
    assert "host cannot be empty or whitespace" in str(exc.value)

    with pytest.raises(ValidationError) as exc:
        Settings(gemini_model="")
    assert "gemini_model cannot be empty or whitespace" in str(exc.value)


def test_to_masked_dict():
    """Verify to_masked_dict properly masks sensitive API keys and tokens."""
    s = Settings(
        gemini_api_key="AIzaSyDummyKeyForTesting12345",
        github_token="ghp_SecretGitHubToken98765",
    )
    masked = s.to_masked_dict()

    assert masked["gemini_api_key"] != "AIzaSyDummyKeyForTesting12345"
    assert masked["gemini_api_key"].startswith("AIz...")
    assert masked["github_token"].startswith("ghp...")
    assert masked["port"] == 8000
    assert masked["host"] == "0.0.0.0"

    # Short secret
    s_short = Settings(gemini_api_key="short", github_token=None)
    masked_short = s_short.to_masked_dict()
    assert masked_short["gemini_api_key"] == "***"
    assert masked_short["github_token"] is None


def test_is_local_storage_property():
    """Verify is_local_storage property."""
    s = Settings(chroma_persist_directory="./data/chroma")
    assert s.is_local_storage is True


def test_embedding_model_validation():
    """Verify embedding_model rejects empty or whitespace strings."""
    with pytest.raises(ValidationError) as exc:
        Settings(embedding_model="   ")
    assert "embedding_model cannot be empty or whitespace" in str(exc.value)


def test_chunk_size_exceeds_context_budget_validation():
    """Verify chunk_size cannot exceed max_context_tokens."""
    with pytest.raises(ValidationError) as exc:
        Settings(chunk_size=3000, max_context_tokens=2048)
    assert "cannot exceed max_context_tokens" in str(exc.value)


def test_module_settings_propagation(monkeypatch):
    """Verify chunker, context assembler, and embedder pick up configuration overrides."""
    monkeypatch.setenv("CHUNK_SIZE", "650")
    monkeypatch.setenv("CHUNK_OVERLAP", "120")
    monkeypatch.setenv("BOUNDARY_SEARCH_WINDOW", "8")
    monkeypatch.setenv("MAX_CONTEXT_TOKENS", "4096")
    monkeypatch.setenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    from src.ingestion.chunker import (
        get_default_chunk_size,
        get_default_overlap,
        get_default_boundary_window,
        CodeChunker,
    )
    from src.rag.context_assembler import get_default_max_context_tokens, ContextAssembler
    from src.embedding.embedder import get_embedding_model_name

    assert get_default_chunk_size() == 650
    assert get_default_overlap() == 120
    assert get_default_boundary_window() == 8
    chunker = CodeChunker(chunk_size=None, overlap=None, boundary_search_window=None)
    assert chunker.chunk_size == 650
    assert chunker.overlap == 120
    assert chunker.boundary_search_window == 8

    assert get_default_max_context_tokens() == 4096
    assembler = ContextAssembler()
    assert assembler.max_context_tokens == 4096

    assert get_embedding_model_name() == "sentence-transformers/all-MiniLM-L6-v2"


def test_runtime_storage_and_registry_settings_propagation(monkeypatch, tmp_path):
    """Verify chroma_store and registry resolve Settings dynamically after import."""
    import src.storage.chroma_store as chroma_mod
    import src.registry.registry as reg_mod
    import src.registry as reg_pkg

    custom_chroma = str(tmp_path / "dyn_chroma")
    custom_registry = str(tmp_path / "dyn_registry.json")

    monkeypatch.setenv("CHROMA_PERSIST_DIRECTORY", custom_chroma)
    monkeypatch.setenv("DEFAULT_COLLECTION_NAME", "custom-col-99")
    monkeypatch.setenv("STORAGE_BATCH_SIZE", "42")
    monkeypatch.setenv("REGISTRY_PATH", custom_registry)

    assert chroma_mod.get_default_chroma_path() == custom_chroma
    assert chroma_mod.get_default_collection_name() == "custom-col-99"
    assert chroma_mod.get_storage_batch_size() == 42
    assert chroma_mod.DEFAULT_CHROMA_PATH == custom_chroma
    assert chroma_mod.DEFAULT_COLLECTION_NAME == "custom-col-99"
    assert chroma_mod.BATCH_SIZE == 42

    store = chroma_mod.get_vector_store()
    assert store.persist_directory == custom_chroma
    assert store.default_collection == "custom-col-99"

    # Explicit None still produces ephemeral in-memory client
    ephemeral = chroma_mod.ChromaVectorStore(persist_directory=None)
    assert ephemeral.persist_directory is None

    with pytest.raises(ValueError, match="batch_size must be >= 1"):
        chroma_mod.ChromaVectorStore(persist_directory=None, batch_size=0)

    assert reg_mod.get_default_registry_path() == custom_registry
    assert reg_mod.DEFAULT_REGISTRY_PATH == custom_registry
    assert reg_pkg.DEFAULT_REGISTRY_PATH == custom_registry

    reg_instance = reg_mod.RepoRegistry()
    assert reg_instance.storage_path == custom_registry

    global_reg = reg_mod.get_repo_registry()
    assert global_reg.storage_path == custom_registry

    # Explicit None still creates an in-memory registry
    mem_reg = reg_mod.RepoRegistry(storage_path=None)
    assert mem_reg.storage_path is None


def test_runtime_github_gemini_and_api_root_settings_propagation(monkeypatch):
    """Verify github_client, gemini, and FastAPI root metadata reflect runtime Settings."""
    from unittest.mock import MagicMock, patch
    import src.ingestion.github_client as gh_mod
    import src.llm.gemini as gemini_mod
    from src.api.app import create_app

    monkeypatch.setenv("GITHUB_API_BASE", "https://github.enterprise.local/api/v3/")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-pro")
    monkeypatch.setenv("APP_NAME", "Custom CodeRag")
    monkeypatch.setenv("APP_VERSION", "2.4.0")

    assert gh_mod.get_github_api_base() == "https://github.enterprise.local/api/v3"
    assert gh_mod.GITHUB_API_BASE == "https://github.enterprise.local/api/v3"
    assert gemini_mod.get_default_gemini_model() == "gemini-2.5-pro"
    assert gemini_mod.DEFAULT_GEMINI_MODEL == "gemini-2.5-pro"

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"default_branch": "develop"}
    with patch("requests.get", return_value=mock_resp) as mock_get:
        branch = gh_mod.get_default_branch("octo", "app", token="test_tok")
        assert branch == "develop"
        mock_get.assert_called_once_with(
            "https://github.enterprise.local/api/v3/repos/octo/app",
            headers={"Authorization": "token test_tok"},
        )

    with pytest.raises(ValueError, match="Repository owner cannot be empty"):
        gh_mod.get_default_branch("  ", "app")
    with pytest.raises(ValueError, match="File path cannot be empty"):
        gh_mod.get_file_content("octo", "app", "  ")

    client = TestClient(create_app())
    root_res = client.get("/")
    assert root_res.status_code == 200
    assert root_res.json()["name"] == "Custom CodeRag"
    assert root_res.json()["version"] == "2.4.0"


def test_cli_and_ui_settings_and_input_validation(monkeypatch, capsys):
    """Verify CLI/UI respect runtime settings and reject invalid arguments cleanly."""
    from src.cli.main import build_parser, main as cli_main
    from src.ui.main import parse_args as ui_parse_args

    # CLI query --max-tokens defaults to None so MAX_CONTEXT_TOKENS applies
    parser = build_parser()
    parsed = parser.parse_args(["query", "Where is config?"])
    assert parsed.max_tokens is None

    # Invalid CLI arguments fail cleanly with exit code 1
    assert cli_main(["query", "   "]) == 1
    assert "Question cannot be empty" in capsys.readouterr().err

    assert cli_main(["query", "valid question", "--top-k", "0"]) == 1
    assert "--top-k must be at least 1" in capsys.readouterr().err

    assert cli_main(["query", "valid question", "--max-tokens", "16"]) == 1
    assert "--max-tokens must be at least 64" in capsys.readouterr().err

    assert cli_main(["metrics", "--queries", "--limit", "0"]) == 1
    assert "--limit must be at least 1" in capsys.readouterr().err

    assert cli_main(["audit", "owner/repo", "--limit", "-5"]) == 1
    assert "--limit must be at least 1" in capsys.readouterr().err

    # UI runner honors API_BASE_URL and validates port and URL scheme
    monkeypatch.setenv("API_BASE_URL", "http://api-svc:8123")
    ui_args = ui_parse_args([])
    assert ui_args.api_url == "http://api-svc:8123"

    with pytest.raises(SystemExit):
        ui_parse_args(["--port", "70000"])
    with pytest.raises(SystemExit):
        ui_parse_args(["--api-url", "ftp://invalid"])
    with pytest.raises(SystemExit):
        ui_parse_args(["--api-url", "http://"])
    with pytest.raises(SystemExit):
        ui_parse_args(["--api-url", "http://localhost:abc"])


@pytest.mark.parametrize(
    "bad_url,expected_msg",
    [
        ("http://", "valid hostname"),
        ("https:///", "valid hostname"),
        ("http://user@:8000", "valid hostname"),
        ("http://localhost:abc", "port must be an integer"),
        ("http://localhost:0", "between 1 and 65535"),
        ("http://localhost:70000", "between 1 and 65535"),
        ("http://bad host:8000", "whitespace or control"),
        ("http://localhost:8000/\nfoo", "whitespace or control"),
        ("http://[invalid", "Malformed URL"),
        ("ftp://api.example.com", "Must start with 'http://' or 'https://'"),
    ],
)
def test_strict_url_validation_rejects_malformed_urls(bad_url, expected_msg):
    """Verify api_base_url and github_api_base reject malformed HTTP(S) URLs."""
    with pytest.raises(ValidationError) as api_exc:
        Settings(api_base_url=bad_url)
    assert expected_msg in str(api_exc.value)

    with pytest.raises(ValidationError) as gh_exc:
        Settings(github_api_base=bad_url)
    assert expected_msg in str(gh_exc.value)


def test_strict_url_validation_accepts_ipv6_and_uppercase_scheme():
    """Verify valid IPv6 and uppercase-scheme HTTP(S) URLs pass validation."""
    s = Settings(
        api_base_url="http://[::1]:8000/",
        github_api_base="HTTPS://api.github.com/",
    )
    assert s.api_base_url == "http://[::1]:8000/"
    assert s.github_api_base == "HTTPS://api.github.com"


@pytest.mark.parametrize("bad_name", ["---", "_codebase", "codebase-", "a__b-"])
def test_default_collection_name_requires_alphanumeric_boundaries(bad_name):
    """Verify default_collection_name starts and ends with an alphanumeric character."""
    with pytest.raises(ValidationError) as exc:
        Settings(default_collection_name=bad_name)
    assert "must start and end with an alphanumeric character" in str(exc.value)


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("port", True),
        ("workers", False),
        ("chunk_size", True),
        ("chunk_overlap", False),
        ("boundary_search_window", True),
        ("max_context_tokens", True),
        ("storage_batch_size", True),
    ],
)
def test_integer_settings_reject_booleans(field, bad_value):
    """Verify boolean values are rejected instead of coerced to 0/1 for int settings."""
    with pytest.raises(ValidationError) as exc:
        Settings(**{field: bad_value})
    assert "got boolean" in str(exc.value)


def test_app_metadata_and_host_whitespace_validation():
    """Verify app_name, app_version, and host reject blank or whitespace-corrupted values."""
    with pytest.raises(ValidationError) as exc:
        Settings(app_name="   ")
    assert "app_name cannot be empty or whitespace" in str(exc.value)

    with pytest.raises(ValidationError) as exc:
        Settings(app_version="")
    assert "app_version cannot be empty or whitespace" in str(exc.value)

    with pytest.raises(ValidationError) as exc:
        Settings(host="127.0.0.1 8000")
    assert "Host must not contain whitespace or control characters" in str(exc.value)

    with pytest.raises(ValidationError) as exc:
        Settings(host="127.0.0.1\n0")
    assert "Host must not contain whitespace or control characters" in str(exc.value)


