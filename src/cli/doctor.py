"""
Diagnostic doctor subcommand helpers for the Developer CLI.
Separates remote API probes, local environment/storage/model checks,
summary scoring, and output rendering from src.cli.main.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
from typing import Any

from src.config import get_settings

_CORE_DEPENDENCIES: tuple[tuple[str, str], ...] = (
    ("chromadb", "chromadb"),
    ("fastapi", "fastapi"),
    ("streamlit", "streamlit"),
    ("tiktoken", "tiktoken"),
    ("sentence_transformers", "sentence-transformers"),
)


def _make_check(category: str, name: str, status: str, message: str) -> dict[str, Any]:
    """Construct a standardized diagnostic check result dictionary."""
    return {
        "category": category,
        "name": name,
        "status": status,
        "message": message,
    }


def _find_existing_ancestor(path: Path) -> Path:
    """Return path if it exists, otherwise its nearest existing ancestor directory."""
    curr = path
    while not curr.exists() and curr.parent != curr:
        curr = curr.parent
    return curr


def _check_remote_liveness(client: Any) -> dict[str, Any]:
    """Probe the remote API /health/live endpoint."""
    from src.ui.client import ApiClientError

    try:
        liveness = client.check_liveness()
        live_status = liveness.get("status", "unknown")
        if live_status == "alive":
            return _make_check(
                "API Server",
                "Liveness Probe",
                "PASS",
                f"/health/live responsive (status={live_status})",
            )
        return _make_check(
            "API Server",
            "Liveness Probe",
            "FAIL",
            f"/health/live returned unexpected status: {live_status}",
        )
    except ApiClientError as exc:
        return _make_check("API Server", "Liveness Probe", "FAIL", f"/health/live probe failed: {exc}")


def _check_remote_readiness(client: Any) -> list[dict[str, Any]]:
    """Probe the remote API /health/ready endpoint and expand subsystem statuses."""
    from src.ui.client import ApiClientError

    readiness = None
    try:
        readiness = client.check_readiness()
    except ApiClientError as exc:
        if exc.status_code == 503 and isinstance(exc.details, dict):
            readiness = exc.details
        else:
            return [_make_check("API Server", "Readiness Probe", "FAIL", f"/health/ready probe failed: {exc}")]

    results: list[dict[str, Any]] = []
    ready_status = readiness.get("status", "unknown")
    subchecks = readiness.get("checks", {})
    if ready_status == "ready":
        results.append(
            _make_check(
                "API Server",
                "Readiness Probe",
                "PASS",
                "All subsystems healthy (storage, registry, persistence)",
            )
        )
    else:
        results.append(
            _make_check(
                "API Server",
                "Readiness Probe",
                "FAIL",
                f"Service readiness degraded (status={ready_status})",
            )
        )

    for sub_name, sub_info in subchecks.items():
        sub_st = sub_info.get("status", "unknown")
        sub_err = sub_info.get("error", "")
        results.append(
            _make_check(
                "Subsystems",
                f"Subsystem: {sub_name}",
                "PASS" if sub_st == "healthy" else "FAIL",
                sub_err if sub_err else f"{sub_name} operational",
            )
        )
    return results


def _check_remote_telemetry(client: Any) -> dict[str, Any]:
    """Verify remote API telemetry reporting is accessible."""
    from src.ui.client import ApiClientError

    try:
        metrics = client.get_metrics()
        total_q = metrics.get("total_queries", 0)
        uptime = metrics.get("uptime_seconds", 0.0)
        return _make_check(
            "Observability",
            "Telemetry Engine",
            "PASS",
            f"Metrics reporting active ({total_q} queries, uptime {uptime:.1f}s)",
        )
    except ApiClientError as exc:
        return _make_check("Observability", "Telemetry Engine", "WARN", f"Metrics query warning: {exc}")


def _run_remote_checks(api_url: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Run diagnostic checks against a remote API server."""
    from src.ui.client import ApiClient, ApiClientError

    checks: list[dict[str, Any]] = []
    recommendations: list[str] = []
    client = ApiClient(base_url=api_url)

    try:
        health = client.health()
        app_name = health.get("app_name", "AI Codebase Intelligence Platform")
        version = health.get("version", "unknown")
        vstore = health.get("vector_store_type", "unknown")
        checks.append(_make_check("API Server", "API Connectivity", "PASS", f"{app_name} v{version} ({vstore})"))
    except ApiClientError as exc:
        checks.append(_make_check("API Server", "API Connectivity", "FAIL", f"Connection failed to {api_url}: {exc}"))
        recommendations.append(
            f"Verify the API service is running on {api_url} (e.g. 'make api' or 'docker compose up')."
        )
        return checks, recommendations

    checks.append(_check_remote_liveness(client))
    checks.extend(_check_remote_readiness(client))
    checks.append(_check_remote_telemetry(client))
    return checks, recommendations


def _check_python_runtime() -> tuple[dict[str, Any], list[str]]:
    """Verify the Python runtime meets the minimum version requirement."""
    py_ver = sys.version_info
    py_str = f"{py_ver.major}.{py_ver.minor}.{py_ver.micro} ({platform.system()} {platform.machine()})"
    if py_ver >= (3, 10):
        return _make_check("Environment", "Python Runtime", "PASS", py_str), []
    return (
        _make_check("Environment", "Python Runtime", "FAIL", f"{py_str} - Python 3.10+ required"),
        ["Upgrade Python to version 3.10 or higher."],
    )


def _check_pytorch_backend() -> tuple[dict[str, Any], list[str]]:
    """Verify PyTorch is importable and report the active compute device."""
    try:
        import torch

        device = "CUDA" if torch.cuda.is_available() else "CPU"
        return _make_check("Environment", "PyTorch Backend", "PASS", f"{torch.__version__} (Device: {device})"), []
    except Exception as exc:
        return (
            _make_check("Environment", "PyTorch Backend", "FAIL", f"PyTorch import failed: {exc}"),
            ["Install PyTorch with 'pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu'."],
        )


def _check_core_dependencies() -> tuple[dict[str, Any], list[str]]:
    """Verify core third-party Python dependencies are installed."""
    missing_deps: list[str] = []
    for mod_name, pkg_name in _CORE_DEPENDENCIES:
        try:
            __import__(mod_name)
        except ImportError:
            missing_deps.append(pkg_name)

    if not missing_deps:
        return (
            _make_check(
                "Environment",
                "Core Dependencies",
                "PASS",
                "chromadb, fastapi, streamlit, tiktoken, sentence-transformers available",
            ),
            [],
        )
    return (
        _make_check("Environment", "Core Dependencies", "FAIL", f"Missing packages: {', '.join(missing_deps)}"),
        ["Run 'make install' or 'pip install -r requirements.txt' to install dependencies."],
    )


def _check_persistence_dir(persist_dir: Path) -> tuple[dict[str, Any], list[str]]:
    """Verify the Chroma persistence directory (or nearest existing ancestor) is writable."""
    try:
        writable = os.access(_find_existing_ancestor(persist_dir), os.W_OK)
        if writable:
            return _make_check("Storage", "Chroma Persistence Dir", "PASS", f"{persist_dir} (writable)"), []
        return (
            _make_check("Storage", "Chroma Persistence Dir", "FAIL", f"{persist_dir} is not writable"),
            [f"Grant write permissions to directory '{persist_dir}'."],
        )
    except Exception as exc:
        return _make_check("Storage", "Chroma Persistence Dir", "FAIL", f"Directory check failed: {exc}"), []


def _check_registry(reg_path: Path) -> tuple[dict[str, Any], list[str]]:
    """Verify the repository registry file is valid JSON and writable (or parent is writable)."""
    try:
        if reg_path.exists():
            reg_writable = os.access(reg_path, os.W_OK) and os.access(reg_path, os.R_OK)
            with open(reg_path, "r", encoding="utf-8") as f:
                json.load(f)
            reg_status = "PASS" if reg_writable else "FAIL"
            reg_msg = f"{reg_path} (valid JSON, {'writable' if reg_writable else 'read-only'})"
        else:
            reg_writable = os.access(_find_existing_ancestor(reg_path.parent), os.W_OK)
            reg_status = "PASS" if reg_writable else "FAIL"
            reg_msg = f"{reg_path} (parent {'writable' if reg_writable else 'not writable'})"

        recs = [f"Ensure registry file or parent directory '{reg_path}' is writable."] if reg_status == "FAIL" else []
        return _make_check("Storage", "Repository Registry", reg_status, reg_msg), recs
    except Exception as exc:
        return (
            _make_check("Storage", "Repository Registry", "FAIL", f"Registry check failed: {exc}"),
            [f"Fix corrupt or unreadable registry at '{reg_path}'."],
        )


def _check_vector_store() -> tuple[dict[str, Any], list[str]]:
    """Verify the configured vector store can be initialized and queried for collections."""
    try:
        from src.storage.chroma_store import get_vector_store

        storage = get_vector_store()
        cols = storage.list_collections()
        return (
            _make_check("Storage", "Vector Store Engine", "PASS", f"{storage.__class__.__name__} ({len(cols)} collections)"),
            [],
        )
    except Exception as exc:
        return (
            _make_check("Storage", "Vector Store Engine", "FAIL", f"Vector store initialization failed: {exc}"),
            ["Verify Chroma vector database path and database locks."],
        )


def _check_embedding_model(settings: Any) -> dict[str, Any]:
    """Report the configured code embedding model."""
    try:
        from src.embedding.embedder import get_embedding_model_name

        embed_model = getattr(settings, "embedding_model", None) or get_embedding_model_name()
        return _make_check("Embedding", "Code Embedding Model", "PASS", f"Configured: {embed_model}")
    except Exception as exc:
        return _make_check("Embedding", "Code Embedding Model", "FAIL", f"Embedder configuration error: {exc}")


def _check_llm_provider(settings: Any, llm_override: str | None) -> tuple[dict[str, Any], list[str]]:
    """Verify the active or overridden LLM provider configuration."""
    raw_llm = llm_override or settings.effective_llm_provider
    resolved_llm = raw_llm.lower().strip() if raw_llm else "fake"
    if resolved_llm == "fake":
        return _make_check("LLM", "LLM Provider", "PASS", "FakeLLMProvider active (testing/offline mode)"), []
    if resolved_llm == "gemini":
        if settings.gemini_api_key or os.environ.get("GEMINI_API_KEY"):
            return (
                _make_check(
                    "LLM",
                    "LLM Provider",
                    "PASS",
                    f"GeminiLLMProvider (model: {settings.gemini_model}, API key configured)",
                ),
                [],
            )
        return (
            _make_check(
                "LLM",
                "LLM Provider",
                "WARN",
                "GeminiLLMProvider (GEMINI_API_KEY unset; queries will fail without key or fake provider)",
            ),
            ["Set GEMINI_API_KEY in .env or run with '--llm fake' for offline testing."],
        )

    try:
        from src.llm.base import get_llm_provider

        llm = get_llm_provider(resolved_llm)
        return _make_check("LLM", "LLM Provider", "PASS", f"{llm.__class__.__name__} active"), []
    except Exception as exc:
        return _make_check("LLM", "LLM Provider", "FAIL", f"LLM provider initialization error: {exc}"), []


def _check_github_token(settings: Any) -> tuple[dict[str, Any], list[str]]:
    """Check whether a GitHub API token is configured."""
    if settings.github_token or os.environ.get("GITHUB_TOKEN"):
        return _make_check("GitHub", "GitHub API Token", "PASS", "GITHUB_TOKEN configured (5,000 req/hr rate limit)"), []
    return (
        _make_check("GitHub", "GitHub API Token", "WARN", "GITHUB_TOKEN unset (unauthenticated 60 req/hr rate limit)"),
        ["Set GITHUB_TOKEN in .env to prevent rate limit throttling during indexing."],
    )


def _run_local_checks(llm_override: str | None) -> tuple[list[dict[str, Any]], list[str]]:
    """Run local environment, storage, model, LLM, and GitHub diagnostic checks."""
    settings = get_settings()
    checks: list[dict[str, Any]] = []
    recommendations: list[str] = []

    check_results = [
        _check_python_runtime(),
        _check_pytorch_backend(),
        _check_core_dependencies(),
        _check_persistence_dir(Path(settings.chroma_persist_directory)),
        _check_registry(Path(settings.registry_path)),
        _check_vector_store(),
    ]
    for check, recs in check_results:
        checks.append(check)
        recommendations.extend(recs)

    checks.append(_check_embedding_model(settings))

    for check, recs in (_check_llm_provider(settings, llm_override), _check_github_token(settings)):
        checks.append(check)
        recommendations.extend(recs)

    return checks, recommendations


def _summarize_checks(checks: list[dict[str, Any]]) -> tuple[int, int, int, str, int]:
    """Compute (passed, warnings, failures, overall_status, exit_code) from check results."""
    passed = sum(1 for c in checks if c["status"] == "PASS")
    warnings = sum(1 for c in checks if c["status"] == "WARN")
    failures = sum(1 for c in checks if c["status"] == "FAIL")

    if failures > 0:
        return passed, warnings, failures, "unhealthy", 1
    if warnings > 0:
        return passed, warnings, failures, "warning", 0
    return passed, warnings, failures, "healthy", 0


def _render_doctor_report(
    checks: list[dict[str, Any]],
    recommendations: list[str],
    passed: int,
    warnings: int,
    failures: int,
    overall_status: str,
    verbose: bool,
) -> None:
    """Render the formatted CLI diagnostic report table."""
    print("AI Codebase Intelligence Platform - Diagnostic Doctor")
    print("=" * 80)
    print(f"{'Category':<15} {'Check':<28} {'Status':<8} {'Details':<27}")
    print("-" * 80)
    for c in checks:
        print(f"{c['category']:<15} {c['name']:<28} {c['status']:<8} {c['message']}")
    print("-" * 80)
    print(
        f"Diagnostic Result: {passed} passed, {warnings} warning{'s' if warnings != 1 else ''}, "
        f"{failures} failure{'s' if failures != 1 else ''} [{overall_status.upper()}]"
    )

    if verbose and recommendations:
        print("\nTroubleshooting & Recommendations:")
        for idx, rec in enumerate(recommendations, 1):
            print(f"  {idx}. {rec}")


def handle_doctor(args: argparse.Namespace) -> int:
    """Run comprehensive platform diagnostic checks (environment, storage, models, probes)."""
    if args.api_url:
        mode = "remote"
        checks, recommendations = _run_remote_checks(args.api_url)
    else:
        mode = "local"
        checks, recommendations = _run_local_checks(getattr(args, "llm", None))

    passed, warnings, failures, overall_status, exit_code = _summarize_checks(checks)

    if args.json:
        report = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "mode": mode,
            "overall_status": overall_status,
            "passed": passed,
            "warnings": warnings,
            "failures": failures,
            "checks": checks,
            "recommendations": recommendations,
        }
        print(json.dumps(report, indent=2))
        return exit_code

    _render_doctor_report(
        checks=checks,
        recommendations=recommendations,
        passed=passed,
        warnings=warnings,
        failures=failures,
        overall_status=overall_status,
        verbose=getattr(args, "verbose", False),
    )
    return exit_code
