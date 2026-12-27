"""
Unit tests for Prometheus metrics exposition and content negotiation.
Tests format_prometheus_metrics formatting, API endpoint, query parameter format,
and Accept header content negotiation.
"""
from __future__ import annotations

from unittest.mock import MagicMock
import pytest
from starlette.testclient import TestClient

from src.api.app import create_app
from src.api.dependencies import get_registry, get_storage, get_telemetry
from src.observability.collector import TelemetryCollector
from src.observability.models import HttpMetricsSnapshot, MetricsSummary, QueryTelemetry
from src.observability.prometheus import format_prometheus_metrics
from src.registry.registry import RepoRegistry
from src.storage.memory_store import InMemoryVectorStore
from src.ui.client import ApiClient, ApiClientError


def test_format_prometheus_metrics_empty() -> None:
    """Verify empty/default metrics summary formats into valid Prometheus text."""
    summary = MetricsSummary(uptime_seconds=12.5)
    output = format_prometheus_metrics(summary)

    assert "# HELP coderag_queries_total" in output
    assert "# TYPE coderag_queries_total counter" in output
    assert "coderag_queries_total 0" in output

    assert "# HELP coderag_query_errors_total" in output
    assert "coderag_query_errors_total 0" in output

    assert 'coderag_tokens_total{type="prompt"} 0' in output
    assert 'coderag_tokens_total{type="completion"} 0' in output
    assert 'coderag_tokens_total{type="total"} 0' in output

    assert "coderag_cost_usd_total 0.000000" in output
    assert "coderag_uptime_seconds 12.5" in output

    assert 'coderag_query_latency_ms{quantile="0.5"} 0.00' in output
    assert 'coderag_stage_latency_ms{stage="retrieval"} 0.00' in output
    assert output.endswith("\n")


def test_format_prometheus_metrics_populated() -> None:
    """Verify populated metrics summary and extra gauges format correctly."""
    summary = MetricsSummary(
        total_queries=15,
        total_prompt_tokens=3200,
        total_completion_tokens=800,
        total_tokens=4000,
        total_cost_usd=0.001250,
        avg_total_latency_ms=250.45,
        avg_stage_latencies_ms={
            "retrieval": 45.2,
            "assembly_rerank": 15.1,
            "generation": 180.0,
            "citations": 10.15,
        },
        p50_latency_ms=220.0,
        p95_latency_ms=450.0,
        p99_latency_ms=600.0,
        error_count=1,
        uptime_seconds=3600.0,
    )
    extra = {
        "coderag_indexed_repos_total": 3,
        "coderag_collections_total": 4,
    }

    output = format_prometheus_metrics(summary, extra_gauges=extra)

    assert "coderag_queries_total 15" in output
    assert "coderag_query_errors_total 1" in output
    assert 'coderag_tokens_total{type="prompt"} 3200' in output
    assert 'coderag_tokens_total{type="completion"} 800' in output
    assert 'coderag_tokens_total{type="total"} 4000' in output
    assert "coderag_cost_usd_total 0.001250" in output
    assert "coderag_uptime_seconds 3600.0" in output
    assert "coderag_latency_avg_ms 250.45" in output
    assert 'coderag_query_latency_ms{quantile="0.5"} 220.00' in output
    assert 'coderag_query_latency_ms{quantile="0.95"} 450.00' in output
    assert 'coderag_query_latency_ms{quantile="0.99"} 600.00' in output
    assert 'coderag_stage_latency_ms{stage="retrieval"} 45.20' in output
    assert 'coderag_stage_latency_ms{stage="generation"} 180.00' in output
    assert "coderag_indexed_repos_total 3" in output
    assert "coderag_collections_total 4" in output


@pytest.fixture
def prom_client(tmp_path):
    """Fixture providing an isolated FastAPI TestClient with dummy data."""
    registry_file = str(tmp_path / "test_reg.json")
    registry = RepoRegistry(registry_file)
    storage = InMemoryVectorStore()
    collector = TelemetryCollector()

    collector.record_query(
        QueryTelemetry(
            question="Where is login?",
            model="gemini-3.8-flash",
            stage_latencies_ms={"retrieval": 30.0, "generation": 100.0},
            total_duration_ms=130.0,
            prompt_tokens=500,
            completion_tokens=100,
            total_tokens=600,
            cost_usd=0.000135,
        )
    )

    app = create_app()
    app.dependency_overrides[get_registry] = lambda: registry
    app.dependency_overrides[get_storage] = lambda: storage
    app.dependency_overrides[get_telemetry] = lambda: collector

    client = TestClient(app)
    return client, collector


def test_api_prometheus_endpoint(prom_client):
    """Verify GET /metrics/prometheus returns text/plain Prometheus format."""
    client, _ = prom_client
    resp = client.get("/metrics/prometheus")
    assert resp.status_code == 200
    assert "text/plain" in resp.headers.get("content-type", "")
    assert "coderag_queries_total 1" in resp.text
    assert 'coderag_tokens_total{type="prompt"} 500' in resp.text
    assert "coderag_indexed_repos_total 0" in resp.text


def test_api_metrics_default_returns_json(prom_client):
    """Verify GET /metrics with default headers returns JSON schema."""
    client, _ = prom_client
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "application/json" in resp.headers.get("content-type", "")
    data = resp.json()
    assert data["total_queries"] == 1
    assert data["total_tokens"] == 600


def test_api_metrics_format_prometheus_query_param(prom_client):
    """Verify GET /metrics?format=prometheus returns Prometheus text."""
    client, _ = prom_client
    resp = client.get("/metrics?format=prometheus")
    assert resp.status_code == 200
    assert "text/plain" in resp.headers.get("content-type", "")
    assert "coderag_queries_total 1" in resp.text


def test_api_metrics_accept_header_content_negotiation(prom_client):
    """Verify GET /metrics with Accept: text/plain returns Prometheus text."""
    client, _ = prom_client
    resp = client.get("/metrics", headers={"Accept": "text/plain"})
    assert resp.status_code == 200
    assert "text/plain" in resp.headers.get("content-type", "")
    assert "coderag_queries_total 1" in resp.text


def test_api_client_get_prometheus_metrics(prom_client, monkeypatch):
    """Verify ApiClient.get_prometheus_metrics retrieves text correctly."""
    client, _ = prom_client
    api_cli = ApiClient(base_url="http://testserver")
    monkeypatch.setattr(api_cli, "session", client)

    text = api_cli.get_prometheus_metrics()
    assert isinstance(text, str)
    assert "coderag_queries_total 1" in text


def test_format_prometheus_metrics_with_http_metrics_and_escaping() -> None:
    """Verify HTTP request metrics render in valid Prometheus v0.0.4 format with escaped labels."""
    summary = MetricsSummary(uptime_seconds=5.0)
    http_metrics = HttpMetricsSnapshot(
        in_flight=2,
        request_counts={
            ("GET", "/repos/{owner}/{repo}", "200"): 4,
            ("POST", '/weird"route\\path\n', "500"): 1,
        },
        duration_sum_ms={
            ("GET", "/repos/{owner}/{repo}"): 12.345,
            ("POST", '/weird"route\\path\n'): 99.5,
        },
        duration_count={
            ("GET", "/repos/{owner}/{repo}"): 4,
            ("POST", '/weird"route\\path\n'): 1,
        },
    )

    output = format_prometheus_metrics(summary, http_metrics=http_metrics)

    assert "# HELP coderag_http_requests_in_flight" in output
    assert "# TYPE coderag_http_requests_in_flight gauge" in output
    assert "coderag_http_requests_in_flight 2" in output
    assert "# TYPE coderag_http_requests_total counter" in output
    assert 'coderag_http_requests_total{method="GET",route="/repos/{owner}/{repo}",status="200"} 4' in output
    assert 'coderag_http_requests_total{method="POST",route="/weird\\"route\\\\path\\n",status="500"} 1' in output
    assert 'coderag_http_request_duration_ms_sum{method="GET",route="/repos/{owner}/{repo}"} 12.35' in output
    assert 'coderag_http_request_duration_ms_count{method="GET",route="/repos/{owner}/{repo}"} 4' in output
    assert output.endswith("\n")


def test_api_prometheus_endpoint_includes_http_metrics(prom_client) -> None:
    """Verify middleware records HTTP metrics by route template and exposes them on /metrics/prometheus."""
    client, collector = prom_client

    assert client.get("/health/live").status_code == 200
    assert client.get("/repos/octocat/hello-world").status_code == 404
    assert client.get("/nonexistent-scanner-path-123").status_code == 404

    prom_resp = client.get("/metrics/prometheus")
    assert prom_resp.status_code == 200
    body = prom_resp.text

    assert 'coderag_http_requests_total{method="GET",route="/health/live",status="200"} 1' in body
    # Parameterized route uses template path rather than raw owner/repo values
    assert 'coderag_http_requests_total{method="GET",route="/repos/{owner}/{repo}",status="404"} 1' in body
    assert "octocat" not in body
    # Unmatched paths collapse into a single bounded label
    assert 'coderag_http_requests_total{method="GET",route="unmatched",status="404"} 1' in body
    assert "nonexistent-scanner-path-123" not in body
    # Current scrape request itself is counted as in-flight
    assert "coderag_http_requests_in_flight 1" in body
    assert 'coderag_http_request_duration_ms_count{method="GET",route="/health/live"} 1' in body

    # After request completes, in-flight gauge returns to 0
    assert collector.get_http_metrics().in_flight == 0


def test_collector_http_metrics_normalization_and_clear() -> None:
    """Verify non-standard HTTP methods normalize to OTHER and clear() preserves live in-flight count."""
    collector = TelemetryCollector()
    collector.increment_http_in_flight()
    collector.record_http_request("PROPFIND", "/dav", 405, 3.2)
    collector.record_http_request("get", "", 200, -1.0)

    snapshot = collector.get_http_metrics()
    assert snapshot.in_flight == 1
    assert snapshot.request_counts[("OTHER", "/dav", "405")] == 1
    assert snapshot.request_counts[("GET", "unmatched", "200")] == 1
    assert snapshot.duration_sum_ms[("GET", "unmatched")] == 0.0

    snap_dict = snapshot.to_dict()
    assert snap_dict["in_flight"] == 1
    assert len(snap_dict["request_counts"]) == 2
    assert len(snap_dict["durations"]) == 2

    collector.clear()
    after_clear = collector.get_http_metrics()
    assert after_clear.in_flight == 1
    assert after_clear.request_counts == {}
    assert after_clear.duration_sum_ms == {}
    assert after_clear.duration_count == {}

    collector.decrement_http_in_flight()
    collector.decrement_http_in_flight()  # clamped at 0
    assert collector.get_http_metrics().in_flight == 0


def test_api_reset_metrics_does_not_underflow_in_flight(prom_client) -> None:
    """Verify DELETE /metrics resets counters without leaving negative in-flight gauges."""
    client, collector = prom_client
    assert client.get("/health/live").status_code == 200
    assert collector.get_http_metrics().request_counts

    resp = client.delete("/metrics")
    assert resp.status_code == 200
    snapshot = collector.get_http_metrics()
    assert snapshot.in_flight == 0
    # Only the in-progress DELETE /metrics completion itself is recorded after clear()
    assert snapshot.request_counts == {("DELETE", "/metrics", "200"): 1}
