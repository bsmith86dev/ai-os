"""RAG retrieval latency through orchestrator proxy."""
import pytest
import requests

from conftest import ORCH


def test_rag_stats(time_it):
    r, dt_ms = time_it(
        "rag.stats",
        lambda: requests.get(f"{ORCH}/v1/rag/stats", timeout=10),
    )
    assert r.status_code == 200
    assert dt_ms < 2000, f"rag stats > 2s ({dt_ms:.0f}ms)"


def test_rag_query(time_it):
    r, dt_ms = time_it(
        "rag.query",
        lambda: requests.post(
            f"{ORCH}/v1/rag/query",
            json={"query": "test query", "limit": 5},
            timeout=15,
        ),
    )
    assert r.status_code in (200, 502, 404)
    assert dt_ms < 5000, f"rag query > 5s ({dt_ms:.0f}ms)"
