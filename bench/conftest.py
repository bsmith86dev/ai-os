"""Shared bench fixtures and helpers.

Each bench module records latency stats and emits a single JSON line to
bench/results.jsonl at session end, so trends are inspectable across runs.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

RESULTS_FILE = Path(__file__).parent / "results.jsonl"

ORCH = os.getenv("AIOS_ORCH", "http://127.0.0.1:8001")
DETECT = os.getenv("AIOS_DETECT", "http://127.0.0.1:8006")
STT = os.getenv("AIOS_STT", "http://127.0.0.1:8003")
TTS = os.getenv("AIOS_TTS", "http://127.0.0.1:8004")
RAG = os.getenv("AIOS_RAG", "http://127.0.0.1:9001")


_session_results: list[dict] = []


def record(name: str, latency_ms: float, **extra) -> None:
    """Append a benchmark result to session list."""
    _session_results.append({
        "name": name,
        "latency_ms": latency_ms,
        **extra,
    })


@pytest.fixture
def time_it():
    """Yields a function that times a callable and records the result."""
    def _timer(name: str, fn, **extra):
        t0 = time.perf_counter()
        result = fn()
        dt_ms = (time.perf_counter() - t0) * 1000
        record(name, dt_ms, **extra)
        return result, dt_ms
    return _timer


def pytest_sessionfinish(session, exitstatus):
    """At session end, write a summary line to results.jsonl."""
    if not _session_results:
        return
    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "exit_status": exitstatus,
        "results": _session_results,
    }
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_FILE.open("a") as f:
        f.write(json.dumps(summary, separators=(",", ":")) + "\n")
    print(f"\n[bench] wrote {len(_session_results)} results to {RESULTS_FILE}")
    print("[bench] summary:")
    for r in _session_results:
        print(f"  {r['name']:40} {r['latency_ms']:8.1f} ms")
