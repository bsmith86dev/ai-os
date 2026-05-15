"""LLM latency: first-token + full response via orchestrator chat path."""
import pytest
import requests

from conftest import ORCH


def _post_chat(model: str, prompt: str, timeout: int = 60):
    return requests.post(
        f"{ORCH}/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=timeout,
    )


def test_llm_short_prompt(time_it):
    """Tiny prompt — measures cold-path overhead + first-token-ish."""
    r, dt_ms = time_it(
        "llm.local-llm.short",
        lambda: _post_chat("local-llm", "Say 'ok' once."),
    )
    assert r.status_code == 200, r.text[:200]
    assert dt_ms < 5000, f"short prompt > 5s ({dt_ms:.0f}ms)"


def test_llm_medium_prompt(time_it):
    """200-token-ish prompt — measures token-rate proxy."""
    prompt = "Summarize in one sentence: " + ("the quick brown fox jumps. " * 30)
    r, dt_ms = time_it(
        "llm.local-llm.medium",
        lambda: _post_chat("local-llm", prompt),
    )
    assert r.status_code == 200
    assert dt_ms < 30000, f"medium prompt > 30s ({dt_ms:.0f}ms)"
