"""Research stage: fetch/clean sources, ingest into RAG, persist cleaned text."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from content_pipeline import db, research  # noqa: E402


def test_is_url():
    assert research.is_url("https://example.com/a")
    assert research.is_url("http://example.com/a")
    assert not research.is_url("just some pasted notes")
    assert not research.is_url("  ")


def test_fetch_and_clean_strips_scripts_and_nav(monkeypatch):
    html = (
        "<html><body>"
        "<nav>Home | About</nav>"
        "<script>evil()</script>"
        "<style>.x{color:red}</style>"
        "<article><h1>Pi-hole 6 Released</h1><p>It has a new UI.</p></article>"
        "<footer>copyright</footer>"
        "</body></html>"
    )

    def fake_get(url, timeout, headers):
        assert url == "https://example.com/pihole6"
        return SimpleNamespace(text=html, raise_for_status=lambda: None)

    monkeypatch.setattr(research.requests, "get", fake_get)

    cleaned = research.fetch_and_clean("https://example.com/pihole6")

    assert "Pi-hole 6 Released" in cleaned
    assert "new UI" in cleaned
    assert "evil()" not in cleaned
    assert "copyright" not in cleaned
    assert "Home | About" not in cleaned


def test_ingest_text_posts_multipart_file(monkeypatch):
    captured = {}

    def fake_post(url, files, timeout):
        captured["url"] = url
        captured["files"] = files
        return SimpleNamespace(raise_for_status=lambda: None)

    monkeypatch.setattr(research.requests, "post", fake_post)

    research.ingest_text("http://127.0.0.1:8001", "run-1", 0, "cleaned text")

    assert captured["url"] == "http://127.0.0.1:8001/v1/rag/ingest"
    filename, _stream, content_type = captured["files"]["file"]
    assert filename == "content-pipeline-run-1-source-0.txt"
    assert content_type == "text/plain"


def test_gather_sources_fetches_ingests_and_persists(tmp_path, monkeypatch):
    conn = db.connect(tmp_path / "pipeline.sqlite")
    db.create_run(conn, "run-1", "Topic", "tech-ai-news")
    db.add_source(conn, "run-1", 0, "https://example.com/a")
    db.add_source(conn, "run-1", 1, "pasted notes about the topic")

    monkeypatch.setattr(research, "fetch_and_clean", lambda url: f"cleaned:{url}")
    ingested = []
    monkeypatch.setattr(
        research, "ingest_text",
        lambda base, run_id, index, text: ingested.append((run_id, index, text)),
    )

    texts = research.gather_sources("http://127.0.0.1:8001", conn, "run-1")

    assert texts == ["cleaned:https://example.com/a", "pasted notes about the topic"]
    assert ingested == [
        ("run-1", 0, "cleaned:https://example.com/a"),
        ("run-1", 1, "pasted notes about the topic"),
    ]
    stored = db.get_sources(conn, "run-1")
    assert stored[0]["cleaned_text"] == "cleaned:https://example.com/a"
    assert stored[1]["cleaned_text"] == "pasted notes about the topic"


def test_gather_sources_skips_already_cleaned_sources_on_resume(tmp_path, monkeypatch):
    conn = db.connect(tmp_path / "pipeline.sqlite")
    db.create_run(conn, "run-1", "Topic", "tech-ai-news")
    db.add_source(conn, "run-1", 0, "https://example.com/a")
    db.save_source_cleaned_text(conn, "run-1", 0, "already cleaned")

    def fail_fetch(url):
        raise AssertionError("should not re-fetch an already-cleaned source")

    monkeypatch.setattr(research, "fetch_and_clean", fail_fetch)
    monkeypatch.setattr(research, "ingest_text", lambda *a, **kw: None)

    texts = research.gather_sources("http://127.0.0.1:8001", conn, "run-1")

    assert texts == ["already cleaned"]


def test_gather_sources_raises_on_no_sources(tmp_path):
    conn = db.connect(tmp_path / "pipeline.sqlite")
    db.create_run(conn, "run-1", "Topic", "tech-ai-news")

    with pytest.raises(ValueError, match="no sources"):
        research.gather_sources("http://127.0.0.1:8001", conn, "run-1")
