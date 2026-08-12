"""Fetches/cleans manually-supplied sources (URLs or literal text) and
ingests each into the existing RAG pipeline for long-term retrieval,
while returning the cleaned text directly for prompt-grounding this run.

See the design spec's "Research stage" section for why retrieval isn't
used for grounding in this first slice (/v1/rag/ingest has no run-scoped
tagging yet)."""
from __future__ import annotations

import io
import sqlite3

import requests
from bs4 import BeautifulSoup

from . import db

_FETCH_TIMEOUT = 20
_INGEST_TIMEOUT = 180
_MAX_CHARS = 50_000


def is_url(value: str) -> bool:
    return value.strip().lower().startswith(("http://", "https://"))


def fetch_and_clean(url: str) -> str:
    response = requests.get(
        url,
        timeout=_FETCH_TIMEOUT,
        headers={"User-Agent": "ai-os-content-pipeline/1.0 (local; single-operator)"},
    )
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    text = " ".join(soup.get_text(separator=" ").split())
    return text[:_MAX_CHARS]


def ingest_text(orchestrator_base_url: str, run_id: str, index: int, text: str) -> None:
    filename = f"content-pipeline-{run_id}-source-{index}.txt"
    response = requests.post(
        f"{orchestrator_base_url}/v1/rag/ingest",
        files={"file": (filename, io.BytesIO(text.encode("utf-8")), "text/plain")},
        timeout=_INGEST_TIMEOUT,
    )
    response.raise_for_status()


def gather_sources(orchestrator_base_url: str, conn: sqlite3.Connection, run_id: str) -> list[str]:
    """Fetch/clean every source for `run_id`, ingest each, persist the
    cleaned text, and return the cleaned texts in source order. Sources
    that already have cleaned_text (a resumed run) are not re-fetched."""
    raw_sources = db.get_sources(conn, run_id)
    if not raw_sources:
        raise ValueError(f"run {run_id} has no sources to research")

    cleaned_texts = []
    for source in raw_sources:
        index = source["source_index"]
        url_or_text = source["url_or_text"]
        if source["cleaned_text"] is not None:
            cleaned_texts.append(source["cleaned_text"])
            continue
        cleaned = fetch_and_clean(url_or_text) if is_url(url_or_text) else url_or_text.strip()
        if not cleaned:
            raise ValueError(f"source {index} produced no usable text: {url_or_text!r}")
        ingest_text(orchestrator_base_url, run_id, index, cleaned)
        db.save_source_cleaned_text(conn, run_id, index, cleaned)
        cleaned_texts.append(cleaned)
    return cleaned_texts
