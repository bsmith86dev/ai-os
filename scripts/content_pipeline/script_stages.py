"""Sequences the three script-writing agent calls (outline -> expand ->
polish) over HTTP against the orchestrator's /v1/agents/{name}/run, and
persists each stage's output for resumability."""
from __future__ import annotations

import sqlite3

import requests

from . import db

_TIMEOUT = 300


def _run_agent(orchestrator_base_url: str, name: str, input_text: str) -> str:
    response = requests.post(
        f"{orchestrator_base_url}/v1/agents/{name}/run",
        json={"input": input_text},
        timeout=_TIMEOUT,
    )
    response.raise_for_status()
    output = response.json()["output"]
    if not output or not output.strip():
        raise ValueError(f"agent {name!r} returned empty output")
    return output


def run_script_chain(
    orchestrator_base_url: str,
    conn: sqlite3.Connection,
    run_id: str,
    topic: str,
    source_texts: list[str],
) -> str:
    sources_block = "\n\n---\n\n".join(source_texts) if source_texts else "(no sources provided)"

    outline_input = f"Topic: {topic}\n\nSource material:\n{sources_block}"
    outline = _run_agent(orchestrator_base_url, "script-outline", outline_input)
    db.save_script_stage(conn, run_id, "outline", outline)

    expand_input = f"Outline:\n{outline}\n\nSource material:\n{sources_block}"
    expanded = _run_agent(orchestrator_base_url, "script-expand", expand_input)
    db.save_script_stage(conn, run_id, "expand", expanded)

    polished = _run_agent(orchestrator_base_url, "script-polish", expanded)
    db.save_script_stage(conn, run_id, "polish", polished)

    return polished
