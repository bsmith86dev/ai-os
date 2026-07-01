"""Memory enrichment — links incidents to relevant prior knowledge.

Calls the orchestrator's /v1/memory/retrieve (fusion: vector + graph + recency)
using the incident's root cause and affected systems as the query. Returns the
top-N memory items so the explainer and API callers can surface relevant context.

Best-effort: any failure returns an empty list so the incident pipeline
continues without enrichment rather than failing.
"""
from __future__ import annotations

import os
from typing import Any

import requests

ORCH_BASE = os.getenv("ORCH_BASE", "http://ai-orchestrator:8000")
_TIMEOUT = int(os.getenv("CIE_ENRICH_TIMEOUT", "20"))
_LIMIT = 5


def enrich(incident: dict[str, Any]) -> list[dict[str, Any]]:
    """Return up to _LIMIT memory items relevant to this incident."""
    parts: list[str] = []
    if incident.get("root_cause"):
        parts.append(incident["root_cause"])
    parts.extend(incident.get("affected_systems", [])[:3])
    query = " ".join(parts).strip()

    if not query:
        return []

    try:
        r = requests.post(
            f"{ORCH_BASE}/v1/memory/retrieve",
            json={"query": query, "limit": _LIMIT, "hops": 1},
            timeout=_TIMEOUT,
        )
        r.raise_for_status()
        return r.json().get("context", [])
    except Exception:
        return []


def write_incident_memory(incident: dict[str, Any]) -> dict[str, Any]:
    """Write a closed incident's summary back to fusion memory.

    This makes the incident a long-term memory: future jobs and agents can
    recall "last time X happened, here's the causal chain and root cause."
    """
    chain = incident.get("causal_chain", [])
    root = incident.get("root_cause", "unknown")
    systems = ", ".join(incident.get("affected_systems", []))
    explanation = incident.get("explanation", "")

    text = (
        f"Incident {incident['id']} ({incident['category']}, {incident['severity']}): "
        f"root_cause={root}. "
        f"Systems affected: {systems}. "
        f"Causal chain: {' → '.join(chain[:5])}."
    )
    if explanation:
        text += f" {explanation}"

    try:
        r = requests.post(
            f"{ORCH_BASE}/v1/memory/ingest",
            json={
                "text": text,
                "metadata": {
                    "type": "incident",
                    "source_name": f"cie:{incident['category']}",
                    "incident_id": incident["id"],
                    "severity": incident.get("severity", "low"),
                },
            },
            timeout=30,
        )
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"ok": False, "error": str(e)}
