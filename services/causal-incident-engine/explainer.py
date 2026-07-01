"""LLM-backed incident explainability.

Given a closed (or open) incident with its causal chain, affected systems,
root cause, and relevant memory refs, asks the LiteLLM gateway to produce
a structured natural-language explanation. Output is stored back on the
incident record as `explanation` (a plain string summary).

Falls back gracefully: if the LLM is unavailable or returns malformed output,
a rule-based summary is generated from the incident fields.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

import requests

LITELLM_BASE = os.getenv("LITELLM_BASE", "http://ai-litellm:4000")
LITELLM_MASTER_KEY = os.getenv("LITELLM_MASTER_KEY", "")
CIE_LLM_MODEL = os.getenv("CIE_LLM_MODEL", "local-hermes")
_TIMEOUT = int(os.getenv("CIE_LLM_TIMEOUT", "120"))

_PROMPT = """\
You are an AI infrastructure incident analyst. Explain this incident in clear, \
operator-friendly language.

Return ONLY minified JSON:
{{"root_cause_summary":"...","why_it_happened":["..."],"system_impact":["..."],"recommended_action":"..."}}

Keep each list item under 20 words. Be specific about systems and actions.

INCIDENT:
{incident_json}
"""


def _rule_based_summary(incident: dict[str, Any]) -> str:
    root = incident.get("root_cause", "unknown root cause")
    systems = incident.get("affected_systems", [])
    chain = incident.get("causal_chain", [])
    sev = incident.get("severity", "low")
    return (
        f"[{sev.upper()}] {root}. "
        f"Affected: {', '.join(systems) or 'none'}. "
        f"Chain ({len(chain)} steps): {chain[0] if chain else 'n/a'}."
    )


def explain(incident: dict[str, Any]) -> str:
    """Generate a human-readable explanation string. Never raises."""
    headers = {"Content-Type": "application/json"}
    if LITELLM_MASTER_KEY:
        headers["Authorization"] = f"Bearer {LITELLM_MASTER_KEY}"

    # Trim memory refs to avoid blowing the context window.
    slim = {
        "id": incident.get("id"),
        "category": incident.get("category"),
        "severity": incident.get("severity"),
        "root_cause": incident.get("root_cause"),
        "affected_systems": incident.get("affected_systems", []),
        "causal_chain": incident.get("causal_chain", [])[:8],
        "memory_context": [
            m.get("text", "")[:200]
            for m in (incident.get("memory_refs") or [])[:3]
        ],
    }

    body = {
        "model": CIE_LLM_MODEL,
        "messages": [
            {"role": "user", "content": _PROMPT.format(incident_json=json.dumps(slim))}
        ],
        "temperature": 0,
        "stream": False,
    }

    try:
        r = requests.post(
            f"{LITELLM_BASE}/v1/chat/completions",
            json=body,
            headers=headers,
            timeout=_TIMEOUT,
        )
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"].strip()
    except Exception:
        return _rule_based_summary(incident)

    # Try to parse structured JSON and convert to prose; fall back to raw.
    try:
        m = re.search(r"\{.*\}", content, re.DOTALL)
        if m:
            parsed = json.loads(m.group())
            parts = [parsed.get("root_cause_summary", "")]
            why = parsed.get("why_it_happened", [])
            if why:
                parts.append("Why: " + "; ".join(why))
            impact = parsed.get("system_impact", [])
            if impact:
                parts.append("Impact: " + "; ".join(impact))
            action = parsed.get("recommended_action", "")
            if action:
                parts.append(f"Action: {action}")
            return " | ".join(p for p in parts if p)
    except Exception:
        pass

    # Raw model output if JSON parse failed.
    return content[:1000] if content else _rule_based_summary(incident)
