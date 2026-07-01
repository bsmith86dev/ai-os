"""LLM-backed entity + relation extraction.

Routed through the LiteLLM gateway (OpenAI-compatible) rather than hitting
Ollama directly, so the graph service inherits the same model routing,
GPU-lane mapping, and local-first defaults as the rest of the stack. The
default model is a small resident local LLM; no cloud key required.
"""
from __future__ import annotations

import json
import os
import re

import requests

LITELLM_BASE = os.getenv("LITELLM_BASE", "http://ai-litellm:4000")
LITELLM_MASTER_KEY = os.getenv("LITELLM_MASTER_KEY", "")
GRAPH_LLM_MODEL = os.getenv("GRAPH_LLM_MODEL", "local-hermes")
LLM_TIMEOUT = int(os.getenv("GRAPH_LLM_TIMEOUT", "120"))

_PROMPT = """You extract a knowledge graph from text about a self-hosted AI system / homelab.

Return ONLY minified JSON, no prose, no markdown fences, in exactly this shape:
{{"nodes":[{{"text":"GPU leasing","type":"system"}}],"edges":[{{"from":"GPU leasing","relation":"enables","to":"job execution"}}]}}

Rules:
- node "type" is one of: system, component, concept, task, event, decision, person, tool.
- "from"/"to" in edges MUST match a node "text" exactly.
- relations are short verb phrases (enables, depends_on, runs_on, breaks, produces, part_of).
- 3-12 nodes. Prefer durable facts and dependencies over trivia.

TEXT:
{text}
"""


def _strip_to_json(raw: str) -> str:
    """Pull the first JSON object out of a model response, tolerating
    ```json fences and leading/trailing chatter."""
    raw = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if fence:
        return fence.group(1)
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        return raw[start : end + 1]
    return raw


def extract_graph(text: str) -> dict:
    """Call the LLM and return {"nodes": [...], "edges": [...]}.

    Never raises — on any failure returns empty lists plus an error marker
    so ingest degrades to a no-op instead of 500-ing the caller.
    """
    headers = {"Content-Type": "application/json"}
    if LITELLM_MASTER_KEY:
        headers["Authorization"] = f"Bearer {LITELLM_MASTER_KEY}"

    body = {
        "model": GRAPH_LLM_MODEL,
        "messages": [{"role": "user", "content": _PROMPT.format(text=text[:6000])}],
        "temperature": 0,
        "stream": False,
    }
    try:
        r = requests.post(
            f"{LITELLM_BASE}/v1/chat/completions",
            json=body,
            headers=headers,
            timeout=LLM_TIMEOUT,
        )
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"]
    except Exception as e:
        return {"nodes": [], "edges": [], "error": f"llm_call_failed: {e}"}

    try:
        data = json.loads(_strip_to_json(content))
    except Exception as e:
        return {"nodes": [], "edges": [], "error": f"invalid_json: {e}", "raw": content[:500]}

    return {
        "nodes": data.get("nodes", []) or [],
        "edges": data.get("edges", []) or [],
    }
