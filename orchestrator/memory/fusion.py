"""Fusion memory engine — unifies vector + graph + recency into one recall.

The orchestrator is the decision layer, so the fusion logic lives here
(per the target architecture: Fusion sits between the orchestrator and the
two backing stores). It does not own a database of its own; it orchestrates:

  - vector recall      -> rag-worker  /search        ("what is similar")
  - graph expansion    -> graph-memory /expand        ("what is connected")
  - recency decay      -> node/edge updated_at        ("what is fresh")

and merges the three signals into a single ranked context list. Writes are
dual-writes: the same memory goes to the vector store (embedded snippet) and
the graph store (extracted entities/relations).

All network calls are best-effort: if either backend is down, fusion
degrades to whatever signal it can still reach instead of failing.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import requests

RAG_BASE = os.getenv("RAG_BASE", "http://rag-worker:9001")
GRAPH_MEMORY_BASE = os.getenv("GRAPH_MEMORY_BASE", "http://ai-graph-memory:9002")

# Scoring weights — semantic similarity dominates, graph connectivity and
# recency refine the ordering. Override via env for tuning without a rebuild.
W_VECTOR = float(os.getenv("FUSION_W_VECTOR", "0.6"))
W_GRAPH = float(os.getenv("FUSION_W_GRAPH", "0.25"))
W_RECENCY = float(os.getenv("FUSION_W_RECENCY", "0.15"))
# Recency half-life in days: a memory this old contributes half its recency.
RECENCY_HALFLIFE_DAYS = float(os.getenv("FUSION_RECENCY_HALFLIFE_DAYS", "30"))


@dataclass
class MemoryItem:
    id: str
    text: str
    type: str = "fact"
    source: str = "unknown"          # qdrant | graph
    vector_score: float = 0.0        # cosine similarity from qdrant
    graph_score: float = 0.0         # connectivity / proximity signal
    recency_score: float = 0.0       # decayed freshness in [0, 1]
    final_score: float = 0.0
    connections: list[dict[str, Any]] = field(default_factory=list)


def _recency_score(updated_at: float | None) -> float:
    """Exponential decay -> 1.0 now, 0.5 at one half-life, ~0 long ago."""
    if not updated_at:
        return 0.0
    age_days = max(0.0, (time.time() - float(updated_at)) / 86400.0)
    return math.exp(-math.log(2) * age_days / RECENCY_HALFLIFE_DAYS)


def _vector_search(query: str, limit: int) -> list[dict[str, Any]]:
    try:
        r = requests.post(
            f"{RAG_BASE}/search", json={"query": query, "limit": limit}, timeout=20
        )
        r.raise_for_status()
        return r.json().get("results", [])
    except Exception:
        return []


def _graph_expand(query: str, hops: int, limit: int) -> dict[str, Any]:
    try:
        r = requests.post(
            f"{GRAPH_MEMORY_BASE}/expand",
            json={"query": query, "hops": hops, "limit": limit},
            timeout=20,
        )
        r.raise_for_status()
        return r.json()
    except Exception:
        return {"seeds": [], "nodes": []}


def run_fusion(query: str, limit: int = 10, hops: int = 1) -> dict[str, Any]:
    """Retrieve fused context for `query`.

    Returns {"query", "context": [MemoryItem...], "counts": {...}}.
    """
    vector_results = _vector_search(query, limit=max(limit, 10))
    graph = _graph_expand(query, hops=hops, limit=max(limit, 20))
    graph_nodes = graph.get("nodes", [])

    memory: dict[str, MemoryItem] = {}

    # 1) Seed with vector hits (semantic recall). qdrant scores are already
    #    in [0, 1] for cosine, so use them directly as the vector signal.
    #    created_at is now stored in the payload (new ingest path), so
    #    recency can be computed for vector hits too; older docs without
    #    the field get 0 (no worse than before).
    for v in vector_results:
        key = (v.get("text") or "").strip().lower()[:120] or v.get("id", "")
        memory[key] = MemoryItem(
            id=v.get("id", key),
            text=v.get("text", ""),
            type=v.get("type", "document"),
            source="qdrant",
            vector_score=float(v.get("score", 0.0)),
            recency_score=_recency_score(v.get("created_at")),
        )

    # 2) Inject graph-reached nodes (structural recall). Closer hops and
    #    higher node importance => stronger graph signal.
    for n in graph_nodes:
        text = (n.get("text") or "").strip()
        key = text.lower()[:120] or n.get("id", "")
        hop = int(n.get("hop", 1))
        importance = float(n.get("importance", 0.5))
        graph_sig = importance / (1.0 + (hop - 1))  # decay per hop
        recency = _recency_score(n.get("updated_at"))
        if key in memory:
            memory[key].graph_score = max(memory[key].graph_score, graph_sig)
            memory[key].recency_score = max(memory[key].recency_score, recency)
        else:
            memory[key] = MemoryItem(
                id=n.get("id", key),
                text=text,
                type=n.get("type", "concept"),
                source="graph",
                graph_score=graph_sig,
                recency_score=recency,
            )

    # 3) Final score = weighted blend of the three signals.
    for item in memory.values():
        item.final_score = (
            item.vector_score * W_VECTOR
            + item.graph_score * W_GRAPH
            + item.recency_score * W_RECENCY
        )

    ranked = sorted(memory.values(), key=lambda x: x.final_score, reverse=True)[:limit]
    return {
        "query": query,
        "context": [asdict(x) for x in ranked],
        "counts": {
            "vector": len(vector_results),
            "graph": len(graph_nodes),
            "fused": len(ranked),
        },
    }


def write_memory(text: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    """Dual-write a memory to the vector store and the graph store.

    Best-effort and independent: a failure in one store does not prevent the
    other write. Returns per-store status so callers can log gaps.
    """
    metadata = metadata or {}
    text = (text or "").strip()
    if not text:
        return {"ok": False, "reason": "empty_text"}

    out: dict[str, Any] = {"ok": True}

    # Vector store: embed + upsert the snippet via rag-worker.
    try:
        r = requests.post(
            f"{RAG_BASE}/ingest_text",
            json={
                "text": text,
                "source_name": metadata.get("source_name", "memory"),
                "metadata": metadata,
            },
            timeout=30,
        )
        r.raise_for_status()
        out["vector"] = r.json()
    except Exception as e:
        out["ok"] = False
        out["vector_error"] = str(e)

    # Graph store: LLM entity/relation extraction via graph-memory.
    try:
        r = requests.post(
            f"{GRAPH_MEMORY_BASE}/ingest",
            json={"text": text, "metadata": metadata},
            timeout=150,
        )
        r.raise_for_status()
        out["graph"] = r.json()
    except Exception as e:
        out["ok"] = False
        out["graph_error"] = str(e)

    return out
