"""Ingestion pipeline: text -> LLM extraction -> graph upsert.

Maps the LLM's free-text entity names to stable node ids via slugify so
edges always reference real nodes (the LLM is told to make from/to match
node text exactly, but we re-derive ids defensively).
"""
from __future__ import annotations

from typing import Any

from graph import add_edge, add_node, slugify
from llm import extract_graph


def process_memory(text: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    text = (text or "").strip()
    if not text:
        return {"status": "skipped", "reason": "empty_text"}

    data = extract_graph(text)
    if data.get("error"):
        return {"status": "error", "reason": data["error"], "nodes": 0, "edges": 0}

    # Upsert nodes first, remembering text -> id so edges resolve.
    text_to_id: dict[str, str] = {}
    n_nodes = 0
    for n in data["nodes"]:
        ntext = (n.get("text") or "").strip()
        if not ntext:
            continue
        nid = add_node(ntext, node_type=n.get("type", "concept"))
        text_to_id[ntext.lower()] = nid
        n_nodes += 1

    # Upsert edges, creating endpoint nodes on the fly if the LLM referenced
    # an entity it forgot to list under "nodes".
    n_edges = 0
    for e in data["edges"]:
        ftext = (e.get("from") or "").strip()
        ttext = (e.get("to") or "").strip()
        relation = (e.get("relation") or "related_to").strip()
        if not ftext or not ttext:
            continue
        fid = text_to_id.get(ftext.lower()) or add_node(ftext)
        tid = text_to_id.get(ttext.lower()) or add_node(ttext)
        text_to_id.setdefault(ftext.lower(), fid)
        text_to_id.setdefault(ttext.lower(), tid)
        add_edge(fid, relation, tid)
        n_edges += 1

    return {"status": "ok", "nodes": n_nodes, "edges": n_edges}
