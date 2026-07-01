"""Graph Memory Service — structural ("what is connected") memory for ai-os.

Complements the vector memory in the rag-worker ("what is similar"). The
orchestrator's fusion layer queries both and merges them. SQLite-backed,
CPU-only, no GPU footprint — extraction is delegated to the LiteLLM gateway.

Endpoints:
  GET  /health                  liveness + graph size
  POST /ingest                  {text, metadata} -> extract + upsert
  GET  /node/{id}               single node
  GET  /neighbors/{id}          one-hop edges (in + out)
  POST /expand                  {seeds:[id], hops, limit} multi-hop BFS
  POST /search                  {query, limit} lexical seed lookup -> nodes
  GET  /stats                   node/edge counts
"""
from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import graph as G
from db import init_db
from extractor import process_memory

app = FastAPI(title="AI-OS Graph Memory", version="1.0.0")


class IngestIn(BaseModel):
    text: str
    metadata: dict[str, Any] = {}


class ExpandIn(BaseModel):
    seeds: list[str] = []
    query: str | None = None  # optional: derive seeds via lexical search
    hops: int = 1
    limit: int = 50


class SearchIn(BaseModel):
    query: str
    limit: int = 10


@app.on_event("startup")
def _startup() -> None:
    init_db()


@app.get("/health")
def health():
    return {"ok": True, **G.stats()}


@app.post("/ingest")
def ingest(mem: IngestIn):
    return process_memory(mem.text, mem.metadata)


@app.get("/node/{node_id}")
def node(node_id: str):
    n = G.get_node(node_id)
    if not n:
        raise HTTPException(404, f"node not found: {node_id}")
    return n


@app.get("/neighbors/{node_id}")
def neighbors(node_id: str):
    return {"node": node_id, "connections": G.get_neighbors(node_id)}


@app.post("/expand")
def expand(req: ExpandIn):
    seeds = list(req.seeds)
    if req.query:
        seeds.extend(n["id"] for n in G.search_nodes(req.query, limit=10))
    seeds = list(dict.fromkeys(seeds))  # de-dup, preserve order
    if not seeds:
        return {"seeds": [], "nodes": []}
    return {"seeds": seeds, "nodes": G.expand(seeds, hops=req.hops, limit=req.limit)}


@app.post("/search")
def search(req: SearchIn):
    return {"query": req.query, "nodes": G.search_nodes(req.query, limit=req.limit)}


@app.get("/stats")
def stats():
    return G.stats()
