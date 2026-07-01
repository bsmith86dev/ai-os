"""Code Intelligence Service (CIS) — local code analysis and debugging assistant.

Port  : 9005  (0.0.0.0 so k3s / Traefik can reach it via the WSL2 host IP)
Auth  : X-API-Key header.  Set CIS_API_KEY env var.  Empty = dev mode (no auth).
Model : CIS_LLM_MODEL (default: local-coder → qwen3-coder-next via Ollama)

Endpoint summary
----------------
GET  /health
GET  /metrics        — Prometheus metrics (no auth required)
GET  /status
POST /code/ingest    — Walk /workspace/<project>/ and index with AST chunking
POST /code/query     — Retrieve context + LLM answer (dep-graph expansion optional)
POST /code/explain   — Structured root-cause + fix output
POST /code/trace     — Trace-mode: numbered execution walk-through
GET  /code/graph/{p} — Dependency graph JSON for project p
GET  /code/files/{p} — List indexed files for project p
DELETE /code/project/{p} — Remove project from registry
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Optional

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel

from core.ast_parser import SUPPORTED_LANGS, detect_language, parse_file
from core.graph import DependencyGraph

# ── config ────────────────────────────────────────────────────────────────────
RAG_BASE = os.getenv("RAG_BASE", "http://rag-worker:9001")
LITELLM_BASE = os.getenv("LITELLM_BASE", "http://ai-litellm:4000")
LITELLM_MASTER_KEY = os.getenv("LITELLM_MASTER_KEY", "")
CIS_API_KEY = os.getenv("CIS_API_KEY", "")      # empty → dev mode, no auth gate
CIS_LLM_MODEL = os.getenv("CIS_LLM_MODEL", "local-coder")
DATA_DIR = Path(os.getenv("DATA_DIR", "/data"))
WORKSPACE = Path(os.getenv("WORKSPACE", "/workspace"))
GRAPH_DIR = DATA_DIR / "graphs"
REGISTRY_FILE = DATA_DIR / "registry.json"

CODE_EXTS = set(SUPPORTED_LANGS)
_PREFIX = "code"

app = FastAPI(title="Code Intelligence Service", version="1.0.0")

# ── Prometheus metrics ────────────────────────────────────────────────────────
_REQ = Counter("cis_requests_total", "Total CIS requests", ["endpoint"])
_INGESTED = Counter("cis_ingest_files_total", "Files ingested", ["project", "language"])
_DURATION = Histogram(
    "cis_query_duration_seconds", "LLM query latency in seconds", ["endpoint"]
)

# ── auth ──────────────────────────────────────────────────────────────────────

def _verify(x_api_key: str = Header(default="")) -> None:
    if CIS_API_KEY and x_api_key != CIS_API_KEY:
        raise HTTPException(status_code=403, detail="Invalid or missing X-API-Key header")


# ── registry ──────────────────────────────────────────────────────────────────

def _load_registry() -> dict:
    if REGISTRY_FILE.exists():
        try:
            return json.loads(REGISTRY_FILE.read_text())
        except Exception:
            return {}
    return {}


def _save_registry(reg: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REGISTRY_FILE.write_text(json.dumps(reg, indent=2))


# ── RAG helpers ───────────────────────────────────────────────────────────────

def _ingest_chunk(chunk: dict, project: str, rel_path: str, lang: str) -> bool:
    with httpx.Client(timeout=30) as c:
        r = c.post(
            f"{RAG_BASE}/ingest_text",
            json={
                "text": chunk["code"],
                "source_name": f"{_PREFIX}:{project}/{rel_path}",
                "metadata": {
                    "type": "code",
                    "project": project,
                    "file": rel_path,
                    "language": lang,
                    "symbol": chunk["symbol"],
                    "chunk_type": chunk["chunk_type"],
                    "line_start": chunk["line_start"],
                    "line_end": chunk["line_end"],
                },
            },
        )
    return r.status_code == 200


def _search_code(query: str, project: Optional[str], limit: int = 15) -> list[dict]:
    try:
        with httpx.Client(timeout=30) as c:
            r = c.post(f"{RAG_BASE}/search", json={"query": query, "limit": 50})
        results = r.json().get("results", []) if r.status_code == 200 else []
    except Exception:
        return []

    out: list[dict] = []
    for item in results:
        if item.get("type") != "code":
            continue
        sn: str = item.get("source_name", "")
        if project and not sn.startswith(f"{_PREFIX}:{project}/"):
            continue
        out.append(item)
        if len(out) >= limit:
            break
    return out


def _build_context(
    chunks: list[dict], project: Optional[str], expand: bool
) -> str:
    """Assemble context string, optionally expanding via dependency graph."""
    if expand and project:
        graph = DependencyGraph.load(GRAPH_DIR / f"{project}.json")
        reg = _load_registry()
        all_files = reg.get(project, {}).get("files", [])
        seed = list({r.get("source_name", "").split("/", 2)[-1] for r in chunks})
        expanded = graph.expand_context(seed, all_files, depth=1)
        extra_files = [f for f in expanded if f not in seed][:3]
        for ef in extra_files:
            extra = _search_code(ef, project, limit=4)
            seen_ids = {c.get("id") for c in chunks}
            chunks = chunks + [c for c in extra if c.get("id") not in seen_ids]

    seen: set[str] = set()
    parts: list[str] = []
    for r in chunks:
        key = r.get("source_name", "") + str(r.get("chunk_index", 0))
        if key in seen:
            continue
        seen.add(key)
        label = r.get("source_name", "?").split("/", 2)[-1]
        parts.append(f"[{label}]\n{r['text']}")

    return "\n\n---\n\n".join(parts)


# ── LLM ───────────────────────────────────────────────────────────────────────

def _llm(messages: list[dict], model: Optional[str] = None) -> str:
    headers: dict = {}
    if LITELLM_MASTER_KEY:
        headers["Authorization"] = f"Bearer {LITELLM_MASTER_KEY}"
    with httpx.Client(timeout=180) as c:
        r = c.post(
            f"{LITELLM_BASE}/v1/chat/completions",
            json={"model": model or CIS_LLM_MODEL, "messages": messages},
            headers=headers,
        )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


# ── request models ────────────────────────────────────────────────────────────

class IngestRequest(BaseModel):
    project: str
    path: str = ""          # relative path inside /workspace; defaults to project name
    extensions: list[str] = []  # empty = all supported extensions


class CodeQuery(BaseModel):
    question: str
    project: Optional[str] = None
    model: Optional[str] = None
    expand_deps: bool = True    # follow import graph for extra context


# ── routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    rag_ok = False
    try:
        with httpx.Client(timeout=5) as c:
            rag_ok = c.get(f"{RAG_BASE}/health").status_code == 200
    except Exception:
        pass
    return {"ok": True, "rag": rag_ok, "model": CIS_LLM_MODEL, "auth": bool(CIS_API_KEY)}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/status")
def status(_: None = Depends(_verify)):
    _REQ.labels(endpoint="status").inc()
    return {
        "service": "code-intelligence-service",
        "projects": list(_load_registry().keys()),
        "workspace": str(WORKSPACE),
        "rag_base": RAG_BASE,
        "litellm_base": LITELLM_BASE,
        "default_model": CIS_LLM_MODEL,
    }


@app.post("/code/ingest")
def ingest(req: IngestRequest, _: None = Depends(_verify)):
    """
    Walk /workspace/<path or project>/ and index all code files into RAG.

    Python → AST-level chunking: one chunk per function/class/method.
    JS/TS/Go → regex-based function/class detection.
    Everything else → overlapping file-level chunks.

    Dependency graph is saved to /data/graphs/<project>.json and used to
    expand context on subsequent queries (import-following, 1 hop).
    """
    _REQ.labels(endpoint="ingest").inc()

    rel = req.path or req.project
    folder = (WORKSPACE / rel).resolve()
    try:
        folder.relative_to(WORKSPACE.resolve())
    except ValueError:
        raise HTTPException(status_code=400, detail="Path escapes workspace root")
    if not folder.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Path not found: {folder}. Mount code under ./workspace/ in docker-compose.",
        )
    if not folder.is_dir():
        raise HTTPException(status_code=400, detail=f"Not a directory: {folder}")

    allowed = (
        {e if e.startswith(".") else f".{e}" for e in req.extensions}
        if req.extensions
        else CODE_EXTS
    )

    graph = DependencyGraph()
    reg = _load_registry()
    summary: list[dict] = []
    all_files: list[str] = []
    total_chunks = 0

    for fpath in sorted(folder.rglob("*")):
        if not fpath.is_file() or fpath.suffix.lower() not in allowed:
            continue
        try:
            code = fpath.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue

        lang = detect_language(fpath.name) or "text"
        chunks, imports = parse_file(code, fpath.name)
        rel_path = str(fpath.relative_to(folder))
        symbols = [c["symbol"] for c in chunks]
        graph.add_file(rel_path, imports, symbols)
        all_files.append(rel_path)

        inserted = sum(
            1 for c in chunks if _ingest_chunk(c, req.project, rel_path, lang)
        )
        total_chunks += inserted
        summary.append(
            {"file": rel_path, "language": lang, "chunks": inserted, "symbols": symbols[:8]}
        )
        _INGESTED.labels(project=req.project, language=lang).inc()

    graph.save(GRAPH_DIR / f"{req.project}.json")
    reg[req.project] = {
        "id": req.project,
        "workspace_path": str(folder),
        "files": all_files,
        "indexed_at": time.time(),
        "total_chunks": total_chunks,
    }
    _save_registry(reg)

    return {
        "project": req.project,
        "files_indexed": len(summary),
        "chunks_total": total_chunks,
        "files": summary,
    }


@app.post("/code/query")
def query(req: CodeQuery, _: None = Depends(_verify)):
    """
    Retrieve semantically relevant code chunks, expand context via dependency
    graph if expand_deps=true, then answer with LLM.
    Best for: "how does X work?", "where is Y used?", general code questions.
    """
    _REQ.labels(endpoint="query").inc()
    t0 = time.time()

    chunks = _search_code(req.question, req.project, limit=15)
    if not chunks:
        raise HTTPException(
            status_code=404,
            detail="No indexed code found. Run POST /code/ingest first.",
        )

    context = _build_context(chunks, req.project, req.expand_deps)

    answer = _llm(
        [
            {
                "role": "system",
                "content": (
                    "You are a senior software engineer performing code analysis. "
                    "Use only the provided code context. "
                    "Be precise: cite file name and line numbers when referencing code. "
                    "Suggest minimal, targeted fixes — do not rewrite unrelated code."
                ),
            },
            {"role": "user", "content": f"Code Context:\n{context}\n\nQuestion:\n{req.question}"},
        ],
        model=req.model,
    )

    _DURATION.labels(endpoint="query").observe(time.time() - t0)
    return {"answer": answer, "project": req.project, "context_chunks": len(chunks)}


@app.post("/code/explain")
def explain(req: CodeQuery, _: None = Depends(_verify)):
    """
    Structured root-cause explanation with minimal fix.
    Best for: "why does this function fail?", specific error debugging.

    Output format enforced:
        Root Cause / Why it fails / Affected lines / Minimal fix / Side effects
    """
    _REQ.labels(endpoint="explain").inc()
    t0 = time.time()

    chunks = _search_code(req.question, req.project, limit=12)
    if not chunks:
        raise HTTPException(status_code=404, detail="No code indexed.")

    context = _build_context(chunks, req.project, req.expand_deps)

    answer = _llm(
        [
            {
                "role": "system",
                "content": (
                    "You are a debugging assistant. "
                    "Structure your entire response in these exact sections:\n\n"
                    "**Root Cause:** (one sentence)\n\n"
                    "**Why it fails:** (mechanism — what state leads to the bug)\n\n"
                    "**Affected lines:** (file:line references)\n\n"
                    "**Minimal fix:**\n```\n<only the changed lines>\n```\n\n"
                    "**Side effects:** (what else could break from this fix)"
                ),
            },
            {"role": "user", "content": f"Code:\n{context}\n\nIssue:\n{req.question}"},
        ],
        model=req.model,
    )

    _DURATION.labels(endpoint="explain").observe(time.time() - t0)
    return {"explanation": answer, "project": req.project, "context_chunks": len(chunks)}


@app.post("/code/trace")
def trace(req: CodeQuery, _: None = Depends(_verify)):
    """
    Trace-mode: walk execution step-by-step like a mental debugger.
    Best for: understanding control flow, finding where exactly a crash happens.

    Output format enforced:
        Step 1 / Step 2 / ... / FAILURE POINT / ROOT CAUSE / FIX / WHY THE FIX WORKS
    """
    _REQ.labels(endpoint="trace").inc()
    t0 = time.time()

    chunks = _search_code(req.question, req.project, limit=10)
    if not chunks:
        raise HTTPException(status_code=404, detail="No code indexed.")

    context = _build_context(chunks, req.project, req.expand_deps)

    answer = _llm(
        [
            {
                "role": "system",
                "content": (
                    "You are in TRACE MODE. Walk execution step-by-step like a debugger. "
                    "Output ONLY in this numbered format — no prose outside it:\n\n"
                    "Step 1: [what happens at entry, what values are passed]\n"
                    "Step 2: [first state change]\n"
                    "Step N: [continue until failure]\n\n"
                    "FAILURE POINT: [exact file:line and what breaks]\n"
                    "ROOT CAUSE: [one sentence]\n"
                    "FIX: [minimal code change, shown as a diff or snippet]\n"
                    "WHY THE FIX WORKS: [one sentence]"
                ),
            },
            {"role": "user", "content": f"Code:\n{context}\n\nTrace this:\n{req.question}"},
        ],
        model=req.model,
    )

    _DURATION.labels(endpoint="trace").observe(time.time() - t0)
    return {"trace": answer, "project": req.project, "context_chunks": len(chunks)}


@app.get("/code/graph/{project}")
def get_graph(project: str, _: None = Depends(_verify)):
    _REQ.labels(endpoint="graph").inc()
    gpath = GRAPH_DIR / f"{project}.json"
    if not gpath.exists():
        raise HTTPException(status_code=404, detail=f"No graph for '{project}'")
    return {"project": project, "graph": DependencyGraph.load(gpath).to_dict()}


@app.get("/code/files/{project}")
def list_files(project: str, _: None = Depends(_verify)):
    _REQ.labels(endpoint="files").inc()
    reg = _load_registry()
    if project not in reg:
        raise HTTPException(status_code=404, detail=f"Project '{project}' not found")
    return reg[project]


@app.delete("/code/project/{project}")
def delete_project(project: str, _: None = Depends(_verify)):
    """Remove from registry and delete saved graph. Vectors remain in Qdrant."""
    _REQ.labels(endpoint="delete").inc()
    reg = _load_registry()
    if project not in reg:
        raise HTTPException(status_code=404, detail=f"Project '{project}' not found")
    del reg[project]
    _save_registry(reg)
    gpath = GRAPH_DIR / f"{project}.json"
    if gpath.exists():
        gpath.unlink()
    return {"deleted": project}
