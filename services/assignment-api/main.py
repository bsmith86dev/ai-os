"""Assignment API — thin service layer between assignment files, RAG, and LiteLLM.

Endpoints
---------
GET  /health
GET  /status
POST /assignments/ingest           — upload file(s) tagged to an assignment_id
POST /assignments/ingest_text      — paste raw text into an assignment
POST /assignments/ingest_folder    — ingest an entire /assignments/<name>/ directory
POST /assignments/query            — retrieve context + LLM answer
POST /assignments/parse            — extract structured JSON schema from assignment content
GET  /assignments                  — list all registered assignment IDs
GET  /assignments/{id}             — metadata for one assignment
DELETE /assignments/{id}           — remove from registry (vectors stay in Qdrant)
"""

from __future__ import annotations

import io
import json
import os
import time
import uuid
from pathlib import Path
from typing import List, Optional

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
from pypdf import PdfReader

# ── config ────────────────────────────────────────────────────────────────────
RAG_BASE = os.getenv("RAG_BASE", "http://rag-worker:9001")
LITELLM_BASE = os.getenv("LITELLM_BASE", "http://ai-litellm:4000")
LITELLM_MASTER_KEY = os.getenv("LITELLM_MASTER_KEY", "")
ASSIGN_LLM_MODEL = os.getenv("ASSIGN_LLM_MODEL", "local-llm")
DATA_DIR = Path(os.getenv("DATA_DIR", "/data"))
ASSIGN_MOUNT = Path(os.getenv("ASSIGN_MOUNT", "/assignments"))
REGISTRY_FILE = DATA_DIR / "registry.json"

CHUNK_SIZE = 900
CHUNK_OVERLAP = 100

# prefix embedded in source_name so we can identify assignment chunks in search
_PREFIX = "assignment"

SUPPORTED_EXTS = {".pdf", ".txt", ".md", ".csv", ".json", ".html"}

app = FastAPI(title="Assignment API", version="1.0.0")


# ── registry (local JSON, survives restarts) ──────────────────────────────────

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


def _register(assignment_id: str, domain: str, priority: str, filename: str, reg: dict) -> None:
    if assignment_id not in reg:
        reg[assignment_id] = {
            "id": assignment_id,
            "domain": domain,
            "priority": priority,
            "created_at": time.time(),
            "files": [],
        }
    if filename and filename not in reg[assignment_id]["files"]:
        reg[assignment_id]["files"].append(filename)


# ── text extraction ───────────────────────────────────────────────────────────

def _extract_text(data: bytes, filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    if ext in SUPPORTED_EXTS:
        return data.decode("utf-8", errors="ignore").strip()
    raise ValueError(f"Unsupported file type: {ext}. Supported: {', '.join(sorted(SUPPORTED_EXTS))}")


def _chunk(text: str) -> list[str]:
    out, start = [], 0
    while start < len(text):
        piece = text[start : start + CHUNK_SIZE].strip()
        if len(piece) > 30:
            out.append(piece)
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return out


def _detect_role(filename: str) -> str:
    name = Path(filename).name.lower()
    if name == "prompt.md":
        return "prompt"
    if name in {"rubric.md", "rubric.txt", "rubric.pdf"}:
        return "rubric"
    return "file"


# ── RAG helpers ───────────────────────────────────────────────────────────────

def _ingest_chunks(
    chunks: list[str],
    assignment_id: str,
    filename: str,
    role: str,
    domain: str,
    priority: str,
) -> int:
    source_name = f"{_PREFIX}:{assignment_id}/{filename}"
    inserted = 0
    with httpx.Client(timeout=60) as client:
        for i, chunk in enumerate(chunks):
            resp = client.post(
                f"{RAG_BASE}/ingest_text",
                json={
                    "text": chunk,
                    "source_name": source_name,
                    "metadata": {
                        "type": "assignment",
                        "assignment_id": assignment_id,
                        "file_name": filename,
                        "role": role,
                        "domain": domain,
                        "priority": priority,
                        "chunk_index": i,
                        "total_chunks": len(chunks),
                    },
                },
            )
            if resp.status_code == 200:
                inserted += 1
    return inserted


def _search(query: str, assignment_id: Optional[str] = None, limit: int = 12) -> list[dict]:
    """Vector search, then client-side filter to assignment-type chunks."""
    with httpx.Client(timeout=30) as client:
        resp = client.post(f"{RAG_BASE}/search", json={"query": query, "limit": 40})
    if resp.status_code != 200:
        return []
    results = resp.json().get("results", [])
    out = []
    for r in results:
        if r.get("type") != "assignment":
            continue
        sn: str = r.get("source_name", "")
        if assignment_id and not sn.startswith(f"{_PREFIX}:{assignment_id}/"):
            continue
        out.append(r)
        if len(out) >= limit:
            break
    return out


# ── LLM helper ────────────────────────────────────────────────────────────────

def _llm(messages: list[dict], model: Optional[str] = None) -> str:
    headers = {}
    if LITELLM_MASTER_KEY:
        headers["Authorization"] = f"Bearer {LITELLM_MASTER_KEY}"
    with httpx.Client(timeout=180) as client:
        resp = client.post(
            f"{LITELLM_BASE}/v1/chat/completions",
            json={"model": model or ASSIGN_LLM_MODEL, "messages": messages},
            headers=headers,
        )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def _strip_json_fences(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1]
        if raw.startswith("json"):
            raw = raw[4:]
    return raw.strip().rstrip("`").strip()


# ── request models ────────────────────────────────────────────────────────────

class IngestTextBody(BaseModel):
    assignment_id: str = "current"
    text: str
    filename: str = "pasted.txt"
    role: str = ""           # auto-detected from filename if blank
    domain: str = ""
    priority: str = "medium"


class QueryRequest(BaseModel):
    question: str
    assignment_id: Optional[str] = None
    model: Optional[str] = None


class ParseRequest(BaseModel):
    assignment_id: str
    model: Optional[str] = None


# ── routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    rag_ok = False
    try:
        with httpx.Client(timeout=5) as c:
            rag_ok = c.get(f"{RAG_BASE}/health").status_code == 200
    except Exception:
        pass
    return {"ok": True, "rag": rag_ok, "model": ASSIGN_LLM_MODEL}


@app.get("/status")
def status():
    reg = _load_registry()
    return {
        "service": "assignment-api",
        "assignments": len(reg),
        "rag_base": RAG_BASE,
        "litellm_base": LITELLM_BASE,
        "default_model": ASSIGN_LLM_MODEL,
    }


@app.post("/assignments/ingest")
async def ingest(
    files: List[UploadFile] = File(...),
    assignment_id: str = Form("current"),
    domain: str = Form(""),
    priority: str = Form("medium"),
):
    """
    Upload one or more files and index them under an assignment_id.
    Role (prompt | rubric | file) is inferred from the filename.
    """
    reg = _load_registry()
    summary = []
    total_chunks = 0

    for upload in files:
        fname = upload.filename or "unknown"
        data = await upload.read()
        try:
            text = _extract_text(data, fname)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        role = _detect_role(fname)
        chunks = _chunk(text)
        inserted = _ingest_chunks(chunks, assignment_id, fname, role, domain, priority)
        total_chunks += inserted
        summary.append({"file": fname, "role": role, "chunks": inserted})
        _register(assignment_id, domain, priority, fname, reg)

    _save_registry(reg)
    return {
        "assignment_id": assignment_id,
        "files_ingested": summary,
        "chunks_total": total_chunks,
    }


@app.post("/assignments/ingest_text")
def ingest_text(body: IngestTextBody):
    """Paste raw text directly (useful for assignment descriptions copied from a web page)."""
    role = body.role or _detect_role(body.filename)
    chunks = _chunk(body.text)
    if not chunks:
        raise HTTPException(status_code=400, detail="text is empty or too short")

    reg = _load_registry()
    inserted = _ingest_chunks(chunks, body.assignment_id, body.filename, role, body.domain, body.priority)
    _register(body.assignment_id, body.domain, body.priority, body.filename, reg)
    _save_registry(reg)

    return {
        "assignment_id": body.assignment_id,
        "filename": body.filename,
        "role": role,
        "chunks_inserted": inserted,
    }


@app.post("/assignments/ingest_folder")
def ingest_folder(
    folder: str,
    assignment_id: str = "",
    domain: str = "",
    priority: str = "medium",
):
    """
    Ingest all supported files in /assignments/<folder>/ (read-only mount).
    Follows the standard layout: prompt.md, rubric.md, files/*.
    assignment_id defaults to the folder name.
    """
    target = ASSIGN_MOUNT / folder
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Folder not found: {target}")
    if not target.is_dir():
        raise HTTPException(status_code=400, detail=f"Not a directory: {target}")

    aid = assignment_id or folder
    reg = _load_registry()
    summary = []
    total_chunks = 0

    for fpath in sorted(target.rglob("*")):
        if not fpath.is_file():
            continue
        if fpath.suffix.lower() not in SUPPORTED_EXTS:
            continue
        try:
            text = _extract_text(fpath.read_bytes(), fpath.name)
        except Exception:
            continue

        role = _detect_role(fpath.name)
        chunks = _chunk(text)
        inserted = _ingest_chunks(chunks, aid, fpath.name, role, domain, priority)
        total_chunks += inserted
        summary.append({"file": str(fpath.relative_to(ASSIGN_MOUNT)), "role": role, "chunks": inserted})
        _register(aid, domain, priority, fpath.name, reg)

    _save_registry(reg)
    return {
        "assignment_id": aid,
        "folder": str(target),
        "files_ingested": summary,
        "chunks_total": total_chunks,
    }


@app.post("/assignments/query")
def query(req: QueryRequest):
    """
    Retrieve relevant chunks from the assignment context and answer via LLM.
    If assignment_id is provided, restricts context to that assignment only.
    """
    chunks = _search(req.question, req.assignment_id, limit=12)
    if not chunks:
        raise HTTPException(
            status_code=404,
            detail="No assignment context found. Run /assignments/ingest first.",
        )

    context = "\n\n---\n\n".join(
        f"[{r.get('source_name', 'source')}]\n{r['text']}"
        for r in chunks
    )

    reg = _load_registry()
    meta = reg.get(req.assignment_id or "", {})
    domain_hint = f"Domain: {meta['domain']}. " if meta.get("domain") else ""

    answer = _llm(
        [
            {
                "role": "system",
                "content": (
                    "You are an assignment assistant. "
                    f"{domain_hint}"
                    "Use only the provided context — do not add outside information. "
                    "Structure your answer: first restate constraints from rubric/prompt, "
                    "then reason step-by-step. Cite the source file when referencing a requirement."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion:\n{req.question}",
            },
        ],
        model=req.model,
    )

    return {
        "answer": answer,
        "assignment_id": req.assignment_id,
        "context_chunks": len(chunks),
    }


@app.post("/assignments/parse")
def parse(req: ParseRequest):
    """
    Use the LLM to extract a structured JSON schema from ingested assignment content.
    Returns: {assignment_id, goals, constraints, topics, deliverables, rubric}.
    Store this and inject it into future prompts for maximum constraint compliance.
    """
    search_q = f"objectives goals requirements rubric deliverables constraints {req.assignment_id}"
    chunks = _search(search_q, req.assignment_id, limit=15)
    if not chunks:
        raise HTTPException(
            status_code=404,
            detail="No content found for this assignment_id. Ingest files first.",
        )

    context = "\n\n".join(r["text"] for r in chunks)

    raw = _llm(
        [
            {
                "role": "system",
                "content": (
                    "Extract structured assignment information from the text below. "
                    "Return ONLY valid JSON — no prose, no markdown fences — matching this schema exactly:\n"
                    '{"assignment_id":"","goals":["..."],"constraints":["..."],'
                    '"topics":["..."],"deliverables":["..."],'
                    '"rubric":[{"criterion":"","points":0,"description":""}]}'
                ),
            },
            {
                "role": "user",
                "content": f"Assignment ID: {req.assignment_id}\n\nContent:\n{context}",
            },
        ],
        model=req.model,
    )

    raw = _strip_json_fences(raw)
    try:
        parsed = json.loads(raw)
        parsed["assignment_id"] = req.assignment_id
        return parsed
    except json.JSONDecodeError:
        return {"assignment_id": req.assignment_id, "raw": raw, "parse_error": True}


@app.get("/assignments")
def list_assignments():
    return _load_registry()


@app.get("/assignments/{assignment_id}")
def get_assignment(assignment_id: str):
    reg = _load_registry()
    if assignment_id not in reg:
        raise HTTPException(status_code=404, detail=f"Assignment '{assignment_id}' not found")
    return reg[assignment_id]


@app.delete("/assignments/{assignment_id}")
def delete_assignment(assignment_id: str):
    """Remove from registry. Vectors stay in Qdrant but won't surface in filtered queries."""
    reg = _load_registry()
    if assignment_id not in reg:
        raise HTTPException(status_code=404, detail=f"Assignment '{assignment_id}' not found")
    del reg[assignment_id]
    _save_registry(reg)
    return {"deleted": assignment_id}
