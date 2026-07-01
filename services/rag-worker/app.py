from __future__ import annotations

import os
import time
import uuid
import shutil
from pathlib import Path
from typing import List
from pydantic import BaseModel

from fastapi import FastAPI, UploadFile, File, HTTPException
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance, PointStruct

# Configuration
QDRANT_URL = os.getenv("QDRANT_URL", "http://ai-qdrant:6333")
COLLECTION = os.getenv("QDRANT_COLLECTION", "personal_memory")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

RAG_ROOT = Path(os.getenv("RAG_ROOT", "/rag"))
INBOX_DIR = RAG_ROOT / "inbox"
PROCESSED_DIR = RAG_ROOT / "processed"
FAILED_DIR = RAG_ROOT / "failed"

app = FastAPI(title="AI-OS RAG Worker", version="1.0.0")

class IngestPathRequest(BaseModel):
    path: str

class SearchRequest(BaseModel):
    query: str
    limit: int = 5

class IngestTextRequest(BaseModel):
    text: str
    source_name: str = "memory"
    metadata: dict = {}

# Init
print(f"Loading embedding model: {EMBED_MODEL}...")
embedder = SentenceTransformer(EMBED_MODEL, trust_remote_code=True)
print(f"Embedding dimension: {embedder.get_sentence_embedding_dimension()}")
qdrant = QdrantClient(url=QDRANT_URL)

def _ensure_dirs() -> None:
    INBOX_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FAILED_DIR.mkdir(parents=True, exist_ok=True)

def _ensure_collection() -> None:
    dim = embedder.get_sentence_embedding_dimension()
    existing = {c.name for c in qdrant.get_collections().collections}
    if COLLECTION not in existing:
        print(f"Creating collection '{COLLECTION}' with {dim} dimensions...")
        qdrant.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
    else:
        print(f"Collection '{COLLECTION}' already exists")

@app.on_event("startup")
def on_startup():
    _ensure_dirs()
    _ensure_collection()
    print(f"RAG Worker ready! Qdrant: {QDRANT_URL}, Collection: {COLLECTION}")

def extract_text_from_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages).strip()

def extract_text_from_txt(path: Path) -> str:
    return path.read_text(encoding='utf-8', errors='ignore')

def extract_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == '.pdf':
        return extract_text_from_pdf(path)
    elif ext in ['.txt', '.md', '.csv', '.json', '.html']:
        return extract_text_from_txt(path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

def chunk_text(text: str) -> List[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return [c.strip() for c in splitter.split_text(text) if c.strip()]

def upsert_chunks(chunks: List[str], source_name: str, source_path: str) -> int:
    vectors = embedder.encode(chunks, show_progress_bar=False)
    points = []
    for idx, (chunk, vector) in enumerate(zip(chunks, vectors)):
        points.append(
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector.tolist(),
                payload={
                    "text": chunk,
                    "source_name": source_name,
                    "source_path": source_path,
                    "chunk_index": idx,
                    "total_chunks": len(chunks),
                    "created_at": time.time(),
                },
            )
        )
    qdrant.upsert(collection_name=COLLECTION, points=points)
    return len(points)

@app.get("/health")
def health():
    try:
        col_info = qdrant.get_collection(COLLECTION)
        return {
            "ok": True,
            "qdrant": "reachable",
            "collection": COLLECTION,
            "model": EMBED_MODEL,
            "embedding_dim": embedder.get_sentence_embedding_dimension(),
            "points_count": col_info.points_count
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}

@app.post("/ingest_path")
def ingest_path(request: IngestPathRequest):
    """Ingest file from shared volume"""
    p = Path(request.path)
    
    # Simple security: must start with /rag
    if not str(p).startswith('/rag'):
        raise HTTPException(status_code=400, detail="Path must be under /rag")
    
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {p}")
    
    try:
        print(f"Processing: {p.name}")
        
        # Extract
        text = extract_text(p)
        if not text or len(text.strip()) < 10:
            raise RuntimeError("No meaningful text extracted")
        
        # Chunk
        chunks = chunk_text(text)
        if not chunks:
            raise RuntimeError("No chunks created")
        
        print(f"  {len(text)} chars → {len(chunks)} chunks")
        
        # Embed & insert
        inserted = upsert_chunks(chunks, p.name, str(p))
        
        # Move to processed
        if str(INBOX_DIR) in str(p.parent):
            dest = PROCESSED_DIR / p.name
            if dest.exists():
                dest = PROCESSED_DIR / f"{p.stem}_{uuid.uuid4().hex[:8]}{p.suffix}"
            shutil.move(str(p), str(dest))
            stored_as = str(dest)
        else:
            stored_as = str(p)
        
        print(f"  ✓ {inserted} vectors → {stored_as}")
        
        return {
            "status": "success",
            "file": p.name,
            "text_length": len(text),
            "chunks": len(chunks),
            "inserted": inserted,
            "stored_as": stored_as
        }
    
    except Exception as e:
        print(f"  ✗ Error: {e}")
        # Move to failed
        try:
            if p.exists() and str(INBOX_DIR) in str(p.parent):
                dest = FAILED_DIR / p.name
                if dest.exists():
                    dest = FAILED_DIR / f"{p.stem}_{uuid.uuid4().hex[:8]}{p.suffix}"
                shutil.move(str(p), str(dest))
        except Exception:
            pass
        raise HTTPException(status_code=500, detail=f"Ingest failed: {e}")

@app.post("/ingest")
async def ingest_upload(file: UploadFile = File(...)):
    """Upload file directly"""
    filename = file.filename or "unknown"
    ext = Path(filename).suffix.lower()
    
    if ext not in ['.pdf', '.txt', '.md', '.csv', '.json', '.html']:
        raise HTTPException(status_code=400, detail=f"Unsupported: {ext}")
    
    tmp_path = INBOX_DIR / f"upload_{uuid.uuid4().hex}_{filename}"
    
    try:
        with tmp_path.open("wb") as f:
            f.write(await file.read())
        return ingest_path(IngestPathRequest(path=str(tmp_path)))
    except Exception as e:
        if tmp_path.exists():
            try:
                shutil.move(str(tmp_path), str(FAILED_DIR / tmp_path.name))
            except Exception:
                pass
        raise HTTPException(status_code=500, detail=f"Upload failed: {e}")

@app.post("/search")
def search(request: SearchRequest):
    """Vector search"""
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query required")
    
    query_vector = embedder.encode([request.query], show_progress_bar=False)[0]
    
    hits = qdrant.search(
        collection_name=COLLECTION,
        query_vector=query_vector.tolist(),
        limit=max(1, min(request.limit, 20)),
        with_payload=True,
    )
    
    results = []
    for h in hits:
        payload = h.payload or {}
        results.append({
            "id": str(h.id),
            "score": h.score,
            "text": payload.get("text", "")[:500],
            "source_name": payload.get("source_name", ""),
            "type": payload.get("type", "document"),
            "chunk_index": payload.get("chunk_index", 0),
            "created_at": payload.get("created_at"),
        })
    
    return {"query": request.query, "limit": request.limit, "results": results}

@app.post("/ingest_text")
def ingest_text(request: IngestTextRequest):
    """Embed and upsert a raw text snippet with arbitrary metadata.

    Used by the orchestrator's fusion memory layer to persist short
    memories (job summaries, notes, decisions) without writing a file.
    Returns the qdrant point id so callers can cross-reference it.
    """
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text required")

    vector = embedder.encode([text], show_progress_bar=False)[0]
    point_id = str(uuid.uuid4())
    payload = {
        "text": text,
        "source_name": request.source_name,
        "type": request.metadata.get("type", "memory"),
        "created_at": time.time(),
    }
    # Merge caller metadata without clobbering the reserved keys above.
    for k, v in request.metadata.items():
        payload.setdefault(k, v)

    qdrant.upsert(
        collection_name=COLLECTION,
        points=[PointStruct(id=point_id, vector=vector.tolist(), payload=payload)],
    )
    return {"status": "success", "id": point_id, "source_name": request.source_name}


@app.get("/stats")
def stats():
    """Collection stats"""
    try:
        col_info = qdrant.get_collection(COLLECTION)
        return {
            "collection": COLLECTION,
            "points_count": col_info.points_count,
            "vectors_count": col_info.vectors_count,
            "status": col_info.status
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Serve web interface
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from pathlib import Path
from starlette.staticfiles import StaticFiles

static_dir = Path("/app/static")
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
def read_root():
    return FileResponse("/app/static/index.html")
