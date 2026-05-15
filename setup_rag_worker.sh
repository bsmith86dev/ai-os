#!/usr/bin/env bash
# RAG Worker Setup - Adapted for Brandon's ai-os environment
# Creates a dedicated Python service for document ingestion

set -Eeuo pipefail

cd "$(dirname "$0")"

if [[ ! -f docker-compose.yml ]]; then
  echo "ERROR: docker-compose.yml not found in $(pwd)"
  exit 1
fi

STAMP="$(date +%Y%m%d-%H%M%S)"
cp -a docker-compose.yml "docker-compose.yml.bak.${STAMP}"
echo "[OK] Backed up docker-compose.yml -> docker-compose.yml.bak.${STAMP}"

# ------------------------------------------------------------------------------
# Create shared rag folders on host
# ------------------------------------------------------------------------------
mkdir -p rag/inbox rag/processed rag/failed
echo "[OK] Created ./rag/{inbox,processed,failed}"

# ------------------------------------------------------------------------------
# Create rag-worker service files
# ------------------------------------------------------------------------------
mkdir -p rag-worker

cat > rag-worker/requirements.txt << 'REQ'
fastapi==0.115.6
uvicorn[standard]==0.34.0
pypdf==6.6.0
langchain-text-splitters==0.3.5
qdrant-client==1.13.2
python-multipart==0.0.20
sentence-transformers==3.3.1
REQ

cat > rag-worker/Dockerfile << 'DOCKER'
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install poppler-utils for PDF processing
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      poppler-utils \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY app.py /app/app.py

EXPOSE 9001
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "9001"]
DOCKER

cat > rag-worker/app.py << 'PY'
from __future__ import annotations

import os
import uuid
import shutil
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance, PointStruct

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------
QDRANT_URL = os.getenv("QDRANT_URL", "http://ai-qdrant:6333")
COLLECTION = os.getenv("QDRANT_COLLECTION", "personal_memory")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Chunking defaults
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# Shared folder
RAG_ROOT = Path(os.getenv("RAG_ROOT", "/rag"))
INBOX_DIR = RAG_ROOT / "inbox"
PROCESSED_DIR = RAG_ROOT / "processed"
FAILED_DIR = RAG_ROOT / "failed"

app = FastAPI(title="AI-OS RAG Worker", version="1.0.0")

# ------------------------------------------------------------------------------
# Init clients
# ------------------------------------------------------------------------------
print(f"Loading embedding model: {EMBED_MODEL}...")
embedder = SentenceTransformer(EMBED_MODEL)
print(f"Embedding dimension: {embedder.get_sentence_embedding_dimension()}")

qdrant = QdrantClient(url=QDRANT_URL)

def _ensure_dirs() -> None:
    INBOX_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FAILED_DIR.mkdir(parents=True, exist_ok=True)

def _embedding_dim() -> int:
    return embedder.get_sentence_embedding_dimension()

def _ensure_collection() -> None:
    dim = _embedding_dim()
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

# ------------------------------------------------------------------------------
# Text extraction
# ------------------------------------------------------------------------------
def extract_text_from_pdf(path: Path) -> str:
    """Extract text from PDF using pypdf"""
    try:
        reader = PdfReader(str(path))
        pages = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                pages.append(text)
        return "\n".join(pages).strip()
    except Exception as e:
        raise RuntimeError(f"PDF extraction failed: {e}")

def extract_text_from_txt(path: Path) -> str:
    """Extract text from plain text file"""
    return path.read_text(encoding='utf-8', errors='ignore')

def extract_text(path: Path) -> str:
    """Route to appropriate extractor based on file type"""
    ext = path.suffix.lower()
    
    if ext == '.pdf':
        return extract_text_from_pdf(path)
    elif ext in ['.txt', '.md', '.csv', '.json', '.html']:
        return extract_text_from_txt(path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

# ------------------------------------------------------------------------------
# Chunking and embedding
# ------------------------------------------------------------------------------
def chunk_text(text: str) -> List[str]:
    """Split text into overlapping chunks"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = [c.strip() for c in splitter.split_text(text) if c.strip()]
    return chunks

def upsert_chunks(chunks: List[str], source_name: str, source_path: str) -> int:
    """Embed chunks and insert into Qdrant"""
    # Generate embeddings
    vectors = embedder.encode(chunks, show_progress_bar=False)

    # Create points
    points: List[PointStruct] = []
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
                },
            )
        )

    # Upsert to Qdrant
    qdrant.upsert(collection_name=COLLECTION, points=points)
    return len(points)

# ------------------------------------------------------------------------------
# API Endpoints
# ------------------------------------------------------------------------------
@app.get("/health")
def health():
    """Health check endpoint"""
    try:
        collections = qdrant.get_collections()
        col_info = qdrant.get_collection(COLLECTION)
        return {
            "ok": True,
            "qdrant": "reachable",
            "collection": COLLECTION,
            "model": EMBED_MODEL,
            "embedding_dim": _embedding_dim(),
            "points_count": col_info.points_count
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}

@app.post("/ingest_path")
def ingest_path(path: str):
    """
    Ingest a file that already exists on shared volume.
    This is the main endpoint n8n will call.
    
    Example: {"path": "/rag/inbox/resume.pdf"}
    """
    p = Path(path)

    # Security: enforce that path is inside RAG_ROOT
    try:
        p_abs = p.resolve()
        root_abs = RAG_ROOT.resolve()
        if root_abs not in p_abs.parents and p_abs != root_abs:
            raise HTTPException(status_code=400, detail=f"Path must be under {RAG_ROOT}")
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="File not found")

    if not p_abs.exists():
        raise HTTPException(status_code=404, detail="File not found")

    # Process the file
    try:
        print(f"Processing: {p_abs.name}")
        
        # Extract text
        text = extract_text(p_abs)
        if not text or len(text.strip()) < 10:
            raise RuntimeError("No meaningful text extracted")

        # Chunk text
        chunks = chunk_text(text)
        if not chunks:
            raise RuntimeError("Chunking produced 0 chunks")

        print(f"  Extracted {len(text)} chars, created {len(chunks)} chunks")

        # Embed and insert
        inserted = upsert_chunks(chunks, source_name=p_abs.name, source_path=str(p_abs))

        # Move to processed if it's in inbox
        if INBOX_DIR.resolve() in p_abs.parents:
            dest = PROCESSED_DIR / p_abs.name
            # Handle duplicates
            if dest.exists():
                dest = PROCESSED_DIR / f"{p_abs.stem}_{uuid.uuid4().hex[:8]}{p_abs.suffix}"
            shutil.move(str(p_abs), str(dest))
            stored_as = str(dest)
        else:
            stored_as = str(p_abs)

        print(f"  ✓ Inserted {inserted} vectors, moved to {stored_as}")

        return {
            "status": "success",
            "file": p_abs.name,
            "text_length": len(text),
            "chunks": len(chunks),
            "inserted": inserted,
            "stored_as": stored_as
        }

    except Exception as e:
        print(f"  ✗ Error: {e}")
        # Move to failed
        try:
            if p_abs.exists() and INBOX_DIR.resolve() in p_abs.parents:
                dest = FAILED_DIR / p_abs.name
                if dest.exists():
                    dest = FAILED_DIR / f"{p_abs.stem}_{uuid.uuid4().hex[:8]}{p_abs.suffix}"
                shutil.move(str(p_abs), str(dest))
        except Exception:
            pass
        raise HTTPException(status_code=500, detail=f"Ingest failed: {e}")

@app.post("/ingest")
async def ingest_upload(file: UploadFile = File(...)):
    """
    Upload a file directly to this service.
    For manual testing. n8n should use /ingest_path instead.
    """
    # Determine file type
    filename = file.filename or "unknown"
    ext = Path(filename).suffix.lower()
    
    if ext not in ['.pdf', '.txt', '.md', '.csv', '.json', '.html']:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")

    tmp_path = INBOX_DIR / f"upload_{uuid.uuid4().hex}_{filename}"
    
    try:
        # Save uploaded file
        with tmp_path.open("wb") as f:
            content = await file.read()
            f.write(content)

        # Use ingest_path to process it
        result = ingest_path(str(tmp_path))
        return result

    except Exception as e:
        # Cleanup on error
        if tmp_path.exists():
            try:
                dest = FAILED_DIR / tmp_path.name
                shutil.move(str(tmp_path), str(dest))
            except Exception:
                pass
        raise HTTPException(status_code=500, detail=f"Upload ingest failed: {e}")

@app.post("/search")
def search(query: str, limit: int = 5):
    """
    Vector search endpoint for testing.
    
    Example: /search?query=cybersecurity&limit=3
    """
    if not query.strip():
        raise HTTPException(status_code=400, detail="Query is required")

    # Generate query embedding
    query_vector = embedder.encode([query], show_progress_bar=False)[0]

    # Search Qdrant
    hits = qdrant.search(
        collection_name=COLLECTION,
        query_vector=query_vector.tolist(),
        limit=max(1, min(limit, 20)),
        with_payload=True,
    )

    results = []
    for h in hits:
        payload = h.payload or {}
        results.append({
            "score": h.score,
            "text": payload.get("text", "")[:500],  # Truncate for readability
            "source_name": payload.get("source_name", ""),
            "source_path": payload.get("source_path", ""),
            "chunk_index": payload.get("chunk_index", 0),
        })

    return {"query": query, "limit": limit, "results": results}

@app.get("/stats")
def stats():
    """Get collection statistics"""
    try:
        col_info = qdrant.get_collection(COLLECTION)
        return {
            "collection": COLLECTION,
            "points_count": col_info.points_count,
            "vectors_count": col_info.vectors_count,
            "indexed_vectors_count": col_info.indexed_vectors_count,
            "status": col_info.status
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
PY

echo "[OK] Created rag-worker/{Dockerfile,requirements.txt,app.py}"

# ------------------------------------------------------------------------------
# Patch docker-compose.yml - Updated for ai-network
# ------------------------------------------------------------------------------
python3 - << 'PY'
import re
from pathlib import Path

p = Path("docker-compose.yml")
s = p.read_text()

def has_service(name: str) -> bool:
    return re.search(rf"(?m)^\s{{2}}{re.escape(name)}\s*:\s*$", s) is not None

# Use ai-network (Brandon's network name)
net_name = "ai-network"

# Insert ai-rag-worker service if missing
if not has_service("ai-rag-worker"):
    m = re.search(r"(?m)^services:\s*$", s)
    if not m:
        raise SystemExit("No top-level 'services:' found in docker-compose.yml")

    # Find insertion point (before networks: or volumes: or end)
    insert_pos = len(s)
    m_end = re.search(r"(?m)^(networks|volumes)\s*:\s*$", s)
    if m_end:
        insert_pos = m_end.start()

    service = f"""
  ai-rag-worker:
    build: ./rag-worker
    container_name: ai-rag-worker
    restart: unless-stopped
    environment:
      - QDRANT_URL=http://ai-qdrant:6333
      - QDRANT_COLLECTION=personal_memory
      - EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
      - RAG_ROOT=/rag
      - CHUNK_SIZE=1000
      - CHUNK_OVERLAP=150
    depends_on:
      - ai-qdrant
    ports:
      - "9001:9001"
    volumes:
      - ./rag:/rag
    networks:
      - {net_name}
"""
    s = s[:insert_pos].rstrip() + "\n" + service + "\n" + s[insert_pos:].lstrip()
    print("[OK] Added ai-rag-worker service")
else:
    print("[SKIP] ai-rag-worker service already exists")

# Add ./rag mount to ai-n8n if not present
if has_service("ai-n8n"):
    m = re.search(r"(?ms)^\s{2}ai-n8n\s*:\s*\n(.*?)(?=^\s{2}[A-Za-z0-9_.-]+\s*:\s*$|\Z)", s)
    if m:
        block = m.group(0)
        if "./rag:/rag" not in block:
            # Add volumes entry
            if re.search(r"(?m)^\s{4}volumes\s*:\s*$", block):
                block2 = re.sub(r"(?m)(^\s{4}volumes\s*:\s*$)", r"\1\n      - ./rag:/rag", block, count=1)
            else:
                # Add volumes section before networks
                if re.search(r"(?m)^\s{4}networks\s*:\s*$", block):
                    block2 = re.sub(r"(?m)^\s{4}networks\s*:\s*$", "    volumes:\n      - ./rag:/rag\n    networks:", block, count=1)
                else:
                    block2 = block.rstrip() + "\n    volumes:\n      - ./rag:/rag\n"
            s = s.replace(block, block2)
            print("[OK] Added ./rag:/rag mount to ai-n8n")
        else:
            print("[SKIP] ai-n8n already has ./rag mount")

p.write_text(s)
PY

echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║  RAG Worker Setup Complete!                             ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""
echo "Next steps:"
echo ""
echo "1. Build and start the RAG worker:"
echo "   docker compose up -d --build ai-rag-worker"
echo ""
echo "2. Check health:"
echo "   curl http://localhost:9001/health"
echo ""
echo "3. Test ingestion:"
echo "   curl -X POST http://localhost:9001/ingest_path \\"
echo "     -H 'Content-Type: application/json' \\"
echo "     -d '{\"path\":\"/rag/inbox/Cybersecurity_Resume_PenTester_Analyst.pdf\"}'"
echo ""
echo "4. Test search:"
echo "   curl 'http://localhost:9001/search?query=cybersecurity&limit=3'"
echo ""
echo "5. View stats:"
echo "   curl http://localhost:9001/stats"
echo ""
