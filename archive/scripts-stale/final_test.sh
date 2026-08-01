#!/bin/bash
# Final RAG Worker Test

echo "🔍 RAG Worker Final Test"
echo ""

# Check where the file is
echo "1. Checking file locations..."
echo ""
echo "Inbox:"
ls -lh ~/ai-os/rag/inbox/ 2>/dev/null | grep -v "^total" || echo "  (empty)"

echo ""
echo "Processed:"
ls -lh ~/ai-os/rag/processed/ 2>/dev/null | grep -v "^total" || echo "  (empty)"

echo ""
echo "Failed:"
ls -lh ~/ai-os/rag/failed/ 2>/dev/null | grep -v "^total" || echo "  (empty)"

# Check if file exists in container
echo ""
echo "2. File visibility in container:"
docker exec ai-rag-worker ls -la /rag/inbox/ 2>/dev/null | grep "\.pdf"

# Check service health
echo ""
echo "3. Service health:"
curl -s http://localhost:9101/health | python3 -m json.tool

# Current stats
echo ""
echo "4. Current stats:"
curl -s http://localhost:9101/stats | python3 -m json.tool

# Try ingestion
echo ""
echo "5. Attempting ingestion..."
echo ""

# Find PDF file
PDF_FILE=$(docker exec ai-rag-worker find /rag/inbox -name "*.pdf" -type f | head -1)

if [ -z "$PDF_FILE" ]; then
    echo "❌ No PDF found in /rag/inbox/"
    echo ""
    echo "Let's create a test file:"
    echo "Test content for RAG ingestion system" > ~/ai-os/rag/inbox/test_rag.txt
    echo "✓ Created test_rag.txt"
    PDF_FILE="/rag/inbox/test_rag.txt"
fi

echo "Ingesting: $PDF_FILE"
echo ""

RESULT=$(curl -s -X POST http://localhost:9101/ingest_path \
  -H 'Content-Type: application/json' \
  -d "{\"path\":\"$PDF_FILE\"}")

echo "$RESULT" | python3 -m json.tool 2>/dev/null || echo "$RESULT"

# Check if successful
if echo "$RESULT" | grep -q '"status":"success"'; then
    echo ""
    echo "✅ SUCCESS!"
    echo ""
    echo "6. Updated stats:"
    curl -s http://localhost:9101/stats | python3 -m json.tool
    
    echo ""
    echo "7. Testing search:"
    curl -s -X POST http://localhost:9101/search \
      -H 'Content-Type: application/json' \
      -d '{"query":"test","limit":3}' | python3 -m json.tool
    
    echo ""
    echo "════════════════════════════════════════════════════════"
    echo "✅ RAG WORKER IS OPERATIONAL!"
    echo "════════════════════════════════════════════════════════"
else
    echo ""
    echo "❌ Ingestion failed. Checking logs..."
    docker compose logs ai-rag-worker --tail 20
fi
