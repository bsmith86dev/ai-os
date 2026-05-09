#!/bin/bash
# Quick fix for RAG worker issues

set -e

echo "🔍 Diagnosing RAG Worker Setup..."
echo ""

# Check 1: File visibility
echo "1. Checking file visibility..."
echo "   On host:"
ls -la ~/ai-os/rag/inbox/ 2>/dev/null || echo "   ❌ Directory not found on host"

echo ""
echo "   In container:"
docker exec ai-rag-worker ls -la /rag/inbox/ 2>/dev/null || echo "   ❌ Can't access container directory"

# Check 2: Collection dimensions
echo ""
echo "2. Checking Qdrant collection dimensions..."
COLLECTION_INFO=$(curl -s http://localhost:6333/collections/personal_memory)
CURRENT_DIM=$(echo "$COLLECTION_INFO" | grep -o '"size":[0-9]*' | head -1 | cut -d':' -f2)
echo "   Current collection dimension: ${CURRENT_DIM}"
echo "   RAG worker expects: 384"

if [ "$CURRENT_DIM" != "384" ]; then
    echo ""
    echo "⚠️  DIMENSION MISMATCH DETECTED!"
    echo ""
    echo "Your collection has ${CURRENT_DIM} dimensions but RAG worker uses 384."
    echo "This MUST be fixed or insertions will fail."
    echo ""
    read -p "Delete and recreate collection? (yes/no): " -r
    
    if [[ $REPLY =~ ^[Yy]es$ ]]; then
        echo "Deleting collection..."
        curl -X DELETE http://localhost:6333/collections/personal_memory
        
        echo "Restarting RAG worker to recreate collection..."
        docker compose restart ai-rag-worker
        
        sleep 5
        echo "Checking new collection..."
        curl -s http://localhost:6333/collections/personal_memory | grep -o '"size":[0-9]*'
    fi
fi

# Check 3: Test health endpoint
echo ""
echo "3. Testing health endpoint..."
HEALTH=$(curl -s http://localhost:9001/health)
echo "$HEALTH"

# Check 4: Verify file path
echo ""
echo "4. Testing file path resolution..."
docker exec ai-rag-worker python3 -c "
from pathlib import Path
inbox = Path('/rag/inbox')
if inbox.exists():
    print(f'✓ /rag/inbox exists')
    files = list(inbox.glob('*'))
    print(f'  Files found: {len(files)}')
    for f in files:
        print(f'  - {f.name}')
else:
    print('✗ /rag/inbox does not exist in container!')
"

echo ""
echo "5. Suggested test command:"
echo ""
echo "If files are visible in container, try:"
echo 'curl -X POST http://localhost:9001/ingest_path \'
echo '  -H "Content-Type: application/json" \'
echo '  -d "{\"path\":\"/rag/inbox/Cybersecurity_Resume_PenTester_Analyst.pdf\"}"'
echo ""
echo "Or test with direct upload:"
echo 'curl -X POST http://localhost:9001/ingest \'
echo '  -F "file=@rag/inbox/Cybersecurity_Resume_PenTester_Analyst.pdf"'
