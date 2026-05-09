#!/bin/bash
# Complete RAG Worker Test and Fix

set -e

echo "🔍 Checking RAG Worker Status..."
echo ""

# Wait for service to be ready
echo "Waiting for service to start..."
for i in {1..30}; do
    if curl -s http://localhost:9101/health > /dev/null 2>&1; then
        echo "✓ Service is responding"
        break
    fi
    echo -n "."
    sleep 2
done
echo ""

# Check health
echo ""
echo "1. Health Check:"
HEALTH=$(curl -s http://localhost:9101/health)
echo "$HEALTH" | python3 -m json.tool 2>/dev/null || echo "$HEALTH"

# Check if collection has wrong dimensions
POINTS_COUNT=$(echo "$HEALTH" | grep -o '"points_count":[0-9]*' | cut -d':' -f2)
echo ""
echo "   Current points: $POINTS_COUNT"

# Check Qdrant collection
echo ""
echo "2. Checking Qdrant Collection:"
QDRANT_INFO=$(curl -s http://localhost:6333/collections/personal_memory)
CURRENT_DIM=$(echo "$QDRANT_INFO" | grep -o '"size":[0-9]*' | head -1 | cut -d':' -f2)
echo "   Vector dimension: $CURRENT_DIM"
echo "   RAG worker expects: 384"

if [ "$CURRENT_DIM" != "384" ]; then
    echo ""
    echo "⚠️  DIMENSION MISMATCH!"
    echo "   Collection has $CURRENT_DIM dimensions but worker needs 384"
    echo ""
    read -p "   Delete and recreate collection? (yes/no): " -r
    
    if [[ $REPLY =~ ^[Yy]es$ ]]; then
        echo ""
        echo "   Deleting collection..."
        curl -s -X DELETE http://localhost:6333/collections/personal_memory
        
        echo "   Restarting RAG worker..."
        docker compose restart ai-rag-worker
        
        echo "   Waiting for restart..."
        sleep 10
        
        # Wait for health
        for i in {1..20}; do
            if curl -s http://localhost:9101/health > /dev/null 2>&1; then
                break
            fi
            echo -n "."
            sleep 2
        done
        echo ""
        
        echo "   Checking new collection..."
        NEW_INFO=$(curl -s http://localhost:6333/collections/personal_memory)
        NEW_DIM=$(echo "$NEW_INFO" | grep -o '"size":[0-9]*' | head -1 | cut -d':' -f2)
        echo "   New dimension: $NEW_DIM"
    fi
fi

# Test ingestion
echo ""
echo "3. Testing Ingestion:"
echo "   File: /rag/inbox/Cybersecurity_Resume_PenTester_Analyst.pdf"
echo ""

RESULT=$(curl -s -X POST http://localhost:9101/ingest_path \
  -H 'Content-Type: application/json' \
  -d '{"path":"/rag/inbox/Cybersecurity_Resume_PenTester_Analyst.pdf"}')

echo "$RESULT" | python3 -m json.tool 2>/dev/null || echo "$RESULT"

# Check if successful
if echo "$RESULT" | grep -q '"status":"success"'; then
    echo ""
    echo "✅ INGESTION SUCCESSFUL!"
    
    # Get stats
    echo ""
    echo "4. Collection Stats:"
    curl -s http://localhost:9101/stats | python3 -m json.tool
    
    # Test search
    echo ""
    echo "5. Testing Search:"
    curl -s -X POST http://localhost:9101/search \
      -H 'Content-Type: application/json' \
      -d '{"query":"penetration testing","limit":3}' | python3 -m json.tool | head -50
    
    echo ""
    echo "════════════════════════════════════════════════════════"
    echo "✅ RAG WORKER IS FULLY OPERATIONAL!"
    echo "════════════════════════════════════════════════════════"
    echo ""
    echo "Your resume has been ingested and is searchable."
    echo ""
    echo "Next: Process more files"
    echo "  cp ~/Documents/*.pdf ~/ai-os/rag/inbox/"
    echo "  # Files will auto-process"
    
else
    echo ""
    echo "❌ Ingestion failed. Check the error above."
    echo ""
    echo "Common fixes:"
    echo "  1. Dimension mismatch → Run this script again and choose 'yes'"
    echo "  2. File not found → Check: docker exec ai-rag-worker ls /rag/inbox/"
    echo "  3. Service not ready → Wait 30 seconds and try again"
    echo ""
    echo "View logs:"
    echo "  docker compose logs ai-rag-worker --tail 50"
fi
