#!/bin/bash
# Complete RAG System Setup

set -e

echo "╔══════════════════════════════════════════════════════════╗"
echo "║  Personal Memory RAG System - Complete Setup            ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

# Step 1: Ingest your actual resume
echo "📄 Step 1: Ingesting Your Resume"
echo "─────────────────────────────────────────────────────────"

# Move resume back from failed to inbox
if [ -f ~/ai-os/rag/failed/Cybersecurity_Resume_PenTester_Analyst.pdf ]; then
    echo "Moving resume from failed back to inbox..."
    mv ~/ai-os/rag/failed/Cybersecurity_Resume_PenTester_Analyst.pdf ~/ai-os/rag/inbox/
    echo "✓ Resume moved to inbox"
else
    echo "Resume not in failed folder, checking other locations..."
    if [ -f ~/ai-os/rag/processed/Cybersecurity_Resume_PenTester_Analyst.pdf ]; then
        echo "✓ Resume already processed"
    fi
fi

# Wait for file to be visible
sleep 2

# Check if file is in inbox
if [ -f ~/ai-os/rag/inbox/Cybersecurity_Resume_PenTester_Analyst.pdf ]; then
    echo ""
    echo "Ingesting resume..."
    RESULT=$(curl -s -X POST http://localhost:9101/ingest_path \
      -H 'Content-Type: application/json' \
      -d '{"path":"/rag/inbox/Cybersecurity_Resume_PenTester_Analyst.pdf"}')
    
    if echo "$RESULT" | grep -q '"status":"success"'; then
        echo "✅ Resume ingested successfully!"
        CHUNKS=$(echo "$RESULT" | grep -o '"chunks":[0-9]*' | cut -d':' -f2)
        echo "   Created $CHUNKS searchable chunks"
    else
        echo "⚠️  Resume ingestion had issues:"
        echo "$RESULT" | python3 -m json.tool 2>/dev/null || echo "$RESULT"
    fi
else
    echo "⚠️  Resume file not found in inbox"
fi

# Step 2: Create query interface
echo ""
echo "🔍 Step 2: Creating Query Interface"
echo "─────────────────────────────────────────────────────────"

cat > ~/ai-os/query_memory.py << 'PYTHON'
#!/usr/bin/env python3
"""
Quick query interface for Personal Memory RAG system
Usage: ./query_memory.py "your search query"
"""

import sys
import requests
import json

RAG_WORKER_URL = "http://localhost:9101"

def search(query: str, limit: int = 5):
    """Search the RAG memory"""
    response = requests.post(
        f"{RAG_WORKER_URL}/search",
        json={"query": query, "limit": limit},
        timeout=30
    )
    response.raise_for_status()
    return response.json()

def get_stats():
    """Get collection statistics"""
    response = requests.get(f"{RAG_WORKER_URL}/stats", timeout=10)
    response.raise_for_status()
    return response.json()

def main():
    if len(sys.argv) < 2:
        print("Usage: ./query_memory.py \"your search query\"")
        print("\nExamples:")
        print("  ./query_memory.py \"penetration testing experience\"")
        print("  ./query_memory.py \"AWS cloud security\"")
        print("  ./query_memory.py \"SIEM configuration\"")
        print("\nOr get stats:")
        print("  ./query_memory.py --stats")
        sys.exit(1)
    
    if sys.argv[1] == "--stats":
        stats = get_stats()
        print(json.dumps(stats, indent=2))
        return
    
    query = " ".join(sys.argv[1:])
    print(f"🔍 Searching for: {query}\n")
    
    results = search(query, limit=5)
    
    if not results["results"]:
        print("No results found.")
        return
    
    print(f"Found {len(results['results'])} results:\n")
    
    for i, result in enumerate(results["results"], 1):
        print(f"{'═' * 70}")
        print(f"Result #{i} (Score: {result['score']:.4f})")
        print(f"Source: {result['source_name']}")
        print(f"Chunk: {result['chunk_index']}")
        print(f"{'─' * 70}")
        print(result['text'])
        print()

if __name__ == "__main__":
    main()
PYTHON

chmod +x ~/ai-os/query_memory.py
echo "✓ Created query_memory.py"

# Step 3: Integration helper for job automation
echo ""
echo "🤖 Step 3: Job Automation Integration"
echo "─────────────────────────────────────────────────────────"

cat > ~/ai-os/job-automation/rag_integration.py << 'PYTHON'
"""
RAG Memory Integration for Job Automation
Use this to search your resume/docs during job application process
"""

import requests
from typing import List, Dict

RAG_WORKER_URL = "http://localhost:9101"

def search_experience(query: str, limit: int = 3) -> List[Dict]:
    """
    Search for relevant experience in your ingested documents
    
    Args:
        query: Job description or keywords to search for
        limit: Max number of results
        
    Returns:
        List of relevant text chunks with scores
    """
    try:
        response = requests.post(
            f"{RAG_WORKER_URL}/search",
            json={"query": query, "limit": limit},
            timeout=30
        )
        response.raise_for_status()
        return response.json()["results"]
    except Exception as e:
        print(f"Warning: RAG search failed: {e}")
        return []

def get_relevant_skills(job_description: str) -> str:
    """
    Extract relevant skills/experience from your docs based on job description
    
    Args:
        job_description: The job posting text
        
    Returns:
        Formatted string of relevant experience
    """
    results = search_experience(job_description, limit=5)
    
    if not results:
        return ""
    
    # Format results
    relevant_exp = []
    for result in results:
        if result["score"] > 0.3:  # Only include relevant matches
            relevant_exp.append(result["text"])
    
    return "\n\n".join(relevant_exp)

def ingest_document(filepath: str) -> Dict:
    """
    Ingest a new document into RAG memory
    
    Args:
        filepath: Path to file in /rag/inbox/
        
    Returns:
        Ingestion result
    """
    try:
        response = requests.post(
            f"{RAG_WORKER_URL}/ingest_path",
            json={"path": filepath},
            timeout=60
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        return {"status": "error", "message": str(e)}

# Example usage in your job automation:
"""
from rag_integration import search_experience, get_relevant_skills

# When generating a resume for a job:
job_desc = "SOC Analyst position requiring SIEM experience..."

# Get relevant experience
relevant_exp = get_relevant_skills(job_desc)

# Use in your LLM prompt:
prompt = f'''
Job Description:
{job_desc}

Relevant Experience from Candidate's Background:
{relevant_exp}

Generate a tailored resume highlighting the most relevant experience...
'''
"""
PYTHON

echo "✓ Created job-automation/rag_integration.py"

# Step 4: Create simple web interface (optional)
echo ""
echo "🌐 Step 4: Creating Web Query Interface"
echo "─────────────────────────────────────────────────────────"

mkdir -p ~/ai-os/rag-worker/static

cat > ~/ai-os/rag-worker/static/index.html << 'HTML'
<!DOCTYPE html>
<html>
<head>
    <title>Personal Memory Search</title>
    <style>
        body {
            font-family: system-ui, -apple-system, sans-serif;
            max-width: 900px;
            margin: 40px auto;
            padding: 20px;
            background: #0a0e27;
            color: #e0e0e0;
        }
        h1 { color: #4fc3f7; }
        .search-box {
            display: flex;
            gap: 10px;
            margin: 20px 0;
        }
        input {
            flex: 1;
            padding: 12px;
            font-size: 16px;
            border: 2px solid #4fc3f7;
            background: #1a1f3a;
            color: #e0e0e0;
            border-radius: 4px;
        }
        button {
            padding: 12px 24px;
            background: #4fc3f7;
            color: #0a0e27;
            border: none;
            border-radius: 4px;
            cursor: pointer;
            font-size: 16px;
            font-weight: bold;
        }
        button:hover { background: #29b6f6; }
        .result {
            background: #1a1f3a;
            border-left: 4px solid #4fc3f7;
            padding: 15px;
            margin: 15px 0;
            border-radius: 4px;
        }
        .score {
            color: #4fc3f7;
            font-weight: bold;
        }
        .source {
            color: #81c784;
            font-size: 14px;
            margin-bottom: 8px;
        }
        .text {
            line-height: 1.6;
            color: #e0e0e0;
        }
        .stats {
            background: #1a1f3a;
            padding: 15px;
            border-radius: 4px;
            margin-bottom: 20px;
            border: 1px solid #4fc3f7;
        }
    </style>
</head>
<body>
    <h1>🧠 Personal Memory Search</h1>
    
    <div class="stats" id="stats">Loading stats...</div>
    
    <div class="search-box">
        <input type="text" id="query" placeholder="Search your documents..." />
        <button onclick="search()">Search</button>
    </div>
    
    <div id="results"></div>
    
    <script>
        // Load stats
        fetch('/stats')
            .then(r => r.json())
            .then(data => {
                document.getElementById('stats').innerHTML = 
                    `📊 Collection: <strong>${data.collection}</strong> | ` +
                    `Documents: <strong>${data.points_count}</strong> chunks indexed`;
            });
        
        // Search function
        function search() {
            const query = document.getElementById('query').value;
            if (!query) return;
            
            document.getElementById('results').innerHTML = '<p>Searching...</p>';
            
            fetch('/search', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({query: query, limit: 5})
            })
            .then(r => r.json())
            .then(data => {
                if (data.results.length === 0) {
                    document.getElementById('results').innerHTML = 
                        '<p>No results found.</p>';
                    return;
                }
                
                let html = `<h3>Found ${data.results.length} results:</h3>`;
                
                data.results.forEach((result, i) => {
                    html += `
                        <div class="result">
                            <div class="score">Score: ${result.score.toFixed(4)}</div>
                            <div class="source">📄 ${result.source_name} (chunk ${result.chunk_index})</div>
                            <div class="text">${result.text}</div>
                        </div>
                    `;
                });
                
                document.getElementById('results').innerHTML = html;
            })
            .catch(err => {
                document.getElementById('results').innerHTML = 
                    '<p>Error: ' + err.message + '</p>';
            });
        }
        
        // Enter key to search
        document.getElementById('query').addEventListener('keypress', (e) => {
            if (e.key === 'Enter') search();
        });
    </script>
</body>
</html>
HTML

# Update app.py to serve the static file
cat >> ~/ai-os/rag-worker/app.py << 'PYTHON'

# Serve web interface
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

app.mount("/static", StaticFiles(directory="/app/static"), name="static")

@app.get("/")
def read_root():
    return FileResponse("/app/static/index.html")
PYTHON

echo "✓ Created web interface"

# Step 5: Show current status
echo ""
echo "📊 Step 5: Current System Status"
echo "─────────────────────────────────────────────────────────"

STATS=$(curl -s http://localhost:9101/stats)
echo "$STATS" | python3 -m json.tool

# Test search
echo ""
echo "🔍 Testing search with your resume:"
curl -s -X POST http://localhost:9101/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"cybersecurity experience","limit":3}' | python3 -m json.tool | head -30

# Final instructions
echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║  ✅ SYSTEM SETUP COMPLETE!                              ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""
echo "🎯 What You Can Do Now:"
echo ""
echo "1. Query from command line:"
echo "   ./query_memory.py \"AWS security experience\""
echo "   ./query_memory.py --stats"
echo ""
echo "2. Use web interface:"
echo "   Rebuild: docker compose up -d --build ai-rag-worker"
echo "   Open: http://localhost:9101"
echo ""
echo "3. Integrate with job automation:"
echo "   See: ~/ai-os/job-automation/rag_integration.py"
echo "   from rag_integration import get_relevant_skills"
echo ""
echo "4. Add more documents:"
echo "   cp ~/Documents/*.pdf ~/ai-os/rag/inbox/"
echo "   # Auto-ingests via workflow or manual API call"
echo ""
echo "5. Use in job applications:"
echo "   # In your resume generator service:"
echo "   relevant_exp = get_relevant_skills(job_description)"
echo "   # Feed to LLM for tailored resume"
echo ""
echo "📁 Files Created:"
echo "   ~/ai-os/query_memory.py"
echo "   ~/ai-os/job-automation/rag_integration.py"
echo "   ~/ai-os/rag-worker/static/index.html"
echo ""
echo "🚀 Next Steps:"
echo "   1. Rebuild RAG worker for web UI: docker compose up -d --build ai-rag-worker"
echo "   2. Test queries with ./query_memory.py"
echo "   3. Integrate with job automation services"
echo "   4. Set up n8n workflow for auto-ingestion"
echo ""
