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
