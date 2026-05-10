from qdrant_client import QdrantClient
import os

QDRANT_URL = os.getenv("QDRANT_URL", "http://ai-qdrant:6333")

client = QdrantClient(QDRANT_URL)

def init_qdrant():
    if "long_term_memory" not in [c.name for c in client.get_collections().collections]:
        client.create_collection(
            collection_name="long_term_memory",
            vectors_config={
                "size": 768,
                "distance": "Cosine"
            }
        )
