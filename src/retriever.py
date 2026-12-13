"""Vector similarity search over document chunks."""
from typing import Any
from .embeddings import embed_text
from .indexer import get_document_collection


def retrieve(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Return text, source metadata, and Chroma's distance for inspection."""
    collection = get_document_collection()
    if collection.count() == 0:
        return []
    result = collection.query(query_embeddings=[embed_text(query)], n_results=min(top_k, collection.count()))
    return [
        {"id": item_id, "text": text, "metadata": metadata, "distance": distance}
        for item_id, text, metadata, distance in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]
