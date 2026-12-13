"""Create and fill the document collection."""
from pathlib import Path
from typing import Any
import chromadb
from .config import CHROMA_DIR, DOCUMENT_COLLECTION
from .embeddings import embed_documents


def get_client(path: Path = CHROMA_DIR) -> chromadb.PersistentClient:
    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(path))


def get_document_collection() -> Any:
    return get_client().get_or_create_collection(name=DOCUMENT_COLLECTION)


def index_documents(chunks_by_source: dict[str, list[str]]) -> int:
    """Upsert chunks so rerunning indexing never creates duplicates."""
    ids: list[str] = []
    texts: list[str] = []
    metadata: list[dict[str, Any]] = []
    for source, chunks in chunks_by_source.items():
        # Include the extension: sample.txt and sample.pdf may share a stem.
        source_id = source.replace(" ", "_").replace(".", "_")
        for position, chunk in enumerate(chunks):
            ids.append(f"{source_id}_{position}")
            texts.append(chunk)
            metadata.append({"source": source, "chunk_index": position})
    if not texts:
        return 0
    collection = get_document_collection()
    collection.upsert(ids=ids, documents=texts, embeddings=embed_documents(texts), metadatas=metadata)
    return len(texts)


def clear_document_index() -> None:
    """Useful when changing chunking settings during an experiment."""
    client = get_client()
    try:
        client.delete_collection(DOCUMENT_COLLECTION)
    except ValueError:
        pass
