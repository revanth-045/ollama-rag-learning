"""One place for settings a learner is likely to change."""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
CHROMA_DIR = PROJECT_DIR / "chroma_db"

DEBUG = True
LLM_MODEL = "llama3"
EMBEDDING_MODEL = "nomic-embed-text"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
RETRIEVAL_TOP_K = 5
RERANK_TOP_K = 3
MEMORY_TOP_K = 3
DOCUMENT_COLLECTION = "documents"
MEMORY_COLLECTION = "memory"
