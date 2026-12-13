"""The only place that talks to Ollama for embeddings."""
from typing import Sequence
import ollama
from .config import EMBEDDING_MODEL


def _connection_error(exc: Exception) -> RuntimeError:
    return RuntimeError(
        "Could not get embeddings from Ollama. Start it with `ollama serve` and run "
        f"`ollama pull {EMBEDDING_MODEL}`. Original error: {exc}"
    )


def embed_text(text: str) -> list[float]:
    """Embed one string using the local nomic model."""
    try:
        response = ollama.embed(model=EMBEDDING_MODEL, input=text)
        return response["embeddings"][0]
    except Exception as exc:
        raise _connection_error(exc) from exc


def embed_documents(documents: Sequence[str]) -> list[list[float]]:
    """Embed a batch; batching avoids one local request per chunk."""
    if not documents:
        return []
    try:
        response = ollama.embed(model=EMBEDDING_MODEL, input=list(documents))
        return response["embeddings"]
    except Exception as exc:
        raise _connection_error(exc) from exc
