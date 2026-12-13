"""Second-stage ranking with a cross encoder."""
from typing import Any, TYPE_CHECKING
from .config import RERANKER_MODEL

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

_model: Any = None


def _get_model() -> Any:
    global _model
    if _model is None:
        # Lazy loading keeps indexing and import checks fast.
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError("Install dependencies with `pip install -r requirements.txt` to use reranking.") from exc
        _model = CrossEncoder(RERANKER_MODEL)
    return _model


def rerank(query: str, documents: list[dict[str, Any]], top_k: int = 3) -> list[dict[str, Any]]:
    """Score query-document pairs together, then return the best candidates."""
    if not documents:
        return []
    try:
        scores = _get_model().predict([(query, item["text"]) for item in documents])
    except Exception as exc:
        print(f"Reranker unavailable; keeping vector order ({exc})")
        return documents[:top_k]
    ranked = [dict(item, rerank_score=float(score)) for item, score in zip(documents, scores)]
    return sorted(ranked, key=lambda item: item["rerank_score"], reverse=True)[:top_k]
