"""Wire the individual learning components into one visible pipeline."""
from typing import Any
from .config import DEBUG, MEMORY_TOP_K, RERANK_TOP_K, RETRIEVAL_TOP_K
from .generator import build_prompt, generate_answer
from .memory import apply_memory_action, extract_memory_action, retrieve_memories
from .query_transform import transform_query
from .reranker import rerank
from .retriever import retrieve


def _show(title: str, value: Any) -> None:
    if DEBUG:
        print(f"\n--- {title} ---\n{value}")


def answer_query(query: str) -> dict[str, Any]:
    """Answer one question and then make a conservative long-term memory update."""
    _show("Original query", query)
    transformed_query = transform_query(query)
    _show("Transformed query (retrieval only)", transformed_query)
    retrieved = retrieve(transformed_query, RETRIEVAL_TOP_K)
    _show("Retrieved chunks", retrieved)
    reranked = rerank(query, retrieved, RERANK_TOP_K)
    _show("Reranked chunks", reranked)
    memories = retrieve_memories(query, MEMORY_TOP_K)
    _show("Retrieved memories", memories)
    prompt = build_prompt(query, reranked, memories)
    _show("Final prompt", prompt)
    answer = generate_answer(prompt)
    _show("Answer", answer)
    decision = extract_memory_action(query, answer)
    action = apply_memory_action(decision)
    _show("Memory action", {"action": action, **decision})
    return {"answer": answer, "transformed_query": transformed_query, "retrieved": retrieved, "reranked": reranked, "memories": memories, "prompt": prompt, "memory_action": action}
