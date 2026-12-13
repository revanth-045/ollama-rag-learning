"""Small educational RAG measurements; not a production benchmark."""
from typing import Any
import ollama
from .config import LLM_MODEL


def hit_at_k(retrieved: list[dict[str, Any]], relevant_ids: list[str], k: int) -> float:
    return float(bool(set(item["id"] for item in retrieved[:k]) & set(relevant_ids)))


def retrieval_relevance(retrieved: list[dict[str, Any]], relevant_ids: list[str]) -> float:
    if not retrieved:
        return 0.0
    return sum(item["id"] in relevant_ids for item in retrieved) / len(retrieved)


def _judge(instruction: str) -> float | None:
    """A transparent 0/1 LLM judge is enough to illustrate the idea."""
    try:
        response = ollama.chat(model=LLM_MODEL, messages=[{"role": "user", "content": instruction + "\nReply with only 0 or 1."}])
        return float(response["message"]["content"].strip()[0] == "1")
    except Exception:
        return None


def evaluate_answer(question: str, expected_answer: str, answer: str, context: str) -> dict[str, float | None]:
    """Use Llama 3 as a simple judge for three educational signals."""
    return {
        "answer_relevance": _judge(f"Does this answer address the question?\nQuestion: {question}\nAnswer: {answer}"),
        "context_relevance": _judge(f"Is this context useful for answering the question?\nQuestion: {question}\nContext: {context}"),
        "faithfulness": _judge(f"Is the answer supported only by the context?\nContext: {context}\nAnswer: {answer}"),
    }


def evaluate_retrieval(retrieved: list[dict[str, Any]], relevant_ids: list[str], k: int = 5) -> dict[str, float]:
    return {"hit_at_k": hit_at_k(retrieved, relevant_ids, k), "retrieval_relevance": retrieval_relevance(retrieved[:k], relevant_ids)}
