"""Prompt construction and answer generation."""
from typing import Any
import ollama
from .config import LLM_MODEL


def build_prompt(query: str, reranked_documents: list[dict[str, Any]], memories: list[dict[str, Any]]) -> str:
    """Show every piece of evidence, making the final step inspectable."""
    document_context = "\n\n".join(f"[{item['id']}] {item['text']}" for item in reranked_documents) or "(No document context found.)"
    memory_context = "\n".join(f"- {item['text']}" for item in memories) or "(No relevant memories found.)"
    return f"""You are a careful assistant. Answer the ORIGINAL user question using only the
provided document context and relevant user memories. Do not invent facts. If the information
is unavailable, say exactly: I don't know based on the provided information.

ORIGINAL USER QUESTION:
{query}

DOCUMENT CONTEXT:
{document_context}

RELEVANT USER MEMORIES:
{memory_context}

ANSWER:"""


def generate_answer(prompt: str) -> str:
    """Generate locally with Llama 3."""
    try:
        response = ollama.chat(model=LLM_MODEL, messages=[{"role": "user", "content": prompt}])
        return response["message"]["content"].strip()
    except Exception as exc:
        raise RuntimeError(f"Could not generate with Ollama. Start `ollama serve` and pull {LLM_MODEL}. Error: {exc}") from exc
