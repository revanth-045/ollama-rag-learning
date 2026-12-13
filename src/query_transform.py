"""Use the LLM to make a retrieval-focused version of a question."""
import ollama
from .config import LLM_MODEL


def transform_query(query: str) -> str:
    """Keep the user's wording for the answer, but search with clearer keywords."""
    prompt = f"""Rewrite the question as one short search query for a technical document collection.
Keep its meaning. Include useful keywords. Return only the rewritten query.

Question: {query}"""
    try:
        answer = ollama.chat(model=LLM_MODEL, messages=[{"role": "user", "content": prompt}])
        rewritten = answer["message"]["content"].strip().strip('"')
        return rewritten or query
    except Exception as exc:
        # Retrieval can still teach something when an optional transformation fails.
        print(f"Query transformation unavailable; using original query ({exc})")
        return query
