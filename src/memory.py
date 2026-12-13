"""Small long-term memory stored separately from document knowledge."""
import json
import uuid
from datetime import datetime, timezone
from typing import Any
import chromadb
import ollama
from .config import CHROMA_DIR, LLM_MODEL, MEMORY_COLLECTION
from .embeddings import embed_text
from .indexer import get_client


def get_memory_collection() -> Any:
    return get_client().get_or_create_collection(name=MEMORY_COLLECTION)


def add_memory(text: str) -> str:
    """Save a durable fact, not a raw transcript message."""
    memory_id = f"memory_{uuid.uuid4().hex[:10]}"
    get_memory_collection().add(
        ids=[memory_id], documents=[text], embeddings=[embed_text(text)],
        metadatas=[{"updated_at": datetime.now(timezone.utc).isoformat()}],
    )
    return memory_id


def retrieve_memories(query: str, top_k: int = 3) -> list[dict[str, Any]]:
    """Find semantically related long-term facts, newest first on equal relevance."""
    collection = get_memory_collection()
    if collection.count() == 0:
        return []
    result = collection.query(query_embeddings=[embed_text(query)], n_results=min(top_k, collection.count()))
    memories = [
        {"id": item_id, "text": text, "metadata": metadata, "distance": distance}
        for item_id, text, metadata, distance in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]
    return sorted(memories, key=lambda item: item["metadata"].get("updated_at", ""), reverse=True)


def _find_memory(memory_text: str) -> dict[str, Any] | None:
    matches = retrieve_memories(memory_text, top_k=1)
    return matches[0] if matches else None


def update_memory(old_memory: str, new_memory: str) -> str | None:
    """Replace the closest old fact; this avoids contradictory preferences."""
    existing = _find_memory(old_memory)
    if existing is None:
        return add_memory(new_memory)
    collection = get_memory_collection()
    collection.update(
        ids=[existing["id"]], documents=[new_memory], embeddings=[embed_text(new_memory)],
        metadatas=[{"updated_at": datetime.now(timezone.utc).isoformat()}],
    )
    return existing["id"]


def delete_memory(memory_text: str) -> str | None:
    """Delete the closest matching fact when the model says it should be removed."""
    existing = _find_memory(memory_text)
    if existing is None:
        return None
    get_memory_collection().delete(ids=[existing["id"]])
    return existing["id"]


def extract_memory_action(user_query: str, assistant_answer: str) -> dict[str, str]:
    """Ask Llama 3 for one conservative, machine-readable memory decision."""
    prompt = f"""You manage a user's LONG-TERM memory. Extract only a stable preference,
personal fact, goal, or explicit correction. Never save general RAG facts or temporary chat.
Return valid JSON only with keys action, memory, old_memory.
action must be exactly ADD, UPDATE, DELETE, or NONE.
For ADD, memory is the new fact. For UPDATE, old_memory is what is replaced and memory is new.
For DELETE, old_memory is what is removed. For NONE, both values are empty strings.

User: {user_query}
Assistant: {assistant_answer}"""
    try:
        raw = ollama.chat(model=LLM_MODEL, messages=[{"role": "user", "content": prompt}], format="json")["message"]["content"]
        decision = json.loads(raw)
        action = str(decision.get("action", "NONE")).upper()
        if action not in {"ADD", "UPDATE", "DELETE", "NONE"}:
            action = "NONE"
        return {"action": action, "memory": str(decision.get("memory", "")), "old_memory": str(decision.get("old_memory", ""))}
    except Exception as exc:
        print(f"Memory extraction unavailable; no memory changed ({exc})")
        return {"action": "NONE", "memory": "", "old_memory": ""}


def apply_memory_action(decision: dict[str, str]) -> str:
    """Perform one explicit memory action and report the outcome."""
    action, memory, old_memory = decision["action"], decision["memory"].strip(), decision["old_memory"].strip()
    if action == "ADD" and memory:
        add_memory(memory)
    elif action == "UPDATE" and memory:
        update_memory(old_memory or memory, memory)
    elif action == "DELETE" and old_memory:
        delete_memory(old_memory)
    else:
        return "NONE"
    return action
