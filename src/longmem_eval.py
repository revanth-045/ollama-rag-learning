"""Educational LongMemEval-style evaluation, not the official benchmark."""
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class MemoryCase:
    name: str
    conversations: list[str]
    query: str
    expected_memory: str
    expected_answer: str
    category: str


CASES = [
    MemoryCase("earlier_turn", ["User: I like Python.", "User: I am learning RAG."], "What language do I like?", "The user likes Python.", "Python", "information many turns earlier"),
    MemoryCase("multiple_conversations", ["Conversation 1: User uses macOS.", "Conversation 2: User is building a RAG project."], "What operating system does the user use?", "The user uses macOS.", "macOS", "multiple conversations"),
    MemoryCase("temporal_preference", ["2025: User prefers Python.", "2026: User now prefers TypeScript."], "What language does the user prefer now?", "The user now prefers TypeScript.", "TypeScript", "temporal/update"),
    MemoryCase("irrelevant_memory", ["User likes coffee.", "User's project is about RAG."], "What is the user's project about?", "The user's project is about RAG.", "RAG", "irrelevant-memory resistance"),
]


def evaluate_cases(retrieve_fn: Callable[[str], list[dict]], answer_fn: Callable[[str], str]) -> dict[str, float]:
    """Score a prepared memory system with simple exact-substring checks."""
    retrieval_hits = answer_hits = temporal_hits = 0
    for case in CASES:
        memories = retrieve_fn(case.query)
        retrieved_text = " ".join(item["text"] for item in memories).lower()
        answer = answer_fn(case.query).lower()
        retrieval_hits += case.expected_memory.lower() in retrieved_text
        answer_hits += case.expected_answer.lower() in answer
        if case.category == "temporal/update":
            temporal_hits += case.expected_memory.lower() in retrieved_text and case.expected_answer.lower() in answer
    total = len(CASES)
    return {"memory_retrieval_accuracy": retrieval_hits / total, "answer_accuracy": answer_hits / total, "temporal_update_accuracy": temporal_hits / 1}
