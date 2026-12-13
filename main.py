"""Command-line entry point for the learning project."""
import json
import sys
from pathlib import Path
from src.chunker import chunk_text
from src.config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR
from src.evaluator import evaluate_answer, evaluate_retrieval
from src.indexer import get_document_collection, index_documents
from src.loader import load_documents
from src.longmem_eval import CASES, evaluate_cases
from src.memory import retrieve_memories
from src.rag_pipeline import answer_query
from src.retriever import retrieve


def ensure_index() -> None:
    if get_document_collection().count() > 0:
        return
    documents = load_documents(DATA_DIR)
    chunks = {source: chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP) for source, text in documents.items()}
    print(f"Indexing {index_documents(chunks)} chunks from {len(documents)} document(s)...")


def run_evaluation() -> None:
    questions = json.loads((Path(__file__).parent / "evaluation" / "test_questions.json").read_text())
    for item in questions:
        result = answer_query(item["question"])
        retrieval_metrics = evaluate_retrieval(result["retrieved"], item["relevant_chunk_ids"])
        answer_metrics = evaluate_answer(item["question"], item["expected_answer"], result["answer"], " ".join(x["text"] for x in result["reranked"]))
        print(f"\n{item['question']}\nRetrieval: {retrieval_metrics}\nAnswer: {answer_metrics}")


def run_memory_evaluation() -> None:
    print("Educational LongMemEval-style evaluation")
    print("Load these case facts into memory first; this command scores the current memory collection.")
    for case in CASES:
        print(f"- {case.name}: {case.category}")
    print(evaluate_cases(lambda q: retrieve_memories(q), lambda q: answer_query(q)["answer"]))


def chat() -> None:
    ensure_index()
    print("Basic RAG learning chat. Type 'exit' to quit.")
    while True:
        try:
            query = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return
        if query.lower() in {"exit", "quit"}:
            print("Goodbye!")
            return
        if query:
            try:
                print(f"\nAnswer: {answer_query(query)['answer']}")
            except RuntimeError as exc:
                print(f"\n{exc}")


if __name__ == "__main__":
    try:
        ensure_index()
        if len(sys.argv) == 1:
            chat()
        elif sys.argv[1] == "evaluate":
            run_evaluation()
        elif sys.argv[1] == "memory-evaluate":
            run_memory_evaluation()
        else:
            print("Usage: python main.py [evaluate|memory-evaluate]")
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Setup error: {exc}")
