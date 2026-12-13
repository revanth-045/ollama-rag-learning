# Basic RAG Learning Project

A complete, deliberately small RAG (Retrieval-Augmented Generation) application. It uses plain Python, local Ollama models, ChromaDB, and a cross-encoder reranker—without LangChain, LlamaIndex, Docker, async code, or a web UI.

## What it teaches

RAG lets an LLM answer with evidence from your documents. Before answering, the program turns the question into a retrieval query, finds semantically similar chunks, reranks them, retrieves any relevant durable user memories, and gives the evidence to Llama 3.

```text
DOCUMENTS -> loading -> chunking -> embeddings -> ChromaDB index

USER QUERY -> query transform -> vector retrieval -> reranking --+
                                                               |
LONG-TERM MEMORY -> memory retrieval --------------------------+-> prompt -> Llama 3 -> answer
                                                                                |
                                                                        memory extraction
                                                                                |
                                                                  ADD / UPDATE / DELETE / NONE
```

The original question is always used for generation. The transformed version is only a better search query.

## Project layout

```text
rag_learning/
├── data/
│   ├── sample.txt              # RAG learning material
│   └── sample.pdf              # PDF version of a short learning sample
├── chroma_db/                  # Created/persisted by ChromaDB at runtime
├── evaluation/
│   └── test_questions.json
├── src/
│   ├── config.py               # Models, paths, DEBUG, tuning values
│   ├── loader.py               # .txt and .pdf -> plain text
│   ├── chunker.py              # overlapping character chunks
│   ├── embeddings.py           # Ollama nomic-embed-text calls
│   ├── indexer.py              # ChromaDB document collection
│   ├── retriever.py            # vector similarity search
│   ├── query_transform.py      # Llama 3 retrieval-query rewrite
│   ├── reranker.py             # CrossEncoder second-stage ranking
│   ├── memory.py               # separate ChromaDB memory collection
│   ├── generator.py            # transparent prompt + Llama 3 answer
│   ├── evaluator.py            # educational RAG metrics
│   ├── longmem_eval.py         # educational LongMemEval-style cases
│   └── rag_pipeline.py         # visible end-to-end answer_query flow
├── main.py                     # terminal chat and evaluation commands
└── requirements.txt
```

## Install and run

Use Python 3.10 or newer.

```bash
cd rag_learning
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
ollama pull llama3
ollama pull nomic-embed-text
ollama serve                          # leave this running if it is not already running
python main.py
```

The cross-encoder is downloaded by `sentence-transformers` the first time reranking runs. It needs internet access once unless it is already cached. Ollama itself is local after models are pulled.

Other commands:

```bash
python main.py evaluate        # document RAG evaluation questions
python main.py memory-evaluate # educational memory-evaluation runner
```

To start fresh after changing chunks or sample data, delete the contents of `chroma_db/` and run `python main.py` again. This removes only the local index and memories.

## Example session

```text
You: Why are vector retrieval and reranking separate?

--- Original query ---
Why are vector retrieval and reranking separate?

--- Transformed query (retrieval only) ---
vector retrieval versus cross encoder reranking in RAG

--- Retrieved chunks ---
[... top 5 chunks, metadata, and distances ...]

--- Reranked chunks ---
[... best 3 chunks and rerank scores ...]

--- Retrieved memories ---
[]

Answer: Vector retrieval quickly finds a small candidate set using embeddings. A cross encoder then reads each query-passage pair together to rank those candidates more precisely.

--- Memory action ---
{'action': 'NONE', ...}
```

`DEBUG = True` in `src/config.py` prints the entire pipeline: original and transformed query, retrieved chunks, reranked chunks, memories, final prompt, answer, and memory action. Set it to `False` only when the output becomes distracting.

## RAG concepts, mapped to code

| Concept | Meaning | Code |
|---|---|---|
| Loading | Turn files into text | `loader.py` |
| Chunking | Divide a long document into retrievable passages | `chunker.py` |
| Embeddings | Numeric meaning representations for semantic search | `embeddings.py` |
| Indexing | Store chunks, vectors, IDs, and sources in ChromaDB | `indexer.py` |
| Query transformation | Reword a question for stronger retrieval terms | `query_transform.py` |
| Retrieval | Find nearest chunk vectors | `retriever.py` |
| Reranking | Precisely reorder the small candidate set | `reranker.py` |
| Generation | Ask Llama 3 using supplied evidence | `generator.py` |
| Memory | Store/retrieve durable user facts separately | `memory.py` |
| Pipeline | Connect the stages in visible order | `rag_pipeline.py` |
| Evaluation | Measure simple retrieval/answer signals | `evaluator.py` |

### Chunking

An LLM context window and an embedding model work better with focused passages than with an entire book. `chunk_size=500` means about 500 characters maximum per chunk. `chunk_overlap=50` repeats roughly 50 characters across adjacent chunks. Overlap protects meaning near a boundary. If chunks are too broad, their embeddings blend unrelated topics; if they are too tiny, they lack enough explanation to answer questions. Both cases reduce retrieval quality.

### Embeddings, indexing, and vector retrieval

`nomic-embed-text` maps both chunks and queries to vectors. ChromaDB stores those vectors with the original text, IDs like `sample_txt_3`, and source metadata. At query time it finds close vectors. Close means semantically similar, not merely keyword-identical. The reported Chroma distance is useful for inspection, but its exact scale depends on the collection's distance function.

### Query transformation and reranking

People often ask broad conversational questions. `transform_query()` asks Llama 3 for concise technical search terms, improving the chance that a relevant chunk reaches retrieval. It must not replace the original question in generation because the user’s intent and wording still matter.

Vector retrieval is fast but approximate. The cross encoder is slower because it reads `(query, passage)` pairs together, so the project only applies it to the top five vector results and retains the top three. This two-stage design combines fast recall with more precise ordering.

### Generation and hallucination

`build_prompt()` includes the original query, reranked documents, and retrieved memories. It tells the LLM to answer only from those inputs and to say `I don't know based on the provided information.` when evidence is absent. This grounding reduces hallucination; it does not make a model infallible, so inspect the displayed context.

## Long-term memory

Short-term memory is recent raw chat context. This project intentionally does **not** treat the last few messages as long-term memory. Instead, `memory.py` owns a separate Chroma collection named `memory` and stores durable facts such as preferences, goals, or corrections.

After each answer, Llama 3 returns a tiny JSON decision:

| Action | Meaning |
|---|---|
| `ADD` | Save a newly stated durable fact. |
| `UPDATE` | Find the old fact and replace it with the newer one. |
| `DELETE` | Remove a fact the user has explicitly retracted. |
| `NONE` | Leave memory unchanged; this is correct for most ordinary questions. |

For example, “I prefer Python over Java” may become an ADD. “I now prefer TypeScript” should become an UPDATE rather than creating two conflicting preferences. Since this is a beginner project, the LLM decision is intentionally transparent in debug output and can be imperfect. For a real system, add validation and a user review flow before writing memory.

## Evaluation

`evaluation/test_questions.json` has questions, expected answers, and expected chunk IDs. `evaluator.py` provides:

- **Hit@K**: whether any expected ID appears in the first K retrieved chunks.
- **Retrieval relevance**: share of retrieved chunks whose IDs were labelled relevant.
- **Answer relevance**: an LLM judge’s simple 0/1 check that the answer addresses the question.
- **Context relevance**: an LLM judge’s simple 0/1 check that retrieved context helps answer it.
- **Faithfulness**: an LLM judge’s simple 0/1 check that the answer is supported by the supplied context.

These are educational signals, not production-grade benchmarks: LLM judges can be inconsistent and the small labels are incomplete. Production evaluation needs a larger curated dataset, robust prompts or human review, repeated measurements, and careful handling of sources.

## Educational LongMemEval-style evaluation

LongMemEval is a memory-focused evaluation benchmark. It is different from document RAG evaluation: RAG asks whether document evidence and answers are good, whereas memory evaluation asks whether durable facts across conversations are recalled and updated correctly. The official benchmark has its own data and protocol.

`src/longmem_eval.py` is explicitly an **Educational LongMemEval-style evaluation**, not an implementation of the official LongMemEval benchmark. Its small cases demonstrate:

- information from an earlier turn,
- facts from multiple conversations,
- time and preference updates,
- irrelevant memories that should not distract retrieval.

It reports basic memory retrieval accuracy, answer accuracy, and temporal/update accuracy using exact substring checks. Load equivalent facts into the project's memory collection before running `python main.py memory-evaluate`; the module is intentionally a transparent teaching scaffold rather than a benchmark claim.

## Complete data flow

```text
data/sample.txt or .pdf
       |
load_document() -> plain text
       |
chunk_text(size=500, overlap=50)
       |
embed_documents() with nomic-embed-text
       |
index_documents() -> ChromaDB "documents"

answer_query(original question)
       |
transform_query() with llama3 (retrieval only)
       |
retrieve() top 5 with vector similarity
       |
rerank() top 3 with CrossEncoder
       +-------------------- retrieve_memories() from ChromaDB "memory"
                                |
                          build_prompt()
                                |
                       generate_answer() with llama3
                                |
              extract_memory_action() -> apply_memory_action()
```

## Common errors

| Problem | Fix |
|---|---|
| `Could not get embeddings from Ollama` | Start `ollama serve`, then run `ollama pull nomic-embed-text`. |
| Generation says model is missing | Run `ollama pull llama3`. |
| Cross encoder fails to load | Ensure internet access on its first run, or pre-download `cross-encoder/ms-marco-MiniLM-L-6-v2`. The project keeps vector order if it cannot load. |
| `No .txt or .pdf documents found` | Put supported files in `data/`. |
| PDF has no extractable text | It is likely a scan; use OCR first or use a text-based PDF. |
| Changes to source files do not appear | Clear `chroma_db/` and run again to rebuild the persistent index. |
| Answers lack evidence | Inspect DEBUG output, then try better chunks, add documents, or adjust `RETRIEVAL_TOP_K`. |

## Next experiments

Change one part at a time: try semantic chunking, add source citations, use metadata filters, improve the memory-extraction prompt, or compare different embedding/reranker models. The files are intentionally separate so every component can be replaced without hiding the rest of the RAG pipeline.
