# Enterprise Knowledge Retrieval Assistant (RAG + Tool-Calling Agent)

A question-answering assistant that answers **only from an organisation's own documents**, cites where every answer came from, refuses what the user's role may not see, and says *"Not found in the documents."* instead of guessing.

It runs on **OpenAI's cloud API** or **fully on-premise with local models (Ollama)**, switched with one line in `.env`. Both modes were evaluated on the same 28-question test set.

Built over 8 mixed-format documents of a fictional fintech, SwiftPay: an HR policy, two SOPs, a monthly operations report, two spreadsheets and two HTML guides. No LangChain or other agent framework is used; every step is written by hand.

---

## Results

28-question evaluation: HR policy, SOPs, service catalogue, a confidential report, PII records, general guides and out-of-scope questions, asked under different roles.

| | Cloud: OpenAI `gpt-6-luna` | Local: Ollama `qwen3:4b` (CPU-only laptop) |
|---|---|---|
| Answer accuracy | **28/28** | **28/28** |
| Citation accuracy (answerable questions) | 22/22 | 22/22 |
| Out-of-scope → "Not found" | 3/3 | 3/3 |
| Access control (blocked roles) | 3/3 | 3/3 |
| PII / confidential leaks | **0** | **0** |
| Latency, full agent (avg) | **3.6 s** (p95 6.2 s) | 399 s (median 332 s) |
| Latency, repeated question (cache hit) | **2 ms** | 20 ms |
| Cost per question | $0.000225 | **$0** |
| Data leaves the machine | Yes (to OpenAI) | **No** |

Local hardware: Intel Core 7 150U laptop, 16 GB RAM, no GPU. Embeddings: `text-embedding-3-small` (cloud) and `nomic-embed-text` (local).

**What the evaluation found and fixed**
- The first cloud run scored **26/28 (93%)**. Both failures were tables the system *had* retrieved correctly in `query.py`. The agent was rewriting the search query into keyword lists and giving up after one search. Passing the user's own wording, returning the top 5 chunks and allowing one retry brought it to **28/28** with no new leaks.
- Smaller local models were much faster but failed at tool use: `llama3.2:3b` got 1/3 (about 36 s per question) and `qwen2.5:3b` got 2/3 (about 24 s per question) on the first three questions. `qwen3:4b` was the only local model that stayed accurate.
- The relevance cutoff depends on the embedding model: 0.30 for OpenAI and 0.56 for nomic, set from measured relevant vs off-topic scores.

> These numbers come from one 28-question test set on 8 documents, written by the author. They show the system works end to end. They aren't a general benchmark.

---

## How it works

```
PHASE 1  Injest.py   Validate -> Extract -> Clean -> Chunk -> Metadata -> Embeddings -> Qdrant
PHASE 2  query.py    Question -> Embedding -> Qdrant search (permission filter) -> Relevance cutoff -> LLM answer with citations
AGENT    agent.py    Question -> LLM chooses tools -> run tools (RAG search, calculators, policy lookups) -> LLM -> ... -> cited answer
```

**Phase 1: ingestion** turns raw files into searchable chunks:
1. **Validate**: file type, size and real format (magic bytes, not just the extension), and a safe file name.
2. **Extract**: one reader per format. PDF (headings by font size, repeated headers/footers removed, tables joined across pages), DOCX (headings, lists, tables), HTML (sections, tables), XLSX/XLS/CSV (every sheet, each row keeps its column names), TXT/MD.
3. **Clean**: fixes broken encoding, normalises whitespace, removes invisible characters.
4. **Chunk**: structure-aware. One chunk per section for documents and one per row for spreadsheets, max 380 words, each starting with its title path (e.g. `Leave Policy > 4. Leave > 4.1 Leave entitlement`).
5. **Metadata**: doc_id, version, owner, department, classification, pages, and **access tags** (`internal`, `confidential`, `restricted + pii`). A chunk is tagged PII if its section is marked restricted/personal or it contains an email or phone number.
6. **Embeddings**: batched, through OpenAI or Ollama.
7. **Vector store**: Qdrant, with one collection per provider. Re-ingesting a document replaces its old version by `doc_id`.

**Phase 2: retrieval**
- **Permission filter**: each role maps to the tags it may see. Qdrant never returns a chunk with a forbidden tag, so restricted data never reaches the prompt. The role is set by code, never by the model or the question.
- **Relevance cutoff**: if even the best chunk scores below the cutoff, the answer is "Not found in the documents." and the LLM isn't called.

**Agent (tool calling)**: a framework-free loop on the OpenAI Responses API. The model picks from 6 tools (in `TOOLS` with strict JSON schemas, mapped in `TOOL_REGISTRY`), our code runs them, and the results go back to the model until it writes a cited answer. It can call several tools in one step, keeps conversation history, and stops after 6 steps.

| Tool | Data source |
|---|---|
| `search_documents` | RAG search with permission filter + cutoff |
| `calculate` | safe arithmetic (the model never does maths itself) |
| `calculate_leave_balance` | leave policy table 4.1 |
| `get_hotel_limit` | travel policy table 5.2 |
| `find_service_owner` | service catalogue sheet |
| `get_training_status` | training records, **HR/admin only** |

Tools read tables from the processed documents, not hard-coded numbers, so re-ingesting an updated policy updates the tools too.

**Answer cache**: a repeated question is answered from disk with no model call. The key is *role + normalised question + data fingerprint + provider/model*, so an HR answer is never served to an employee, re-ingesting expires old answers, and cloud answers are never served in local mode.

**Streamlit app**: a chat interface with a role selector, the answer, and a *"How I got this answer"* panel showing each tool call, timings, tokens and cache hits.

![Streamlit app: cited answer and an out-of-scope question answered "Not found"](docs/streamlit_demo.png)

---

## Project structure

```
Gen_AI/
├── Injestion_phase_1/        # Phase 1: one file per step, each runs on its own
│   ├── config.py             # all settings + provider switch (openai / ollama)
│   ├── validate.py  extract.py  clean.py  chunking.py  metadata.py
│   ├── embeddings.py         # OpenAI or Ollama embeddings
│   ├── vector_store.py       # Qdrant collection, replace-by-doc_id
│   └── Injest.py             # runs steps 1-7 end to end
├── retrieval/
│   └── query.py              # Phase 2: permission filter, cutoff, cited answer
├── tool_calling/
│   ├── tools.py              # 6 tools, TOOLS schemas, TOOL_REGISTRY
│   ├── agent.py              # agent loop, history, timing
│   └── cache.py              # answer cache
├── evaluation/
│   ├── questions.json        # 28 test questions with expected facts and sources
│   ├── evaluate.py           # accuracy, citations, leaks, latency, cost
│   └── results_summary_*.json
├── app.py                    # Streamlit chat app
├── docs/
│   └── streamlit_demo.png    # screenshot of the app
├── SDK_call.py               # Sprint 1: first LLM call
├── chat_memory.py            # Sprint 2: concept demo, the model is stateless
└── requirements.txt
```
`Dataset/` (input documents), `data/` (chunks, vectors, cache, logs) and `.env` aren't committed.

---

## Setup and run

```bash
python -m venv .venv
.venv\Scripts\activate                 # macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Create `.env` in `Gen_AI/`:
```
# Cloud (default)
PROVIDER=openai
OPENAI_API_KEY=your-key-here
MIN_SCORE=0.30

# Or fully local: install Ollama, then `ollama pull nomic-embed-text` and `ollama pull qwen3:4b`
# PROVIDER=ollama
# MIN_SCORE=0.56
```

Put documents (PDF, DOCX, XLSX, XLS, CSV, HTML, TXT, MD) in `Gen_AI/Dataset/`, then:
```bash
python Injestion_phase_1\config.py                    # check the setup
python Injestion_phase_1\Injest.py                    # build the vector database
python retrieval\query.py "How many sick days do I get?"
python tool_calling\agent.py --role hr "Has Arjun Mehta finished his training?"
python evaluation\evaluate.py                          # full evaluation
streamlit run app.py                                   # chat app at http://localhost:8501
```

---

## Design decisions

| Choice | Picked | Why |
|---|---|---|
| Vector DB | Qdrant (local mode) | Vector, text and metadata together; metadata filters for access control; runs locally or in Docker |
| Chunking | Structure-aware | Fixed-size chunks split sections and tables; one section or row per chunk keeps answers whole |
| Agent | Hand-written loop | Every step is visible and explainable; no framework lock-in |
| Provider switch | One `.env` line | Same code for cloud and on-premise; separate collections because 1,536-dim and 768-dim vectors can't be mixed |
| Local LLM | `qwen3:4b` | The only small local model that kept full accuracy with tools |
| Access control | In retrieval, not in prompts | Restricted chunks are never retrieved, so the model can't leak what it never sees |

---

## Known limits

- **Local mode is slow on a CPU-only laptop** (about 5 to 7 minutes per question with qwen3:4b, whose reasoning can't be switched off through the OpenAI-compatible API). A GPU server would be needed for real use.
- **Out-of-scope questions still cost one LLM call in agent mode**, because the cutoff runs inside `search_documents`, after the model decides to search.
- **DOCX has no page numbers**, so DOCX answers cite file and section. Scanned PDFs (OCR) aren't supported.
- **PII detection** relies on document classification labels plus email/phone patterns. A name alone in an unlabelled document wouldn't be flagged.
- **Evaluation uses keyword grading** on 28 author-written questions. It isn't an LLM-judge or RAGAS-style benchmark.
- **The Streamlit role selector is a demo shortcut.** A real deployment would take the role from the user's login.

---

## Roadmap

- [x] Sprint 1: LLM API call (Responses API, tokens, pricing)
- [x] Sprint 2: chat memory concept (stateless model, context window)
- [x] Sprint 3: RAG pipeline (ingestion, semantic search, cited answers) + relevance cutoff
- [x] Permission filter (role-based access tags in retrieval)
- [x] Tool calling agent (6 tools, registry, multi-step loop, history)
- [x] Answer cache + latency timing
- [x] Evaluation (28 questions: accuracy, citations, leaks, latency, cost)
- [x] Local models (Ollama: nomic-embed-text + qwen3:4b), evaluated against cloud
- [x] Streamlit chat app
- [ ] next: hybrid keyword + vector search, reranking, LLM-judge evaluation, GPU deployment
