# Enterprise Knowledge Retrieval Assistant (RAG)

A question-answering assistant that answers **only from an organisation's own documents** and cites where each answer came from (document, section, page). If the documents don't cover a question, it says so instead of guessing.

Built over a mixed set of 8 company documents (HR policy, SOPs, an operations report, spreadsheets and HTML guides) for a fictional fintech, SwiftPay.

> **Status: in progress.** Ingestion, semantic search, cited answers and the relevance cutoff are done and tested. The permission filter, tool calling, caching, evaluation and the local-model swap are next (see [Roadmap](#roadmap)).

---

## How it works

```
PHASE 1  Injest.py   Validate -> Extract -> Clean -> Chunk -> Metadata -> Embeddings -> Qdrant
PHASE 2  query.py    Question -> Query embedding -> Top 3 chunks -> Relevance cutoff -> Prompt + context -> LLM answer with citations
```

**Phase 1: ingestion** turns raw files into searchable chunks:
1. **Validate**: checks the file type, size and real format (magic bytes, not just the extension), and gives the file a safe name.
2. **Extract**: one reader per format. PDF (headings by font size, repeated headers/footers removed, tables joined across pages), DOCX (headings, lists, tables), HTML (h1-h6 sections, tables), XLSX/XLS/CSV (every sheet, each row keeps its column names).
3. **Clean**: fixes broken encoding, normalises spaces, removes invisible characters and empty blocks.
4. **Chunk**: structure-aware. One chunk per section for documents and one per row for spreadsheets, max 380 words, each starting with its title path (e.g. `Leave Policy > 4. Leave > 4.1 Leave entitlement`).
5. **Metadata**: doc_id, title, version, owner, department, classification, pages, and **access tags** (`internal`, `confidential`, `restricted + pii`). A chunk is tagged PII if its section is marked restricted/personal or it contains an email or phone number.
6. **Embeddings**: each chunk becomes a 1,536-number vector (batched, 100 per call).
7. **Vector store**: vectors, text and metadata are stored in Qdrant. Re-ingesting a document replaces its old version by `doc_id`, so there are no duplicates.

**Phase 2: query**
- The question is embedded and compared with every chunk using **cosine similarity** (1 = same meaning, 0 = unrelated).
- The top 3 chunks are returned with their score, distance and source.
- **Relevance cutoff (0.30):** if even the best chunk scores below 0.30, the question is out of scope. The assistant replies *"Not found in the documents."* and **skips the LLM call entirely (0 LLM tokens)**.
- Otherwise the chunks are numbered and sent to the LLM with strict instructions: use only this context, and cite every fact as `[1]`, `[2]`, ...

---

## Example output

**In-scope question:** the LLM is called and the answer is cited
```
Query: How many sick days do I get?
  [1] score 0.4521  POL-HR-010_Leave_Travel_and_Expense_Policy.docx | 4. Leave > 4.1 Leave entitlement
  [2] score 0.3482  POL-HR-010_Leave_Travel_and_Expense_Policy.docx | 4. Leave > 4.2 Applying for leave
  [3] score 0.3346  POL-HR-010_Leave_Travel_and_Expense_Policy.docx | 4. Leave > 4.4 Public holidays

Answer: You get 10 working days of sick leave per year. [1]
[tokens: 634 in / 19 out]
```

**Out-of-scope question:** the LLM is skipped
```
Query: Who won the cricket world cup?
  [1] score 0.1639  SwiftPay_Service_Catalogue_and_Ownership.xlsx | Teams
  ...
Answer: Not found in the documents.
[LLM skipped: best score 0.1639 is below the 0.3 cutoff, 0 LLM tokens]
```

---

## Project structure

```
Gen_AI/
├── Injestion_phase_1/        # Phase 1: one file per step, each runs on its own
│   ├── config.py             # all settings: folders, limits, model names, collection
│   ├── validate.py           # 1. type, size, magic-byte format check
│   ├── extract.py            # 2. PDF / DOCX / HTML / XLSX / XLS / CSV / TXT readers
│   ├── clean.py              # 3. encoding fix, whitespace, invisible characters
│   ├── chunking.py           # 4. section / table-row / key-value chunks
│   ├── metadata.py           # 5. document + chunk metadata, access tags, PII flag
│   ├── embeddings.py         # 6. batched OpenAI embeddings + cost
│   ├── vector_store.py       # 7. Qdrant collection, replace-by-doc_id
│   └── Injest.py             # runs steps 1-7 end to end
├── retrieval/
│   └── query.py              # Phase 2: search, relevance cutoff, cited answer
├── SDK_call.py               # Sprint 1: first LLM call (Responses API)
├── chat_memory.py            # Sprint 2: concept demo, the model is stateless (not production)
├── requirements.txt
└── .gitignore                # .env, .venv/, data/, Dataset/, __pycache__/
```
`Dataset/` (input documents) and `data/` (generated chunks, embeddings, Qdrant DB) are not committed. `data/` is rebuilt by running `Injest.py`.

---

## Setup and run

```bash
python -m venv .venv
.venv\Scripts\activate             # Windows  (macOS/Linux: source .venv/bin/activate)
python -m pip install -r requirements.txt
```
Create a `.env` file in `Gen_AI/`:
```
OPENAI_API_KEY=your-key-here
OPENAI_MODEL=gpt-6-luna
```
Put your documents (PDF, DOCX, XLSX, XLS, CSV, HTML, TXT, MD) in `Gen_AI/Dataset/`, then:
```bash
python Injestion_phase_1\Injest.py --dry-run     # steps 1-5 only, free: check data/chunks/ first
python Injestion_phase_1\Injest.py               # full run: embeddings + Qdrant
python retrieval\query.py "How many sick days do I get?"
```
Each step can also be run alone, e.g. `python Injestion_phase_1\extract.py`.

---

## Results on the 8-document dataset

| Document | Chunks | Method | PII chunks |
|---|---|---|---|
| POL-HR-010 Leave, Travel & Expense policy (docx) | 16 | section | 0 |
| RPT-OPS-2026-09 operations report (docx) | 10 | section | 1 (on-call roster appendix) |
| SOP-OPS-001 (pdf) | 17 | section | 0 |
| SOP-OPS-005 (pdf) | 16 | section | 0 |
| Employee training records (xls) | 26 | table_row + key_value | 26 (file is Restricted) |
| Service catalogue & ownership (xlsx) | 29 | table_row + key_value | 0 |
| TimesFM guide (html) | 35 | section | 0 |
| Kimi K3 report (html) | 9 | section | 0 |
| **Total** | **158** | | **27** |

Embedding the whole dataset: **14,917 tokens, about $0.0003.**

---

## Design decisions

| Choice | Picked | Why |
|---|---|---|
| Vector DB | **Qdrant** (local mode) | Stores vector + text + metadata together, has cosine search and metadata filters (needed for access control), is open source and runs locally or in Docker. |
| Chunking | **Structure-aware** | Fixed-size chunks cut sections and tables in half. One section or one row per chunk keeps each answer in one piece, and the title path gives the chunk its context. |
| Embeddings | `text-embedding-3-small` | 1,536 dims, $0.02 per 1M tokens. Isolated in `embeddings.py` so it can be swapped for a local model. |
| LLM | `gpt-6-luna` via the Responses API | Low cost, and enough for "answer from these chunks". Set in `.env`. |
| Relevance cutoff | **0.30** | Relevant questions on this dataset scored about 0.33 to 0.45, and off-topic ones about 0.16. Below 0.30 the LLM isn't called. The value depends on the embedding model and is re-checked if the model changes. |
| Updates | Replace by `doc_id` | A new version of a policy (even with a new file name) replaces the old chunks instead of duplicating them. |

---

## Roadmap

- [x] **Sprint 1**: LLM API call (Responses API, tokens and pricing)
- [x] **Sprint 2**: chat memory concept demo (stateless model, context window)
- [x] **Sprint 3**: RAG pipeline (ingestion, semantic search, cited answers)
- [x] Relevance cutoff (skip the LLM for out-of-scope questions)
- [ ] **Step 1, permission filter**: map each role (employee / manager / HR / admin) to the access tags it may see, and filter inside `retrieve()` so restricted and PII chunks never reach the prompt. It lives in the retrieval layer so every tool built on top inherits it.
- [ ] **Step 2, tool calling**: an agent loop where the LLM chooses tools (document search, calculator, date calculator, policy lookups), with the user's role passed in by code, never chosen by the LLM.
- [ ] **Step 3, caching + latency timing**: cache answers so repeated questions return instantly, and time each stage (embedding, search, LLM) to measure the gain.
- [ ] **Step 4, evaluation**: a test set of questions with known correct sources to measure citation accuracy, "not found" behaviour, latency and cost per question.
- [ ] **Step 5, local models**: swap to a local embedding model and local LLM for on-premise use, re-ingest, re-check the cutoff, and compare against the cloud version using the step 4 evaluation.

---

## Known limits

- **DOCX has no page numbers** (Word only decides pages when printing), so DOCX answers cite file + section.
- **Scanned PDFs need OCR**, which isn't built yet (these PDFs contain real text).
- **JavaScript-filled HTML**: content that a page builds in the browser with JavaScript isn't in the file, so it isn't ingested.
- **PII detection** relies on document classification labels plus email/phone patterns. A name with no contact details in an unlabelled document wouldn't be flagged.
- **Access tags are stored but not yet enforced**. That's Step 1 of the roadmap.
