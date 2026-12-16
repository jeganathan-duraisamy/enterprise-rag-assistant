"""
Phase 2: Ask a question (retrieval + answer)

    User query -> Query embedding -> Search Qdrant (top 3, permission filter) -> Relevance cutoff
               -> Prompt + context -> LLM answer

Permission filter: every chunk carries access_tags from metadata.py (internal / confidential / restricted + pii).
The user's role decides which tags they may see, and Qdrant only searches chunks the role is allowed to see.
The role is set by our code (a login, or the --role flag), never by the model or the question.

Relevance cutoff: if the best chunk scores below MIN_SCORE, nothing in the documents is about the
question, so we answer "Not found in the documents." ourselves and skip the LLM call (0 LLM tokens).

Usage (from Gen_AI/):
    python retrieval\\query.py "How many sick days do I get?"
    python retrieval\\query.py --role hr "Who is on call in week 1?"
    python retrieval\\query.py           # asks you to type the question

Run Injestion_phase_1/Injest.py first, so the collection has chunks in it.
"""
import argparse
import os
import sys
from pathlib import Path

# Reuse the phase 1 code (config, embeddings, vector_store) from the Injestion_phase_1/ folder
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Injestion_phase_1"))

from qdrant_client import models

from config import COLLECTION, LLM_MODEL, PROVIDER, llm_client
from embeddings import embed_texts
from vector_store import get_client

TOP_K = 3
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.30"))   # relevance cutoff; 0.30 suits text-embedding-3-small. Re-check per model.
NOT_FOUND = "Not found in the documents."

# Permission filter: which access tags each role may see
ROLE_TAGS = {
    "employee": {"internal"},
    "manager":  {"internal", "confidential"},
    "hr":       {"internal", "confidential", "restricted", "pii"},
    "admin":    {"internal", "confidential", "restricted", "pii"},
}
ALL_TAGS = {"internal", "confidential", "restricted", "pii"}

INSTRUCTIONS = """You answer questions for SwiftPay employees using ONLY the context below.
Rules:
- Use only facts written in the context. Do not use outside knowledge.
- After each fact, cite its source number like [1] or [2].
- If the context does not contain the answer, reply exactly: """ + NOT_FOUND


def permission_filter(role: str) -> models.Filter:
    """Hide every chunk that has at least one tag this role is not allowed to see."""
    if role not in ROLE_TAGS:
        raise ValueError(f"Unknown role '{role}'. Use one of: {', '.join(ROLE_TAGS)}")
    denied = sorted(ALL_TAGS - ROLE_TAGS[role])
    if not denied:                      # hr / admin see everything
        return None
    return models.Filter(must_not=[
        models.FieldCondition(key="access_tags", match=models.MatchAny(any=denied))
    ])


def retrieve(query: str, role: str = "employee", top_k: int = TOP_K) -> dict:
    """Embed the query and return the top-k closest chunks this role may see, with scores and sources."""
    query_embedding = embed_texts([query], kind="query")[0][0]

    qc = get_client()
    hits = qc.query_points(COLLECTION, query=query_embedding, limit=top_k, with_payload=True,
                           query_filter=permission_filter(role)).points
    qc.close()

    results = []
    for rank, hit in enumerate(hits, start=1):
        p = hit.payload
        results.append({
            "rank": rank,
            "chunk_id": p["chunk_id"],
            "document": p["text"],
            "score": round(hit.score, 4),               # cosine similarity: 1 = same meaning
            "distance": round(max(0.0, 1 - hit.score), 4),   # cosine distance: 0 = same meaning
            "source": {
                "file_name": p["file_name"],
                "doc_id": p["doc_id"],
                "section": p["section_path"],
                "sheet": p.get("sheet"),
                "page_start": p.get("page_start"),
                "page_end": p.get("page_end"),
            },
            "access_tags": p["access_tags"],
        })
    return {"query": query, "role": role, "query_embedding": query_embedding, "results": results}


def source_label(src: dict) -> str:
    label = f"{src['file_name']} | {src['section']}"
    if src["page_start"]:
        pages = src["page_start"] if src["page_start"] == src["page_end"] else f"{src['page_start']}-{src['page_end']}"
        label += f" | page {pages}"
    return label


def build_context(results: list) -> str:
    """Combine the top chunks into one context block, each with a number the answer can cite."""
    return "\n\n".join(f"[{r['rank']}] Source: {source_label(r['source'])}\n{r['document']}" for r in results)


def llm_options() -> dict:
    """Reasoning setting per provider. Small local models answer much faster with thinking switched off."""
    if PROVIDER == "ollama":
        return {"extra_body": {"think": False}}
    return {"reasoning": {"effort": "low"}}


def with_no_think(instructions: str) -> str:
    """Qwen3 models also obey '/no_think' written in the prompt: a second way to switch thinking off."""
    if PROVIDER == "ollama" and LLM_MODEL.startswith("qwen3"):
        return instructions + "\n/no_think"
    return instructions


def clean_answer(text: str) -> str:
    """If a local model still prints its thinking, keep only what comes after the closing </think> tag."""
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.strip()


def answer(query: str, role: str = "employee") -> dict:
    retrieved = retrieve(query, role)

    # Relevance cutoff: best score too low -> out of context, so skip the LLM (no LLM tokens spent)
    best_score = retrieved["results"][0]["score"] if retrieved["results"] else 0.0
    if best_score < MIN_SCORE:
        return {**retrieved, "context": "", "answer": NOT_FOUND, "llm_called": False,
                "best_score": best_score, "usage": {"input_tokens": 0, "output_tokens": 0}}

    context = build_context(retrieved["results"])

    response = llm_client().responses.create(
        model=LLM_MODEL,
        instructions=with_no_think(INSTRUCTIONS),
        input=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}],
        **llm_options(),
    )
    return {**retrieved, "context": context, "answer": clean_answer(response.output_text), "llm_called": True, "best_score": best_score,
            "usage": {"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ask the SwiftPay documents a question")
    parser.add_argument("question", nargs="*")
    parser.add_argument("--role", default="employee", choices=list(ROLE_TAGS))
    args = parser.parse_args()

    question = " ".join(args.question) or input("Question: ").strip()
    out = answer(question, args.role)

    print(f"\nProvider: {PROVIDER} | LLM: {LLM_MODEL} | collection: {COLLECTION} | cutoff: {MIN_SCORE}")
    print(f"Query: {out['query']}   (role: {out['role']}, can see: {', '.join(sorted(ROLE_TAGS[out['role']]))})")
    print(f"Query embedding: {len(out['query_embedding'])} numbers, first 5: {[round(x, 4) for x in out['query_embedding'][:5]]}")
    print(f"\nTop {TOP_K} chunks:")
    for r in out["results"]:
        print(f"  [{r['rank']}] score {r['score']}  distance {r['distance']}  {source_label(r['source'])}  tags={r['access_tags']}")
        print(f"      {r['document'][:160].replace(chr(10), ' / ')}...")
    print(f"\nAnswer:\n{out['answer']}")
    if out["llm_called"]:
        print(f"\n[tokens: {out['usage']['input_tokens']} in / {out['usage']['output_tokens']} out]")
    else:
        print(f"\n[LLM skipped: best score {out['best_score']} is below the {MIN_SCORE} cutoff, 0 LLM tokens]")
