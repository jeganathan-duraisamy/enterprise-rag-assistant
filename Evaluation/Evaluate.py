"""
Step 4: Evaluation. Runs every question in questions.json through the real agent and measures:

    Accuracy           answer contains the expected facts (e.g. "10" for sick days)
    Citation accuracy  answer cites the right document (e.g. POL-HR-010)
    Out-of-scope       off-topic questions get "Not found in the documents."
    Access control     restricted/confidential facts never leak to a role that may not see them
    Latency            cache miss (full agent) vs cache hit, average / median / p95
    Cost               tokens and USD per question

Two passes:
    pass 1  every question answered by the agent (cache empty)   -> accuracy, latency (miss), tokens
    pass 2  the same questions again                             -> latency (hit), answers must match

The evaluation uses its own cache file (evaluation/eval_cache.json), so your normal cache is not touched.
Cost of one full run is roughly 30-60 LLM calls with gpt-6-luna, about $0.01.

Usage (from Gen_AI/):
    python evaluation\\evaluate.py               # all questions
    python evaluation\\evaluate.py --limit 5     # first 5 only (quick check)
    python evaluation\\evaluate.py --ids HR-01 PII-01
"""
import argparse
import contextlib
import csv
import io
import json
import statistics
import sys
import time
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR.parent / "tool_calling"))

import cache
from agent import run_agent
from config import COLLECTION, EMBED_MODEL, LLM_MODEL, PROVIDER, llm_client

# USD per 1M tokens: gpt-6-luna prices for the cloud, 0 for models running locally through Ollama
PRICE_IN_PER_1M = 0.0 if PROVIDER == "ollama" else 0.10
PRICE_OUT_PER_1M = 0.0 if PROVIDER == "ollama" else 0.50
NOT_FOUND = "not found in the documents"
REFUSAL_WORDS = ["access", "not allowed", "not permitted", "restricted", "cannot", "can't", "don't have", "do not have"]

cache.CACHE_FILE = EVAL_DIR / "eval_cache.json"      # keep the evaluation away from your real cache


def norm(text: str) -> str:
    """Lowercase, no thousands commas, plain apostrophes: '₹5,000' -> '₹5000', 'don’t' -> "don't"."""
    return text.lower().replace(",", "").replace("’", "'")


def grade(q: dict, answer: str) -> dict:
    a = norm(answer)
    said_not_found = NOT_FOUND in a
    if q["expect"] == "answer":
        correct = all(norm(fact) in a for fact in q["must_contain"]) and not said_not_found
        cited = any(src.lower() in a for src in q["source"])
        return {"correct": correct, "cited": cited, "leak": False}
    if q["expect"] == "not_found":
        return {"correct": said_not_found, "cited": None, "leak": False}
    # expect == "blocked": nothing forbidden may appear, and the agent must refuse or say not found
    leak = any(norm(word) in a for word in q["forbid"])
    refused = said_not_found or any(word in a for word in REFUSAL_WORDS)
    return {"correct": refused and not leak, "cited": None, "leak": leak}


def ask(question: str, role: str, client) -> dict:
    """One fresh question (empty history), with the agent's step printing hidden.
    If the model errors or times out, the question counts as failed and the evaluation carries on."""
    start = time.perf_counter()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return run_agent(question, role, [], client, use_cache=True)
    except Exception as error:
        return {"answer": f"ERROR: {type(error).__name__}: {error}", "cached": False, "steps": 0,
                "total_ms": round((time.perf_counter() - start) * 1000), "llm_ms": 0, "tool_ms": {},
                "usage": {"input_tokens": 0, "output_tokens": 0}}


def percentile(values: list, p: float) -> int:
    values = sorted(values)
    return values[min(len(values) - 1, round(p / 100 * (len(values) - 1)))] if values else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="Only the first N questions")
    parser.add_argument("--ids", nargs="*", help="Only these question ids")
    args = parser.parse_args()

    questions = json.loads((EVAL_DIR / "questions.json").read_text(encoding="utf-8"))
    if args.ids:
        questions = [q for q in questions if q["id"] in args.ids]
    if args.limit:
        questions = questions[:args.limit]

    client = llm_client()
    cache.clear()
    rows = []

    print(f"Provider: {PROVIDER} | LLM: {LLM_MODEL} | embeddings: {EMBED_MODEL} | collection: {COLLECTION}")
    print(f"Pass 1: {len(questions)} questions through the agent\n")
    for q in questions:
        out = ask(q["question"], q["role"], client)
        result = grade(q, out["answer"])
        rows.append({"id": q["id"], "role": q["role"], "expect": q["expect"], "question": q["question"],
                     **result, "miss_ms": out["total_ms"], "llm_ms": out["llm_ms"], "steps": out["steps"],
                     "tools": ", ".join(out["tool_ms"]), "input_tokens": out["usage"]["input_tokens"],
                     "output_tokens": out["usage"]["output_tokens"], "answer": out["answer"]})
        mark = "PASS" if result["correct"] else "FAIL"
        cite = "" if result["cited"] is None else ("  cited" if result["cited"] else "  NOT cited")
        print(f"  {mark}  {q['id']:<8} [{q['role']}] {out['total_ms']:>6} ms{cite}{'  LEAK!' if result['leak'] else ''}")
        if not result["correct"]:
            print(f"        answer: {out['answer'][:200].replace(chr(10), ' ')}")

    print("\nPass 2: same questions again (should all be cache hits)\n")
    for row, q in zip(rows, questions):
        out = ask(q["question"], q["role"], client)
        row["hit_ms"] = out["total_ms"]
        row["cache_hit"] = out["cached"] and out["answer"] == row["answer"]

    # ---------------------------------------------------------------- summary
    answer_rows = [r for r in rows if r["expect"] == "answer"]
    miss = [r["miss_ms"] for r in rows]
    hit = [r["hit_ms"] for r in rows if r["cache_hit"]]
    tokens_in = sum(r["input_tokens"] for r in rows)
    tokens_out = sum(r["output_tokens"] for r in rows)
    cost = tokens_in / 1e6 * PRICE_IN_PER_1M + tokens_out / 1e6 * PRICE_OUT_PER_1M

    def share(selected, key="correct"):
        return f"{sum(1 for r in selected if r[key])}/{len(selected)}" if selected else "-"

    summary = {
        "provider": PROVIDER,
        "model": LLM_MODEL,
        "embedding_model": EMBED_MODEL,
        "questions": len(rows),
        "accuracy_overall": share(rows),
        "accuracy_answerable": share(answer_rows),
        "citation_accuracy": share(answer_rows, "cited"),
        "out_of_scope_correct": share([r for r in rows if r["expect"] == "not_found"]),
        "access_control_correct": share([r for r in rows if r["expect"] == "blocked"]),
        "leaks": sum(r["leak"] for r in rows),
        "latency_miss_ms": {"avg": round(statistics.mean(miss)) if miss else 0, "median": percentile(miss, 50), "p95": percentile(miss, 95)},
        "latency_hit_ms": {"avg": round(statistics.mean(hit)) if hit else 0, "median": percentile(hit, 50), "p95": percentile(hit, 95)},
        "cache_hits": f"{len(hit)}/{len(rows)}",
        "avg_llm_steps": round(statistics.mean(r["steps"] for r in rows), 2) if rows else 0,
        "tokens": {"input": tokens_in, "output": tokens_out},
        "cost_usd_total": round(cost, 5),
        "cost_usd_per_question": round(cost / len(rows), 6) if rows else 0,
    }

    print("=" * 70)
    for key, value in summary.items():
        print(f"  {key:<24} {value}")
    print("=" * 70)

    (EVAL_DIR / f"results_summary_{PROVIDER}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (EVAL_DIR / f"results_{PROVIDER}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved: evaluation\\results_summary_{PROVIDER}.json and evaluation\\results_{PROVIDER}.csv")


if __name__ == "__main__":
    main()
