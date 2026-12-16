"""
Answer cache: a repeated question is answered from disk in milliseconds, with no LLM or embedding calls.

How a cache key is built (all three must match for a hit):
    1. the question, normalised   "How many SICK days do I get??" == "how many sick days do i get"
    2. the user's role            an HR answer (with personal data) must never be served to an employee
    3. a data fingerprint         re-running Injest.py changes data/processed, so old answers expire automatically
    4. the provider + model       a cloud (gpt-6-luna) answer is never served when you run the local model

Not cached:
    - follow-up questions in chat mode ("who is HIS manager?" depends on earlier turns; the agent checks this)
    - "Maximum agent steps reached." and errors

The cache lives in data/cache/answer_cache.json. data/ is in .gitignore, which matters: cached HR answers
can contain personal data.

Usage (from Gen_AI/):
    python tool_calling\\cache.py           # show what is cached
    python tool_calling\\cache.py --clear   # empty the cache
"""
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Injestion_phase_1"))
from config import BASE_DIR, LLM_MODEL, PROCESSED_DIR, PROVIDER   # Injestion_phase_1/config.py

CACHE_FILE = BASE_DIR / "data" / "cache" / "answer_cache.json"
MAX_AGE_DAYS = 7          # an answer older than this is asked again


def normalise(question: str) -> str:
    """Lowercase, drop punctuation, single spaces."""
    kept = "".join(char if char.isalnum() else " " for char in question.lower())
    return " ".join(kept.split())


def data_fingerprint() -> str:
    """Changes whenever a processed document is added, removed or re-ingested."""
    files = sorted(f"{p.name}:{p.stat().st_mtime_ns}" for p in PROCESSED_DIR.glob("*.json"))
    return hashlib.sha256("|".join(files).encode()).hexdigest()[:16]


def cache_key(question: str, role: str) -> str:
    return hashlib.sha256(f"{PROVIDER}|{LLM_MODEL}|{role}|{normalise(question)}|{data_fingerprint()}".encode()).hexdigest()


def _load() -> dict:
    if CACHE_FILE.exists():
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    return {}


def get(question: str, role: str):
    """Return the cached answer, or None on a miss / expired entry."""
    entry = _load().get(cache_key(question, role))
    if entry and time.time() - entry["created_at"] < MAX_AGE_DAYS * 86400:
        return entry["answer"]
    return None


def put(question: str, role: str, answer: str) -> None:
    cache = _load()
    cache[cache_key(question, role)] = {"question": question, "role": role, "answer": answer, "created_at": time.time()}
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    CACHE_FILE.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")


def clear() -> None:
    CACHE_FILE.unlink(missing_ok=True)


if __name__ == "__main__":
    if "--clear" in sys.argv:
        clear()
        print("Cache cleared.")
    else:
        entries = _load().values()
        print(f"{len(entries)} cached answers in {CACHE_FILE}")
        for e in entries:
            age_min = (time.time() - e["created_at"]) / 60
            print(f"  [{e['role']}] {e['question']}   ({age_min:.0f} min old)")

