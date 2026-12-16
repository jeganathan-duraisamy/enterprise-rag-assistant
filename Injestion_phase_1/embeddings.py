"""
Step 6: Generate embeddings (OpenAI text-embedding-3-small, or nomic-embed-text through Ollama when PROVIDER=ollama)

Each chunk text -> a list of 1,536 numbers. Similar meaning gives similar numbers.
We send chunks in batches (one API call per 100 chunks) instead of one call per chunk.

Run it on its own to embed every chunk file in data/chunks/ (made by metadata.py):   python embeddings.py
The vectors are saved in data/embeddings/<file>.jsonl (chunk_id + vector), ready for the vector database.
This step calls the OpenAI API: about 10,000 tokens for our 8 files, roughly $0.0002.
"""
from config import EMBED_BATCH_SIZE, EMBED_MODEL, EMBED_PRICE_PER_1M, llm_client

_client = None


def client():
    global _client
    if _client is None:
        _client = llm_client()                  # OpenAI cloud, or Ollama on this computer (config.PROVIDER)
    return _client


def add_task_prefix(texts: list, kind: str) -> list:
    """nomic-embed-text is trained to see 'search_document: ' on stored text and 'search_query: ' on questions.
    Other models (OpenAI) don't need it, so the texts are returned unchanged."""
    if not EMBED_MODEL.startswith("nomic-embed"):
        return texts
    prefix = "search_query: " if kind == "query" else "search_document: "
    return [prefix + t for t in texts]


def embed_texts(texts: list, kind: str = "document") -> tuple:
    """Return (vectors, tokens_used). kind = 'document' for chunks, 'query' for questions.
    Vectors come back in the same order as texts."""
    texts = add_task_prefix(texts, kind)
    vectors, tokens = [], 0
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start:start + EMBED_BATCH_SIZE]
        resp = client().embeddings.create(model=EMBED_MODEL, input=batch)
        vectors.extend(item.embedding for item in sorted(resp.data, key=lambda d: d.index))
        usage = getattr(resp, "usage", None)
        tokens += getattr(usage, "total_tokens", 0) or 0       # Ollama may not report tokens
    return vectors, tokens


def cost_usd(tokens: int) -> float:
    return tokens / 1_000_000 * EMBED_PRICE_PER_1M


if __name__ == "__main__":
    import json

    from config import BASE_DIR, CHUNKS_DIR

    EMBEDDINGS_DIR = BASE_DIR / "data" / "embeddings"
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(CHUNKS_DIR.glob("*.jsonl"))
    if not files:
        raise SystemExit("No files in data/chunks/. Run python metadata.py first.")

    total_tokens = 0
    for f in files:
        chunks = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
        vectors, tokens = embed_texts([c["text"] for c in chunks])
        total_tokens += tokens
        with open(EMBEDDINGS_DIR / f.name, "w", encoding="utf-8") as out:
            for c, v in zip(chunks, vectors):
                out.write(json.dumps({"chunk_id": c["chunk_id"], "vector": v}) + "\n")
        print(f"{f.name}: {len(vectors)} vectors x {len(vectors[0])} numbers, {tokens:,} tokens "
              f"(${cost_usd(tokens):.5f})  first 5: {[round(x, 4) for x in vectors[0][:5]]}")

    print(f"\nTotal: {total_tokens:,} tokens, ${cost_usd(total_tokens):.5f}. Saved in data/embeddings/")
