"""
Step 7: Store in the vector database (Qdrant)

Collection "enterprise_knowledge_chunks": one chunk = one point
    id      : UUID made from chunk_id  -> uploading the same file again overwrites, no duplicates
    vector  : 1,536 numbers, compared with cosine similarity
    payload : chunk text + all metadata

Runs without Docker by default (data saved in data/qdrant/).
Set QDRANT_URL=http://localhost:6333 in .env to use the Qdrant server in Docker (with the dashboard).

Run it on its own to load data/chunks/ + data/embeddings/ into Qdrant:   python vector_store.py
(no API calls; run python embeddings.py first)
"""
import uuid

from qdrant_client import QdrantClient, models

from config import COLLECTION, QDRANT_PATH, QDRANT_URL

INDEXED_FIELDS = {
    "doc_id": models.PayloadSchemaType.KEYWORD,
    "file_name": models.PayloadSchemaType.KEYWORD,
    "access_tags": models.PayloadSchemaType.KEYWORD,
    "department": models.PayloadSchemaType.KEYWORD,
    "pii": models.PayloadSchemaType.BOOL,
}


def get_client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL) if QDRANT_URL else QdrantClient(path=str(QDRANT_PATH))


def ensure_collection(qc: QdrantClient, dim: int) -> None:
    if qc.collection_exists(COLLECTION):
        return
    qc.create_collection(COLLECTION, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
    if QDRANT_URL:                                  # payload indexes only matter on the server
        for field, schema in INDEXED_FIELDS.items():
            qc.create_payload_index(COLLECTION, field_name=field, field_schema=schema)


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def replace_document(qc: QdrantClient, doc_id: str, chunks: list, vectors: list) -> int:
    """Delete ALL old points of this document (any version, any file name), then insert the new ones."""
    qc.delete(COLLECTION, points_selector=models.FilterSelector(filter=models.Filter(
        must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))])))
    points = [models.PointStruct(id=point_id(c["chunk_id"]), vector=v, payload=c) for c, v in zip(chunks, vectors)]
    qc.upsert(COLLECTION, points=points, wait=True)
    return len(points)


def collection_stats(qc: QdrantClient) -> dict:
    total = qc.count(COLLECTION, exact=True).count
    pii = qc.count(COLLECTION, exact=True, count_filter=models.Filter(
        must=[models.FieldCondition(key="pii", match=models.MatchValue(value=True))])).count
    return {"points": total, "pii_points": pii}


if __name__ == "__main__":
    import json

    from config import BASE_DIR, CHUNKS_DIR, EMBED_DIM

    EMBEDDINGS_DIR = BASE_DIR / "data" / "embeddings"
    files = sorted(CHUNKS_DIR.glob("*.jsonl"))
    if not files:
        raise SystemExit("No files in data/chunks/. Run python metadata.py first.")

    qc = get_client()
    ensure_collection(qc, EMBED_DIM)
    for f in files:
        emb_file = EMBEDDINGS_DIR / f.name
        if not emb_file.exists():
            print(f"{f.name}: SKIPPED, no vectors in data/embeddings/ (run python embeddings.py)")
            continue
        chunks = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
        vectors = {}
        for line in emb_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                vectors[row["chunk_id"]] = row["vector"]
        missing = [c["chunk_id"] for c in chunks if c["chunk_id"] not in vectors]
        if missing:
            print(f"{f.name}: SKIPPED, {len(missing)} chunks have no vector (re-run python embeddings.py)")
            continue
        n = replace_document(qc, chunks[0]["doc_id"], chunks, [vectors[c["chunk_id"]] for c in chunks])
        print(f"{f.name}: {n} points saved (doc_id {chunks[0]['doc_id']})")

    st = collection_stats(qc)
    print(f"\nQdrant '{COLLECTION}': {st['points']} points, {st['pii_points']} marked pii")
    print("Stored in:", QDRANT_URL or QDRANT_PATH)
    qc.close()
