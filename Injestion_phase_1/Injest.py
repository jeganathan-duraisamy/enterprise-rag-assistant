"""
Sprint 3: Document ingestion pipeline

    Upload -> Validate -> Extract text -> Clean -> Chunk -> Metadata -> Embeddings -> Store in Qdrant

Each step lives in its own file (validate.py, extract.py, clean.py, chunking.py, metadata.py,
embeddings.py, vector_store.py) and can be run alone. This file runs them all, in order, for every document.

Usage:
    python Injest.py                     # every file in Dataset/
    python Injest.py path/to/file.pdf    # one file (or a folder)
    python Injest.py --dry-run           # steps 1-5 only: no OpenAI calls, no database

Outputs you can open and inspect:
    data/documents/<file>          validated copy (step 1)
    data/processed/<file>.json     extracted + cleaned structure (steps 2-3)
    data/chunks/<file>.jsonl       chunks with metadata (steps 4-5)
    data/embeddings/<file>.jsonl   chunk_id + vector (step 6)
    data/qdrant/                   the vector database (step 7, when not using Docker)
"""
import argparse
import json
import sys
from pathlib import Path

from chunk import make_chunks
from clean import clean_document
from config import BASE_DIR, CHUNKS_DIR, COLLECTION, EMBED_DIM, EMBED_MODEL, PROCESSED_DIR, RAW_DIR
from extract import extract, stats
from metadata import add_metadata, document_metadata
from validate import ValidationError, store_file, validate_file


def process_file(path: Path, dry_run: bool, qc=None) -> dict:
    print(f"\n=== {path.name}")

    # 1. Upload + validate
    info = validate_file(path)
    stored = store_file(path, info)
    print(f"  [1] validate   OK  ({info['file_type']}, {info['size_bytes'] / 1024:.1f} KB)")

    # 2. Extract text (structure kept)
    doc = extract(stored)
    s = stats(doc)
    pages = f"{s['pages']} pages, " if s["pages"] else ""
    print(f"  [2] extract    {pages}{s['characters']:,} chars, {s['words']:,} words, "
          f"{s['headings']} headings, {s['tables']} tables")

    # 3. Clean
    doc = clean_document(doc)
    s2 = stats(doc)
    print(f"  [3] clean      {s['characters']:,} -> {s2['characters']:,} chars")
    (PROCESSED_DIR / f"{info['file_name']}.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. Chunk
    chunks = make_chunks(doc, info["file_name"])
    sizes = [c["word_count"] for c in chunks]
    methods = sorted({c["chunk_method"] for c in chunks})
    print(f"  [4] chunk      {len(chunks)} chunks ({', '.join(methods)}), "
          f"words avg {sum(sizes) // max(len(sizes), 1)}, max {max(sizes, default=0)}")

    # 5. Metadata
    doc_meta = document_metadata(doc, info)
    chunks = add_metadata(chunks, doc_meta)
    n_pii = sum(c["pii"] for c in chunks)
    print(f"  [5] metadata   doc_id={doc_meta['doc_id']}, department={doc_meta['department']}, "
          f"classification={doc_meta['classification']}, pii chunks={n_pii}")
    with open(CHUNKS_DIR / f"{info['file_name']}.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    result = {"file": info["file_name"], "chunks": len(chunks), "pii": n_pii, "tokens": 0, "stored": 0}
    if dry_run or not chunks:
        return result

    # 6. Embeddings
    from embeddings import cost_usd, embed_texts
    vectors, tokens = embed_texts([c["text"] for c in chunks])
    print(f"  [6] embed      {len(vectors)} vectors x {len(vectors[0])} numbers, {tokens:,} tokens (${cost_usd(tokens):.5f})")
    embeddings_dir = BASE_DIR / "data" / "embeddings"
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    with open(embeddings_dir / f"{info['file_name']}.jsonl", "w", encoding="utf-8") as f:
        for c, v in zip(chunks, vectors):
            f.write(json.dumps({"chunk_id": c["chunk_id"], "vector": v}) + "\n")

    # 7. Store in Qdrant (old points of the same doc_id are replaced, so no duplicates)
    from vector_store import replace_document
    stored_n = replace_document(qc, doc_meta["doc_id"], chunks, vectors)
    print(f"  [7] store      {stored_n} points saved in '{COLLECTION}'")

    result.update(tokens=tokens, stored=stored_n)
    return result


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into the vector database.")
    parser.add_argument("paths", nargs="*", help="files or folders (default: Dataset/)")
    parser.add_argument("--dry-run", action="store_true", help="run steps 1-5 only (no API calls, no database)")
    args = parser.parse_args()

    files = []
    for p in (Path(x) for x in (args.paths or [RAW_DIR])):
        files.extend(sorted(f for f in p.iterdir() if f.is_file()) if p.is_dir() else [p])
    if not files:
        sys.exit(f"No files found. Put your documents in {RAW_DIR}")

    qc = None
    if not args.dry_run:
        from vector_store import ensure_collection, get_client
        qc = get_client()
        ensure_collection(qc, EMBED_DIM)
        print(f"Embedding model: {EMBED_MODEL} | Collection: {COLLECTION}")

    results, rejected = [], []
    for f in files:
        try:
            results.append(process_file(f, args.dry_run, qc))
        except ValidationError as e:
            print(f"  [1] validate   REJECTED: {e}")
            rejected.append(f.name)

    # Summary
    print("\n" + "=" * 70)
    print(f"Files ingested: {len(results)}   rejected: {len(rejected)}")
    print(f"Chunks: {sum(r['chunks'] for r in results)}   (pii: {sum(r['pii'] for r in results)})")
    if not args.dry_run:
        from embeddings import cost_usd
        from vector_store import collection_stats
        tokens = sum(r["tokens"] for r in results)
        print(f"Embedding tokens: {tokens:,}   cost: ${cost_usd(tokens):.5f}")
        st = collection_stats(qc)
        print(f"Qdrant '{COLLECTION}': {st['points']} points, {st['pii_points']} marked pii")
        qc.close()


if __name__ == "__main__":
    main()