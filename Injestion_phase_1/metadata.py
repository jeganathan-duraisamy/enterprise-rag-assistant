"""
Step 5: Add metadata

Document level (same for every chunk of a file):
    doc_id, title, file_name, file_type, version, owner, department, classification
    -> read from the "Document control" table (or the "About" sheet), with safe defaults
Chunk level:
    chunk_id, section_path, page_start / page_end, sheet, access_tags, pii

Access tags drive the permission filter later:
    Internal              -> ["internal"]
    Confidential          -> ["confidential"]
    Restricted / personal -> ["restricted", "pii"]
A chunk is also marked ["restricted", "pii"] when its section says "personal data" / "Restricted",
or when its text contains an email address or a phone number.

Run it on its own to add metadata to every file in data/processed/:   python metadata.py
"""
from datetime import datetime, timezone

DEPARTMENTS = {"HR": "Human Resources", "OPS": "IT Operations", "FIN": "Finance", "SEC": "Security", "IT": "IT"}


# ----------------------------------------------------------------------------- PII checks
def has_email(text: str) -> bool:
    """A word with an @ and a dot after it, e.g. arjun.mehta@swiftpay.example"""
    for word in text.split():
        name, at, domain = word.partition("@")
        if at and name and "." in domain:
            return True
    return False


def has_phone(text: str) -> bool:
    """10 or more digits in a row, allowing spaces, + and - between them, e.g. +91 90000 11001"""
    digits = 0
    for ch in text:
        if ch.isdigit():
            digits += 1
            if digits >= 10:
                return True
        elif ch not in " +-":
            digits = 0
    return False


# ----------------------------------------------------------------------------- document level
def document_control(doc: dict) -> dict:
    """Find the Field/Detail table that holds 'Document ID', 'Version', 'Classification'..."""
    for b in doc["blocks"]:
        if b["type"] in ("table", "sheet"):
            pairs = {r[0].strip().lower(): r[1].strip() for r in b["rows"] if len(r) >= 2}
            if "document id" in pairs:
                return pairs
    return {}


def classification_of(control: dict, header_text: str) -> str:
    value = control.get("classification", "")
    if value:
        return value
    for word in ("RESTRICTED", "CONFIDENTIAL", "INTERNAL", "PUBLIC"):   # e.g. Word header "... CONFIDENTIAL"
        if word in header_text.upper():
            return word.capitalize()
    return "Internal"                                                   # safe default


def department_of(doc_id: str) -> str:
    """POL-HR-010 -> HR -> Human Resources"""
    parts = doc_id.split("-")
    if len(parts) >= 3 and parts[0].isalpha() and parts[0].isupper():
        return DEPARTMENTS.get(parts[1], parts[1])
    return "General"


def base_tags(classification: str) -> list:
    c = classification.split(".")[0].lower()     # "Confidential. Appendix B is Restricted" -> "confidential"
    if "restricted" in c or "personal" in c:
        return ["restricted", "pii"]
    if "confidential" in c:
        return ["confidential"]
    if "public" in c:
        return ["public"]
    return ["internal"]


def document_metadata(doc: dict, info: dict) -> dict:
    control = document_control(doc)
    doc_id = control.get("document id") or info["file_name"].rsplit(".", 1)[0]
    return {
        "doc_id": doc_id,
        "title": control.get("title") or doc["title"],
        "file_name": info["file_name"],
        "file_type": info["file_type"],
        "version": control.get("version"),
        "owner": control.get("owner"),
        "department": department_of(doc_id),
        "classification": classification_of(control, doc.get("header_text", "")),
        "total_pages": doc.get("pages"),
        "sha256": info["sha256"],
    }


# ----------------------------------------------------------------------------- chunk level
def chunk_tags(chunk: dict, doc_tags: list) -> list:
    tags = set(doc_tags)
    section = chunk["section_path"].lower()
    if "personal data" in section or "restricted" in section or has_email(chunk["text"]) or has_phone(chunk["text"]):
        tags.discard("internal")
        tags.update({"restricted", "pii"})
    return sorted(tags)


def add_metadata(chunks: list, doc_meta: dict) -> list:
    doc_tags = base_tags(doc_meta["classification"])
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for c in chunks:
        c.update(doc_meta)
        c["access_tags"] = chunk_tags(c, doc_tags)
        c["pii"] = "pii" in c["access_tags"]
        c["ingested_at"] = now
    return chunks


if __name__ == "__main__":
    import json

    from chunk import make_chunks
    from config import CHUNKS_DIR, PROCESSED_DIR, RAW_DIR
    from validate import validate_file

    files = sorted(PROCESSED_DIR.glob("*.json"))
    if not files:
        raise SystemExit("No files in data/processed/. Run python clean.py first.")
    total_pii = 0
    for f in files:
        doc = json.loads(f.read_text(encoding="utf-8"))
        file_name = f.name[:-len(".json")]
        info = validate_file(RAW_DIR / file_name)                 # file_name, file_type, sha256
        chunks = add_metadata(make_chunks(doc, file_name), document_metadata(doc, info))
        with open(CHUNKS_DIR / f"{file_name}.jsonl", "w", encoding="utf-8") as out:
            for c in chunks:
                out.write(json.dumps(c, ensure_ascii=False) + "\n")
        pii = sum(c["pii"] for c in chunks)
        total_pii += pii
        m = chunks[0] if chunks else {}
        print(f"{file_name}\n   doc_id={m.get('doc_id')} | department={m.get('department')} | "
              f"classification={m.get('classification')} | chunks={len(chunks)} | pii chunks={pii}")
    print(f"\nTotal pii chunks: {total_pii}. Chunks with metadata saved in data/chunks/")
