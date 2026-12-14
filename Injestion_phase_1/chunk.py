"""
Step 4: Split into chunks (structure-aware chunking)

One method per document type, so every chunk is ONE meaningful part:

  Documents (PDF, DOCX, HTML, MD, TXT)  ->  section / heading chunking
      one chunk per section; tables inside a section are written as one line per row
      ("| City: Mumbai | Hotel limit per night (INR): 5,000 |"), so values stay with their labels.
  Spreadsheets (XLSX, XLS, CSV)         ->  table-row chunking
      one chunk per row; 2-column sheets (Field / Detail) stay together as one key-value chunk.
  Anything too long (> MAX_CHUNK_WORDS) ->  recursive fallback
      split at paragraphs / table rows, then sentences, then words (with a small overlap).

Every chunk starts with its TITLE PATH ("Leave, Travel and Expense Policy > 5. Business travel > 5.2 Hotel limits"),
so it still makes sense on its own, and gets a stable id: "<file>::0000", "<file>::0001", ...

Run it on its own to chunk every file in data/processed/ (made by clean.py):   python chunking.py
"""
from config import MAX_CHUNK_WORDS, MIN_CHUNK_WORDS, OVERLAP_WORDS


def words(text: str) -> int:
    return len(text.split())


def table_to_lines(rows) -> list:
    """Each row becomes one line with its column names: | Header: value | Header: value |"""
    if len(rows) < 2:
        return [" | ".join(rows[0])] if rows else []
    header, lines = rows[0], []
    for row in rows[1:]:
        cells = [f"{header[i] if i < len(header) and header[i] else f'Column {i + 1}'}: {v}"
                 for i, v in enumerate(row) if v]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def split_sentences(text: str) -> list:
    """Split text after every word that ends with . ! or ?"""
    sentences, current = [], []
    for word in text.split(" "):
        current.append(word)
        if word.endswith((".", "!", "?")):
            sentences.append(" ".join(current))
            current = []
    if current:
        sentences.append(" ".join(current))
    return sentences


def split_long_unit(text: str, limit: int) -> list:
    """Recursive fallback for one unit that is too long: sentences first, then words with overlap."""
    if words(text) <= limit:
        return [text]
    sentences = split_sentences(text)
    if len(sentences) > 1:
        return pack(sentences, limit)
    tokens, out, step = text.split(), [], max(1, limit - OVERLAP_WORDS)
    for start in range(0, len(tokens), step):
        out.append(" ".join(tokens[start:start + limit]))
        if start + limit >= len(tokens):
            break
    return out


def pack(units: list, limit: int) -> list:
    """Greedily put units (paragraphs / rows / sentences) together while they fit in the limit."""
    pieces, current = [], []
    for unit in units:
        for part in split_long_unit(unit, limit):
            if current and words("\n".join(current + [part])) > limit:
                pieces.append("\n".join(current))
                current = []
            current.append(part)
    if current:
        pieces.append("\n".join(current))
    return pieces


def sections_of(doc: dict) -> list:
    """Walk the blocks and group them under their heading path."""
    sections, stack, current = [], [], {"path": [], "units": [], "pages": []}

    def close():
        if current["units"]:
            sections.append(current)

    for b in doc["blocks"]:
        if b["type"] == "heading":
            close()
            while stack and stack[-1][0] >= b["level"]:
                stack.pop()
            stack.append((b["level"], b["text"]))
            current = {"path": [t for _, t in stack], "units": [], "pages": []}
        elif b["type"] == "text":
            current["units"].extend(line for line in b["text"].split("\n") if line.strip())
        elif b["type"] == "table":
            current["units"].extend(table_to_lines(b["rows"]))
        for key in ("page", "page_end"):
            if b.get(key):
                current["pages"].append(b[key])
    close()
    return sections


def chunk_document(doc: dict) -> list:
    chunks = []
    for sec in sections_of(doc):
        path = " > ".join([doc["title"]] + sec["path"])
        limit = MAX_CHUNK_WORDS - words(path)
        for piece in pack(sec["units"], limit):
            if words(piece) < MIN_CHUNK_WORDS:
                continue
            chunks.append({
                "text": f"{path}\n{piece}",
                "section_path": path,
                "page_start": min(sec["pages"]) if sec["pages"] else None,
                "page_end": max(sec["pages"]) if sec["pages"] else None,
                "sheet": None,
                "chunk_method": "section",
            })
    return chunks


def chunk_spreadsheet(doc: dict) -> list:
    chunks = []
    for sheet in (b for b in doc["blocks"] if b["type"] == "sheet"):
        path = f"{doc['title']} > {sheet['name']}"
        limit = MAX_CHUNK_WORDS - words(path)
        rows = sheet["rows"]
        n_cols = max((len(r) for r in rows), default=0)

        if n_cols <= 2:
            # Key-value sheet (Field / Detail, Measure / Count): keep it together
            lines = [f"{r[0]}: {r[1] if len(r) > 1 else ''}".strip() for r in rows[1:]] if rows else []
            units = sheet["notes"] + lines
            for piece in pack(units, limit):
                chunks.append({"text": f"{path}\n{piece}", "section_path": path, "page_start": None,
                               "page_end": None, "sheet": sheet["name"], "chunk_method": "key_value"})
        else:
            # Data table: one chunk per row, each row keeps its column names
            for line in table_to_lines(rows):
                for piece in split_long_unit(line, limit):
                    chunks.append({"text": f"{path}\n{piece}", "section_path": path, "page_start": None,
                                   "page_end": None, "sheet": sheet["name"], "chunk_method": "table_row"})
            if sheet["notes"]:
                for piece in pack(sheet["notes"], limit):
                    chunks.append({"text": f"{path}\n{piece}", "section_path": path, "page_start": None,
                                   "page_end": None, "sheet": sheet["name"], "chunk_method": "key_value"})
    return chunks


def make_chunks(doc: dict, file_name: str) -> list:
    chunks = chunk_spreadsheet(doc) if doc["kind"] == "spreadsheet" else chunk_document(doc)
    for i, c in enumerate(chunks):
        c["chunk_id"] = f"{file_name}::{i:04d}"
        c["chunk_index"] = i
        c["word_count"] = words(c["text"])
    return chunks


if __name__ == "__main__":
    import json

    from config import CHUNKS_DIR, PROCESSED_DIR

    files = sorted(PROCESSED_DIR.glob("*.json"))
    if not files:
        raise SystemExit("No files in data/processed/. Run python clean.py first.")
    total = 0
    for f in files:
        doc = json.loads(f.read_text(encoding="utf-8"))
        file_name = f.name[:-len(".json")]                 # "policy.docx.json" -> "policy.docx"
        chunks = make_chunks(doc, file_name)
        total += len(chunks)
        sizes = [c["word_count"] for c in chunks]
        methods = ", ".join(sorted({c["chunk_method"] for c in chunks}))
        with open(CHUNKS_DIR / f"{file_name}.jsonl", "w", encoding="utf-8") as out:
            for c in chunks:
                out.write(json.dumps(c, ensure_ascii=False) + "\n")
        print(f"{file_name}: {len(chunks)} chunks ({methods}), words avg {sum(sizes) // max(len(sizes), 1)}, max {max(sizes, default=0)}")
    print(f"\nTotal: {total} chunks, saved in data/chunks/")
