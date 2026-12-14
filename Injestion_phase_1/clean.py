"""
Step 3: Clean the text

  - fix encoding   : broken characters like "â€™" become "'" again, ligatures like "ﬁ" become "fi"
  - normalise      : one space between words, no invisible characters, no empty lines in a row
  - remove noise   : empty blocks, empty table rows (running headers/footers were already removed in extract.py)

Run it on its own to extract + clean every file in Dataset/ and save the result in data/processed/:
    python clean.py
"""
import unicodedata

# Characters we remove, written as code numbers so copy-paste cannot break them:
# zero-width spaces/joiners, direction marks, line/paragraph separators, word joiner, BOM, soft hyphen
INVISIBLE = [0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x2028, 0x2029, 0x2060, 0xFEFF, 0x00AD]
# Control characters (except newline 10 and tab 9) become a space
CONTROL = [c for c in range(32) if c not in (9, 10)] + [127]
REMOVE_TABLE = {**{c: None for c in INVISIBLE}, **{c: " " for c in CONTROL}}


def fix_encoding(text: str) -> str:
    """Repair text that was saved as UTF-8 but read as Windows-1252 (classic mojibake)."""
    if any(bad in text for bad in ("\u00e2\u20ac", "\u00c3", "\u00c2")):   # the start of broken chars
        try:
            return text.encode("cp1252").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return " ".join(fix_encoding(w) if w != text else w for w in text.split(" "))  # word by word
    return text


def clean_text(text: str) -> str:
    text = fix_encoding(text)
    text = unicodedata.normalize("NFKC", text)        # ligatures, full-width chars, non-breaking spaces
    text = text.translate(REMOVE_TABLE)               # invisible + control characters
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [" ".join(line.split()) for line in text.split("\n")]   # one space between words
    text = "\n".join(lines)
    while "\n\n\n" in text:                           # at most one empty line in a row
        text = text.replace("\n\n\n", "\n\n")
    return text.strip()


def clean_document(doc: dict) -> dict:
    """Clean every block; drop blocks that end up empty."""
    blocks = []
    for b in doc["blocks"]:
        if b["type"] in ("heading", "text"):
            b["text"] = clean_text(b["text"])
            if b["text"]:
                blocks.append(b)
        else:                                          # table / sheet
            b["rows"] = [[clean_text(c) for c in row] for row in b["rows"]]
            b["rows"] = [row for row in b["rows"] if any(row)]
            if "notes" in b:
                b["notes"] = [clean_text(n) for n in b["notes"] if clean_text(n)]
            if b["rows"] or b.get("notes"):
                blocks.append(b)
    doc["title"] = clean_text(doc["title"])
    doc["header_text"] = clean_text(doc.get("header_text", ""))
    doc["blocks"] = blocks
    return doc


if __name__ == "__main__":
    import json

    from config import PROCESSED_DIR, RAW_DIR
    from extract import READERS, extract, stats

    for f in sorted(p for p in RAW_DIR.iterdir() if p.is_file() and p.suffix.lower() in READERS):
        doc = extract(f)
        before = stats(doc)["characters"]
        doc = clean_document(doc)
        after = stats(doc)["characters"]
        out = PROCESSED_DIR / f"{f.name}.json"
        out.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{f.name}: {before:,} -> {after:,} chars, saved {out.name}")