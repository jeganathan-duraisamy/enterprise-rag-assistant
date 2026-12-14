"""
Step 2: Extract text (one reader per file format)

Every reader returns the same shape, so the next steps do not care about the format:

    {
      "title":  "Leave, Travel and Expense Policy",
      "kind":   "document" | "spreadsheet",
      "pages":  4 or None,
      "header_text": "...",           # running header (used later to find the classification)
      "blocks": [
         {"type": "heading", "level": 1, "text": "4. Leave", "page": 2},
         {"type": "text",    "text": "The leave year runs ...", "page": 2},
         {"type": "table",   "rows": [["City", "Limit"], ["Mumbai", "5,000"]], "page": 2, "page_end": 3},
         {"type": "sheet",   "name": "Services", "rows": [[...], ...]},    # spreadsheets only
      ]
    }

We keep the STRUCTURE (headings, tables, page numbers), because the chunker needs it:
a table row must stay one line with its column names, and every chunk needs its section and page.

Run it on its own to see what is extracted from every file in Dataset/:   python extract.py
"""
import csv
import re
from collections import Counter
from datetime import date, datetime
from pathlib import Path


# ----------------------------------------------------------------------------- helpers
def cell_to_str(value) -> str:
    """Turn a spreadsheet/table cell into clean text (dates as YYYY-MM-DD, 12.0 as 12)."""
    if value is None:
        return ""
    if isinstance(value, (datetime, date)):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).replace("\n", " ").strip()


def clean_rows(rows):
    """Drop fully empty rows and trailing empty cells."""
    out = []
    for row in rows:
        row = [cell_to_str(c) for c in row]
        while row and not row[-1]:
            row.pop()
        if any(row):
            out.append(row)
    return out


# ----------------------------------------------------------------------------- DOCX
def read_docx(path: Path) -> dict:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    d = docx.Document(str(path))
    title, blocks = None, []

    for el in d.element.body.iterchildren():
        tag = el.tag.split("}")[1]
        if tag == "p":
            p = Paragraph(el, d)
            text = p.text.strip()
            if not text:
                continue
            style = p.style.name if p.style is not None else ""
            if style == "Title":
                title = text
            elif style.startswith("Heading"):
                level = int(re.sub(r"\D", "", style) or 1)
                blocks.append({"type": "heading", "level": level, "text": text, "page": None})
            elif style == "List Paragraph":
                blocks.append({"type": "text", "text": f"- {text}", "page": None})
            else:
                blocks.append({"type": "text", "text": text, "page": None})
        elif tag == "tbl":
            rows = clean_rows([[c.text for c in r.cells] for r in Table(el, d).rows])
            if rows:
                blocks.append({"type": "table", "rows": rows, "page": None})

    header = " ".join(p.text for s in d.sections for p in s.header.paragraphs)
    # Word does not store page numbers (they depend on the printer), so pages = None
    return {"title": title or path.stem, "kind": "document", "pages": None,
            "header_text": header, "blocks": blocks}


# ----------------------------------------------------------------------------- PDF
def read_pdf(path: Path) -> dict:
    import pdfplumber

    with pdfplumber.open(str(path)) as pdf:
        n_pages = len(pdf.pages)
        page_items = []                       # per page: list of (top, item)
        all_line_texts = []                   # to find running headers / footers

        for page_no, page in enumerate(pdf.pages, start=1):
            tables = page.find_tables()
            boxes = [t.bbox for t in tables]

            def outside_tables(obj, boxes=boxes):
                cx, cy = (obj["x0"] + obj["x1"]) / 2, (obj["top"] + obj["bottom"]) / 2
                return not any(x0 <= cx <= x1 and top <= cy <= bottom for x0, top, x1, bottom in boxes)

            items = []
            for line in page.filter(outside_tables).extract_text_lines(return_chars=True):
                chars = [c for c in line["chars"] if c["text"].strip()]
                if not chars:
                    continue
                size = Counter(round(c["size"], 1) for c in chars).most_common(1)[0][0]
                bold = sum("Bold" in c["fontname"] for c in chars) > len(chars) / 2
                text = re.sub(r"\(cid:\d+\)", "-", line["text"]).strip()   # unmapped bullet glyphs
                items.append((line["top"], {"kind": "line", "text": text,
                                            "size": size, "bold": bold, "page": page_no}))
                all_line_texts.append(re.sub(r"\d+", "#", text))
            for t in tables:
                rows = clean_rows(t.extract())
                if rows:
                    items.append((t.bbox[1], {"kind": "table", "rows": rows, "page": page_no}))
            items.sort(key=lambda x: x[0])
            page_items.append([it for _, it in items])

    # Running header/footer = a line that repeats on most pages (page numbers ignored)
    counts = Counter(all_line_texts)
    repeated = {t for t, c in counts.items() if n_pages > 1 and c >= max(2, n_pages * 0.5)}
    header_text = " ".join(t for t in repeated)

    # Font sizes: the most common size is body text, bigger + bold lines are headings
    lines = [it for items in page_items for it in items if it["kind"] == "line"
             and re.sub(r"\d+", "#", it["text"]) not in repeated]
    body_size = Counter(it["size"] for it in lines).most_common(1)[0][0] if lines else 10
    heading_sizes = sorted({it["size"] for it in lines if it["bold"] and it["size"] > body_size}, reverse=True)
    title_size = heading_sizes[0] if len(heading_sizes) > 2 else None   # biggest size = document title
    levels = {s: i + 1 for i, s in enumerate(s for s in heading_sizes if s != title_size)}

    title, blocks = None, []
    for items in page_items:
        first_on_page = True
        for it in items:
            if it["kind"] == "line":
                if re.sub(r"\d+", "#", it["text"]) in repeated:
                    continue                                    # running header / footer removed
                if title_size and it["size"] == title_size and it["bold"] and title is None:
                    title = it["text"]
                elif it["bold"] and it["size"] in levels:
                    blocks.append({"type": "heading", "level": levels[it["size"]], "text": it["text"], "page": it["page"]})
                else:
                    text = it["text"]
                    prev = blocks[-1] if blocks else None
                    starts_new = text.startswith(("•", "-", "–")) or re.match(r"^\d+\.?\s", text)
                    if prev and prev["type"] == "text" and prev["page"] == it["page"] and not starts_new:
                        prev["text"] += " " + text                      # same paragraph, next line
                    elif prev and prev["type"] == "text" and prev["page"] == it["page"]:
                        prev["text"] += "\n" + text                     # new bullet in the same block
                    else:
                        blocks.append({"type": "text", "text": text, "page": it["page"]})
                first_on_page = False
            else:
                prev = blocks[-1] if blocks else None
                # A table that starts a page right after a table on the previous page = same table
                if (first_on_page and prev and prev["type"] == "table"
                        and len(prev["rows"][0]) == len(it["rows"][0])):
                    rows = it["rows"][1:] if it["rows"][0] == prev["rows"][0] else it["rows"]
                    prev["rows"].extend(rows)
                    prev["page_end"] = it["page"]
                else:
                    blocks.append({"type": "table", "rows": it["rows"], "page": it["page"], "page_end": it["page"]})
                first_on_page = False

    for b in blocks:
        if b["type"] == "text":
            b["text"] = b["text"].replace("•", "-")
    return {"title": title or path.stem, "kind": "document", "pages": n_pages,
            "header_text": header_text, "blocks": blocks}


# ----------------------------------------------------------------------------- HTML
def read_html(path: Path) -> dict:
    from bs4 import BeautifulSoup, Comment, NavigableString

    soup = BeautifulSoup(path.read_bytes(), "lxml")
    for tag in soup(["script", "style", "noscript", "svg", "button", "nav", "form", "iframe", "canvas", "input", "select"]):
        tag.decompose()

    page_title = soup.title.get_text(" ", strip=True) if soup.title else ""
    h1 = soup.find("h1")
    title = (h1.get_text(" ", strip=True) if h1 else "") or page_title or path.stem

    block_tags = {"p", "div", "section", "article", "main", "header", "footer", "aside", "ul", "ol", "li",
                  "pre", "blockquote", "dl", "dt", "dd", "figure", "figcaption", "details", "summary", "br", "hr"}
    blocks, buf = [], []

    def flush():
        text = " ".join("".join(buf).split())
        buf.clear()
        if text:
            blocks.append({"type": "text", "text": text, "page": None})

    def walk(node):
        for child in node.children:
            if isinstance(child, Comment):
                continue
            if isinstance(child, NavigableString):
                buf.append(str(child))
            elif child.name in ("h1", "h2", "h3", "h4", "h5", "h6"):
                flush()
                text = child.get_text(" ", strip=True)
                if text and not (child.name == "h1" and text == title):
                    blocks.append({"type": "heading", "level": int(child.name[1]), "text": text, "page": None})
            elif child.name == "table":
                flush()
                rows = clean_rows([[c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
                                   for tr in child.find_all("tr")])
                if rows:
                    blocks.append({"type": "table", "rows": rows, "page": None})
            elif child.name in block_tags:
                flush()
                if child.name == "li":
                    buf.append("- ")
                walk(child)
                flush()
            else:
                walk(child)                                    # inline tag: <b>, <span>, <a> ...

    walk(soup.body or soup)
    flush()
    return {"title": title, "kind": "document", "pages": None, "header_text": "", "blocks": blocks}


# ----------------------------------------------------------------------------- Spreadsheets
def read_xlsx(path: Path) -> dict:
    import openpyxl

    wb = openpyxl.load_workbook(str(path), data_only=True, read_only=True)
    sheets = [(ws.title, [list(r) for r in ws.iter_rows(values_only=True)]) for ws in wb.worksheets]
    wb.close()
    return _spreadsheet(path, sheets)


def read_xls(path: Path) -> dict:
    import xlrd

    book = xlrd.open_workbook(str(path))
    sheets = []
    for sh in book.sheets():
        rows = []
        for r in range(sh.nrows):
            row = []
            for c in range(sh.ncols):
                cell = sh.cell(r, c)
                if cell.ctype == xlrd.XL_CELL_DATE:          # Excel stores dates as numbers
                    row.append(xlrd.xldate_as_datetime(cell.value, book.datemode))
                else:
                    row.append(cell.value)
            rows.append(row)
        sheets.append((sh.name, rows))
    return _spreadsheet(path, sheets)


def read_csv(path: Path) -> dict:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    rows = list(csv.reader(text.splitlines()))
    return _spreadsheet(path, [(path.stem, rows)])


def _spreadsheet(path: Path, sheets) -> dict:
    """Every sheet becomes one 'sheet' block: the header row + data rows, plus any free-text rows."""
    blocks, title = [], None
    for name, raw_rows in sheets:
        rows = clean_rows(raw_rows)
        if not rows:
            continue
        notes, table = [], []
        for row in rows:
            filled = [c for c in row if c]
            if not table and len(filled) < 2:
                notes.append(filled[0])                    # title lines above the table
            elif table and len(filled) == 1 and row[0] and len(row[0].split()) > 5:
                notes.append(row[0])                       # a note line under the table
            else:
                table.append(row)
        if title is None and notes:
            title = notes[0]
        blocks.append({"type": "sheet", "name": name, "notes": notes, "rows": table, "page": None})
    return {"title": title or path.stem, "kind": "spreadsheet", "pages": None, "header_text": "", "blocks": blocks}


# ----------------------------------------------------------------------------- TXT / MD
def read_text(path: Path) -> dict:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    blocks, title = [], None
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        m = re.match(r"^(#{1,6})\s+(.*)", para) if path.suffix.lower() == ".md" else None
        if m and "\n" not in para:
            level, heading = len(m.group(1)), m.group(2).strip()
            if level == 1 and title is None:
                title = heading
            else:
                blocks.append({"type": "heading", "level": level, "text": heading, "page": None})
        else:
            blocks.append({"type": "text", "text": para, "page": None})
    return {"title": title or path.stem, "kind": "document", "pages": None, "header_text": "", "blocks": blocks}


READERS = {
    ".pdf": read_pdf, ".docx": read_docx, ".html": read_html, ".htm": read_html,
    ".xlsx": read_xlsx, ".xls": read_xls, ".csv": read_csv, ".txt": read_text, ".md": read_text,
}


def extract(path: Path) -> dict:
    return READERS[Path(path).suffix.lower()](Path(path))


def stats(doc: dict) -> dict:
    """Pages, characters and words, so we can see what was extracted."""
    parts = []
    for b in doc["blocks"]:
        if b["type"] in ("heading", "text"):
            parts.append(b["text"])
        else:
            parts.extend(b.get("notes", []))
            parts.extend(" ".join(r) for r in b["rows"])
    text = "\n".join(parts)
    return {"pages": doc["pages"], "characters": len(text), "words": len(text.split()),
            "headings": sum(b["type"] == "heading" for b in doc["blocks"]),
            "tables": sum(b["type"] in ("table", "sheet") for b in doc["blocks"])}


if __name__ == "__main__":
    from config import RAW_DIR

    for f in sorted(p for p in RAW_DIR.iterdir() if p.is_file() and p.suffix.lower() in READERS):
        doc = extract(f)
        s = stats(doc)
        pages = f"{s['pages']} pages, " if s["pages"] else ""
        print(f"{f.name}\n   title: {doc['title']}\n   {pages}{s['characters']:,} chars, {s['words']:,} words, "
              f"{s['headings']} headings, {s['tables']} tables")
