"""
Step 1: Upload and validate

Checks every file before we spend any time on it:
  - file type   : extension must be in the allowed list
  - size        : not empty, not above MAX_FILE_MB
  - format      : the bytes must really be that format (a .pdf renamed from .exe is rejected)
Valid files are copied into data/documents/ with a safe file name.

Run it on its own to check every file in Dataset/:   python validate.py
"""
import hashlib
import re
import shutil
import zipfile
from pathlib import Path

from config import ALLOWED_EXTENSIONS, DOCS_DIR, MAX_FILE_MB

# The first bytes ("magic bytes") of each binary format
OLE_MAGIC = b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1"     # old Office files (.xls)
TEXT_TYPES = {".html", ".htm", ".csv", ".txt", ".md"}


class ValidationError(Exception):
    pass


def safe_name(name: str) -> str:
    """Keep letters, digits, dot, dash and underscore only, so a file can only be saved in DOCS_DIR."""
    name = Path(name).name                      # drops any folder part like ../../
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    if not name:
        raise ValidationError("file name is empty after cleaning")
    return name


def check_format(path: Path, ext: str) -> None:
    head = path.read_bytes()[:8]
    if ext == ".pdf":
        if not head.startswith(b"%PDF"):
            raise ValidationError("not a real PDF")
    elif ext in (".docx", ".xlsx"):
        if not zipfile.is_zipfile(path):
            raise ValidationError(f"not a real {ext} (not a zip package)")
        inner = "word/document.xml" if ext == ".docx" else "xl/workbook.xml"
        with zipfile.ZipFile(path) as z:
            if inner not in z.namelist():
                raise ValidationError(f"not a real {ext} (missing {inner})")
    elif ext == ".xls":
        if not head.startswith(OLE_MAGIC):
            raise ValidationError("not a real .xls")
    elif ext in TEXT_TYPES:
        data = path.read_bytes()
        if b"\x00" in data:
            raise ValidationError("binary content in a text file")
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            data.decode("cp1252")               # raises if it is not text either


def validate_file(path: Path) -> dict:
    """Return basic file info, or raise ValidationError."""
    path = Path(path)
    if not path.is_file():
        raise ValidationError("file not found")

    ext = path.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValidationError(f"type {ext or '(none)'} is not allowed")

    size = path.stat().st_size
    if size == 0:
        raise ValidationError("file is empty")
    if size > MAX_FILE_MB * 1024 * 1024:
        raise ValidationError(f"file is larger than {MAX_FILE_MB} MB")

    try:
        check_format(path, ext)
    except ValidationError:
        raise
    except Exception as e:                       # e.g. a broken zip
        raise ValidationError(f"format check failed: {e}") from e

    return {
        "file_name": safe_name(path.name),
        "file_type": ext.lstrip("."),
        "size_bytes": size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def store_file(path: Path, info: dict) -> Path:
    """Copy the validated file into data/documents/ under its safe name."""
    dest = DOCS_DIR / info["file_name"]
    if Path(path).resolve() != dest.resolve():
        shutil.copy2(path, dest)
    return dest


if __name__ == "__main__":
    from config import RAW_DIR

    files = sorted(f for f in RAW_DIR.iterdir() if f.is_file())
    ok = 0
    for f in files:
        try:
            info = validate_file(f)
            print(f"OK        {f.name}  ({info['file_type']}, {info['size_bytes'] / 1024:.1f} KB)")
            ok += 1
        except ValidationError as e:
            print(f"REJECTED  {f.name}  -> {e}")
    print(f"\n{ok} of {len(files)} files are valid.")