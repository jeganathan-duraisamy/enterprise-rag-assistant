"""
config.py: all settings for the RAG pipeline in one place.

Every other file imports from here, so a folder or a model name is changed in ONE place only.
Run it on its own to check your setup:   python config.py
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

# Folders (created automatically)
RAW_DIR = BASE_DIR / "Dataset"                   # your documents (PDF, DOCX, XLSX, XLS, HTML, ...)
DOCS_DIR = BASE_DIR / "data" / "documents"       # validated copies with safe names
PROCESSED_DIR = BASE_DIR / "data" / "processed"  # extracted + cleaned text (JSON), one per file
CHUNKS_DIR = BASE_DIR / "data" / "chunks"        # final chunks + metadata (JSONL), one per file

# Step 1: upload and validate
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".xls", ".html", ".htm", ".csv", ".txt", ".md"}
MAX_FILE_MB = 50

# Step 4: chunking
MAX_CHUNK_WORDS = 380        # about 500 tokens
MIN_CHUNK_WORDS = 8          # drop tiny leftovers like a cover line "Company name / Policy"
OVERLAP_WORDS = 40           # only used when one paragraph is too long and must be cut by words

# Provider: where the embedding model and the LLM run. Change it in .env with one line:
#   PROVIDER=openai   -> OpenAI's cloud API (default)
#   PROVIDER=ollama   -> models on this computer through Ollama (on-premise: no data leaves the machine)
PROVIDER = os.getenv("PROVIDER", "openai").lower()
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/v1/")

# Step 6: embeddings
if PROVIDER == "ollama":
    EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
    EMBED_DIM = 768                    # vector size of nomic-embed-text
    EMBED_PRICE_PER_1M = 0.0           # runs locally: no API cost
else:
    EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
    EMBED_DIM = 1536                   # vector size of text-embedding-3-small
    EMBED_PRICE_PER_1M = 0.02          # USD per 1M input tokens
EMBED_BATCH_SIZE = 100                 # chunks sent per call

# LLM (used by retrieval/query.py and tool_calling/agent.py)
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:4b" if PROVIDER == "ollama" else os.getenv("OPENAI_MODEL", "gpt-6-luna"))

# Step 7: vector database (Qdrant)
QDRANT_URL = os.getenv("QDRANT_URL", "")            # e.g. http://localhost:6333 when running in Docker
QDRANT_PATH = BASE_DIR / "data" / "qdrant"          # used when QDRANT_URL is empty (no Docker needed)
# One collection per provider: 768-number and 1,536-number vectors can't live in (or be compared in) one collection,
# and keeping both lets you compare cloud vs local without re-ingesting.
COLLECTION = "enterprise_knowledge_chunks_local" if PROVIDER == "ollama" else "enterprise_knowledge_chunks"

for folder in (DOCS_DIR, PROCESSED_DIR, CHUNKS_DIR):
    folder.mkdir(parents=True, exist_ok=True)


def llm_client():
    """The same OpenAI SDK for both providers: Ollama speaks the OpenAI API format, only the address changes."""
    from openai import OpenAI
    if PROVIDER == "ollama":
        # A CPU laptop can need more than the SDK's default 10 minutes for one answer, so wait up to 30 minutes
        timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "1800"))
        return OpenAI(base_url=OLLAMA_URL, api_key="ollama", timeout=timeout, max_retries=0)  # key required but ignored
    return OpenAI()                                             # reads OPENAI_API_KEY from .env


if __name__ == "__main__":
    print("Project folder :", BASE_DIR)
    print("Dataset folder :", RAW_DIR, "(found)" if RAW_DIR.is_dir() else "(MISSING)")
    if RAW_DIR.is_dir():
        files = sorted(f.name for f in RAW_DIR.iterdir() if f.is_file())
        print(f"Files in Dataset: {len(files)}")
        for name in files:
            print("   -", name)
    print("Output folders :", DOCS_DIR.name, "/", PROCESSED_DIR.name, "/", CHUNKS_DIR.name, "(inside data/)")
    print("Allowed types  :", ", ".join(sorted(ALLOWED_EXTENSIONS)), f"| max {MAX_FILE_MB} MB")
    print("Chunk size     :", MAX_CHUNK_WORDS, "words max")
    print("Provider       :", PROVIDER, f"({OLLAMA_URL})" if PROVIDER == "ollama" else "(OpenAI cloud)")
    print("Embedding model:", EMBED_MODEL, f"({EMBED_DIM} numbers)")
    print("LLM            :", LLM_MODEL)
    print("Qdrant         :", QDRANT_URL or f"local folder {QDRANT_PATH}", "| collection:", COLLECTION)
    print("OpenAI key     :", "found in .env" if os.getenv("OPENAI_API_KEY") else "MISSING in .env")

