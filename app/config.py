import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


def _bool(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT_DIR / "data"))
# Vector DB. A URL talks to a Qdrant server (production); empty = embedded local storage in
# QDRANT_PATH (single process only, for quick local dev without Docker).
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
QDRANT_PATH = Path(os.getenv("QDRANT_PATH", DATA_DIR / "qdrant"))
TRANSCRIPT_DIR = Path(os.getenv("TRANSCRIPT_DIR", DATA_DIR / "transcripts"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "youtube_transcripts")

# Models
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")

# Chunking
CHUNK_CHARS = int(os.getenv("CHUNK_CHARS", "1000"))
CHUNK_OVERLAP = float(os.getenv("CHUNK_OVERLAP", "0.15"))  # fraction of snippets carried into the next chunk

# Retrieval
TOP_K_VECTOR = int(os.getenv("TOP_K_VECTOR", "8"))
TOP_K_BM25 = int(os.getenv("TOP_K_BM25", "8"))
TOP_K_FINAL = int(os.getenv("TOP_K_FINAL", "5"))
MAX_RERANK_CANDIDATES = int(os.getenv("MAX_RERANK_CANDIDATES", "30"))
ENABLE_RERANKER = _bool("ENABLE_RERANKER", "true")
ENABLE_QUERY_EXPANSION = _bool("ENABLE_QUERY_EXPANSION", "false")  # measured: ~+1s/query for <1% nDCG gain (evaluation/RESULTS.md)

MAX_TRANSCRIPT_CHARS = int(os.getenv("MAX_TRANSCRIPT_CHARS", "500000"))
