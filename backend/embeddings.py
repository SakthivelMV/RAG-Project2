
# embeddings.py — primary Ollama embeddings with local Sentence-Transformers fallback
import os, requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# --- Ollama primary ---
OLLAMA_URL      = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
# e.g., bge-m3 (1024), snowflake-arctic-embed (1024), nomic-embed-text:latest (768)
PRIMARY_MODEL   = os.getenv("EMBED_MODEL", "all-minilm:l6-v2")
PRIMARY_DIM     = int(os.getenv("EMBED_DIM", "1024"))

# --- Fallback: Sentence-Transformers (local, reliable) ---
FALLBACK_ST_MODEL = os.getenv("EMBED_FALLBACK_ST_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
FALLBACK_DIM      = int(os.getenv("EMBED_FALLBACK_DIM", "384"))

_session = requests.Session()
_retries = Retry(total=3, backoff_factor=1.0, status_forcelist=[502, 503, 504], allowed_methods=["POST", "GET"])
_session.mount("http://", HTTPAdapter(max_retries=_retries))
_session.mount("https://", HTTPAdapter(max_retries=_retries))

_st_model = None

def _st_embed_one(text: str) -> list[float]:
    """Local Python embedding via Sentence-Transformers; returns FALLBACK_DIM by default."""
    global _st_model
    if _st_model is None:
        from sentence_transformers import SentenceTransformer
        _st_model = SentenceTransformer(FALLBACK_ST_MODEL)
    # returns numpy array (FALLBACK_DIM,)
    vec = _st_model.encode(text, normalize_embeddings=True)
    return vec.tolist()

def _ollama_embed_one(text: str) -> list[float]:
    """Ollama embeddings; raise if empty or wrong length to trigger fallback."""
    url = f"{OLLAMA_URL}/api/embeddings"
    r = _session.post(url, json={"model": PRIMARY_MODEL, "input": text}, timeout=(5, 60))
    r.raise_for_status()
    data = r.json()

    if data.get("error"):
        raise RuntimeError(f"Ollama embeddings error ({PRIMARY_MODEL}): {data['error']}")

    vec = data.get("embedding")
    # Some builds may return "embeddings":[vec] for single input:
    if vec is None and isinstance(data.get("embeddings"), list) and len(data["embeddings"]) == 1:
        vec = data["embeddings"][0]

    # If empty or wrong length, signal failure
    if not isinstance(vec, list) or len(vec) != PRIMARY_DIM:
        raise RuntimeError(
            f"Ollama embedding invalid: len={len(vec) if isinstance(vec, list) else 'N/A'} expected {PRIMARY_DIM}"
        )
    return vec

def embed_texts(texts: list[str]) -> tuple[list[list[float]], int]:
    """
    Returns (embeddings, dim).
    Tries Ollama first; if Ollama returns empty or errors, falls back to Sentence-Transformers (384-dim).
    The 'dim' is the active dimension for FAISS to match.
    """
    out: list[list[float]] = []
    active_dim: int | None = None

    for t in texts:
        t = (t or "").strip()
        if not t:
            raise RuntimeError("Attempted to embed empty text.")
        try:
            vec = _ollama_embed_one(t)
            out.append(vec)
            active_dim = active_dim or PRIMARY_DIM
        except Exception:
            vec = _st_embed_one(t)
            out.append(vec)
            active_dim = active_dim or FALLBACK_DIM

    return out, (active_dim or FALLBACK_DIM)

def embed_text(text: str) -> tuple[list[float], int]:
    vecs, dim = embed_texts([text])
    return vecs[0], dim
