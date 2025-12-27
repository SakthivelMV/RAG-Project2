
# ingest.py — PDF → text → chunks → embeddings → FAISS
import os
from typing import Dict, List, Tuple
import re
from PyPDF2 import PdfReader
from embeddings import embed_texts

def _clean_text(s: str) -> str:
    s = (s or "").replace("\x0c", " ")
    return re.sub(r"\s+", " ", s).strip()

def _chunk_text(text: str, max_chars: int = 1200, overlap: int = 200) -> List[str]:
    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + max_chars, n)
        chunk = text[start:end]
        chunks.append(chunk)
        if end == n:
            break
        start = max(end - overlap, 0)
    return chunks

def ingest_pdf(
    pdf_path: str,
    store,
    source: str = None,
    *,
    max_chars: int = 1200,
    overlap: int = 200,
) -> Dict:
    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    filename = os.path.basename(pdf_path)
    source = source or filename

    # 1) Extract page texts
    reader = PdfReader(pdf_path)
    page_items: List[Tuple[str, str]] = []
    for i, page in enumerate(reader.pages, start=1):
        txt = page.extract_text() or ""
        txt = _clean_text(txt)
        if txt:
            page_items.append((txt, f"{filename}#page-{i}"))

    if not page_items:
        return {"chunks_indexed": 0, "doc_id": filename, "preview": [], "vec_ids_range": [], "skipped_chunks": 0}

    # 2) Chunk per page
    texts: List[str] = []
    sources: List[str] = []
    for txt, src in page_items:
        for ch in _chunk_text(txt, max_chars=max_chars, overlap=overlap):
            ch = ch.strip()
            if not ch:
                continue
            texts.append(ch)
            sources.append(src)

    if not texts:
        return {"chunks_indexed": 0, "doc_id": filename, "preview": [], "vec_ids_range": [], "skipped_chunks": 0}

    # 3) Embed (primary Ollama → fallback ST) and align FAISS dim if needed
    embeddings, dim = embed_texts(texts)

    # Align FAISS index to 'dim' (one-time reset; clears previous data if dim differs)
    if store.index.d != dim:
        import faiss
        store.clear()  # deletes FAISS contents and chunks table
        store.index = faiss.IndexFlatIP(dim)
        store.persist()

    vec_ids = store.add_texts(texts, embeddings, doc_id=filename, source=source)

    return {
        "chunks_indexed": len(texts),
        "doc_id": filename,
        "preview": texts[:2],
        "vec_ids_range": [min(vec_ids), max(vec_ids)] if vec_ids else [],
        "skipped_chunks": 0,
    }
