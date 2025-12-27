
import os, time, json
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from dotenv import load_dotenv

from embeddings import embed_texts
from vectorstore import FaissStore
from ingest import ingest_pdf
from llm import generate_answer

from cache import cache, make_cache_key  # your existing cache utils

load_dotenv()
app = FastAPI(title="FAQ Chatbot")

# --- CORS for Vite dev server ---
origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Config ---
INDEX_DIR = os.getenv("INDEX_DIR", "./data/index")
DOC_DB    = os.getenv("DOC_DB", "./data/docstore.sqlite")
TOP_K     = int(os.getenv("TOP_K", "5"))
PROVIDER  = os.getenv("GEN_MODEL", "tinyllama")

# Default FAISS dim (will auto-align to active embedding dim)
EMBED_DIM = int(os.getenv("EMBED_DIM", "1024"))  # if you expect bge-m3; auto-reset happens if fallback uses 384

# Global vector store
store = FaissStore(INDEX_DIR, DOC_DB, dim=EMBED_DIM)

@app.get("/health")
def health():
    return {"status": "ok"}

# --- Upload & ingest a PDF ---

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a .pdf file")

    # Save the uploaded file
    tmp_path = f"./data/uploads/{file.filename}"
    os.makedirs(os.path.dirname(tmp_path), exist_ok=True)
    try:
        with open(tmp_path, "wb") as f:
            f.write(await file.read())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save upload: {e}")

    # Ingest (PDF → text → chunks → embeddings → FAISS)
    try:
        result = ingest_pdf(tmp_path, store, source=file.filename)
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")

    # Normalize response – includes legacy keys for your frontend ("name", "count")
    chunks_indexed = int(result.get("chunks_indexed") or 0)
    resp = {
        "message": "indexed",
        "file_name": file.filename,
        "name": file.filename,                         # <-- legacy alias
        "doc_id": result.get("doc_id") or file.filename,

        "chunks_indexed": chunks_indexed,
        "count": chunks_indexed,                       # <-- legacy alias

        "preview": result.get("preview") or [],
        "vec_ids_range": result.get("vec_ids_range") or [],
        "skipped_chunks": int(result.get("skipped_chunks") or 0),
        "has_text": chunks_indexed > 0,
    }
    return resp


# --- Ask (non-streamed) ---
@app.post("/ask")
async def ask(question: str = Form(...)):
    question = (question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    key = make_cache_key(question, provider=PROVIDER)
    cached = cache.get(key)
    if cached:
        return {
            "answer": cached["answer"],
            "chunks": cached["chunks"],
            "scores": cached.get("scores", []),
            "timings": {
                "embedding_ms": 0.0, "retrieval_ms": 0.0,
                "llm_total_ms": 0.0, "llm_provider_ms": 0.0,
                "end_to_end_ms": 0.0
            },
            "provider_meta": {**cached.get("provider_meta", {}), "cache_hit": True},
            "provider": PROVIDER
        }

    t_total_start = time.monotonic()

    # Embed question and ensure FAISS matches active dim
    t_embed_start = time.monotonic()
    try:
        vecs, dim = embed_texts([question])
        q_vec = vecs[0]
        if store.index.d != dim:
            import faiss
            store.clear()
            store.index = faiss.IndexFlatIP(dim)
            store.persist()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding failed: {e}")
    t_embed = round((time.monotonic() - t_embed_start) * 1000, 2)

    # Retrieve top-k chunks
    t_retrieve_start = time.monotonic()
    try:
        chunks, scores = store.search(q_vec, k=TOP_K)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {e}")
    t_retrieve = round((time.monotonic() - t_retrieve_start) * 1000, 2)

    # Generate answer (strict context-only prompt)
    t_llm_start = time.monotonic()
    try:
        answer_text, provider_latency_ms, provider_meta = generate_answer(question, chunks)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM failed: {e}")
    t_llm = round((time.monotonic() - t_llm_start) * 1000, 2)

    t_total = round((time.monotonic() - t_total_start) * 1000, 2)

    result = {
        "answer": answer_text,
        "chunks": chunks,
        "scores": scores,
        "timings": {
            "embedding_ms": t_embed,
            "retrieval_ms": t_retrieve,
            "llm_total_ms": t_llm,
            "llm_provider_ms": provider_latency_ms,
            "end_to_end_ms": t_total
        },
        "provider_meta": {**provider_meta, "cache_hit": False},
        "provider": PROVIDER
    }

    cache.set(key, {
        "answer": answer_text, "chunks": chunks,
        "scores": scores, "timings": result["timings"],
        "provider_meta": result["provider_meta"]
    })
    return result

# --- Helper: format Server-Sent Events ---
def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

# --- /search (preview retrieval) ---
@app.post("/search")
async def search(q: str = Form(...), k: int = Form(default=TOP_K)):
    q = (q or "").strip()
    if not q:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    try:
        vecs, dim = embed_texts([q])
        q_vec = vecs[0]
        if store.index.d != dim:
            import faiss
            store.clear()
            store.index = faiss.IndexFlatIP(dim)
            store.persist()
        chunks, scores = store.search(q_vec, k=k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {e}")

    return {"query": q, "top_k": k, "chunks": chunks, "scores": scores}

# --- /ask/stream (SSE streaming tokens) ---
@app.get("/ask/stream")
async def ask_stream(question: str):
    question = (question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    def build_strict_prompt(q: str, retrieved):
        if not retrieved:
            prompt = (
                f"Question:\n{q}\n\n"
                "Context:\n(No relevant context found in the document.)\n\n"
                "Answer ONLY based on context. If missing, reply: "
                "\"I don't know based on the provided document.\"\n\n"
                "Answer:"
            )
            citations = []
            return prompt, citations

        MAX_CONTEXT_CHARS = 5000
        ctx_lines, total = [], 0
        citations = []
        for i, r in enumerate(retrieved, start=1):
            line = f"{i}. {r['text']} (Source: {r['source']})"
            if total + len(line) > MAX_CONTEXT_CHARS:
                break
            ctx_lines.append(line)
            total += len(line)
            citations.append({"source": r["source"]})
        context = "\n\n".join(ctx_lines)

        prompt = (
            "Use ONLY the following context to answer the question. "
            "Do NOT add information that is not present in the context. "
            "If the answer is not present, reply exactly: "
            "\"I don't know based on the provided document.\"\n\n"
            f"Question:\n{q}\n\nContext:\n{context}\n\nAnswer:"
        )
        return prompt, citations

    def gen():
        # 1) Embed + retrieve (align FAISS dim if needed)
        try:
            vecs, dim = embed_texts([question])
            q_vec = vecs[0]
            if store.index.d != dim:
                import faiss
                store.clear()
                store.index = faiss.IndexFlatIP(dim)
                store.persist()
            rows, scores = store.search(q_vec, k=TOP_K)
        except Exception as e:
            yield _sse({"type": "error", "detail": f"Search failed: {e}"})
            return

        # 2) Send initial context info to client
        try:
            yield _sse({"type": "context", "citations": [{"source": r["source"]} for r in rows], "scores": scores})
        except Exception:
            return

        # 3) Build strict prompt and stream tokens
        prompt, citations = build_strict_prompt(question, rows)

        try:
            from llm import ask_llm_stream
        except Exception as e:
            yield _sse({"type": "error", "detail": f"LLM stream import failed: {e}"})
            return

        try:
            for event in ask_llm_stream(prompt):
                if "delta" in event:
                    yield _sse({"type": "token", "delta": event["delta"]})
                if event.get("done"):
                    yield _sse({"type": "done", "meta": event.get("meta", {}), "citations": citations})
                    break
        except Exception as e:
            yield _sse({"type": "error", "detail": f"LLM stream failed: {e}"})

    return StreamingResponse(gen(), media_type="text/event-stream")

# --- Optional maintenance endpoints ---
@app.get("/store/stats")
def store_stats():
    return store.stats()

@app.post("/store/clear")
def store_clear():
    store.clear()
    return {"ok": True}
