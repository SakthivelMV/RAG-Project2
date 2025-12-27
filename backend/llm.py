
# llm.py — TinyLLaMA chat (non-stream & stream)
import os, time, requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import json

OLLAMA_URL  = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
GEN_MODEL   = os.getenv("GEN_MODEL", "tinyllama")  # local generation model

_session = requests.Session()
_retries = Retry(total=3, backoff_factor=1.0, status_forcelist=[502,503,504], allowed_methods=["POST","GET"])
_session.mount("http://", HTTPAdapter(max_retries=_retries))
_session.mount("https://", HTTPAdapter(max_retries=_retries))

DEFAULT_TIMEOUT = (5, 120)

def ask_llm(prompt: str):
    """Non-stream chat; returns (text, latency_ms, meta)"""
    url = f"{OLLAMA_URL}/api/chat"
    body = {
        "model": GEN_MODEL,
        "messages": [
            {"role": "system", "content":
             "You are a helpful assistant. Use ONLY the provided context to answer the question. "
             "If the answer is not present in the context, reply exactly: "
             "\"I don't know based on the provided document.\""},
            {"role": "user", "content": prompt}
        ],
        "stream": False
    }
    t0 = time.monotonic()
    r = _session.post(url, json=body, timeout=DEFAULT_TIMEOUT)
    r.raise_for_status()
    t1 = time.monotonic()

    resp = r.json()
    text = resp["message"]["content"]
    ns = resp.get("total_duration") or 0
    latency_ms = round(ns / 1_000_000, 2) if ns else round((t1 - t0) * 1000, 2)
    meta = {"model": resp.get("model"), "done_reason": resp.get("done_reason"), "ollama_total_ns": ns}
    return text, latency_ms, meta

def ask_llm_stream(prompt: str):
    """Stream TinyLLaMA tokens via Ollama /api/chat (stream=True). Yields dict events."""
    url = f"{OLLAMA_URL}/api/chat"
    body = {
        "model": GEN_MODEL,
        "messages": [
            {"role": "system", "content":
             "You are a helpful assistant. Use ONLY the provided context to answer the question. "
             "If the answer is not present in the context, reply exactly: "
             "\"I don't know based on the provided document.\""},
            {"role": "user", "content": prompt}
        ],
        "stream": True
    }
    with _session.post(url, json=body, timeout=(5, 300), stream=True) as r:
        r.raise_for_status()
        for raw in r.iter_lines(decode_unicode=True):
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if obj.get("message"):
                delta = obj["message"].get("content", "")
                if delta:
                    yield {"delta": delta}
            if obj.get("done"):
                meta = {
                    "model": obj.get("model"),
                    "done_reason": obj.get("done_reason"),
                    "ollama_total_ns": obj.get("total_duration"),
                }
                yield {"done": True, "meta": meta}
                break

def generate_answer(question, retrieved_chunks):
    # Cap context by approx chars to fit TinyLLaMA
    MAX_CONTEXT_CHARS = 5000
    if not retrieved_chunks:
        prompt = (
            f"Question:\n{question}\n\n"
            "Context:\n(No relevant context found in the document.)\n\n"
            "Answer ONLY based on context. If missing, reply: "
            "\"I don't know based on the provided document.\"\n\n"
            "Answer:"
        )
        return ask_llm(prompt)

    ctx_lines, total = [], 0
    for i, c in enumerate(retrieved_chunks, start=1):
        line = f"{i}. {c['text']} (Source: {c['source']})"
        if total + len(line) > MAX_CONTEXT_CHARS:
            break
        ctx_lines.append(line)
        total += len(line)
    context = "\n\n".join(ctx_lines)

    prompt = (
        "Use ONLY the following context to answer the question. "
        "Do NOT add information that is not present in the context. "
        "If the answer is not present, reply exactly: "
        "\"I don't know based on the provided document.\"\n\n"
        f"Question:\n{question}\n\nContext:\n{context}\n\nAnswer:"
    )
    return ask_llm(prompt)
