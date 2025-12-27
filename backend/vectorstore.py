
# vectorstore.py
import os
import sqlite3
from contextlib import closing
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import faiss

class FaissStore:
    def __init__(self, index_dir: str, db_path: str, dim: int):
        os.makedirs(index_dir, exist_ok=True)
        self.index_path = os.path.join(index_dir, "faiss.index")
        self.dim = int(dim)

        # Cosine-like via inner product on normalized vectors
        self.index: faiss.Index = faiss.IndexFlatIP(self.dim)

        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_db()

        # Load existing index if present; recreate if dim mismatch
        if os.path.exists(self.index_path):
            loaded = faiss.read_index(self.index_path)
            if hasattr(loaded, "d") and loaded.d != self.dim:
                print(f"[FaissStore] Index dim mismatch: loaded={loaded.d}, expected={self.dim}. Recreating index.")
                self.index = faiss.IndexFlatIP(self.dim)
                self.persist()
            else:
                self.index = loaded

    def _init_db(self):
        with closing(self.conn.cursor()) as cur:
            cur.execute("""
              CREATE TABLE IF NOT EXISTS chunks(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                vec_id INTEGER UNIQUE,
                doc_id TEXT,
                source TEXT,
                text TEXT
              )
            """)
            self.conn.commit()

    @staticmethod
    def _normalize(vecs: Any, expected_dim: Optional[int] = None) -> np.ndarray:
        """Return 2D float32 C-contiguous array (n, d) with L2-normalized rows."""
        arr = np.asarray(vecs, dtype=np.float32)
        if arr.size == 0:
            raise ValueError("Empty embedding array provided to FAISS.")
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim > 2:
            arr = arr.reshape(-1, arr.shape[-1])
        if expected_dim is not None and arr.shape[1] != expected_dim:
            raise ValueError(f"Embedding dimension mismatch: got d={arr.shape[1]} vs expected d={expected_dim}")
        if not arr.flags['C_CONTIGUOUS']:
            arr = np.ascontiguousarray(arr, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.clip(norms, 1e-10, None)

    def add_texts(self, texts: List[str], embeddings: List[List[float]], doc_id: str, source: str) -> List[int]:
        if len(texts) != len(embeddings):
            raise ValueError(f"texts count ({len(texts)}) != embeddings count ({len(embeddings)})")
        arr = self._normalize(embeddings, expected_dim=self.index.d)

        start_vec_id = self.index.ntotal
        self.index.add(arr)

        with closing(self.conn.cursor()) as cur:
            for i, t in enumerate(texts):
                vec_id = start_vec_id + i
                cur.execute("INSERT INTO chunks(vec_id, doc_id, source, text) VALUES(?,?,?,?)",
                            (vec_id, doc_id, source, t))
            self.conn.commit()

        self.persist()
        return list(range(start_vec_id, start_vec_id + len(texts)))

    def search(self, query_embedding, k: int = 5) -> Tuple[List[Dict[str, str]], List[float]]:
        q = self._normalize(query_embedding, expected_dim=self.index.d)
        ntotal = getattr(self.index, "ntotal", 0)
        if ntotal == 0:
            return [], []
        k = max(1, min(k, ntotal))
        D, I = self.index.search(q, k)
        ids = I[0].tolist()

        rows: List[Dict[str, str]] = []
        with closing(self.conn.cursor()) as cur:
            for vec_id in ids:
                cur.execute("SELECT text, source, doc_id FROM chunks WHERE vec_id = ?", (vec_id,))
                r = cur.fetchone()
                if r:
                    rows.append({"text": r[0], "source": r[1], "doc_id": r[2]})
        return rows, D[0].tolist()

    def persist(self):
        faiss.write_index(self.index, self.index_path)

    def clear(self):
        self.index = faiss.IndexFlatIP(self.dim)
        self.persist()
        with closing(self.conn.cursor()) as cur:
            cur.execute("DELETE FROM chunks")
            self.conn.commit()

    def stats(self) -> Dict[str, Any]:
        ntotal = getattr(self.index, "ntotal", 0)
        with closing(self.conn.cursor()) as cur:
            cur.execute("SELECT COUNT(*) FROM chunks")
            rows = cur.fetchone()[0]
        return {"dim": self.index.d, "ntotal": ntotal, "rows": rows, "index_path": self.index_path}
