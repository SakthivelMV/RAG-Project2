
from functools import lru_cache
import hashlib, json
 
def normalize_question(q: str) -> str:
    return " ".join(q.strip().lower().split())

def corpus_fingerprint() -> str:
    try:
        with open("./data/corpus_fp.txt", "r") as f:
            return f.read().strip()
    except Exception:
        return "fp:unknown"

def make_cache_key(question: str, provider: str) -> str:
    raw = json.dumps({"q": normalize_question(question), "provider": provider, "fp": corpus_fingerprint()}, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

class SimpleLRUCache:
    def __init__(self, max_items=1000):
        self.store = {}
        self.order = []
        self.max_items = max_items

    def get(self, key):
        if key in self.store:
            self.order.remove(key)
            self.order.append(key)
            return self.store[key]
        return None

    def set(self, key, value):
        if key in self.store:
            self.store[key] = value
            self.order.remove(key)
            self.order.append(key)
            return
        if len(self.order) >= self.max_items:
            oldest = self.order.pop(0)
            self.store.pop(oldest, None)
        self.store[key] = value
        self.order.append(key)

cache = SimpleLRUCache(max_items=1000)
