
import os, json, hashlib
from redis import Redis
os.environ['HF_HUB_DISABLE_SSL_VERIFY'] = '1'
 
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
CACHE_TTL = int(os.getenv("CACHE_TTL_SECONDS", "259200"))  # 3 days
r = Redis.from_url(REDIS_URL)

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
    return "faqcache:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()

def get(key: str):
    val = r.get(key)
    return json.loads(val) if val else None

def set(key: str, obj: dict):
    r.set(key, json.dumps(obj), ex=CACHE_TTL)
