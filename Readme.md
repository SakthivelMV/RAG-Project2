*Backend Run*
uvicorn main:app --reload --host 0.0.0.0 --port 8000

ollama:http://localhost:11434/
curl http://127.0.0.1:11434/api/tags


1. Using Lama for embedding and retrieval. PDF files can be uploaded or drag & drop.
2. Using cache.py to get data from memory.
3. Using FAISS for vector DB.
4. Can switch between LLM for output and comparing latency.
5. Having Dark Mode and Light Mode in frotend.
6. The time taken for embedding,retrieving,LLM Provider, LLM Total, End to End time is displayed with the answers in milliseconds.

