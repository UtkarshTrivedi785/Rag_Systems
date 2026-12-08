# RAG Course — Level 1 to Level 5

Learn Retrieval Augmented Generation from zero to production, one level at a time.

- **Level 1** — Foundations: raw Python + LangChain simple version, FAISS, Groq
- **Level 2** — Core Pipeline: FastAPI Doc Chatbot, Qdrant, PDF/TXT/DOCX upload, citations
- **Level 3** — Advanced Retrieval: hybrid search (BM25 + vector), reranker, multi-query, `/compare`
- **Level 4** — Evaluation & Reliability *(coming next)*
- **Level 5** — Production *(capstone)*

## How to run a level

```bash
cd level-01   # or level-02 / level-03
pip install -r requirements.txt
# Level 1 simple: pip install -r requirements-simple.txt
set GROQ_API_KEY=gsk_your-key-here   # Windows; use setx for permanent
python rag_level1_simple_langchain.py   # Level 1
uvicorn main:app --reload               # Level 2 / 3, then open http://127.0.0.1:8000
```

Get a free Groq key at https://console.groq.com — never commit your key.
