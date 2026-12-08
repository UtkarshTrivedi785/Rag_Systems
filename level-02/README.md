# RAG Course — Level 2: Core Pipeline
**Goal:** Turn your Level 1 notebook script into a real Doc Chatbot — upload a file, ask a question in a browser, get an answer with citations.

**Time:** 3–4 hours | **Prerequisite:** Level 1 working

## What changes from Level 1?

| Level 1 | Level 2 |
|---|---|
| Terminal, ask one question | Browser UI, chat + upload |
| `.txt` only, then PDF added | PDF + TXT + DOCX, via upload |
| FAISS, in-memory, rebuilt every run | Qdrant, persistent vector DB |
| Fixed chunk 500 / overlap 50 | You choose chunking, and test it |
| No sources shown properly | Every answer cites `[file, page]` |

## 2.1 Ingestion — Files In, Chunks Out

Ingestion is everything before retrieval:
```
Upload → Load → Clean → Chunk → Embed → Store in Qdrant
```

Loaders in this project:
- `.txt` — plain read, UTF-8, ignore bad bytes
- `.pdf` — PyPDFLoader, one Document per page
- `.docx` — python-docx, paragraphs joined

Cleaning (you already learned why): drop null bytes / control chars, drop blank pages. A scanned-image PDF has no text — PyPDF returns empty, we skip it. OCR is Level 3/5, not here.

## 2.2 Chunking — The Most Important Level 2 Skill

Chunking is not "cut every 500 chars". It's a trade-off:

| Strategy | How | Good for | Bad for |
|---|---|---|---|
| Fixed size | Every 500 chars | Simple, predictable | Cuts sentences mid-way |
| Recursive | Try `\n\n`, then `\n`, then `. `, then ` ` | Keeps paragraphs together | Still arbitrary size |
| Semantic | Split when meaning changes | Best quality | Slow, needs embeddings |
| Parent document | Small child chunks for search, big parent for answer | Best of both | More code |

**Level 2 default: Recursive, 1000 chars, 200 overlap.**
Why bigger than Level 1's 500? In a chatbot you want enough context for a full answer, not a fragment. Overlap 200 means a sentence cut at the edge still appears in the next chunk.

**Rule of thumb to test yourself:**
- Too small (200) → answer is fragmented, LLM guesses the rest
- Too big (2000) → chunk contains 3 topics, retrieval gets noisy
- Change `CHUNK_SIZE` in `main.py`, re-upload, ask the same question, compare. That experiment *is* the lesson.

## 2.3 Embeddings — Pick One, Know Why

We keep `all-MiniLM-L6-v2` (384-dim, fast, free, local) for Level 2.
- `text-embedding-3-small` (OpenAI, 1536-dim) — better quality, costs money, needs API key
- `bge-large` — better quality, slower, bigger download

For learning, local + free wins. In Level 4 you'll measure whether a better embedding actually improves *your* answers — don't pay before you measure.

## 2.4 Vector DB — Why Qdrant, Not FAISS?

FAISS is a library: fast, but it's just a file in RAM. Restart the app, it's gone.
Qdrant is a database: it persists, it filters by metadata (`source = "syllabus.pdf"`), it scales, it has an API and a dashboard.

Level 2 uses Qdrant in **in-memory mode** (`QdrantClient(location=":memory:")`) so you don't need Docker on Windows yet. The API is identical — in Level 5 we just point the same code at a real Qdrant server in Docker, no rewrite.

Key Qdrant concepts:
- **Collection** = a table, here `docs`
- **Point** = one chunk + its vector + its metadata (source, page)
- **Search** = give a question vector, get top-K nearest points

## 2.5 Prompting With Citations

Level 1 prompt said "answer using only the context". Level 2 adds citations:

```
Answer using ONLY the context below.
Cite each fact as [source, page].
If the answer is not in the context, say "I don't know from the uploaded documents."
```

The UI shows those sources under the answer, clickable in spirit — file name + page number. A RAG answer without a source is just a chatbot answer. A RAG answer *with* a source is verifiable.

## 2.6 The API

Run it, then open http://127.0.0.1:8000

- `GET /` — chat UI
- `GET /health` — `{"status": "ok", "chunks": 123}`
- `POST /upload` — multipart file, `.pdf/.txt/.docx`, ingests it immediately
- `POST /ask` — `{"question": "...", "k": 5}` → `{"answer": "...", "sources": [{"source": "...", "page": 1, "text": "..."}]}`

## Project 2: Doc Chatbot — Build This Now

1. `pip install -r requirements.txt`
2. Set your Groq key (fresh terminal if you used `setx`):
   ```
   set GROQ_API_KEY=gsk_your-key-here
   ```
3. Run:
   ```
   uvicorn main:app --reload
   ```
4. Open http://127.0.0.1:8000 — upload a PDF, ask a question, check the sources.

**Try these experiments:**
- Upload your 5th-sem syllabus PDF, ask a question from it, check the page number in the citation is right.
- Change `CHUNK_SIZE` 1000 → 300, restart, re-upload, ask the *same* question. Which answer is better?
- Ask a question NOT in the docs. It must say it doesn't know.
- Upload 2 files on the same topic and ask a question that needs both. Does it combine them?

## Exit Test — You Pass Level 2 When You Can:

- [ ] Upload a PDF in the browser and get a cited answer
- [ ] Explain recursive chunking vs fixed chunking, and why overlap exists
- [ ] Explain FAISS vs Qdrant in one sentence each
- [ ] Explain what a Qdrant collection / point is
- [ ] Change chunk size and describe how the answer changed

Next: **Level 3 — Advanced Retrieval** (hybrid search, rerankers, query rewriting).
