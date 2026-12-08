# RAG Course — Level 1: Foundations
**Goal:** Understand RAG so clearly you can explain it to a friend in 2 minutes, and build a working RAG in raw Python — no LangChain, no magic.

**Time:** 2–3 hours | **Prerequisite:** Basic Python

---

## 1.1 The Problem RAG Solves

An LLM like ChatGPT / Llama is a **closed-book exam student**.

It was trained on data up to a cutoff date. It does NOT know:
1. Your private documents (your college notes, company docs, your door-system code)
2. New information after its training
3. Specific facts it was never trained on

So when you ask it something it doesn't know, it doesn't say "I don't know". It **hallucinates** — it invents a confident-sounding wrong answer.

Example:
> Q: What is the slam threshold in Utkarsh's door system?
> LLM (no RAG): "It is 1500." — invented.
> LLM (with RAG): It first *looks up* your notes, finds "Slam threshold was raised to 2000", then answers "2000".

RAG turns a closed-book exam into an **open-book exam**.

## 1.2 What is RAG? The 3 Steps

**RAG = Retrieval Augmented Generation**

1. **RETRIEVE** — Find the relevant pieces from YOUR documents
2. **AUGMENT** — Put those pieces into the prompt, along with the question
3. **GENERATE** — LLM answers *using only that given context*

```
User Question
     ↓
[1] RETRIEVE: search your docs → top 3 relevant chunks
     ↓
[2] AUGMENT: Question + Retrieved Chunks → New Prompt
     ↓
[3] GENERATE: LLM answers from that prompt
     ↓
Answer + Sources
```

**Key rule of Level 1:** The LLM is NOT the knowledge. Your documents are the knowledge. The LLM is just a smart reader/writer.

## 1.3 Embeddings — How Search Understands Meaning

Normal search (Ctrl+F) matches *words*. RAG search matches *meaning*.

An **embedding** converts text into a list of numbers (a vector). Example with a tiny fake model:

```
"cat"    → [0.9, 0.1, 0.2]
"dog"    → [0.85, 0.15, 0.25]   ← close to cat (both animals)
"car"    → [0.1, 0.9, 0.8]      ← far away
```

In real life we use 384 numbers (all-MiniLM-L6-v2) or 1536 numbers (OpenAI). Similar meaning = vectors point in a similar direction.

We measure closeness with **Cosine Similarity**:
- 1.0 = same meaning
- 0.0 = unrelated
- -1.0 = opposite

So "How to open the door?" and "Door opening procedure" will be close, even though they share almost no words. Keyword search would fail here. Embedding search passes.

**Analogy:** Think of a library. Embeddings are like giving every book a GPS coordinate based on its topic. Animal books are in one corner, car books in another. Your question also gets a GPS coordinate, and we just find the nearest books.

## 1.4 Chunking — Why We Cut Documents

An LLM has a **context window** — a limit on how much text it can read at once. E.g. 8k, 128k tokens. A token is ~4 characters, ~0.75 words.

You cannot paste a 200-page PDF into every question. It's slow, expensive, and the LLM gets confused (lost in the middle).

So we cut documents into **chunks**:
- Chunk size: ~500–1000 characters for Level 1
- Overlap: ~50–100 characters, so a sentence cut at the boundary isn't lost

```
Doc: [...................................]
Chunks: [chunk 1: 500 chars][chunk 2: 500 chars, 50 overlap]...
```

Too small chunks = meaning is broken.
Too big chunks = irrelevant extra text dilutes the answer.
500 chars is a safe starting point. We will master this in Level 2.

## 1.5 Vector Database — Where Chunks Live

After chunking + embedding, we store:
`chunk text + its vector + metadata (source file, page no.)`

A **vector DB** (FAISS for Level 1, Qdrant later) is just a very fast search engine for vectors. Given a question vector, it returns the Top-K nearest chunk vectors in milliseconds, even among millions.

FAISS is a library, not a server. Perfect for learning.

## 1.6 The Full Level 1 Pipeline

Offline (once):
```
Docs (.txt/.pdf) → Chunk → Embed each chunk → Store in FAISS
```

Online (every question):
```
Question → Embed question → FAISS search Top-3 → Build prompt → LLM → Answer
```

Prompt we send to the LLM:
```
Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know from the given documents."

Context:
[chunk 1]
[chunk 2]
[chunk 3]

Question: ...
Answer:
```

That "say I don't know" line is a **guardrail**. It's what stops hallucination. We will expand this in Level 4.

## 1.7 What RAG Is NOT

- Not fine-tuning. Fine-tuning teaches the model new *behaviour/skills*. RAG gives it new *facts* at query time. RAG is cheaper, faster to update, and you can cite sources.
- Not just "chat with PDF". Production RAG needs ingestion, evaluation, security, monitoring — that's Levels 2–5.
- Not magic. If retrieval returns the wrong chunks, the answer will be wrong. Retrieval quality = RAG quality.

---

## Project 1: Notebook RAG (Build This Now)

Build `rag_level1.py` — no LangChain, no framework.

**Steps:**
1. `pip install -r requirements.txt`
2. Put your docs in `docs/` — 3 sample docs are already there
3. Run: `python3 rag_level1.py`
4. Ask questions, and *watch the retrieved chunks printed* before the answer. That print is the most important learning in Level 1.

**Try these questions:**
- "What is the slam threshold in the door system?"
- "What transistor is used for the buzzer?"
- "What is RAG and why do we chunk documents?"

Then try a question NOT in the docs, e.g. "What is the capital of France?" — the correct RAG behaviour is to say it doesn't know from the documents, not to invent.

**Files:**
- `rag_level1.py` — full pipeline, heavily commented
- `docs/` — sample knowledge base
- `requirements.txt`

## Exit Test — You Pass Level 1 When You Can:

- [ ] Explain RAG in 2 minutes without notes
- [ ] Explain embeddings + cosine similarity with the library analogy
- [ ] Explain why we chunk, and what happens if chunks are too big/small
- [ ] Run the project, see retrieved chunks, and explain why a wrong answer happened (bad retrieval vs bad generation)
- [ ] Answer: Why is RAG better than fine-tuning for private, changing documents?

If you can do all 5, you're ready for Level 2: Core Pipeline.
