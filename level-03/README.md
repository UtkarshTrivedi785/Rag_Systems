# RAG Course — Level 3: Advanced Retrieval
**Goal:** Fix the cases where Level 2 gives a wrong or incomplete answer — not by changing the LLM, but by finding *better* chunks.

**Time:** 3–4 hours | **Prerequisite:** Level 2 chatbot running

**Pace note:** Level 3 has 3 ideas only. Learn them one at a time, in order. Each one has a switch in `main.py` — turn it ON, test, turn it OFF, compare. Don't turn all 3 on at once on day one.

---

## Why Level 2 sometimes fails

Level 2 uses only vector search — meaning search.
It fails in 3 predictable ways:

1. **Exact words matter** — you ask for "SW-420", vector search finds "vibration sensor" but misses the exact code `SW-420`.
2. **The right chunk is rank 6, not rank 1** — retrieval returns 5 chunks, the good one is just outside.
3. **Your question is vague** — "tell me about the door" — the system doesn't know if you mean wiring, angle, or power.

Level 3 fixes each one, in order.

## 3.1 Hybrid Search — Meaning + Exact Words

**Idea in one line:** Search twice — once by meaning (vector), once by exact words (BM25 / keyword) — then combine the lists.

BM25 is just smart keyword search. It scores a chunk high if it contains your exact words, especially rare words like `SW-420`, `QMC5883L`, `BC547`.

**How we combine:** Reciprocal Rank Fusion (RRF). A chunk that is #1 in one list and #3 in the other beats a chunk that is #1 in only one list. No maths to memorise — LangChain's `EnsembleRetriever` does it, weights 0.5 / 0.5.

**When it helps:** codes, names, numbers, product IDs.
**When it doesn't:** a paraphrased question with no exact words in the docs.

Switch in `main.py`: `USE_HYBRID = True`

## 3.2 Reranker — A Second, Slower, Smarter Look

**Idea in one line:** Retrieve 10 chunks fast, then re-read those 10 carefully with a second model, and keep only the best 5.

The first search (vector + BM25) is fast but shallow — it only compares vectors.
The reranker is a Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`). It reads the *question + chunk together*, like a human, and gives a real relevance score.

**Why not use it for everything?** It's slow. You can't run it on 7893 chunks. You run it on 10. That's the pattern: fast retrieval → slow reranking.

**When it helps:** the right chunk was rank 6–10, reranking pulls it into the top 5.
**Cost:** ~1 second extra per question, on your laptop.

Switch in `main.py`: `USE_RERANKER = True`

## 3.3 Query Rewriting — Ask the Same Question 3 Ways

**Idea in one line:** Your one question becomes 3 questions, we search for all 3, then merge.

Example:
- You ask: "Why does Wi-Fi drop after 20 minutes?"
- LLM rewrites to:
  1. "Wi-Fi drops after 20 minutes door system"
  2. "ESP32 brownout boost converter Wi-Fi"
  3. "XL6009 thermal shutdown Wi-Fi disconnect"

Each version finds different chunks. Together they cover more than the original alone.

This is called Multi-Query. HyDE is a cousin — the LLM *imagines* a fake answer first, then searches with that. We use Multi-Query here, it's simpler and more reliable.

**When it helps:** vague / short questions.
**When it hurts:** it triples the retrieval work, and sometimes the rewrites drift off-topic. Keep it OFF by default, turn it ON for vague questions.

Switch in `main.py`: `USE_MULTI_QUERY = False` (try it, then decide)

## 3.4 How to Measure — Don't Guess, Compare

Level 3 project adds `/compare`:
```
POST /compare  {"question": "..."}
```
It runs the *same* question twice:
- A: Level 2 style — vector only, top 5
- B: Level 3 style — hybrid + reranker (+ multi-query if on)

And returns both answers + both source lists, side by side. You judge which sources are better. That judgement *is* the evaluation skill for Level 4.

## Project 3: Upgrade Your Level 2 Chatbot

This folder is a copy of Level 2, with only the retrieval part changed. The UI, upload, FastAPI, Qdrant, and Groq parts are identical — don't re-learn them.

1. `pip install -r requirements.txt` — adds `rank-bm25` only; the reranker model downloads on first run (~80 MB)
2. Set your Groq key, then:
   ```
   uvicorn main:app --reload
   ```
3. Open http://127.0.0.1:8000 — upload a PDF, ask a question

**Do these experiments, one at a time:**
1. Turn `USE_HYBRID` OFF, ask: "What transistor is used for the buzzer?" Note the sources.
   Turn it ON, ask again. Did `BC547` move up?
2. Turn `USE_RERANKER` ON, ask a question where the answer was in rank 6 before. Did it move into the top 5?
3. Turn `USE_MULTI_QUERY` ON, ask a vague question like "tell me about the door". Better or worse?
4. Use `/compare` for the same question and compare A vs B sources yourself.

## Exit Test — You Pass Level 3 When You Can:

- [ ] Explain hybrid search in one line: meaning + exact words
- [ ] Explain reranking: fast top-10, slow re-read, keep top-5
- [ ] Explain multi-query: one question → three questions → merge
- [ ] Show a question where Level 3 sources are better than Level 2 sources, using `/compare`
- [ ] Say when to turn multi-query OFF

Next: **Level 4 — Evaluation & Reliability** (RAGAS, golden dataset, guardrails).
