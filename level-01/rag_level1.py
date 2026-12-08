"""
RAG Level 1 — Notebook RAG (No LangChain, No Framework)
========================================================
Pipeline: Docs -> Chunk -> Embed -> FAISS -> Retrieve -> Prompt -> LLM

Run:
    pip install -r requirements.txt
    python3 rag_level1.py

Set GROQ_API_KEY env var for real LLM answers (free at console.groq.com).
Without a key, it still shows retrieval — which is the core of RAG.
"""
import os
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

DOCS_DIR = Path(__file__).parent / "docs"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 3
MODEL_NAME = "all-MiniLM-L6-v2"  # 384-dim, fast, free, runs locally


def load_docs():
    docs = []
    for f in sorted(DOCS_DIR.glob("*.txt")):
        docs.append((f.name, f.read_text(encoding="utf-8")))
    return docs


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Cut text into overlapping chunks. Overlap saves sentences cut at boundary."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def build_index(model):
    """OFFLINE step: chunk all docs, embed them, store in FAISS."""
    all_chunks, sources = [], []
    for filename, text in load_docs():
        for chunk in chunk_text(text):
            all_chunks.append(chunk)
            sources.append(filename)

    print(f"Loaded {len(all_chunks)} chunks from {len(load_docs())} docs")
    embeddings = model.encode(all_chunks, convert_to_numpy=True)
    # Normalize for cosine similarity (FAISS inner product = cosine after norm)
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])  # exact search, perfect for learning
    index.add(embeddings)
    return index, all_chunks, sources


def retrieve(index, chunks, sources, model, question, k=TOP_K):
    """ONLINE step 1: embed question, find Top-K nearest chunks."""
    q_emb = model.encode([question], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    scores, ids = index.search(q_emb, k)
    results = []
    for score, idx in zip(scores[0], ids[0]):
        results.append({"score": float(score), "text": chunks[idx], "source": sources[idx]})
    return results


def generate_answer(question, retrieved):
    """ONLINE steps 2+3: Augment prompt + Generate with LLM."""
    context = "\n\n".join([f"[{r['source']}]\n{r['text']}" for r in retrieved])
    prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know from the given documents."

Context:
{context}

Question: {question}
Answer:"""

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        print("\n--- NO GROQ_API_KEY set ---")
        print("Showing retrieved context only. Set GROQ_API_KEY for a real LLM answer.")
        print("Prompt that WOULD be sent to the LLM:\n")
        print(prompt)
        return None

    from groq import Groq
    client = Groq(api_key=api_key)
    resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return resp.choices[0].message.content


def ask(index, chunks, sources, model, question):
    print(f"\n{'='*60}\nQ: {question}\n{'='*60}")
    retrieved = retrieve(index, chunks, sources, model, question)
    print("RETRIEVED CHUNKS (this is the 'R' in RAG):")
    for i, r in enumerate(retrieved, 1):
        print(f"\n  [{i}] score={r['score']:.3f} source={r['source']}")
        print(f"      {r['text'][:200]}...")
    answer = generate_answer(question, retrieved)
    if answer:
        print(f"\nANSWER:\n{answer}")


def main():
    print("Loading embedding model... (first run downloads ~90MB)")
    model = SentenceTransformer(MODEL_NAME)
    index, chunks, sources = build_index(model)

    print("\nType a question, or 'quit' to exit.")
    print("Try: What is the slam threshold in the door system?")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in ("quit", "exit", "q"):
            break
        if q:
            ask(index, chunks, sources, model, q)


if __name__ == "__main__":
    main()
