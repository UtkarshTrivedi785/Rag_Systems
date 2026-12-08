"""
RAG Level 3 — Advanced Retrieval (Hybrid + Reranker + Multi-Query)
=====================================================================
Same app as Level 2, only the retrieval part changed.
Learn ONE switch at a time — don't turn all 3 on at once on day one.

Switches (top of this file):
  USE_HYBRID      = True   # vector + BM25 keyword search, combined with RRF
  USE_RERANKER    = True   # re-read top-10 carefully, keep top-5
  USE_MULTI_QUERY = False  # one question -> 3 questions -> merge (try it, then decide)

Run:
    pip install -r requirements.txt
    set GROQ_API_KEY=gsk_...
    uvicorn main:app --reload
Open: http://127.0.0.1:8000
Compare: POST /compare {"question": "..."}  -> Level 2 vs Level 3, side by side
"""
import os
import re
import shutil
from pathlib import Path

import docx
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain.retrievers import EnsembleRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

# --- Switches: learn one at a time ---
USE_HYBRID = True
USE_RERANKER = True
USE_MULTI_QUERY = False

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 5
RETRIEVE_K = 10  # retrieve 10, rerank down to 5
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL = "openai/gpt-oss-120b"
COLLECTION = "docs"

BASE = Path(__file__).parent
UPLOAD_DIR = BASE / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="RAG Level 3 — Advanced Retrieval")
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")

_reranker = None


def get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        print(f"Loading reranker {RERANK_MODEL}... (first run downloads ~80 MB)")
        _reranker = CrossEncoder(RERANK_MODEL)
    return _reranker


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")
    return "".join(ch for ch in text if ch in ("\n", "\t") or ch.isprintable())


def load_file(path: Path) -> list[Document]:
    docs: list[Document] = []
    suffix = path.suffix.lower()
    if suffix == ".txt":
        text = clean_text(path.read_text(encoding="utf-8", errors="ignore"))
        if text.strip():
            docs.append(Document(page_content=text, metadata={"source": path.name, "page": 1}))
    elif suffix == ".pdf":
        for page in PyPDFLoader(str(path)).load():
            text = clean_text(page.page_content)
            if text.strip():
                page.page_content = text
                page.metadata["source"] = path.name
                docs.append(page)
    elif suffix == ".docx":
        text = "\n".join(p.text for p in docx.Document(str(path)).paragraphs)
        text = clean_text(text)
        if text.strip():
            docs.append(Document(page_content=text, metadata={"source": path.name, "page": 1}))
    return docs


embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    encode_kwargs={"batch_size": 32, "normalize_embeddings": True},
)
qdrant = QdrantClient(location=":memory:")
try:
    qdrant.get_collection(COLLECTION)
except Exception:
    qdrant.create_collection(COLLECTION, vectors_config=VectorParams(size=384, distance=Distance.COSINE))
store = QdrantVectorStore(client=qdrant, collection_name=COLLECTION, embedding=embeddings)
splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

# Keep all chunks in memory too — BM25 needs the actual text, Qdrant only has vectors.
all_chunks: list[Document] = []


def add_docs(docs: list[Document]) -> int:
    chunks = [c for c in splitter.split_documents(docs) if c.page_content.strip()]
    if not chunks:
        return 0
    store.add_documents(chunks)
    all_chunks.extend(chunks)
    return len(chunks)


for _f in sorted(UPLOAD_DIR.glob("*")):
    add_docs(load_file(_f))

llm = ChatGroq(model=LLM_MODEL, temperature=0, groq_api_key=os.getenv("GROQ_API_KEY"))


def expand_queries(question: str) -> list[str]:
    """Multi-query: ask the LLM for 3 versions of the same question."""
    prompt = (
        "Rewrite this question in 3 different ways to help search a document collection. "
        "Return only the 3 questions, one per line, no numbering.\n\n"
        f"Question: {question}"
    )
    try:
        out = llm.invoke(prompt).content or ""
    except Exception:
        return [question]
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    lines = [re.sub(r"^\d+[\.\)]\s*", "", ln) for ln in lines][:3]
    return [question] + lines if lines else [question]


def rerank(question: str, docs: list[Document], top_k: int = TOP_K) -> list[Document]:
    if not docs:
        return docs
    ranker = get_reranker()
    pairs = [(question, d.page_content) for d in docs]
    scores = ranker.predict(pairs)
    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return [d for d, _ in ranked[:top_k]]


def retrieve(question: str, hybrid: bool, rerank_on: bool, multi: bool) -> list[Document]:
    """Level 3 retrieval pipeline. Set the flags to compare with Level 2."""
    questions = expand_queries(question) if multi else [question]
    seen, merged = set(), []
    for q in questions:
        if hybrid and all_chunks:
            bm25 = BM25Retriever.from_documents(all_chunks)
            bm25.k = RETRIEVE_K
            vector = store.as_retriever(search_kwargs={"k": RETRIEVE_K})
            ensemble = EnsembleRetriever(retrievers=[bm25, vector], weights=[0.5, 0.5])
            docs = ensemble.invoke(q)
        else:
            docs = store.as_retriever(search_kwargs={"k": RETRIEVE_K}).invoke(q)
        for d in docs:
            key = (d.metadata.get("source"), d.metadata.get("page"), d.page_content[:200])
            if key not in seen:
                seen.add(key)
                merged.append(d)
    if rerank_on:
        return rerank(question, merged, TOP_K)
    return merged[:TOP_K]


def answer_with(question: str, retrieved: list[Document]) -> dict:
    if not retrieved:
        return {"answer": "I don't know from the uploaded documents.", "sources": []}
    context = "\n\n".join(
        f"[{d.metadata.get('source', '?')}, page {d.metadata.get('page', '?')}]\n{d.page_content}"
        for d in retrieved
    )
    prompt = (
        "Answer the question using ONLY the context below.\n"
        "Cite each fact as [source, page].\n"
        "If the answer is not in the context, say \"I don't know from the uploaded documents.\"\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    answer = llm.invoke(prompt).content
    sources = [{"source": d.metadata.get("source", "?"), "page": d.metadata.get("page", "?"),
                "text": d.page_content[:300]} for d in retrieved]
    return {"answer": answer, "sources": sources}


class AskRequest(BaseModel):
    question: str
    k: int = TOP_K


@app.get("/")
def home():
    return FileResponse(BASE / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "chunks": qdrant.count(COLLECTION).count,
            "hybrid": USE_HYBRID, "reranker": USE_RERANKER, "multi_query": USE_MULTI_QUERY}


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".pdf", ".txt", ".docx"}:
        return {"error": f"Only .pdf / .txt / .docx supported, got {suffix}"}
    path = UPLOAD_DIR / file.filename
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    docs = load_file(path)
    if not docs:
        return {"error": f"No readable text in {file.filename} — scanned PDF? It needs OCR."}
    added = add_docs(docs)
    return {"filename": file.filename, "chunks_added": added,
            "total_chunks": qdrant.count(COLLECTION).count}


@app.post("/ask")
def ask(req: AskRequest):
    retrieved = retrieve(req.question, USE_HYBRID, USE_RERANKER, USE_MULTI_QUERY)
    return answer_with(req.question, retrieved)


@app.post("/compare")
def compare(req: AskRequest):
    """Same question, Level 2 vs Level 3, side by side. You judge the sources."""
    level2_docs = retrieve(req.question, hybrid=False, rerank_on=False, multi=False)
    level3_docs = retrieve(req.question, hybrid=USE_HYBRID, rerank_on=USE_RERANKER, multi=USE_MULTI_QUERY)
    return {
        "question": req.question,
        "level2_vector_only": answer_with(req.question, level2_docs),
        "level3_hybrid_rerank": answer_with(req.question, level3_docs),
    }
