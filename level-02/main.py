"""
RAG Level 2 — Doc Chatbot (FastAPI + Qdrant + LangChain)
=========================================================
Run:
    pip install -r requirements.txt
    set GROQ_API_KEY=gsk_...        (Windows, fresh terminal if you used setx)
    uvicorn main:app --reload
Open: http://127.0.0.1:8000

Flow: Upload (.pdf/.txt/.docx) -> Clean -> Recursive chunk -> Embed
      -> Qdrant (in-memory for Level 2, same API as the real server in Level 5)
      Ask -> Retrieve top-K -> Prompt with citations -> Groq LLM -> Answer + sources
"""
import os
import shutil
from pathlib import Path

import docx
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

# --- Config: change these to experiment (this IS the Level 2 lesson) ---
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 5
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-120b"  # Groq replacement for retired llama-3.3-70b-versatile
COLLECTION = "docs"

BASE = Path(__file__).parent
UPLOAD_DIR = BASE / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="RAG Level 2 — Doc Chatbot")
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")


def clean_text(text: str) -> str:
    """Drop null bytes / control chars that crash the tokenizer."""
    if not isinstance(text, str):
        return ""
    text = text.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")
    return "".join(ch for ch in text if ch in ("\n", "\t") or ch.isprintable())


def load_file(path: Path) -> list[Document]:
    """Load one file into Documents. PDF = one Document per page."""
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


# --- Embeddings + Qdrant (in-memory for Level 2) ---
embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    encode_kwargs={"batch_size": 32, "normalize_embeddings": True},
)
qdrant = QdrantClient(location=":memory:")
# QdrantVectorStore expects the collection to already exist, so create it
# first: 384-dim for all-MiniLM-L6-v2, Cosine distance for normalised vectors.
try:
    qdrant.get_collection(COLLECTION)
except Exception:
    qdrant.create_collection(
        COLLECTION,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )
store = QdrantVectorStore(client=qdrant, collection_name=COLLECTION, embedding=embeddings)
splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

# Load any files already in data/uploads on startup (e.g. your Level 1 docs)
for _f in sorted(UPLOAD_DIR.glob("*")):
    _docs = load_file(_f)
    if _docs:
        _chunks = splitter.split_documents(_docs)
        _chunks = [c for c in _chunks if c.page_content.strip()]
        if _chunks:
            store.add_documents(_chunks)

llm = ChatGroq(model=LLM_MODEL, temperature=0, groq_api_key=os.getenv("GROQ_API_KEY"))


class AskRequest(BaseModel):
    question: str
    k: int = TOP_K


@app.get("/")
def home():
    return FileResponse(BASE / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "chunks": qdrant.count(COLLECTION).count, "chunk_size": CHUNK_SIZE}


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
    chunks = [c for c in splitter.split_documents(docs) if c.page_content.strip()]
    store.add_documents(chunks)
    return {"filename": file.filename, "pages_or_docs": len(docs), "chunks_added": len(chunks),
            "total_chunks": qdrant.count(COLLECTION).count}


@app.post("/ask")
def ask(req: AskRequest):
    retrieved = store.as_retriever(search_kwargs={"k": req.k}).invoke(req.question)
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
        f"Context:\n{context}\n\nQuestion: {req.question}\nAnswer:"
    )
    answer = llm.invoke(prompt).content
    sources = [{
        "source": d.metadata.get("source", "?"),
        "page": d.metadata.get("page", "?"),
        "text": d.page_content[:300],
    } for d in retrieved]
    return {"answer": answer, "sources": sources}
