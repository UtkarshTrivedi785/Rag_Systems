"""
RAG Level 1 — SIMPLE version (LangChain style, what coders actually use)
=========================================================================
Same project as rag_level1.py, same docs, same questions.
Difference: LangChain does the chunking / embedding / FAISS work for you.

Raw version:   ~150 lines, you manage FAISS yourself
This version:  ~35 lines, LangChain manages it

Run:
    pip install -r requirements-simple.txt
    export GROQ_API_KEY="your-key"   # free at console.groq.com
    python3 rag_level1_simple_langchain.py
"""
import os
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq

DOCS_DIR = Path(__file__).parent / "docs"


def clean_text(text: str) -> str:
    """PDFs often contain null bytes / lone surrogates / control chars.
    They look like text in Python but the Rust tokenizer rejects them,
    crashing the whole batch with 'TextEncodeInput must be Union[...]'."""
    if not isinstance(text, str):
        return ""
    # Drop bytes that aren't valid UTF-8, then drop null/control chars.
    text = text.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")
    return "".join(ch for ch in text if ch == "\n" or ch == "\t" or ch.isprintable())

# 1. Load + chunk — one line each, instead of writing chunk_text() yourself
# .txt: read as UTF-8 and ignore bad bytes (files copied from Word/PDF often
# contain smart quotes / bullets that Windows cp1252 can't decode).
# .pdf: PyPDFLoader reads one Document per page, with source + page in metadata.
docs = []
for f in sorted(DOCS_DIR.glob("*")):
    if f.suffix.lower() == ".txt":
        text = f.read_text(encoding="utf-8", errors="ignore")
        docs.append(Document(page_content=text, metadata={"source": f.name}))
    elif f.suffix.lower() == ".pdf":
        for page in PyPDFLoader(str(f)).load():
            if not isinstance(page.page_content, str) or not page.page_content.strip():
                continue  # blank / scanned page, no text to embed
            page.metadata["source"] = f.name
            docs.append(page)

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)
# Drop empty / non-text chunks: some PDF pages (blank / scanned / image-only)
# come back as None or empty, and the embedding model crashes on those.
before = len(chunks)
cleaned = []
for c in chunks:
    text = clean_text(c.page_content)
    if text.strip():
        c.page_content = text
        cleaned.append(c)
chunks = cleaned
print(f"Loaded {len(docs)} documents, {before} chunks ({before - len(chunks)} empty/bad chunks dropped), {len(chunks)} usable")
if not chunks:
    print("\nERROR: No docs found!")
    print(f"Expected .txt or .pdf files in: {DOCS_DIR}")
    print("Create that 'docs' folder next to this .py file and put your .txt / .pdf files in it, then run again.")
    raise SystemExit(1)

# 2. Embed + store — LangChain hides FAISS normalize / IndexFlatIP / add()
# batch_size=32 embeds in small batches so a huge doc set doesn't blow up RAM.
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"batch_size": 32, "normalize_embeddings": True},
)
# Embed in batches, and if a batch fails, test its chunks one by one
# so ONE bad chunk can't kill all 7893. Bad chunks are skipped + reported.
print("Embedding chunks... (this takes a while for 1000s of chunks)")
good_chunks, good_vectors = [], []
for start in range(0, len(chunks), 32):
    batch = chunks[start:start + 32]
    try:
        vecs = embeddings.embed_documents([c.page_content for c in batch])
        good_chunks.extend(batch)
        good_vectors.extend(vecs)
    except Exception:
        for c in batch:
            try:
                v = embeddings.embed_documents([c.page_content])[0]
                good_chunks.append(c)
                good_vectors.append(v)
            except Exception as e:
                print(f"  Skipped bad chunk from {c.metadata.get('source', '?')}: {e}")
                print(f"    {c.page_content[:120]!r}")
    if (start // 32 + 1) % 10 == 0:
        print(f"  ... {min(start + 32, len(chunks))}/{len(chunks)} chunks done")
print(f"Embedded {len(good_chunks)}/{len(chunks)} chunks, skipped {len(chunks) - len(good_chunks)} bad ones")
texts = [c.page_content for c in good_chunks]
metadatas = [c.metadata for c in good_chunks]
db = FAISS.from_embeddings(list(zip(texts, good_vectors)), embeddings, metadatas=metadatas)
retriever = db.as_retriever(search_kwargs={"k": 3})

# 3. LLM — same Groq model as the raw version
if not os.getenv("GROQ_API_KEY"):
    print("\nERROR: GROQ_API_KEY is not set.")
    print("Get a free key at https://console.groq.com -> API Keys -> Create API Key")
    print("Then in this terminal run:  set GROQ_API_KEY=your-key-here")
    print("Then run this script again. Do NOT share your key with anyone.")
    raise SystemExit(1)

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0,
               groq_api_key=os.getenv("GROQ_API_KEY"))


def ask(question: str):
    # Retrieve: this is the only RAG-specific call
    retrieved = retriever.invoke(question)
    print("\nRETRIEVED CHUNKS:")
    for d in retrieved:
        print(f"  - {d.metadata.get('source', '?')}: {d.page_content[:150]}...")

    # Augment + Generate: same prompt idea as the raw version
    context = "\n\n".join(d.page_content for d in retrieved)
    prompt = (
        "Answer using ONLY the context below. "
        "If it is not in the context, say \"I don't know from the given documents.\"\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    print("\nANSWER:")
    print(llm.invoke(prompt).content)


if __name__ == "__main__":
    print("Type a question, or 'quit' to exit.")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in ("quit", "exit", "q"):
            break
        if q:
            ask(q)
