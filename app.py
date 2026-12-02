from contextlib import asynccontextmanager
import io
import os
import threading
import time
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from rag import (
    create_vectorstore,
    extract_text_with_stats,
    generate_answer,
    get_embeddings,
    retrieve_context,
    split_text,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_PATH = (
    os.path.join(BASE_DIR, "templates", "index.html")
    if os.path.exists(os.path.join(BASE_DIR, "templates", "index.html"))
    else os.path.join(BASE_DIR, "index.html")
)

# In-memory session store: session_id -> vectorstore
_vectorstores = {}


def _warm_embeddings():
    """Preload the embedding model in the background so first PDF upload is fast."""
    try:
        get_embeddings()
    except Exception:
        pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=_warm_embeddings, daemon=True).start()
    yield


app = FastAPI(title="PDF RAG Assistant", lifespan=lifespan)


class AskRequest(BaseModel):
    session_id: str
    question: str


@app.get("/", response_class=HTMLResponse)
async def home():
    """Serve the modern HTML + Tailwind frontend."""
    with open(TEMPLATE_PATH, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """Extract text, chunk, and index an uploaded PDF into FAISS."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a valid .pdf file.")

    start = time.perf_counter()
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")

    try:
        text, pages = extract_text_with_stats(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to read PDF: {exc}") from exc

    if not text.strip():
        raise HTTPException(
            status_code=400,
            detail="No extractable text found in this PDF (it may be scanned/image-only).",
        )

    chunks = split_text(text)
    if not chunks:
        raise HTTPException(status_code=400, detail="Could not split PDF text into chunks.")

    vectorstore = create_vectorstore(chunks)
    session_id = str(uuid.uuid4())
    _vectorstores[session_id] = vectorstore

    elapsed_ms = round((time.perf_counter() - start) * 1000)
    return {
        "session_id": session_id,
        "filename": file.filename,
        "pages": pages,
        "chunks": len(chunks),
        "elapsed_ms": elapsed_ms,
    }


@app.post("/api/ask")
async def ask_question(payload: AskRequest):
    """Retrieve context from the session's vectorstore and generate an answer."""
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    vectorstore = _vectorstores.get(payload.session_id)
    if vectorstore is None:
        raise HTTPException(
            status_code=404,
            detail="Document session not found. Please upload and process a PDF first.",
        )

    start = time.perf_counter()
    try:
        context = retrieve_context(vectorstore, question)
        answer = generate_answer(context, question)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to generate answer: {exc}") from exc

    elapsed_ms = round((time.perf_counter() - start) * 1000)
    return {
        "answer": answer,
        "context": context,
        "elapsed_ms": elapsed_ms,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
