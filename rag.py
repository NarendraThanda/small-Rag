import os
import threading
from dotenv import load_dotenv

load_dotenv()

_embeddings_lock = threading.Lock()
_embeddings_instance = None

_groq_lock = threading.Lock()
_groq_client = None


def extract_text_with_stats(pdf_file):
    """Extract text from a PDF file-like object and return (text, page_count)."""
    from pypdf import PdfReader

    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text, len(reader.pages)


def extract_text(pdf_file):
    """Extract all text from a PDF file-like object."""
    text, _ = extract_text_with_stats(pdf_file)
    return text


def split_text(text):
    """Split extracted text into overlapping chunks for embedding."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    return splitter.split_text(text)


def get_embeddings():
    """Return a cached HuggingFaceEmbeddings instance (thread-safe)."""
    global _embeddings_instance
    if _embeddings_instance is None:
        with _embeddings_lock:
            if _embeddings_instance is None:
                from langchain_community.embeddings import HuggingFaceEmbeddings

                _embeddings_instance = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )
    return _embeddings_instance


def create_vectorstore(chunks):
    """Create a FAISS vectorstore from text chunks."""
    from langchain_community.vectorstores import FAISS

    embeddings = get_embeddings()
    return FAISS.from_texts(chunks, embeddings)


def retrieve_context(vectorstore, question, k=3):
    """Retrieve top-k relevant chunks for a question and join them."""
    docs = vectorstore.similarity_search(question, k=k)
    return "\n\n".join(doc.page_content for doc in docs)


def get_groq_client():
    """Return a cached Groq client instance."""
    global _groq_client
    if _groq_client is None:
        with _groq_lock:
            if _groq_client is None:
                from groq import Groq

                _groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    return _groq_client


def generate_answer(context, question):
    """Generate an answer grounded in the retrieved context using Groq."""
    prompt = f"""Answer using only the provided context.

Context:
{context}

Question:
{question}

If the answer is unavailable, say you don't know."""

    client = get_groq_client()
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content
