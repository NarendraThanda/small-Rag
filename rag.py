from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
from groq import Groq
import os
def extract_text(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""

    return text

# Implementing chunking
def split_text(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 500,
        chunk_overlap = 50
    )

    chunks = splitter.split_text(text)

    return chunks

def get_embeddings():
    embeddings = HuggingFaceEmbeddings(
        model_name = "sentence-transformers/all-MiniLM-L6-v2"

    )
    return embeddings

#Create a vector database

def create_vectorstore(chunks):
    embeddings = get_embeddings()
    vectorstore = FAISS.from_texts(
        chunks,
        embeddings
    )
    return vectorstore


#implemente Reterival

def retrieve_context(vectorstore, question):
    docs = vectorstore.similarity_search(
        question,
        k = 3
    )
    context = "\n\n".join(
        doc.page_content for doc in docs
    )
    return context

#Connetc LLM
load_dotenv()

client = Groq(
    api_key = os.getenv("GROQ_API_KEY")

)
def generate_answer(context, question):
    prompt = f"""
     Answer using only the provided context.

    Context:
    {context}

    Question:
    {question}

    If the answer is unavailable,
    say you don't know.
    """

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )

    return response.choices[0].message.content


