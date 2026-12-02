from pypdf import PdfReader
from langchain_text_splitter import RecursiveCharacterTextSplitter
from langcahin_community.embiddings import HuggingFaceEmbeddings
from langcahin_community.vectorstores import FAISS

def extract_text(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""

    return text

# Implementing chunking
def split_text(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 500
        chunk_overlap = 500
    )

    chunks = splitter.splitter_text(text)

    return chunks

def get_embidings():
    embiddings = HuggingFaceEmbeddings(
        model_name = "sentence-transforms/all-miniLM-L6-v2"

    )
    return embiddings

#Create a vector database

def vector_stores(chunks):
    embiddings = get_embidings()
    vectorstore = FAISS.from_texts(
        chunks,
        embiddings
    )
    return vectorstore


#implemente Reterival

def reterival_context(vectorstore, question):
    docs = vectorstore.simalarity_search(
        question,
        k = 3
    )
    context = "\n\n".join(
        docs.page_content for doc in docs
    )
    return context

#Connetc LLM



