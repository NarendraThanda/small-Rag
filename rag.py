from pypdf import PdfReader
from langchain_text_splitter import RecursiveCharacterTextSplitter


def extract_text(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""

    return text

def split_text(text):

    text = 
    