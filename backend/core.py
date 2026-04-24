import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vector_store = Chroma(
    collection_name="policies",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

def process_pdf(file_path: str, filename: str):
    loader = PyMuPDFLoader(file_path)
    docs = loader.load()
    
    # Keeping insurance clauses intact with recursive splitting
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    
    for split in splits:
        split.metadata["source"] = filename
        
    vector_store.add_documents(splits)

def delete_policy_from_db(filename: str):
    vector_store.delete(where={"source": filename})