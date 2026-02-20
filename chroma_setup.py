import os
from dotenv import load_dotenv
load_dotenv()

from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma

PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
HF_MODEL = os.getenv("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

def get_embedding_model():
    return HuggingFaceEmbeddings(model_name=HF_MODEL)

def get_vectorstore():
    embed = get_embedding_model()
    vectordb = Chroma(persist_directory=PERSIST_DIR, embedding_function=embed)
    return vectordb
