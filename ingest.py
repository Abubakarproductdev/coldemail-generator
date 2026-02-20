import os
from dotenv import load_dotenv
load_dotenv()

from langchain.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import TextLoader
from langchain.vectorstores import Chroma  # noqa: E402

PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
HF_MODEL = os.getenv("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
PORTFOLIO_DIR = "portfolios"

def ingest_text_files(folder=PORTFOLIO_DIR):
    embed = HuggingFaceEmbeddings(model_name=HF_MODEL)
    all_docs = []
    for fname in os.listdir(folder):
        path = os.path.join(folder, fname)
        if not os.path.isfile(path):
            continue
        # support .txt and .md for now
        if fname.lower().endswith((".txt", ".md")):
            loader = TextLoader(path, encoding="utf8")
            docs = loader.load()
        else:
            print(f"Skipping {fname} (unsupported extension).")
            continue

        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        chunks = splitter.split_documents(docs)
        all_docs.extend(chunks)
        

    if not all_docs:
        print("No documents found to ingest. Drop .txt files into the 'portfolios' folder.")
        return

    vectordb = Chroma.from_documents(all_docs, embedding=embed, persist_directory=PERSIST_DIR)
    vectordb.persist()
    print(f"Ingested {len(all_docs)} chunks into Chroma at {PERSIST_DIR}")

if __name__ == "__main__":
    ingest_text_files()