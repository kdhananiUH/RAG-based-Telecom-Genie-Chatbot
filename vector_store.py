from chromadb import PersistentClient
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.retrievers import BM25Retriever

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
import shutil


from config import (project_root,
    CHROMA_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL
)



def ingest_documents(chunks:list[Document]):

    #docs = load_pdfs("./data")

    #chunks = split_documents(docs)

    #print(f"Total chunks: {len(chunks)}")
    
    CHROMA_PATH = project_root/"chroma_db"
    COLLECTION_NAME = "pdf_documents"

    # Start fresh so the CRUD flow produces the same result each time.
    if CHROMA_PATH.exists():
        shutil.rmtree(CHROMA_PATH)
        print("Removed the old Chroma directory.")
    else:
        print("No previous Chroma directory was found.")
    print("Initialising embedding model...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    print(f"Embedding and storing in Chroma collection '{COLLECTION_NAME}'...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_PATH,
    )

    print(f"  Done. {vectorstore._collection.count()} vectors stored.")


    print("Ingestion complete")
