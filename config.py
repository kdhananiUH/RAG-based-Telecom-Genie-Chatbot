import os
from dotenv import load_dotenv
from pathlib import Path


project_root = Path.cwd()


dotenv_path = project_root / ".env"
load_dotenv(dotenv_path=dotenv_path)

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

PDF_DIRECTORY = "./data"

CHROMA_PATH = project_root/"chroma_db"

COLLECTION_NAME = "pdf_documents"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

LLM_MODEL = "gemini-3-flash-preview"