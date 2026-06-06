from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_pdfs(pdf_directory):

    documents = []

    pdf_files = Path(pdf_directory).glob("*.pdf")

    for pdf_file in pdf_files:

        try:

            loader = PyPDFLoader(str(pdf_file))

            pages = loader.load()

            for page in pages:
                page.metadata["source_file"] = "Customer Guide"

            documents.extend(pages)

            print(f"Loaded: {pdf_file.name}")


        except Exception as e:

            print(f"Failed: {pdf_file.name}")
            print(e)
    print(f'Loaded {len(documents)} documents')

    return documents

def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    print(f'Splitted {len(documents)} documents into {len(chunks)} chunks')

    return chunks