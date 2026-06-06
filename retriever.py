from langchain_classic.retrievers import EnsembleRetriever
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from config import CHROMA_PATH, COLLECTION_NAME, EMBEDDING_MODEL


class HybridRetriever:
    """Builds an ensemble retriever from persisted Chroma chunks and BM25."""

    def __init__(self, top_k=3, weights=None):
        self.top_k = top_k
        self.weights = weights or [0.5, 0.5]

        self.embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        self.vectorstore = Chroma(
            persist_directory=str(CHROMA_PATH),
            collection_name=COLLECTION_NAME,
            embedding_function=self.embedding_model,
        )

        self.retriever = self._build_retriever(top_k=self.top_k)

    def _load_chroma_documents(self):
        collection_data = self.vectorstore.get(include=["documents", "metadatas"])

        documents = []
        for content, metadata in zip(
            collection_data.get("documents", []),
            collection_data.get("metadatas", []),
        ):
            if content:
                documents.append(
                    Document(
                        page_content=content,
                        metadata=metadata or {},
                    )
                )

        if not documents:
            raise ValueError(
                "No documents found in Chroma. Run document ingestion before retrieval."
            )

        return documents

    def _build_retriever(self, top_k):
        vector_retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": top_k}
        )

        bm25_retriever = BM25Retriever.from_documents(
            self._load_chroma_documents()
        )
        bm25_retriever.k = top_k

        return EnsembleRetriever(
            retrievers=[bm25_retriever, vector_retriever],
            weights=self.weights,
        )

    def retrieve(self, query, top_k=None):
        if top_k is not None and top_k != self.top_k:
            self.top_k = top_k
            self.retriever = self._build_retriever(top_k=top_k)

        return self.retriever.invoke(query)


def create_retriever(top_k=3, weights=None):
    return HybridRetriever(top_k=top_k, weights=weights)
