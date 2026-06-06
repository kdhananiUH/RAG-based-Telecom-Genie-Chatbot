from langchain_google_genai import ChatGoogleGenerativeAI

from config import (
    LLM_MODEL
)
from retriever import create_retriever


class RAGPipeline:

    def __init__(self):

        self.llm = ChatGoogleGenerativeAI(
            model=LLM_MODEL,
            temperature=0.2
        )

        self.retriever = create_retriever(top_k=3)

    def retrieve(self, query, top_k=3):

        return self.retriever.retrieve(query, top_k=top_k)

    def build_context(self, docs):

        context_parts = []

        for doc in docs:

            source = doc.metadata.get("source") or doc.metadata.get("source_file", "Unknown")
            page = doc.metadata.get("page", "Unknown")

            context_parts.append(
                f"[Source: {source}, Page: {page}]\n"
                f"{doc.page_content}"
            )

        return "\n\n".join(context_parts)

    def ask(self, question):

        docs = self.retrieve(question)

        context = self.build_context(docs)

        prompt = f"""

                    Answer ONLY using the provided context.

                    If the answer is not contained in the context,
                    respond exactly:

                    "I could not find that information."

                    Context:
                    {context}

                    Question:
                    {question}

                    Answer:
                    """

        response = self.llm.invoke(prompt)

        return {
            "answer": response.content,
            "sources": [
                {
                    "source": doc.metadata.get("source"),
                    "source_file": doc.metadata.get("source_file"),
                    "page": doc.metadata.get("page")
                }
                for doc in docs
            ]
        }
