import os

os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import streamlit as st
from dotenv import load_dotenv

from rag_pipeline import RAGPipeline


load_dotenv()

SAMPLE_QUESTIONS = [
    "Why is my mobile internet so slow?",
    "My calls keep dropping — what should I do?",
    "How do I activate international roaming?",
    "Why is my bill higher than usual this month?",
    "My phone shows SIM not detected after a restart",
    "How do I enable Wi-Fi calling?",
    "I was charged for roaming but had a bundle active",
    "How do I unlock my phone for another network?",
]

st.set_page_config(
    page_title="Telecom Genie",
    page_icon="",
    layout="centered",
)


@st.cache_resource
def get_pipeline():
    return RAGPipeline()


def stream_text(text):
    if isinstance(text, list):
        text = " ".join(
            item.get("text", str(item)) if isinstance(item, dict) else str(item)
            for item in text
        )
    else:
        text = str(text)

    for word in text.split():
        yield word + " "


def render_sources(sources):
    if not sources:
        return

    st.markdown("**Sources**")

    for index, source in enumerate(sources, start=1):
        source_name = source.get("source_file") or source.get("source") or "Unknown"
        page = source.get("page", "Unknown")
        st.caption(f"{index}. Source: {source_name} | Page: {page}")


if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# Sidebar
with st.sidebar:
    st.title("Telecom Genie")
    st.caption("Powered by RAG")
    st.divider()

    st.markdown("**Sample questions**")
    st.caption("Click one to send it instantly.")
    for question in SAMPLE_QUESTIONS:
        if st.button(question, use_container_width=True):
            st.session_state.pending_question = question

    st.divider()
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []


# Main
st.title("Telecom Genie")
st.caption("Ask me anything about your indexed documents.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_sources(message.get("sources", []))


question = st.chat_input("Ask Telecom Genie...")
if st.session_state.pending_question:
    question = st.session_state.pending_question
    st.session_state.pending_question = None


if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        pipeline = get_pipeline()
        result = pipeline.ask(question)
        answer = result["answer"]
        sources = result.get("sources", [])
        response = st.write_stream(stream_text(answer))
        render_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": response, "sources": sources}
    )
