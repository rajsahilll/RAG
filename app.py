import os

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

load_dotenv()
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")


def read_file(file):
    """Return a list of (page_number, text)."""
    if file.name.lower().endswith(".pdf"):
        return [(i, p.extract_text() or "") for i, p in enumerate(PdfReader(file).pages, 1)]
    return [(1, file.getvalue().decode("utf-8", errors="ignore"))]


def chunk(text, size=150, overlap=30):
    """Split text into overlapping word chunks so ideas are not cut off."""
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size - overlap)]


@st.cache_data(show_spinner="Reading your notes...")
def build_index(files):
    chunks = [
        {"file": f.name, "page": page, "text": piece}
        for f in files
        for page, text in read_file(f)
        for piece in chunk(text)
    ]
    if not chunks:
        return [], None
    vectors = load_embedder().encode([c["text"] for c in chunks], normalize_embeddings=True)
    return chunks, vectors


def retrieve(question, chunks, vectors, k=4):
    query = load_embedder().encode([question], normalize_embeddings=True)[0]
    scores = vectors @ query  # cosine similarity
    return [chunks[i] for i in np.argsort(scores)[::-1][:k]]


def answer(question, sources):
    context = "\n\n".join(
        f"[{n}] ({s['file']}, page {s['page']})\n{s['text']}" for n, s in enumerate(sources, 1)
    )
    prompt = (
        "You are a study assistant. Answer using only the notes below and cite them like [1]. "
        "If the notes do not contain the answer, say 'I could not find this in your notes.'\n\n"
        f"Notes:\n{context}\n\nQuestion: {question}"
    )
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    return client.models.generate_content(model=MODEL, contents=prompt).text


st.set_page_config(page_title="Study Assistant")
st.title("Study Assistant")
st.write("Upload your notes, then ask a question about them.")

if not os.getenv("GEMINI_API_KEY"):
    st.error("Add GEMINI_API_KEY to a .env file, then restart the app.")
    st.stop()

files = st.file_uploader("Notes (PDF or TXT)", type=["pdf", "txt"], accept_multiple_files=True)
if not files:
    st.stop()

chunks, vectors = build_index(files)
if not chunks:
    st.warning("No text found. Scanned PDFs need OCR first.")
    st.stop()

question = st.chat_input("Ask about your notes")
if question:
    st.chat_message("user").write(question)
    sources = retrieve(question, chunks, vectors)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                st.write(answer(question, sources))
        except Exception as e:
            st.error(f"The model request failed: {e}")
        with st.expander("Passages used"):
            for n, s in enumerate(sources, 1):
                st.markdown(f"**[{n}] {s['file']}, page {s['page']}**")
                st.write(s["text"])
