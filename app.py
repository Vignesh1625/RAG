import os
import tempfile

import streamlit as st

from dotenv import load_dotenv

from src.pdf_loader import load_pdf
from src.vectorstore import create_vectorstore
from src.rag_chain import create_chain

load_dotenv()

st.set_page_config(
    page_title="PDF RAG Chatbot",
    layout="wide"
)

st.title("PDF RAG Chatbot")

uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)

if uploaded_file:

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as tmp:

        tmp.write(uploaded_file.read())

        pdf_path = tmp.name

    with st.spinner("Processing PDF..."):

        docs = load_pdf(pdf_path)

        vectordb = create_vectorstore(docs)

        qa_chain = create_chain(vectordb)

        st.session_state.qa_chain = qa_chain

    st.success("PDF Processed Successfully")

question = st.text_input(
    "Ask a question"
)

if question:

    result = st.session_state.qa_chain.run(question)

    st.write(result)