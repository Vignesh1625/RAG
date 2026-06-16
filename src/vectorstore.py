from langchain_chroma import Chroma

from src.embeddings import get_embeddings


def create_vectorstore(documents):

    vectordb = Chroma.from_documents(
        documents=documents,
        embedding=get_embeddings(),
        persist_directory="./chroma_db"
    )

    return vectordb


def load_vectorstore():

    return Chroma(
        persist_directory="./chroma_db",
        embedding_function=get_embeddings()
    )