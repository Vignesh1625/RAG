import os

from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA


def create_chain(vectordb):

    retriever = vectordb.as_retriever(
        search_kwargs={"k": 4}
    )

    llm = ChatGroq(
        groq_api_key=os.getenv("GROQ_API_KEY"),
        model_name="llama-3.3-70b-versatile"
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever
    )

    return qa_chain