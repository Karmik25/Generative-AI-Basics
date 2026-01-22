import streamlit as st
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama

from langchain_groq import ChatGroq
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
import os
from dotenv import load_dotenv

load_dotenv()
import time

groq_api_key = os.getenv("GROQ_API_KEY")

def vector_embedding():
    if "vectors" not in st.session_state:
        st.session_state.embeddings = OllamaEmbeddings(model="nomic-embed-text")
        st.session_state.loader = PyPDFDirectoryLoader("us/")
        st.session_state.documents = st.session_state.loader.load()
        st.session_state.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        st.session_state.final_documents = st.session_state.text_splitter.split_documents(st.session_state.documents)
        st.session_state.vectors = FAISS.from_documents(
            st.session_state.final_documents,
            st.session_state.embeddings
        )

st.title("Chatbot demo with LlaMa-3")

llm = ChatGroq(groq_api_key=groq_api_key, model="llama-3.1-8b-instant", temperature=0)

prompt = ChatPromptTemplate.from_template(
"""
Answer the question based on the provided context only.
Please provide me the most accurate response based on the context.
<context>
{context}
</context>
Questions : {input}
"""
)

prompt1 = st.text_input("Enter your question here")

if st.button("Document Embedding"):
    vector_embedding()
    st.write("Document Embedding Completed")

if prompt1:
    if "vectors" not in st.session_state:
        st.warning("Please embed documents first.")
        st.stop()

    start = time.time()
    document_chain = create_stuff_documents_chain(llm=llm, prompt=prompt)
    retriever = st.session_state.vectors.as_retriever()
    retrieval_chain = create_retrieval_chain(
        retriever,
        document_chain
    )
    response = retrieval_chain.invoke({"input": prompt1})
    print("Response Time: ", time.process_time() - start)
    st.write(response["answer"])

    with st.expander("See Conversation Details"):
        for i, doc in enumerate(response["context"]):
            st.write(doc.page_content)
            st.write("-----------------------------")
