
import os
import sys
#  Fix path so we can import from src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))
from dotenv import load_dotenv
from loader import load_and_split  # from src/loader.py
from embed_store import store_and_return_db  # from src/embedstore.py
import streamlit as st
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import HuggingFacePipeline
from langchain.chains.question_answering import load_qa_chain
from transformers import pipeline

#  Load environment variables if any
load_dotenv()

#  Streamlit UI Setup
st.set_page_config(page_title=" Chatbot", layout="wide")
st.title("📘 Chatbot")
st.markdown("Upload a **PDF file** and chat with it below.")

#  Session chat history
if "history" not in st.session_state:
    st.session_state.history = []

#  Upload PDF
uploaded_file = st.file_uploader(" Upload your PDF here", type=["pdf"])
if uploaded_file:
    # Save uploaded file to 'data/user_file.pdf' 
    os.makedirs("data", exist_ok=True)
    file_path = os.path.join("data", "user_file.pdf")
    with open(file_path, "wb") as f:
        f.write(uploaded_file.read())
    st.success(" PDF uploaded successfully!")

    #  1️ Load and split into chunks
    chunks = load_and_split(file_path)
    # st.info(f" PDF split into {len(chunks)} chunks.")#

    # 2️ Generate embeddings & store in FAISS DB
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = store_and_return_db(chunks, embeddings)

    # 3️ Load small LLM (Flan-T5-Base)
    pipe = pipeline("text2text-generation", model="google/flan-t5-base", max_length=512)
    llm = HuggingFacePipeline(pipeline=pipe)

    # 4️ Load Question Answering Chain
    chain = load_qa_chain(llm, chain_type="stuff")

    # 5️ Ask questions
    user_input = st.chat_input(" Ask a question from your PDF...")
    if user_input:
        # Search in FAISS DB for top 3 similar chunks
        docs = db.similarity_search(user_input, k=3)

        # Get response from LLM using the QA chain
        response = chain.run(input_documents=docs, question=user_input)

        # Store in session history
        st.session_state.history.append((user_input, response))

    # 6️ Display chat history like ChatGPT
    for q, a in st.session_state.history:
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            st.markdown(a)






