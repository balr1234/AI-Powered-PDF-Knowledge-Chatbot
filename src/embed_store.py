# src/embed_store.py

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

def store_and_return_db(chunks, embeddings_model=None, db_path="faiss_index"):
    """
    Takes list of document chunks and embedding model,
    stores them in a FAISS DB and returns the FAISS object.
    """
    # If no embedding model is passed, use default
    if embeddings_model is None:
        embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # Create vector store
    db = FAISS.from_documents(chunks, embeddings_model)

    # Save to local path
    db.save_local(db_path)

    return db




