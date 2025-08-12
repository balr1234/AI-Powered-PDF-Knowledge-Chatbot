import os
import sys
from transformers import pipeline
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains.question_answering import load_qa_chain
from langchain.llms import HuggingFacePipeline

# Fix import path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.loader import load_and_split

# Load FAISS DB
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = FAISS.load_local("faiss_index", embedding_model, allow_dangerous_deserialization=True)

# Load offline HuggingFace model
generator = pipeline("text2text-generation", model="google/flan-t5-large")
llm = HuggingFacePipeline(pipeline=generator)

# QA chain
chain = load_qa_chain(llm, chain_type="stuff")

print("\n Offline RAG Chatbot Ready! (type 'exit' to quit)\n")

# Loop
while True:
    query = input("You: ").strip()
    if query.lower() in ["exit", "quit"]:
        print(" Goodbye!")
        break
    if not query:
        print(" Please type a question.")
        continue

    docs = db.similarity_search(query)

    # Use invoke, not run
    result = chain.invoke({
        "input_documents": docs,
        "question": query
    })

    #  Only show answer part
    print(f" Answer: {result['output_text'].strip()}\n")



