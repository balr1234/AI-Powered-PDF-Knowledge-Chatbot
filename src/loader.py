from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter

def load_and_split(pdf_path="data/machineLearning.pdf"):
    """
    Loads and splits a PDF file into chunks.
    Default file path: data/machineLearning.pdf
    """
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    splitter = CharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(docs)

    print(f"Loaded {len(chunks)} chunks from {pdf_path}")
    
    return chunks


if __name__ == "__main__":
    load_and_split()

