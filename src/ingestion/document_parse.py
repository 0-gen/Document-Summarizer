from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

def load_documents(
    folder_path: str
    ,verbose: bool = False
):
    """
    Load PDF documents from directory.
    """

    documents = []
    for file in Path(folder_path).glob("*.pdf"):
        if verbose:
            print(f"Loading: {file.name}")

        loader = PyPDFLoader(str(file))

        docs = loader.load()

        # Add metadata
        for doc in docs:
            doc.metadata["source"] = file.name

        documents.extend(docs)

    if verbose:
        print(f"Loaded {len(documents)} pages")

    return documents

def split_documents(
    documents
    ,chunk_size: int = 1000
    ,chunk_overlap: int = 200
    ,verbose: bool = False
):
    """
    Split documents into chunks.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size
        ,chunk_overlap=chunk_overlap
    )

    chunks = splitter.split_documents(
        documents
    )

    if verbose:
        print(
            f"Created {len(chunks)} chunks"
        )

    return chunks



def create_vectorstore(
    chunks
    ,embeddings
    ,persist_path: str
    ,verbose: bool = False
):
    """
    Create and persist FAISS vector database.
    """

    if verbose:
        print("Creating embeddings and FAISS index...")

    vectorstore = FAISS.from_documents(
        chunks
        ,embeddings
    )

    vectorstore.save_local(
        persist_path
    )

    if verbose:
        print(
            f"Saved vectorstore to {persist_path}"
        )

    return vectorstore



def build_vectorstore(
    data_path
    ,embeddings
    ,persist_path
    ,verbose=False
):

    # If vectorstore exists, load it
    if Path(persist_path).exists():

        if verbose:
            print("Loading existing FAISS vectorstore")

        vectorstore = FAISS.load_local(
            persist_path
            ,embeddings
            ,allow_dangerous_deserialization=True
        )

        return vectorstore

    # Otherwise create it
    if verbose:
        print("Creating new vectorstore")

    documents = load_documents(
        data_path
        ,verbose
    )

    chunks = split_documents(
        documents
        ,verbose
    )

    vectorstore = FAISS.from_documents(
        chunks
        ,embeddings
    )

    vectorstore.save_local(
        persist_path
    )

    return vectorstore