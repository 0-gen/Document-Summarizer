from langchain_core.documents import Document

def create_retriever(vectorstore, k=5):
    """
    Create a retriever from FAISS vectorstore.
    """
    retriever = vectorstore.as_retriever(
        search_kwargs={
            "k": k
        }
    )

    return retriever

def retrieve_documents(retriever, query):
    """
    Retrieve relevant document chunks.

    Returns:
        List[Document]
    """

    documents = retriever.invoke(query)

    return documents


def format_documents(documents):
    """
    Convert retrieved documents into LLM context.
    """

    context = ""

    for doc in documents:

        source = doc.metadata.get(
            "source"
            ,"unknown"
        )

        context += f"""
Source: {source}

{doc.page_content}

--------------------
"""

    return context