from src.ingestion.document_parse import build_vectorstore
from src.models.embeddings import get_embeddings
from src.models.llm import get_gemini_model
from src.retrieval.retriever import (
    create_retriever
    ,retrieve_documents
    ,format_documents
)
from src.output.report_generation import (
    generate_answer
    ,generate_report
    ,save_report
)
from src.ingestion.image_loader import load_image
"""
embeddings = get_embeddings()
db = build_vectorstore(
    data_path="Agentic AI/data"
    ,embeddings=embeddings
    ,persist_path="./vectorstore/faiss_index"
    ,verbose=True
)

retriever = create_retriever(db)

docs = retrieve_documents(
    retriever
    ,"Summarize this document"
)

context = format_documents(
    docs
)

report = generate_report(
    get_gemini_model()
    ,context
)
filepath = save_report(
    report[0]['text']
)

print(
    f"Report saved: {filepath}"
)"""

image_descriptions = load_image("data")

for image in range(len(image_descriptions)):
    print(f'Description for image {image+1}:')
    print(image_descriptions[image].page_content)
