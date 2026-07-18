from langchain_core.prompts import ChatPromptTemplate
from pathlib import Path
from datetime import datetime

RAG_PROMPT = """
You are a document analysis assistant.

Answer the question using ONLY the provided context.

Context:

{context}


Question:

{question}


Answer:
"""

def generate_answer(
        llm
        ,context
        ,question
):
    """
    Generate answer using model.
    """
    prompt = ChatPromptTemplate.from_template(
        RAG_PROMPT
    )

    chain = prompt | llm

    response = chain.invoke(
        {
            "context": context
            ,"question": question
        }
    )

    return response.content

REPORT_PROMPT = """
You are a professional report writer.

Using the context below, create a structured report.

Include:

1. Executive Summary
2. Key Findings
3. Risks
4. Recommendations
5. Conclusion


Context:

{context}
"""

def generate_report(
        llm
        ,context
):

    prompt = ChatPromptTemplate.from_template(
        REPORT_PROMPT
    )

    chain = prompt | llm


    response = chain.invoke(
        {
            "context": context
        }
    )

    return response.content

def save_report(
    report
    ,output_dir="Agentic AI/reports"
):

    Path(output_dir).mkdir(
        exist_ok=True
    )
    print(output_dir)
    print(Path.cwd())
    filename = (
        f"report_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        f".md"
    )

    filepath = Path(output_dir) / filename

    with open(
        filepath
        ,"w"
        ,encoding="utf-8"
    ) as file:

        file.write(report)

    return filepath