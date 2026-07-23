def get_image_prompt():
    prompt = """
    Describe this image in detail, and in a human way where you are saying it to someone who is blind.

    Include:
    - Scene
    - Objects
    - Characters
    - Actions
    - Background
    - Mood
    - Colors

    Be descriptive because the output will be stored
    in a semantic search database.
    """
    return prompt


def get_rag_prompt():
    prompt = """
    You are a document analysis assistant.

    Answer the question using ONLY the provided context.

    Context:

    {context}


    Question:

    {question}


    Answer:
    """
    return prompt

def get_report_prompt():
    prompt = """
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
    return prompt