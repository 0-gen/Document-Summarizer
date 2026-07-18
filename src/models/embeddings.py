#from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()
def get_embeddings():
    """embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001"
        #model = "text-embedding-004"
    )"""
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5"
    )

    return embeddings


