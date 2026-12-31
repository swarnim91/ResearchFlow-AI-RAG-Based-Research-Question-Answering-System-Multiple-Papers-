import os
from dotenv import load_dotenv

load_dotenv()


def get_groq_api_key() -> str | None:
    """Resolve GROQ_API_KEY from environment variables or Streamlit secrets."""
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key.strip()
    try:
        import streamlit as st

        if "GROQ_API_KEY" in st.secrets:
            return str(st.secrets["GROQ_API_KEY"]).strip()
    except Exception:
        pass
    return None


GROQ_API_KEY = get_groq_api_key()
PAPERS_DIR = "papers"
VECTOR_DB_DIR = "vector_db"
METADATA_DIR = "metadata"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
NUM_RETRIEVED_DOCS = 4
TEMPERATURE = 0
MODEL_NAME = os.getenv("GROQ_MODEL_NAME", "openai/gpt-oss-120b")
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
