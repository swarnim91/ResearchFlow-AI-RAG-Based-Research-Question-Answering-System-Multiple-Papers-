import sys

# Patch sqlite3 for Streamlit Cloud compatibility with ChromaDB
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import os
import shutil
import tempfile
import uuid
import streamlit as st

from config import MODEL_NAME, get_groq_api_key
from main import (
    ask_question,
    clear_chroma_cache,
    create_synthesis_chain,
    create_vector_store,
    get_available_groq_models,
    get_embeddings,
    load_paper_with_metadata,
)

st.set_page_config(page_title="ResearchFlow AI", page_icon="🔬", layout="centered")

st.title("🔬 ResearchFlow AI")
st.write("Upload research papers and ask questions across them.")


@st.cache_resource
def load_cached_embeddings():
    """Load and cache the sentence-transformer embeddings once across sessions."""
    return get_embeddings()


def get_session_workspace():
    """Return an isolated per-session directory for uploaded papers and metadata."""
    if "session_dir" not in st.session_state:
        st.session_state.session_dir = tempfile.mkdtemp(prefix="researchflow_")
    return st.session_state.session_dir


session_dir = get_session_workspace()
papers_dir = os.path.join(session_dir, "papers")
metadata_dir = os.path.join(session_dir, "metadata")
os.makedirs(papers_dir, exist_ok=True)
os.makedirs(metadata_dir, exist_ok=True)

@st.cache_data(ttl=300)
def fetch_groq_models(key: str):
    """Cache available Groq chat models for 5 minutes."""
    return get_available_groq_models(key)


# Sidebar configuration (API key fallback for Streamlit Cloud / local runs)
configured_key = get_groq_api_key()
with st.sidebar:
    st.header("Configuration")
    if configured_key:
        st.success("Groq API key loaded.")
        api_key = configured_key
    else:
        api_key = st.text_input(
            "Groq API Key",
            type="password",
            help="Set GROQ_API_KEY in Streamlit Secrets or .env, or paste it here.",
        ).strip()
        if not api_key:
            st.warning("Enter your Groq API key to ask questions.")

    available_models = fetch_groq_models(api_key) if api_key else [MODEL_NAME]
    selected_model = st.selectbox(
        "Groq Model",
        options=available_models,
        index=0,
        help="Active models available for your Groq API key.",
    )

# =============================
# Upload Paper
# =============================
st.header("Upload Research Paper")

uploaded_files = st.file_uploader(
    "Upload Research Papers",
    type="pdf",
    accept_multiple_files=True,
)

if uploaded_files:
    st.markdown("### 📚 Selected Papers")
    for uploaded_file in uploaded_files:
        st.write(f"• {uploaded_file.name}")

    if st.button("Process Papers"):
        with st.spinner("Processing papers..."):
            # Clean old papers and metadata in this session
            for d in (papers_dir, metadata_dir):
                shutil.rmtree(d, ignore_errors=True)
                os.makedirs(d, exist_ok=True)

            # Release any previous Chroma handles in this session
            old_db_dir = st.session_state.get("vector_db_dir")
            st.session_state.pop("vectorstore", None)
            clear_chroma_cache()
            if old_db_dir and os.path.exists(old_db_dir):
                shutil.rmtree(old_db_dir, ignore_errors=True)

            all_docs = []
            failed_files = []

            for uploaded_file in uploaded_files:
                safe_name = os.path.basename(uploaded_file.name)
                file_path = os.path.join(papers_dir, safe_name)
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                try:
                    docs = load_paper_with_metadata(
                        file_path, "uploaded", metadata_dir=metadata_dir
                    )
                    all_docs.extend(docs)
                except Exception as e:
                    failed_files.append((safe_name, str(e)))

            for name, err in failed_files:
                st.warning(f"Could not process `{name}`: {err}")

            if not all_docs:
                st.error("No readable PDF content was found to index.")
            else:
                try:
                    new_db_dir = os.path.join(
                        session_dir, f"vector_db_{uuid.uuid4().hex[:8]}"
                    )
                    embeddings = load_cached_embeddings()
                    vectorstore = create_vector_store(
                        all_docs,
                        persist_directory=new_db_dir,
                        embeddings=embeddings,
                    )
                    st.session_state.vectorstore = vectorstore
                    st.session_state.vector_db_dir = new_db_dir
                    st.session_state.indexed_files = [
                        f.name for f in uploaded_files if f.name not in dict(failed_files)
                    ]
                    st.success("All papers indexed successfully!")
                except Exception as e:
                    st.error(f"Failed to build vector index: {e}")

if st.session_state.get("indexed_files"):
    st.caption(
        f"Indexed in this session: {', '.join(st.session_state.indexed_files)}"
    )

# =============================
# Ask Question
# =============================
st.header("Ask Research Question")

question = st.text_input("Enter your research question")

if st.button("Ask"):
    if not question.strip():
        st.warning("Please enter a question.")
    elif not api_key:
        st.error(
            "GROQ_API_KEY is missing. Add it to Streamlit Secrets (or .env) "
            "or enter it in the sidebar."
        )
    elif "vectorstore" not in st.session_state or st.session_state.vectorstore is None:
        st.error("No papers indexed yet. Upload and process a paper first.")
    else:
        with st.spinner("Analyzing papers..."):
            try:
                qa_chain = create_synthesis_chain(
                    st.session_state.vectorstore,
                    api_key=api_key,
                    model_name=selected_model,
                )
                result = ask_question(
                    qa_chain, question.strip(), metadata_dir=metadata_dir
                )
            except Exception as e:
                result = {"answer": f"Error: {e}", "cited_papers": {}}

        st.subheader("Answer")
        st.write(result["answer"])

        if result.get("cited_papers"):
            st.subheader("Referenced Papers")
            for filename, metadata in result["cited_papers"].items():
                st.markdown(f"**{metadata.get('title', filename)}**")
                st.write(f"Authors: {metadata.get('authors', 'Unknown')}")
                st.write(f"Year: {metadata.get('year', 'Unknown')}")
                st.write("---")

