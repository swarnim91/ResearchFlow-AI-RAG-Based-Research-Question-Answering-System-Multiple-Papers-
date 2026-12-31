import sys
# Patch sqlite3 for Streamlit Cloud compatibility with ChromaDB
try:
    __import__('pysqlite3')
    sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
except ImportError:
    pass

import sqlite3
import chromadb

st.write("### Environment Diagnostics")

st.write("ChromaDB version:", chromadb.__version__)

st.write("SQLite version:", sqlite3.sqlite_version)

st.write("SQLite module:", sqlite3.__file__)

st.write("Vector DB path:", os.path.abspath(VECTOR_DB_DIR))

db_file = os.path.join(VECTOR_DB_DIR, "chroma.sqlite3")

st.write("Database exists:", os.path.exists(db_file))

if os.path.exists(db_file):
    st.write("Database size:", os.path.getsize(db_file))
import streamlit as st
import os
import shutil
from main import create_vector_store, load_vector_store, create_synthesis_chain, ask_question, load_paper_with_metadata
from config import PAPERS_DIR, VECTOR_DB_DIR, METADATA_DIR

st.title("🔬 ResearchFlow AI")
st.write("Upload research papers and ask questions across them.")

# Ensure papers directory exists
os.makedirs(PAPERS_DIR, exist_ok=True)

# =============================
# Upload Paper
# =============================

st.header("Upload Research Paper")

uploaded_files = st.file_uploader(
    "Upload Research Papers",
    type="pdf",
    accept_multiple_files=True
)

if uploaded_files:

    st.markdown("### 📚 Uploaded Papers")

    file_paths = []

    for uploaded_file in uploaded_files:

        file_path = os.path.join(PAPERS_DIR, uploaded_file.name)

        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        file_paths.append(file_path)

        st.write(uploaded_file.name)

    if st.button("Process Papers"):

        with st.spinner("Processing papers..."):

            # Initialize vectorstore state
            vectorstore = None

            # Clean up old vector DB and metadata to ensure only new papers are indexed
            for d in [VECTOR_DB_DIR, METADATA_DIR]:
                if os.path.exists(d):
                    shutil.rmtree(d, ignore_errors=True)
                os.makedirs(d, exist_ok=True)
                
            # Clean up old papers from previous sessions
            current_files = {f.name for f in uploaded_files}
            if os.path.exists(PAPERS_DIR):
                for f_name in os.listdir(PAPERS_DIR):
                    if f_name not in current_files:
                        try:
                            os.remove(os.path.join(PAPERS_DIR, f_name))
                        except Exception:
                            pass

            for file_path in file_paths:
                docs = load_paper_with_metadata(file_path, "uploaded")
                
                if vectorstore is None:
                    vectorstore = create_vector_store(docs)
                else:
                    from langchain.text_splitter import RecursiveCharacterTextSplitter
                    import uuid
                    
                    text_splitter = RecursiveCharacterTextSplitter(
                        chunk_size=500,
                        chunk_overlap=100
                    )
                    chunks = text_splitter.split_documents(docs)
                    ids = [str(uuid.uuid4()) for _ in range(len(chunks))]
                    vectorstore.add_documents(chunks, ids=ids)
                    vectorstore.persist()
            
            st.cache_resource.clear()
            st.success("All papers indexed successfully!")

# =============================
# Ask Question
# =============================

st.header("Ask Research Question")

question = st.text_input("Enter your research question")

if st.button("Ask"):

    if not question:
        st.warning("Please enter a question")
    else:

        vectorstore = load_vector_store()

        if vectorstore is None:
            st.error("No papers indexed yet. Upload and process a paper first.")
        else:

            @st.cache_resource
            def get_chain():
                vectorstore = load_vector_store()
                return create_synthesis_chain(vectorstore)

            qa_chain = get_chain()

            with st.spinner("Analyzing papers..."):

                result = ask_question(qa_chain, question)

            st.subheader("Answer")

            st.write(result["answer"])

            if result["cited_papers"]:

                st.subheader("Referenced Papers")

                for filename, metadata in result["cited_papers"].items():

                    st.markdown(f"**{metadata.get('title', filename)}**")
                    st.write(f"Authors: {metadata.get('authors','Unknown')}")
                    st.write(f"Year: {metadata.get('year','Unknown')}")
                    st.write("---")
