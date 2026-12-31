from functools import lru_cache
import json
import os
import chromadb
from langchain.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL_NAME,
    METADATA_DIR,
    MODEL_NAME,
    NUM_RETRIEVED_DOCS,
    PAPERS_DIR,
    TEMPERATURE,
    VECTOR_DB_DIR,
    get_groq_api_key,
)
from metadata_extractor import extract_metadata, save_metadata


@lru_cache(maxsize=1)
def get_embeddings():
    """Load and cache the HuggingFace sentence-transformer embeddings model."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)


def clear_chroma_cache():
    """Clear ChromaDB's internal client registry to avoid stale SQLite handles."""
    try:
        chromadb.api.client.SharedSystemClient.clear_system_cache()
    except Exception:
        pass


def load_paper_with_metadata(file_path, category, metadata_dir=METADATA_DIR):
    """Load paper and extract metadata."""
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    metadata = extract_metadata(file_path)
    metadata["category"] = category
    save_metadata(metadata["filename"], metadata, metadata_dir=metadata_dir)

    for doc in documents:
        doc.metadata.update(metadata)

    return documents


def load_all_papers(base_dir):
    """Load all papers from all categories."""
    all_documents = []
    if not os.path.exists(base_dir):
        return all_documents

    for category in os.listdir(base_dir):
        cat_path = os.path.join(base_dir, category)
        if not os.path.isdir(cat_path):
            continue

        print(f"Loading {category} papers...")
        for filename in os.listdir(cat_path):
            if filename.lower().endswith(".pdf"):
                file_path = os.path.join(cat_path, filename)
                try:
                    docs = load_paper_with_metadata(file_path, category)
                    all_documents.extend(docs)
                    print(f"  ✓ Loaded {filename}")
                except Exception as e:
                    print(f"  ✗ Error loading {filename}: {e}")

    return all_documents


def create_vector_store(documents, persist_directory=VECTOR_DB_DIR, embeddings=None):
    """Split documents into chunks and create a Chroma vector store."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = text_splitter.split_documents(documents)
    chunks = [c for c in chunks if c.page_content and c.page_content.strip()]

    if not chunks:
        raise ValueError(
            "No extractable text found in the provided PDF(s). "
            "Scanned or image-only PDFs are not supported without OCR."
        )

    if embeddings is None:
        embeddings = get_embeddings()

    clear_chroma_cache()

    if persist_directory:
        os.makedirs(persist_directory, exist_ok=True)
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=persist_directory,
        )
    else:
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
        )

    return vectorstore


def load_vector_store(persist_directory=VECTOR_DB_DIR, embeddings=None):
    """Load an existing Chroma vector store from disk."""
    if os.path.exists(persist_directory) and os.listdir(persist_directory):
        if embeddings is None:
            embeddings = get_embeddings()
        return Chroma(
            persist_directory=persist_directory,
            embedding_function=embeddings,
        )
    return None


def load_metadata(filename, metadata_dir=METADATA_DIR):
    """Load metadata for a paper."""
    json_path = os.path.join(metadata_dir, f"{os.path.splitext(filename)[0]}.json")
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def get_available_groq_models(api_key):
    """Fetch active chat-capable model IDs from the Groq API."""
    if not api_key:
        return [MODEL_NAME]
    try:
        from groq import Groq

        client = Groq(api_key=api_key)
        response = client.models.list()
        excluded_keywords = ("whisper", "tts", "guard", "orpheus", "playai")
        models = [
            m.id
            for m in response.data
            if getattr(m, "active", True)
            and not any(kw in m.id.lower() for kw in excluded_keywords)
        ]
        if MODEL_NAME in models:
            models.remove(MODEL_NAME)
            models.insert(0, MODEL_NAME)
        return models or [MODEL_NAME]
    except Exception:
        return [MODEL_NAME]


def create_synthesis_chain(vectorstore, api_key=None, model_name=None):
    """Create the RetrievalQA synthesis chain backed by Groq."""
    resolved_key = api_key or get_groq_api_key()
    if not resolved_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Set it in your environment, .env file, "
            "or Streamlit Secrets."
        )

    llm = ChatGroq(
        groq_api_key=resolved_key,
        model_name=model_name or MODEL_NAME,
        temperature=TEMPERATURE,
    )

    template = """You are a strict research assistant.

Use ONLY the provided context to answer.
If the answer is not present, say: "Not found in provided papers."

First, provide a brief "Summary:" paragraph that summarizes the explicit answer to the question based on the context.
Then, under a new section "Details:", provide the detailed explanation.

Context:
{context}

Question:
{question}

Answer:"""

    prompt = PromptTemplate(
        template=template,
        input_variables=["context", "question"],
    )

    base_retriever = vectorstore.as_retriever(
        search_kwargs={"k": NUM_RETRIEVED_DOCS}
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=base_retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},
    )
    return qa_chain


def ask_question(qa_chain, question, metadata_dir=METADATA_DIR):
    """Ask question and get synthesized answer."""
    try:
        result = qa_chain.invoke({"query": question})
        answer = result["result"]
        sources = result.get("source_documents", [])

        cited_papers = {}
        for source in sources:
            filename = source.metadata.get("filename", "Unknown")
            if filename not in cited_papers:
                metadata = load_metadata(filename, metadata_dir=metadata_dir)
                if not metadata:
                    metadata = {
                        "title": source.metadata.get("title", filename),
                        "authors": source.metadata.get("authors", "Unknown"),
                        "year": source.metadata.get("year", "Unknown"),
                        "category": source.metadata.get("category", "Unknown"),
                        "filename": filename,
                    }
                cited_papers[filename] = metadata

        return {
            "answer": answer,
            "sources": sources,
            "cited_papers": cited_papers,
        }
    except Exception as e:
        return {
            "answer": f"Error: {str(e)}",
            "sources": [],
            "cited_papers": {},
        }

def main():
    """Main function."""
    print("=" * 60)
    print("🔬 Academic Research Companion")
    print("=" * 60)
    
    vectorstore = load_vector_store()
    
    if vectorstore is None:
        print("\nCreating database from papers...")
        documents = load_all_papers(PAPERS_DIR)
        if not documents:
            print("No papers found! Add PDFs to 'papers' folder.")
            return
        vectorstore = create_vector_store(documents)
    
    qa_chain = create_synthesis_chain(vectorstore)
    
    print("\n" + "=" * 60)
    print("System ready! Ask research questions")
    print("Type 'quit' to exit")
    print("=" * 60)
    
    while True:
        question = input("\n🔬 Research question: ").strip()
        if question.lower() in ['quit', 'exit', 'q']:
            break
        
        print("\nAnalyzing papers...")
        result = ask_question(qa_chain, question)
        
        print("\n" + "=" * 60)
        print("📊 Synthesized Answer:")
        print("=" * 60)
        print(result["answer"])
        
        if result["cited_papers"]:
            print("\n" + "=" * 60)
            print("📚 Papers Referenced:")
            print("=" * 60)
            for filename, metadata in result["cited_papers"].items():
                print(f"\n• {metadata.get('title', filename)}")
                print(f"  Authors: {metadata.get('authors', 'Unknown')}")
                print(f"  Year: {metadata.get('year', 'Unknown')}")
                print(f"  Category: {metadata.get('category', 'Unknown')}")
        
        print("\n" + "=" * 60)

if __name__ == "__main__":
    main()
