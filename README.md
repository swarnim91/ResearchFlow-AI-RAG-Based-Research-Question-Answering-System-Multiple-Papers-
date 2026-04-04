# 🔬 ResearchFlow AI

An intelligent **Retrieval-Augmented Generation (RAG)** system that allows users to upload research papers (PDFs) and ask natural language questions to get accurate, context-grounded answers.

---

## 🚀 Overview

**ResearchFlow AI** is designed to simplify research by enabling users to:

* 📄 Upload multiple research papers
* 🔍 Perform semantic search across documents
* 🤖 Ask questions in natural language
* 📊 Get precise, context-based answers with citations

The system ensures that answers are **strictly derived from the uploaded documents**, reducing hallucinations and improving reliability.

---

## 🧠 How It Works

1. **Document Ingestion**

   * PDFs are loaded and parsed
   * Metadata (title, authors, year) is extracted
   * Text is split into optimized chunks

2. **Embedding & Storage**

   * Each chunk is converted into vector embeddings
   * Stored in a **Chroma vector database**

3. **Query Processing**

   * User query is enhanced for better retrieval
   * Relevant chunks are retrieved using semantic similarity

4. **Context Compression**

   * Irrelevant information is filtered out
   * Only high-quality context is passed to the model

5. **Answer Generation**

   * LLM generates answers strictly based on retrieved context
   * Provides referenced papers for transparency

---

## 🏗️ Tech Stack

* **Frontend:** Streamlit
* **LLM:** Groq (LLaMA 3.3 70B)
* **Embeddings:** Sentence Transformers (MiniLM / MPNet)
* **Vector DB:** Chroma
* **PDF Processing:** PyPDF
* **Framework:** LangChain

---

## 📂 Project Structure

```
ResearchFlow AI/
│── papers/               # Uploaded PDFs
│── vector_db/            # Vector database
│── metadata/             # Extracted metadata
│── main.py               # Core RAG pipeline
│── streamlit_app.py      # UI interface
│── metadata_extractor.py # Metadata extraction logic
│── config.py             # Configuration
│── requirements.txt      # Dependencies
```

---

## ⚙️ Installation

### 1. Clone Repository

```bash
git clone https://github.com/your-username/researchflow-ai.git
cd researchflow-ai
```

### 2. Create Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Setup Environment Variables

Create `.env` file:

```
GROQ_API_KEY=your_api_key_here
```

---

## ▶️ Running the App

```bash
streamlit run streamlit_app.py
```

---

## 🧪 Usage

1. Upload one or more PDF research papers
2. Click **"Process Papers"** to index them
3. Ask any research question
4. View:

   * 📊 Answer
   * 📚 Referenced papers with metadata

---

## 🔧 Configuration

Edit `config.py`:

```python
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
NUM_RETRIEVED_DOCS = 4
TEMPERATURE = 0
MODEL_NAME = "llama-3.3-70b-versatile"
```

---

## ✨ Features

* ✅ Multi-document question answering
* ✅ Semantic search with vector embeddings
* ✅ Context-aware answer generation
* ✅ Metadata extraction (title, authors, year)
* ✅ Streamlit interactive UI
* ✅ Scalable architecture

---

## ⚠️ Known Limitations

* Performance depends on embedding quality
* Large PDFs may increase processing time
* Requires internet for LLM and embeddings

---

## 🚀 Future Improvements

* 🔥 Hybrid search (BM25 + vector search)
* 🔥 Reranking using cross-encoders
* 🔥 Multi-query retrieval
* 🔥 Chat history & memory
* 🔥 Domain-specific filtering

---

## 🤝 Contributing

Contributions are welcome!

1. Fork the repository
2. Create a new branch
3. Make changes
4. Submit a pull request

---

## 📜 License

This project is licensed under the MIT License.

---

## 👨‍💻 Author

**Swarnim Sugandh**

---

## ⭐ Support

If you like this project, give it a ⭐ on GitHub!
