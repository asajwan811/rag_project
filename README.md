# 🧠 DocMind — Document Q&A with RAG

A production-ready **Retrieval-Augmented Generation (RAG)** system that answers questions from PDF documents with cited page numbers. Built with LangChain, Gemini API, FAISS, and Streamlit.

---

## 🏗️ Architecture

```
PDF Upload
    │
    ▼
PyPDFLoader → pages with metadata
    │
    ▼
RecursiveCharacterTextSplitter
  chunk_size=1000, overlap=200
    │
    ▼
Gemini Embeddings (embedding-001)
    │
    ▼
FAISS Vector Store (MMR search)
    │
    ▼
ConversationalRetrievalChain
  + ConversationBufferWindowMemory (k=5)
  + Custom prompt (citations enforced)
    │
    ▼
Gemini 1.5 Flash → Answer with [Page X] citations
```

---

## 🚀 Quick Start

### 1. Clone / copy the project
```bash
cd rag_project
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Get a Gemini API key
Go to [aistudio.google.com](https://aistudio.google.com) → Create API key (free tier available).

### 4. Run the app
```bash
streamlit run app.py
```

### 5. Use it
1. Paste your Gemini API key in the sidebar
2. Upload one or more PDF files
3. Click **Process Documents**
4. Ask questions — answers cite page numbers automatically

---

## 📁 Project Structure

```
rag_project/
├── app.py              # Streamlit UI (sidebar + chat interface)
├── rag_pipeline.py     # Core RAG logic (chunking, embeddings, retrieval)
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

---

## ⚙️ Key Design Decisions

| Component | Choice | Why |
|---|---|---|
| Embeddings | `models/embedding-001` | Gemini's best semantic embedding model |
| LLM | `gemini-1.5-flash` | Fast, cheap, long context window |
| Retrieval | MMR (Maximal Marginal Relevance) | Reduces redundant chunks in context |
| Chunking | `RecursiveCharacterTextSplitter` | Respects sentence/paragraph boundaries |
| Memory | `ConversationBufferWindowMemory(k=5)` | Keeps last 5 turns, avoids context overflow |
| Prompt | Custom with strict citation rules | Reduces hallucination by grounding answers |

---

## 🧪 Hallucination Reduction Strategy

1. **Targeted retrieval** — MMR search fetches 5 diverse, relevant chunks (not just top-5 by cosine)
2. **Strict prompt** — LLM is instructed to only use provided context and to cite [Page X]
3. **Low temperature** — `temperature=0.1` keeps the model deterministic and factual
4. **Source attribution** — Every answer shows which file + page it came from
5. **"I don't know" fallback** — Prompt explicitly instructs the model to admit when context lacks the answer

---

## 🔧 Customisation

**Change chunk size** (in `rag_pipeline.py`):
```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,   # larger = more context per chunk
    chunk_overlap=300, # larger = fewer missed boundaries
)
```

**Retrieve more chunks** (in `_build_chain`):
```python
search_kwargs={"k": 8, "fetch_k": 16}  # retrieve 8 chunks, re-rank from 16
```

**Switch to Gemini 1.5 Pro** (in `__init__`):
```python
model="gemini-1.5-pro"  # slower but smarter for complex docs
```

---

## 📊 Resume Talking Points

- **RAG pipeline**: PDF → chunks → Gemini embeddings → FAISS index → MMR retrieval → LLM answer
- **Source attribution**: Custom prompt enforces `[Page X]` citations; metadata preserved through the full pipeline
- **Hallucination reduction**: Low temperature + strict context-grounding prompt + MMR diversity retrieval
- **Conversation memory**: `ConversationBufferWindowMemory` enables follow-up questions with 5-turn context
- **Production patterns**: Modular `RAGPipeline` class, clean separation of ingestion / retrieval / UI layers
