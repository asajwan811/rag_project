"""
Document Q&A — Streamlit UI
Run with: streamlit run app.py
"""

import os
import time
import tempfile
from pathlib import Path

import streamlit as st
from rag_pipeline import RAGPipeline


# ── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="DocMind — PDF Q&A",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
  /* ── Base ── */
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
  }
  .stApp {
    background: #0f1117;
    color: #e2e8f0;
  }

  /* ── Sidebar ── */
  section[data-testid="stSidebar"] {
    background: #161b27;
    border-right: 1px solid #2d3748;
  }
  section[data-testid="stSidebar"] .stMarkdown h1,
  section[data-testid="stSidebar"] .stMarkdown h2,
  section[data-testid="stSidebar"] .stMarkdown h3 {
    color: #a78bfa;
  }

  /* ── Chat messages ── */
  .user-msg {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px 12px 4px 12px;
    padding: 14px 18px;
    margin: 8px 0;
    margin-left: 15%;
    color: #e2e8f0;
    font-size: 15px;
    line-height: 1.6;
  }
  .assistant-msg {
    background: #131c2e;
    border: 1px solid #1e3a5f;
    border-left: 3px solid #6366f1;
    border-radius: 4px 12px 12px 12px;
    padding: 14px 18px;
    margin: 8px 0;
    margin-right: 10%;
    color: #e2e8f0;
    font-size: 15px;
    line-height: 1.7;
  }
  .source-badge {
    display: inline-block;
    background: #1e1b4b;
    border: 1px solid #4338ca;
    color: #a5b4fc;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    padding: 2px 8px;
    border-radius: 4px;
    margin: 3px 3px 0 0;
  }
  .sources-section {
    margin-top: 10px;
    padding-top: 8px;
    border-top: 1px solid #1e293b;
  }
  .sources-label {
    font-size: 11px;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 4px;
  }

  /* ── Status bar ── */
  .status-card {
    background: #0d1520;
    border: 1px solid #1e3a5f;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 8px 0;
  }
  .status-ready {
    border-left: 3px solid #10b981;
  }
  .status-empty {
    border-left: 3px solid #f59e0b;
  }

  /* ── Metric chips ── */
  .metric-row {
    display: flex;
    gap: 10px;
    margin: 10px 0;
  }
  .metric-chip {
    background: #1a2035;
    border: 1px solid #2d3748;
    border-radius: 8px;
    padding: 8px 14px;
    flex: 1;
    text-align: center;
  }
  .metric-value {
    font-size: 22px;
    font-weight: 600;
    color: #818cf8;
    font-family: 'JetBrains Mono', monospace;
  }
  .metric-label {
    font-size: 11px;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.07em;
  }

  /* ── Inputs ── */
  .stTextInput input, .stTextArea textarea {
    background: #1a2035 !important;
    border: 1px solid #334155 !important;
    color: #e2e8f0 !important;
    border-radius: 8px !important;
  }
  .stTextInput input:focus, .stTextArea textarea:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 2px rgba(99,102,241,0.2) !important;
  }

  /* ── Buttons ── */
  .stButton button {
    background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    transition: opacity 0.2s !important;
  }
  .stButton button:hover {
    opacity: 0.88 !important;
  }

  /* ── File uploader ── */
  .stFileUploader {
    background: #1a2035;
    border: 2px dashed #334155;
    border-radius: 10px;
    padding: 10px;
  }

  /* ── Spinner ── */
  .thinking-indicator {
    display: flex;
    align-items: center;
    gap: 8px;
    color: #818cf8;
    font-size: 14px;
    padding: 12px;
  }

  /* ── Divider ── */
  hr { border-color: #1e293b !important; }

  /* ── Welcome screen ── */
  .welcome-box {
    text-align: center;
    padding: 60px 20px;
    color: #475569;
  }
  .welcome-icon {
    font-size: 56px;
    margin-bottom: 16px;
  }
  .welcome-title {
    font-size: 22px;
    font-weight: 500;
    color: #94a3b8;
    margin-bottom: 8px;
  }
  .welcome-sub {
    font-size: 14px;
    color: #475569;
  }
</style>
""", unsafe_allow_html=True)


# ── Session state init ────────────────────────────────────────────────────────

def init_state():
    if "rag" not in st.session_state:
        st.session_state.rag = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "doc_stats" not in st.session_state:
        st.session_state.doc_stats = {"pages": 0, "chunks": 0, "files": []}

init_state()


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🧠 DocMind")
    st.markdown("*RAG-powered PDF intelligence*")
    st.markdown("---")

    # API Key
    st.markdown("### ⚙️ Configuration")
    api_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_...",
        help="Get your free key at console.groq.com",
    )

    if api_key:
        if st.session_state.rag is None:
            st.session_state.rag = RAGPipeline(api_key=api_key)
            st.success("API key set ✓")
    else:
        st.warning("Enter your Groq API key to start.")

    st.markdown("---")

    # Upload
    st.markdown("### 📄 Upload Documents")
    uploaded_files = st.file_uploader(
        "Drop PDFs here",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files and st.session_state.rag:
        if st.button("🔍 Process Documents", use_container_width=True):
            with st.spinner("Chunking & embedding..."):
                tmp_paths = []
                for f in uploaded_files:
                    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
                    tmp.write(f.read())
                    tmp.close()
                    tmp_paths.append(tmp.name)

                try:
                    pages, chunks = st.session_state.rag.load_pdfs(tmp_paths)
                    st.session_state.doc_stats = {
                        "pages": pages,
                        "chunks": chunks,
                        "files": [f.name for f in uploaded_files],
                    }
                    st.session_state.messages = []  # Fresh chat on new docs
                    st.success(f"Ready! {pages} pages → {chunks} chunks")
                except Exception as e:
                    st.error(f"Error: {e}")
                finally:
                    for p in tmp_paths:
                        os.unlink(p)

    # Stats
    stats = st.session_state.doc_stats
    if stats["files"]:
        st.markdown("---")
        st.markdown("### 📊 Index Stats")
        st.markdown(f"""
        <div class="metric-row">
          <div class="metric-chip">
            <div class="metric-value">{stats['pages']}</div>
            <div class="metric-label">Pages</div>
          </div>
          <div class="metric-chip">
            <div class="metric-value">{stats['chunks']}</div>
            <div class="metric-label">Chunks</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("**Loaded files:**")
        for fname in stats["files"]:
            st.markdown(f"- `{fname}`")

    # Controls
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            if st.session_state.rag:
                st.session_state.rag.reset_memory()
            st.rerun()
    with col2:
        if st.button("♻️ Reset All", use_container_width=True):
            if st.session_state.rag:
                st.session_state.rag.clear_all()
            st.session_state.doc_stats = {"pages": 0, "chunks": 0, "files": []}
            st.session_state.messages = []
            st.rerun()

    st.markdown("---")
    st.markdown("""
    <div style="font-size:11px; color:#475569;">
    Stack: LangChain · Groq LLaMA 3.3 · FAISS · Streamlit<br>
    Embeddings: gemini-embedding-001
    </div>
    """, unsafe_allow_html=True)


# ── Main area ─────────────────────────────────────────────────────────────────

st.markdown("## 💬 Document Q&A")

rag: RAGPipeline = st.session_state.rag

# Status banner
if not api_key:
    st.markdown("""
    <div class="status-card status-empty">
    🔑 Enter your Gemini API key in the sidebar to begin.
    </div>
    """, unsafe_allow_html=True)
elif rag and not rag.is_ready:
    st.markdown("""
    <div class="status-card status-empty">
    📂 Upload PDF documents in the sidebar and click <b>Process Documents</b>.
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown(f"""
    <div class="status-card status-ready">
    ✅ Index ready — {stats['chunks']} chunks across {len(stats['files'])} file(s). Ask anything below.
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# Chat history
if not st.session_state.messages:
    st.markdown("""
    <div class="welcome-box">
      <div class="welcome-icon">🔍</div>
      <div class="welcome-title">No conversation yet</div>
      <div class="welcome-sub">Upload a PDF and ask your first question.<br>
      Answers will cite the exact page numbers from your document.</div>
    </div>
    """, unsafe_allow_html=True)
else:
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f'<div class="user-msg">🙋 {msg["content"]}</div>', unsafe_allow_html=True)
        else:
            sources_html = ""
            if msg.get("sources"):
                badges = "".join(
                    f'<span class="source-badge">📄 {s}</span>'
                    for s in msg["sources"]
                )
                sources_html = f"""
                <div class="sources-section">
                  <div class="sources-label">Sources</div>
                  {badges}
                </div>
                """
            st.markdown(
                f'<div class="assistant-msg">🧠 {msg["content"]}{sources_html}</div>',
                unsafe_allow_html=True,
            )

# Input box
st.markdown(" ")
with st.container():
    question = st.chat_input(
        "Ask a question about your document…",
        disabled=(not (rag and rag.is_ready)),
    )

if question:
    # Show user message immediately
    st.session_state.messages.append({"role": "user", "content": question})

    with st.spinner("Retrieving & generating answer…"):
        result = rag.query(question)

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
    })

    st.rerun()
