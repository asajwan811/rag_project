"""
RAG Pipeline — Document Q&A with LangChain + Gemini + FAISS
Compatible with: langchain>=1.3, langchain-classic, langchain-google-genai>=4
"""

import os
from typing import List, Tuple, Optional
from pathlib import Path

from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferWindowMemory
from langchain_core.prompts import PromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

def _safe_page_num(raw) -> int:
    try:
        if hasattr(raw, "get_object"):
            raw = raw.get_object()
        return int(raw)
    except Exception:
        return 0
# ── Prompt with enforced source attribution ──────────────────────────────────

SYSTEM_PROMPT = PromptTemplate(
    input_variables=["context", "chat_history", "question"],
    template="""You are a precise document assistant. Answer questions ONLY using the provided context.

RULES:
- Always cite page numbers like [Page X] after each fact you mention.
- If the answer isn't in the context, say "I don't find this in the uploaded document."
- Be concise but complete. Use bullet points for multi-part answers.
- Never hallucinate or add external knowledge beyond the document.

CONTEXT (with page numbers):
{context}

CHAT HISTORY:
{chat_history}

QUESTION: {question}

ANSWER (with page citations):""",
)


class RAGPipeline:
    """
    Production-ready RAG pipeline:
      1. PDF loading & chunking (RecursiveCharacterTextSplitter)
      2. Gemini embedding generation (embedding-001)
      3. FAISS vector store with MMR similarity search
      4. ConversationalRetrievalChain with sliding window memory (k=5)
      5. Source attribution — cited page numbers in every answer
    """

    def __init__(self, api_key: str):
        os.environ["GOOGLE_API_KEY"] = api_key

        self.embeddings = FastEmbedEmbeddings(
            model="BAAI/bge-small-en-v1.5"
        )
        self.llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0.1,          # Low temp → fewer hallucinations
            api_key="",
        )

        self.vector_store: Optional[FAISS] = None
        self.chain: Optional[ConversationalRetrievalChain] = None
        self.memory = ConversationBufferWindowMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer",
            k=5,                      # Keep last 5 turns
        )
        self.loaded_files: List[str] = []
        self.total_chunks: int = 0

    # ── Document ingestion ──────────────────────────────────────────────────

    def load_pdfs(self, pdf_paths: List[str]) -> Tuple[int, int]:
        """Load PDFs, chunk them, build/extend the FAISS index."""
        import pypdf
        all_docs: List[Document] = []

        for path in pdf_paths:
            fname = Path(path).name
            reader = pypdf.PdfReader(path)
            for i, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                # Build metadata with guaranteed plain Python types
                doc = Document(
                    page_content=text,
                    metadata={"page": i, "source_file": fname}
                )
                all_docs.extend([doc])

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ".", "!", "?", " ", ""],
        )
        chunks = splitter.split_documents(all_docs)
        self.total_chunks = len(chunks)

        # Enrich each chunk with a human-readable citation string
        # Enrich each chunk with a human-readable citation string
        for chunk in chunks:
            # Sanitise ALL metadata values — pypdf can leave IndirectObjects anywhere
            clean_meta = {}
            for k, v in chunk.metadata.items():
                clean_meta[k] = _safe_page_num(v) if hasattr(v, "get_object") else v
            chunk.metadata = clean_meta

            raw_page = chunk.metadata.get("page", 0)
            page_num = _safe_page_num(raw_page) + 1
            file_name = chunk.metadata.get("source_file", "Document")
            chunk.metadata["citation"] = f"{file_name} — Page {page_num}"
            chunk.metadata["page_number"] = page_num

        # Build or extend the FAISS index
        if self.vector_store is None:
            self.vector_store = FAISS.from_documents(chunks, self.embeddings)
        else:
            self.vector_store.add_documents(chunks)

        self._build_chain()
        self.loaded_files = [Path(p).name for p in pdf_paths]
        return len(all_docs), len(chunks)

    # ── Chain construction ──────────────────────────────────────────────────

    def _build_chain(self):
        retriever = self.vector_store.as_retriever(
            search_type="mmr",             # Max Marginal Relevance → diverse chunks
            search_kwargs={"k": 5, "fetch_k": 10},
        )

        self.chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=retriever,
            memory=self.memory,
            combine_docs_chain_kwargs={"prompt": SYSTEM_PROMPT},
            return_source_documents=True,
            output_key="answer",
            verbose=False,
        )

    # ── Query ───────────────────────────────────────────────────────────────

    def query(self, question: str) -> dict:
        """
        Returns a dict with:
          answer      — LLM response string with inline [Page X] citations
          sources     — deduplicated list of "filename — Page N" strings
          source_docs — raw LangChain Document objects
        """
        if not self.chain:
            return {
                "answer": "⚠️ No documents loaded yet. Please upload a PDF first.",
                "sources": [],
                "source_docs": [],
            }

        result = self.chain.invoke({"question": question})

        # Deduplicate sources while preserving order
        sources = []
        seen = set()
        for doc in result.get("source_documents", []):
            citation = doc.metadata.get("citation", "Unknown source")
            if citation not in seen:
                sources.append(citation)
                seen.add(citation)

        return {
            "answer": result["answer"],
            "sources": sources,
            "source_docs": result.get("source_documents", []),
        }

    # ── Utilities ───────────────────────────────────────────────────────────

    def reset_memory(self):
        """Clear conversation history without dropping the vector index."""
        self.memory.clear()

    def clear_all(self):
        """Full reset — index, memory, chain, file list."""
        self.vector_store = None
        self.chain = None
        self.memory.clear()
        self.loaded_files = []
        self.total_chunks = 0

    @property
    def is_ready(self) -> bool:
        return self.vector_store is not None and self.chain is not None
