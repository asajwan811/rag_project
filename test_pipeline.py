"""
Quick smoke-test for the RAG pipeline (no Streamlit needed).

Usage:
    export GOOGLE_API_KEY="your-key-here"
    python test_pipeline.py path/to/your.pdf "Your question here"
"""

import sys
import os
from rag_pipeline import RAGPipeline


def main():
    api_key = os.environ.get("GOOGLE_API_KEY", "")
    if not api_key:
        print("❌ Set GOOGLE_API_KEY environment variable first.")
        sys.exit(1)

    if len(sys.argv) < 3:
        print("Usage: python test_pipeline.py <pdf_path> <question>")
        sys.exit(1)

    pdf_path = sys.argv[1]
    question = sys.argv[2]

    if not os.path.exists(pdf_path):
        print(f"❌ File not found: {pdf_path}")
        sys.exit(1)

    print(f"\n🔧 Initialising RAG pipeline…")
    rag = RAGPipeline(api_key=api_key)

    print(f"📄 Loading: {pdf_path}")
    pages, chunks = rag.load_pdfs([pdf_path])
    print(f"   → {pages} pages | {chunks} chunks | FAISS index ready\n")

    print(f"❓ Question: {question}")
    print("─" * 60)

    result = rag.query(question)

    print(f"🧠 Answer:\n{result['answer']}\n")
    print("📌 Sources:")
    for src in result["sources"]:
        print(f"   • {src}")

    # Follow-up to test memory
    print("\n─" * 60)
    followup = "Can you summarise what you just told me in one sentence?"
    print(f"❓ Follow-up: {followup}")
    result2 = rag.query(followup)
    print(f"🧠 Answer:\n{result2['answer']}")


if __name__ == "__main__":
    main()
