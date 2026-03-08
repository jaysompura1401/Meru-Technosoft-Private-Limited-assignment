"""
Hellobooks – Streamlit Web UI
Run with: streamlit run app.py
"""

import sys
import os
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from src.rag_engine import load_documents, build_vector_store, ask, load_vector_store, retrieve, generate_answer

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Hellobooks – AI Accounting Assistant",
    page_icon="📚",
    layout="centered"
)

KNOWLEDGE_BASE_DIR = "knowledge_base"
VECTOR_STORE_DIR = "vector_store"

# ─── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")

    api_key = st.text_input(
        "Anthropic API Key",
        type="password",
        placeholder="sk-ant-...",
        help="Get yours at console.anthropic.com"
    )
    if api_key:
        os.environ["ANTHROPIC_API_KEY"] = api_key

    st.divider()
    st.subheader("🗄️ Vector Store")

    if st.button("🔨 Build / Rebuild Vector Store", use_container_width=True):
        with st.spinner("Loading documents and generating embeddings..."):
            try:
                docs = load_documents(KNOWLEDGE_BASE_DIR)
                build_vector_store(docs, store_path=VECTOR_STORE_DIR)
                st.success(f"✅ Built {len(docs)} chunks!")
                st.session_state["store_ready"] = True
            except Exception as e:
                st.error(f"Error: {e}")

    store_exists = os.path.exists(os.path.join(VECTOR_STORE_DIR, "index.faiss"))
    if store_exists:
        st.success("✅ Vector store ready")
        st.session_state["store_ready"] = True
    else:
        st.warning("⚠️ Vector store not built yet")

    st.divider()
    top_k = st.slider("Top-K documents to retrieve", 1, 6, 3)

    st.divider()
    st.subheader("📋 Sample Questions")
    sample_questions = [
        "What is double-entry bookkeeping?",
        "How do I read a balance sheet?",
        "What is free cash flow?",
        "What are common invoice payment terms?",
        "How is gross profit margin calculated?",
        "What's the difference between AR and AP?",
        "What is VAT and how is it calculated?",
    ]
    for q in sample_questions:
        if st.button(q, key=q, use_container_width=True):
            st.session_state["selected_question"] = q

# ─── Main Content ────────────────────────────────────────────────────────────
st.title("📚 Hellobooks")
st.markdown("### AI-Powered Accounting Assistant")
st.markdown(
    "Ask any question about **bookkeeping, invoices, P&L, balance sheets, cash flow**, taxes, and more."
)
st.divider()

# Pre-fill from sample question
default_val = st.session_state.pop("selected_question", "")

query = st.text_area(
    "Your question:",
    value=default_val,
    placeholder="e.g. What is the difference between accounts payable and receivable?",
    height=100
)

col1, col2 = st.columns([1, 4])
with col1:
    ask_btn = st.button("🔍 Ask", type="primary", use_container_width=True)
with col2:
    if not api_key:
        st.warning("Enter your Anthropic API key in the sidebar.")

# ─── Answer ──────────────────────────────────────────────────────────────────
if ask_btn and query.strip():
    if not api_key and not os.environ.get("ANTHROPIC_API_KEY"):
        st.error("Please enter your Anthropic API key in the sidebar.")
    elif not store_exists:
        st.error("Please build the vector store first using the sidebar button.")
    else:
        with st.spinner("🤔 Retrieving relevant documents and generating answer..."):
            try:
                index, documents, model = load_vector_store(VECTOR_STORE_DIR)
                retrieved_docs = retrieve(query, index, documents, model, top_k=top_k)
                answer = generate_answer(query, retrieved_docs)

                st.success("✅ Answer generated")

                st.markdown("### 💡 Answer")
                st.markdown(answer)

                st.divider()
                st.markdown("### 📎 Sources Retrieved")
                for i, doc in enumerate(retrieved_docs, 1):
                    with st.expander(f"Source {i}: {doc['topic']} (relevance: {doc['score']:.2f})"):
                        st.markdown(f"**File:** `{doc['source']}`")
                        st.markdown(f"**Chunk ID:** `{doc['id']}`")
                        st.text(doc["content"][:500] + ("..." if len(doc["content"]) > 500 else ""))

            except Exception as e:
                st.error(f"Error: {e}")

# ─── Chat History ─────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<small style='color:gray'>Hellobooks uses RAG (Retrieval-Augmented Generation). "
    "Answers are based only on the provided accounting knowledge base.</small>",
    unsafe_allow_html=True
)
