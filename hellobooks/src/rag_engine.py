"""
RAG Engine for Hellobooks Accounting Assistant
Uses sentence-transformers for embeddings, FAISS for vector storage,
and Claude (Anthropic) as the LLM.
"""

import os
import json
import pickle
from pathlib import Path
from typing import List, Tuple

import numpy as np


def load_documents(knowledge_base_dir: str) -> List[dict]:
    """Load all markdown documents from the knowledge base directory."""
    docs = []
    kb_path = Path(knowledge_base_dir)

    for md_file in sorted(kb_path.glob("*.md")):
        with open(md_file, "r", encoding="utf-8") as f:
            content = f.read()

        # Split into chunks of ~500 tokens (roughly 400 words)
        chunks = chunk_text(content, chunk_size=400, overlap=50)

        for i, chunk in enumerate(chunks):
            docs.append({
                "id": f"{md_file.stem}_{i}",
                "source": md_file.name,
                "topic": md_file.stem.replace("_", " ").title(),
                "content": chunk
            })

    print(f"✅ Loaded {len(docs)} chunks from {len(list(kb_path.glob('*.md')))} documents.")
    return docs


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 50) -> List[str]:
    """Split text into overlapping word chunks."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def build_vector_store(documents: List[dict], store_path: str = "vector_store"):
    """
    Generate embeddings using sentence-transformers and save with FAISS.
    """
    try:
        from sentence_transformers import SentenceTransformer
        import faiss
    except ImportError:
        raise ImportError(
            "Please install required packages:\n"
            "  pip install sentence-transformers faiss-cpu"
        )

    print("🔄 Loading embedding model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    texts = [doc["content"] for doc in documents]
    print(f"🔄 Generating embeddings for {len(texts)} chunks...")
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    embeddings = embeddings.astype("float32")

    # Normalize for cosine similarity
    faiss.normalize_L2(embeddings)

    # Build FAISS index
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)  # Inner product = cosine similarity after normalization
    index.add(embeddings)

    # Save everything
    os.makedirs(store_path, exist_ok=True)
    faiss.write_index(index, os.path.join(store_path, "index.faiss"))
    with open(os.path.join(store_path, "documents.pkl"), "wb") as f:
        pickle.dump(documents, f)
    with open(os.path.join(store_path, "model_name.txt"), "w") as f:
        f.write("all-MiniLM-L6-v2")

    print(f"✅ Vector store built and saved to '{store_path}/'")
    return index, documents, model


def load_vector_store(store_path: str = "vector_store"):
    """Load an existing FAISS vector store."""
    try:
        import faiss
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise ImportError(
            "Please install required packages:\n"
            "  pip install sentence-transformers faiss-cpu"
        )

    index_path = os.path.join(store_path, "index.faiss")
    docs_path = os.path.join(store_path, "documents.pkl")

    if not os.path.exists(index_path):
        raise FileNotFoundError(
            f"No vector store found at '{store_path}/'. "
            "Run build_vector_store() first."
        )

    index = faiss.read_index(index_path)
    with open(docs_path, "rb") as f:
        documents = pickle.load(f)

    with open(os.path.join(store_path, "model_name.txt")) as f:
        model_name = f.read().strip()

    model = SentenceTransformer(model_name)
    print(f"✅ Loaded vector store: {index.ntotal} vectors, model='{model_name}'")
    return index, documents, model


def retrieve(query: str, index, documents: List[dict], model, top_k: int = 3) -> List[dict]:
    """Retrieve the most relevant document chunks for a query."""
    try:
        import faiss
    except ImportError:
        raise ImportError("Please install faiss-cpu")

    query_embedding = model.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(query_embedding)

    distances, indices = index.search(query_embedding, top_k)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx != -1:
            doc = documents[idx].copy()
            doc["score"] = float(dist)
            results.append(doc)

    return results


def generate_answer(query: str, retrieved_docs: List[dict]) -> str:
    """Use Claude API to generate an answer based on retrieved context."""
    try:
        import anthropic
    except ImportError:
        raise ImportError("Please install anthropic: pip install anthropic")

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError(
            "ANTHROPIC_API_KEY environment variable not set.\n"
            "Set it with: export ANTHROPIC_API_KEY='your-key-here'"
        )

    # Build context from retrieved documents
    context_parts = []
    for i, doc in enumerate(retrieved_docs, 1):
        context_parts.append(
            f"[Source {i}: {doc['topic']} ({doc['source']}), relevance={doc['score']:.2f}]\n{doc['content']}"
        )
    context = "\n\n---\n\n".join(context_parts)

    system_prompt = """You are Hellobooks, an expert AI accounting assistant. 
You help small business owners and bookkeepers understand accounting concepts clearly.

Answer questions based ONLY on the provided context. If the context doesn't contain 
enough information to answer confidently, say so and suggest what kind of professional 
they should consult.

Keep answers clear, concise, and practical. Use bullet points or numbered lists 
when helpful. Always cite which topic your answer is based on."""

    user_message = f"""Context from the accounting knowledge base:

{context}

---

User question: {query}

Please provide a helpful, accurate answer based on the context above."""

    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1000,
        system=system_prompt,
        messages=[{"role": "user", "content": user_message}]
    )

    return response.content[0].text


def ask(query: str, store_path: str = "vector_store", top_k: int = 3) -> Tuple[str, List[dict]]:
    """
    Full RAG pipeline: retrieve + generate.
    Returns (answer, retrieved_docs)
    """
    index, documents, model = load_vector_store(store_path)
    retrieved = retrieve(query, index, documents, model, top_k=top_k)
    answer = generate_answer(query, retrieved)
    return answer, retrieved
