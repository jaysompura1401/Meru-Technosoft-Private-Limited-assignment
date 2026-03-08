# 📚 Hellobooks – AI Accounting Assistant

> An AI-powered bookkeeping Q&A prototype built with **RAG (Retrieval-Augmented Generation)**.  
> Ask natural language questions about accounting and get accurate, context-grounded answers.

---

## 🏗️ Architecture

```
User Question
     │
     ▼
┌─────────────────────────────────────────────────────────┐
│                    RAG Pipeline                         │
│                                                         │
│  1. QUERY EMBEDDING                                     │
│     sentence-transformers (all-MiniLM-L6-v2)           │
│              │                                          │
│              ▼                                          │
│  2. VECTOR SEARCH                                       │
│     FAISS index (cosine similarity)                     │
│     → Top-K relevant document chunks                    │
│              │                                          │
│              ▼                                          │
│  3. CONTEXT ASSEMBLY                                    │
│     Retrieved chunks + source citations                 │
│              │                                          │
│              ▼                                          │
│  4. LLM GENERATION                                      │
│     Claude (claude-sonnet-4-20250514) via Anthropic API │
│              │                                          │
│              ▼                                          │
│         Answer + Sources                                │
└─────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
hellobooks/
├── knowledge_base/                 # Task 1: Accounting documents
│   ├── bookkeeping.md
│   ├── invoices.md
│   ├── profit_and_loss.md
│   ├── balance_sheet.md
│   ├── cash_flow.md
│   ├── accounts_payable_receivable.md
│   └── tax_and_vat.md
│
├── src/
│   ├── __init__.py
│   └── rag_engine.py               # Core RAG logic (embeddings, FAISS, LLM)
│
├── main.py                         # CLI interface
├── app.py                          # Streamlit web UI
├── requirements.txt
├── Dockerfile                      # Task 3: Docker deployment
├── docker-compose.yml
├── .env.example
└── README.md
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- An [Anthropic API key](https://console.anthropic.com/)

### 1. Clone and Install

```bash
git clone https://github.com/YOUR_USERNAME/hellobooks.git
cd hellobooks

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Set Your API Key

```bash
cp .env.example .env
# Edit .env and set your key:
# ANTHROPIC_API_KEY=sk-ant-...

# Or export directly:
export ANTHROPIC_API_KEY="sk-ant-your-key-here"
```

### 3. Build the Vector Store

```bash
python main.py --build
```

This reads all markdown files from `knowledge_base/`, generates embeddings using  
`sentence-transformers (all-MiniLM-L6-v2)`, and saves a FAISS index to `vector_store/`.

### 4. Ask a Question

**CLI – single query:**
```bash
python main.py --query "What is the difference between accounts payable and receivable?"
```

**CLI – interactive mode:**
```bash
python main.py
```

**Web UI (Streamlit):**
```bash
streamlit run app.py
# Open http://localhost:8501
```

---

## 🐳 Docker Deployment

### Using Docker

```bash
docker build -t hellobooks .
docker run -p 8501:8501 -e ANTHROPIC_API_KEY="sk-ant-..." hellobooks
# Open http://localhost:8501
```

### Using Docker Compose

```bash
# Set your API key in .env
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env

docker-compose up --build
# Open http://localhost:8501
```

**Run a CLI query inside Docker:**
```bash
docker run -e ANTHROPIC_API_KEY="sk-ant-..." hellobooks \
  python main.py --query "What is free cash flow?"
```

---

## 💬 Example Questions

| Question | Topic |
|----------|-------|
| What is double-entry bookkeeping? | Bookkeeping |
| How do I create a proper invoice? | Invoices |
| How is gross profit margin calculated? | Profit & Loss |
| What does a balance sheet tell me? | Balance Sheet |
| What is the difference between cash flow and profit? | Cash Flow |
| What is the difference between AR and AP? | Accounts |
| How does VAT work? | Tax |

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.11 |
| Embeddings | `sentence-transformers` (all-MiniLM-L6-v2) |
| Vector Store | `FAISS` (IndexFlatIP, cosine similarity) |
| LLM | Claude via `anthropic` SDK |
| Web UI | `Streamlit` |
| Containerization | Docker + Docker Compose |

---

## 🧩 How It Works (RAG Deep Dive)

### Step 1 – Knowledge Base
7 markdown files covering core accounting topics are stored in `knowledge_base/`.  
Each file is chunked into ~400-word overlapping segments for granular retrieval.

### Step 2 – Embedding & Indexing
```python
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(chunks)        # 384-dimensional vectors
faiss.normalize_L2(embeddings)           # Normalize for cosine similarity
index = faiss.IndexFlatIP(384)           # Inner product index
index.add(embeddings)
```

### Step 3 – Retrieval
```python
query_vec = model.encode([query])
faiss.normalize_L2(query_vec)
distances, indices = index.search(query_vec, top_k=3)
```

### Step 4 – Generation
The top-K chunks are assembled into a context prompt and sent to Claude:
```python
client = anthropic.Anthropic()
response = client.messages.create(
    model="claude-sonnet-4-20250514",
    system="You are Hellobooks, an expert AI accounting assistant...",
    messages=[{"role": "user", "content": f"Context: {context}\n\nQuestion: {query}"}]
)
```

---

## ⚙️ Configuration

| Environment Variable | Default | Description |
|---------------------|---------|-------------|
| `ANTHROPIC_API_KEY` | required | Your Anthropic API key |

Retrieval `top_k` can be adjusted via:
- CLI: edit `top_k` in `main.py`
- Web UI: use the sidebar slider

---

## 📄 License

MIT License — free to use and modify.
