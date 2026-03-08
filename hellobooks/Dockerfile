# ────────────────────────────────────────────────
# Hellobooks – AI Accounting Assistant
# ────────────────────────────────────────────────
FROM python:3.11-slim

# Metadata
LABEL maintainer="Hellobooks"
LABEL description="AI-powered accounting Q&A using RAG"

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the embedding model so it's cached in the image
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy project files
COPY . .

# Build the FAISS vector store from the knowledge base
RUN python main.py --build

# Expose Streamlit port
EXPOSE 8501

# Default: run Streamlit UI
# Override with: docker run ... python main.py --query "your question"
CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
