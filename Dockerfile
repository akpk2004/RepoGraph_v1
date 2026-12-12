FROM python:3.11-slim

WORKDIR /app

# 1. Install system dependencies (git is required for cloning repositories)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 2. Install CPU-only PyTorch FIRST (~200 MB instead of ~2.5 GB)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# 3. Now install your app dependencies (pip will reuse the CPU torch above)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Pre-bake the HuggingFace models into the Docker image during build
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
    SentenceTransformer('BAAI/bge-small-en-v1.5'); \
    CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

# 5. Copy application code and create data directory
COPY . .
RUN mkdir -p /app/data

EXPOSE 7860

# 6. Run FastAPI internally (8000) and Streamlit publicly (7860)
CMD ["sh", "-c", "uvicorn backend.main:app --host 127.0.0.1 --port 8000 & streamlit run frontend/app.py --server.port 7860 --server.address 0.0.0.0 --server.headless true"]