FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/app/.hf
WORKDIR /app

# Hugging Face Spaces runs the container as uid 1000, so /app must belong to that user
RUN useradd -m -u 1000 user && chown user:user /app

# CPU-only PyTorch keeps the image ~1.5 GB smaller than the default CUDA build
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt requirements-ci.txt ./
RUN pip install -r requirements.txt

USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH

# Bake model weights into the image so the first request is not slow
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('BAAI/bge-reranker-base')"

COPY --chown=user:user . .
RUN python scripts/build_index.py

# Hugging Face Spaces expects port 7860; override with -e PORT=...
ENV PORT=7860
EXPOSE 7860 8000
CMD streamlit run ui/app.py --server.port ${PORT} --server.address 0.0.0.0 --server.headless true
