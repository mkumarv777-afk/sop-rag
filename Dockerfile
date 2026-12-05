# Step 15: container for the Gradio demo on Google Cloud Run.
FROM python:3.12-slim
WORKDIR /app

# CPU-only torch first: the default Linux wheel bundles CUDA and is several GB larger.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir chromadb sentence-transformers anthropic pydantic gradio

COPY src ./src
COPY data ./data
COPY app.py .

# Bake both models and the index into the image, so a cold start doesn't download 1.2 GB.
RUN python -c "from app import build; from src.rag.rerank import load_reranker; build(); load_reranker()"
ENV HF_HUB_OFFLINE=1

CMD ["python", "app.py"]
