FROM python:3.12-slim

RUN useradd --create-home app
WORKDIR /home/app/rag
ENV HF_HOME=/home/app/models RAG_LOG_TO_FILE=false PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Download the models now, so the app starts without waiting for them.
RUN python -c "from sentence_transformers import CrossEncoder, SentenceTransformer; \
SentenceTransformer('BAAI/bge-base-en-v1.5'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')" \
    && chown -R app /home/app
ENV HF_HUB_OFFLINE=1

COPY --chown=app . .
USER app
EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn server:app --host 0.0.0.0 --port ${PORT:-7860} --proxy-headers --forwarded-allow-ips '*'"]
