# Multi-stage production Dockerfile for GenRAG (API + Streamlit UI)
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install -r requirements.txt

FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    GENRAG_DATA_DIR=/app/genrag_data \
    GENRAG_CACHE_DIR=/app/genrag_cache \
    STUDY_DIR=/app/study_materials

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY genrag/ ./genrag/
COPY api/ ./api/
COPY ui/ ./ui/
COPY benchmarks/ ./benchmarks/
COPY web_app.py rag_study_assistant.py admin_webhook.py guardrails.py audit_chain.py ragas_evaluator.py supabase_storage_util.py ./
COPY .streamlit/ ./.streamlit/

RUN mkdir -p /app/genrag_data /app/genrag_cache /app/study_materials \
    && useradd -m -u 10001 genrag \
    && chown -R genrag:genrag /app

USER genrag

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
