# Study Material Assistant — Upgraded GenRAG Architecture

<!-- codex-readme-refresh -->

## Project overview

Agentic GenRAG study assistant with LangGraph orchestration, hybrid retrieval, FastAPI/SSE APIs, evaluation, and Docker support.

This README is organized to make setup, usage, architecture, and project details easier to find. See the sections below for the implementation and documentation.

## Contents

- [Key Upgrades Over Baseline RAG](#key-upgrades-over-baseline-rag)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [1. Local Setup](#1-local-setup)
- [2. Run API, UI, or CLI](#2-run-api-ui-or-cli)
- [3. Docker Deployment](#3-docker-deployment)
- [4. Tests & Benchmarking](#4-tests-benchmarking)
- [Documentation](#documentation)


An adaptive, agentic **Generative Retrieval-Augmented Generation (GenRAG)** platform built on top of the Study Material RAG Assistant. Upgrades single-shot RAG into a modular, async, **LangGraph-orchestrated** architecture with hierarchical/semantic chunking, multi-query & HyDE retrieval, cross-encoder reranking, clearly tagged generative intermediate context, claim-level self-evaluation with abstention control, FastAPI REST/SSE APIs, Docker support, and a RAGAS 0.4 evaluation harness.

---

## Key Upgrades Over Baseline RAG

| Capability | Baseline RAG (`rag_study_assistant.py`) | Upgraded GenRAG (`genrag/`, `api/`, `ui/`) |
|---|---|---|
| **Query Processing** | Raw query passed directly | LLM intent classification, query rewriting, expansion, multi-query generation, compound decomposition, and HyDE (`genrag/query/`) |
| **Document Ingestion** | `.pdf`/`.txt`, word-count splitting | `.pdf` (LlamaParse/PyMuPDF/pypdf), `.docx`, `.md`, `.txt`; `tiktoken` recursive, semantic breakpoint, context-aware, and `Parent -> Child` hierarchical chunking; metadata + summaries + LLM contextual prefixes (`genrag/ingestion/`) |
| **Retrieval Engine** | Rebuilt BM25 + `.pkl` per query | Cached per-room BM25 + FAISS+SQLite (or Supabase `pgvector`), metadata filtering, multi-query RRF, parent-child expansion, and CrossEncoder reranking (`genrag/retrieval/`) |
| **Generative Retrieval** | Mixed general knowledge in prompt | Query-to-doc, hypothetical context, enrichment, and intermediate knowledge strictly isolated & tagged `[GENERATED - UNVERIFIED]` (`genrag/generation/`) |
| **Adaptive & Agentic Loop** | Linear single-shot | LangGraph 7-agent `StateGraph` with conditional routing, sufficiency checks, query reformulation loop (`max_iterations` capped), and bounded revision (`genrag/agents/`) |
| **Hallucination Control** | Heuristic cosine check clamped `[10, 100]` | Claim-level faithfulness, `[i]` citation validation, unsupported-claim detection, confidence estimation, and abstention gate (`genrag/evaluation/self_eval.py`) |
| **Engineering & Security** | 1,970-line Streamlit monolith + `.pkl` | Decoupled `genrag/` + async FastAPI (`api/`) + hardened `ui/` (bcrypt + HMAC cookies), multi-format injection scan, thread-safe SHA-256 audit chain, disk/Redis caching, Docker Compose |
| **Benchmarking** | Custom LLM prompts with constant fallbacks | Real `ragas>=0.4` + empirical evaluator + latency/token/cost telemetry comparing Baseline vs GenRAG (`benchmarks/run_comparison.py`) |

---

## Project Structure

```text
personal_RAG_System-main/
├── genrag/                          # Modular, UI-agnostic GenRAG engine
│   ├── core/                        # Config (pydantic-settings), models, exceptions, logging/cost telemetry, cache
│   ├── providers/                   # Configurable LLM (Groq/OpenAI/Gemini/Anthropic/Ollama), Embeddings, CrossEncoder
│   ├── storage/                     # VectorStore abstraction, LocalFAISSStore (SQLite+FAISS), PgVectorStore, BlobStore
│   ├── ingestion/                   # Multi-format parsers, semantic/recursive/hierarchical/context-aware chunkers, enrichers
│   ├── query/                       # Intent & filter analyzer, rewriter/decomposer, HyDE
│   ├── retrieval/                   # Cached BM25, hybrid RRF + metadata filtering, parent-child expansion, RetrievalEngine
│   ├── generation/                  # Generative context ([GENERATED - UNVERIFIED]), context builder, synthesizer, study tools
│   ├── evaluation/                  # SelfEvaluator (faithfulness/citations/abstention), RAGAS 0.4 & Baseline vs GenRAG runner
│   ├── agents/                      # LangGraph StateGraph across 7 modular agents with conditional routing
│   └── security/                    # Multi-format injection guardrails, Redis/memory rate limiter, thread-safe audit chain
├── api/                             # FastAPI backend (upload/ingest, query, SSE stream, study tools, evaluate, audit, webhook)
├── ui/                              # Refactored Streamlit Admin & Student panels (bcrypt + HMAC signed cookies)
├── benchmarks/                      # Sample corpus, golden dataset, comparison runner, and measured reports
├── tests/                           # Comprehensive pytest suite
├── docs/                            # ARCHITECTURE.md, API.md, DEPLOYMENT.md, ROADMAP.md
├── web_app.py                       # Backward-compatible Streamlit launcher
├── rag_study_assistant.py           # Backward-compatible baseline RAG + `--genrag` CLI
├── admin_webhook.py                 # Backward-compatible FastAPI webhook entrypoint
├── Dockerfile & docker-compose.yml  # Containerized API + UI + Redis deployment
└── requirements.txt
```

---

## Quick Start

### 1. Local Setup
```powershell
python -m venv .venv --system-site-packages
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
# Add GROQ_API_KEY to .env
```

### 2. Run API, UI, or CLI
```powershell
# FastAPI backend (Swagger at http://localhost:8000/docs)
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 0.0.0.0 --port 8000

# Streamlit UI (http://localhost:8501)
.\.venv\Scripts\python.exe -m streamlit run web_app.py

# CLI (GenRAG mode)
.\.venv\Scripts\python.exe rag_study_assistant.py --genrag ingest
.\.venv\Scripts\python.exe rag_study_assistant.py --genrag chat
```

### 3. Docker Deployment
```bash
docker compose up --build -d
```

### 4. Tests & Benchmarking
```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
.\.venv\Scripts\python.exe test_rag_upgrades.py
.\.venv\Scripts\python.exe benchmarks/run_comparison.py
```

---

## Documentation
- Architecture & Agentic Graph: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- FastAPI Endpoints & Schemas: [docs/API.md](docs/API.md)
- Deployment & Docker Guide: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)
- Latest Benchmark Report: [benchmarks/reports/benchmark_report.md](benchmarks/reports/benchmark_report.md)
- Future Roadmap: [docs/ROADMAP.md](docs/ROADMAP.md)
