# Baseline RAG vs GenRAG Evaluation Report (Measured Retrieval Benchmark)

- **Dataset**: `benchmarks/sample_dataset.json` (5 Q&A pairs across 3 study documents; 11 parent / 12 child chunks)
- **Models Active**: `sentence-transformers/all-MiniLM-L6-v2` (dense) + `CachedBM25Index` (sparse) + `cross-encoder/ms-marco-MiniLM-L-6-v2` (reranker)
- **LLM / E2E Status**: `N/A — Live LLM calls skipped because configured API key returned an error (GROQ_API_KEY is not set. Add GROQ_API_KEY to your .env file or environment variables....)`
- **Timestamp (UTC)**: `2026-12-14T08:00:27.081871+00:00`

## Measured Retrieval & Latency Comparison

| Metric | Baseline RAG (Single-Shot Hybrid RRF) | GenRAG (Multi-Query + Parent-Child + Cross-Encoder) | Delta |
|---|---:|---:|---:|
| Context Precision | 96.7% | 95.0% | -1.7% |
| Context Recall | 79.6% | 80.0% | +0.3% |
| Source MRR | 1.000 | 1.000 | +0.000 |
| Source Hit@3 | 100.0% | 100.0% | +0.0% |
| Avg Retrieval Latency (ms) | 48.0 | 175.9 | +127.9 |
| Faithfulness (E2E LLM) | Not run (quota exhausted) | Not run (quota exhausted) | — |
| Answer Relevancy (E2E LLM) | Not run (quota exhausted) | Not run (quota exhausted) | — |
| Tokens & Cost / Query | Not run (quota exhausted) | Not run (quota exhausted) | — |

> **Note**: End-to-end RAGAS Faithfulness, Answer Relevancy, Token Consumption, and Cost/Query require a valid `GROQ_API_KEY` (re-run `python benchmarks/run_comparison.py` after adding `GROQ_API_KEY` to `.env`; all unit/integration tests pass in `tests/`).

## Per-Question Retrieval Breakdown (GenRAG vs Baseline)

| # | Question | Baseline Prec / Rec | GenRAG Prec / Rec | Baseline ms | GenRAG ms |
|---:|---|---:|---:|---:|---:|
| 1 | What is the net yield of ATP and NADH from glycolysis p... | 100.0% / 78.3% | 100.0% / 78.3% | 78.0 | 619.3 |
| 2 | How does chemiosmosis generate ATP during oxidative pho... | 100.0% / 83.6% | 100.0% / 85.3% | 19.9 | 65.6 |
| 3 | Compare L1 and L2 regularization in machine learning op... | 83.3% / 78.8% | 75.0% / 78.8% | 104.3 | 60.6 |
| 4 | How does Adam differ from standard batch gradient desce... | 100.0% / 84.8% | 100.0% / 84.8% | 15.3 | 65.2 |
| 5 | Why does a two-stage hybrid retrieval system combine BM... | 100.0% / 72.5% | 100.0% / 72.5% | 22.6 | 68.8 |
