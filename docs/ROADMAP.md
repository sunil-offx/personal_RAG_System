# Future Enhancement Roadmap

1. **Multimodal Document Understanding & Page Visual Retrieval**:
   - Integrate vision-language parsing (or ColPali-style page image embeddings) to index diagrams, chemical structures, and handwritten lecture slides natively alongside OCR text.
2. **GraphRAG Entity & Concept Linking**:
   - Build a lightweight per-room concept knowledge graph (extracted during ingestion) to support structural multi-hop traversal across chapters and textbooks.
3. **Background Task Queue for High-Volume Ingestion**:
   - Offload large textbook batch ingestion (`>100` pages) from FastAPI request handlers to Celery / ARQ / Redis worker queues with WebSocket progress updates (`GET /api/v1/jobs/{job_id}`).
4. **PostgreSQL + pgvector Unified Persistence**:
   - Consolidate the remaining local JSON metadata files (`users_local.json`, `rooms_local.json`, `history_local.json`) into PostgreSQL/Supabase relational tables with Alembic migrations and multi-worker consistency.
5. **Fine-Grained RBAC & OAuth2 / OIDC SSO**:
   - Replace Basic Auth / local credentials with institutional OIDC/OAuth2 SSO (e.g., Google Workspace / university SSO) and role-scoped JWT access tokens.
6. **Automated Regression CI Gates**:
   - Run `benchmarks/run_comparison.py` on PRs against a versioned golden evaluation dataset to block merges that regress faithfulness, context recall, or p95 latency.
