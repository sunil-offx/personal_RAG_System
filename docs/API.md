# GenRAG FastAPI Reference

Base URL (local): `http://localhost:8000`
Interactive OpenAPI docs: `http://localhost:8000/docs`

## Authentication & Headers
- **API Key** (optional): When `GENRAG_API_KEY` is configured, pass `X-API-Key: <key>` on `/api/v1/*` routes.
- **Rate Limiting**: Pass `X-User-Id` (or falls back to client IP). Exceeding `GENRAG_RATE_LIMIT_REQUESTS` returns HTTP `429` with `Retry-After`.
- **Admin Endpoints** (`/admin/webhook`, `/api/v1/audit/*`): HTTP Basic Auth validated against `ADMIN_EMAIL` / `ADMIN_PASSWORD` (and `ADMIN_EMAIL_1..8`).

---

## Endpoints

### 1. System Health
- `GET /health`
  - **Response**: `{"status": "ok", "service": "genrag-api", "version": "2.0.0"}`

### 2. Document Ingestion
- `POST /api/v1/rooms/{room_code}/upload` (`multipart/form-data`, field `files`, optional query param `force=false`)
  - Uploads `.pdf`, `.txt`, `.md`, `.docx` files to `BlobStore`, runs prompt injection scanning, executes hierarchical chunking + enrichment + indexing, and appends an audit block.
- `POST /api/v1/ingest`
  - **Body**: `{"room_code": "BIO101", "study_dir": null, "force": false}`
  - Ingests either a local directory (`study_dir`) or files stored in `BlobStore` for `room_code`.
- `GET /api/v1/rooms/{room_code}/documents`
  - Returns stored `DocumentMetadata` entries (summaries, keywords, page count, SHA-256 hash).
- `DELETE /api/v1/rooms/{room_code}/documents/{filename}`
  - Deletes document from blob storage and compacts the room FAISS + SQLite index.

### 3. Query & Study Tools
- `POST /api/v1/query`
  - **Body**:
    ```json
    {
      "query": "Compare L1 and L2 regularization.",
      "room_code": "ML101",
      "retrieval_mode": "hybrid",
      "comparison_mode": false,
      "allow_supplemental_note": false,
      "enable_generative_context": true,
      "strict_abstention": true,
      "max_iterations": 3,
      "use_cache": true
    }
    ```
  - **Response (`GenRAGResponse`)**: Includes `answer`, `abstained`, `intent`, `query_analysis`, `verified_sources[]`, `generated_context[]` (`[GENERATED - UNVERIFIED]`), `evaluation` (`SelfEvalReport`), `metrics` (latencies, tokens, USD cost, cache hit), `agent_trace[]`, and `iterations_used`.
- `POST /api/v1/query/stream`
  - Same body as `/api/v1/query`; returns `text/event-stream` SSE events (`status`, `agent`, `result`).
- `POST /api/v1/study/quiz` & `POST /api/v1/study/flashcards`
  - **Body**: `{"room_code": "ML101", "count": 5}`

### 4. Evaluation & Benchmarking
- `POST /api/v1/evaluate/compare`
  - **Body**: `{"room_code": "ML101", "mode": "hybrid", "sample_count": 5, "dataset": null}`
  - Executes side-by-side `Baseline RAG` vs `GenRAG` evaluation and returns `ComparisonReport`.
- `GET /api/v1/evaluate/history?room_code=ML101`

### 5. Admin & Security Audit
- `POST /admin/webhook` (HTTP Basic Auth)
  - Supports `action="rebuild_index"` (`data={"room_code": "..."}`) and `action="delete_user"` (`email="..."`).
- `GET /api/v1/audit/verify` (HTTP Basic Auth)
  - Verifies cryptographic integrity of the SHA-256 hash chain.
- `GET /api/v1/audit/chain` (HTTP Basic Auth)
