# Deployment Guide

## 1. Environment Configuration
1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Set your Groq API key (`GROQ_API_KEY`) in `.env` (default provider is `GENRAG_LLM_PROVIDER=groq`, using `llama-3.1-8b-instant` and `llama-3.3-70b-versatile`). Alternative providers (`openai`, `gemini`, `anthropic`, `ollama`) can be enabled explicitly via `GENRAG_LLM_PROVIDER`.
3. Configure security credentials in production:
   - `GENRAG_AUTH_SECRET`: 32+ char random secret for HMAC-signed Streamlit session cookies.
   - `ADMIN_EMAIL` / `ADMIN_PASSWORD`: admin credentials for UI & `/admin/webhook`.
   - `GENRAG_API_KEY` (optional): enforces `X-API-Key` on `/api/v1/*`.
4. Optional cloud persistence:
   - `SUPABASE_URL` & `SUPABASE_KEY` for cloud Storage & `pgvector` (`documents` table + `match_documents` RPC).
   - `ENABLE_FIRESTORE=true` & `FIREBASE_KEY_PATH=firebase_key.json` for Firebase Firestore sync.

## 2. Local Development (`.venv`)
```powershell
python -m venv .venv --system-site-packages
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Start FastAPI backend
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# Start Streamlit UI (in a second terminal)
.\.venv\Scripts\python.exe -m streamlit run web_app.py --server.port 8501

# Optional CLI usage
.\.venv\Scripts\python.exe rag_study_assistant.py --genrag ingest
.\.venv\Scripts\python.exe rag_study_assistant.py --genrag chat
```

## 3. Docker & Docker Compose Deployment
```bash
docker compose up --build -d
```
Services started:
- `genrag-api`: FastAPI service on `http://localhost:8000` (with `/health` healthcheck)
- `genrag-ui`: Streamlit web interface on `http://localhost:8501`
- `redis`: Redis 7 cache & distributed sliding-window rate limiter on `6379`

Check logs & status:
```bash
docker compose ps
docker compose logs -f genrag-api genrag-ui
```

## 4. Running Tests & Benchmarks
```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
.\.venv\Scripts\python.exe test_rag_upgrades.py
.\.venv\Scripts\python.exe benchmarks/run_comparison.py
```
