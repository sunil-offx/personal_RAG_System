# GenRAG Technical Architecture

## 1. Overview

GenRAG upgrades the legacy single-shot Study Material RAG Assistant into a modular, async-first, LangGraph-orchestrated **Generative & Adaptive RAG** platform while keeping backward-compatible Streamlit, CLI, and webhook entrypoints.

## 2. Core Design & Data Flows

### 2.1 Offline Ingestion Pipeline (`genrag/ingestion/`)
1. **Multi-Format Parsing (`parsers.py`)**: Extracts text and page/heading hints from `.pdf` (LlamaParse -> PyMuPDF -> pypdf), `.docx` (headings & tables), `.md`, and `.txt`, computing SHA-256 content hashes for incremental deduplication.
2. **Guardrail Scanning (`security/guardrails.py`)**: Scans all extracted text (across PDF, DOCX, MD, TXT) for embedded indirect prompt injections prior to indexing.
3. **Document Metadata & Summarization (`enrichers.py`)**: Extracts title, statistical/LLM keywords, and document summary.
4. **Hierarchical & Semantic Chunking (`chunkers.py`)**:
   - Builds `Parent` section chunks (`~1024` tokens, heading-aware via `ContextAwareChunker`) linked bidirectionally (`parent_id`, `child_ids`) to `Child` leaf chunks (`~384` tokens).
   - Child chunks support embedding-breakpoint `SemanticChunker` or `tiktoken`-bounded `RecursiveChunker`.
5. **LLM-Assisted Contextualization (`enrichers.py`)**: Generates a concise situational prefix and atomic key takeaway stored in `ChunkNode.contextual_text`, while preserving `ChunkNode.text` verbatim for accurate inline source citations.
6. **Vector & Relational Persistence (`storage/`)**: Stores child vectors in FAISS `IndexFlatIP` (`LocalFAISSStore`) alongside SQLite metadata/hierarchies (eliminating unsafe `.pkl` deserialization), with optional dual sync to Supabase `pgvector` (`PgVectorStore`).

### 2.2 Online Agentic Query Pipeline (`genrag/agents/`)

```mermaid
flowchart TD
    Q["User Query"] --> SEC["Prompt Injection & Rate Limiter"]
    SEC --> CACHE{"Response Cache (Disk/Redis/Memory)"}
    CACHE -->|Hit| OUT["Cached GenRAGResponse"]
    CACHE -->|Miss| QA["1. QueryAnalysisAgent"]

    QA -->|"direct_chat"| GEN["7. AnswerGenerationAgent"]
    QA -->|"simple factual"| RET["3. RetrievalAgent"]
    QA -->|"moderate / complex"| QGEN["2. QueryGenerationAgent (Rewrite / Multi-Query / Decompose / HyDE)"]

    QGEN --> RET
    RET --> RERANK["4. RerankingAgent (Cross-Encoder)"]
    RERANK --> EVAL["6. EvaluationAgent"]

    EVAL -->|"pre_gen: insufficient & iter < max_iterations"| QGEN
    EVAL -->|"pre_gen: insufficient & max_iterations reached"| GEN
    EVAL -->|"pre_gen: sufficient"| CTX["5. ContextGenerationAgent ([GENERATED - UNVERIFIED])"]
    CTX --> GEN
    GEN --> EVAL
    EVAL -->|"post_gen: low faithfulness & revision < 1"| GEN
    EVAL -->|"post_gen: verified or abstained"| OUT
```

### 2.3 Strict Provenance Separation (Rule 9)
`RetrievalAwareContextBuilder` renders two isolated prompt blocks:
- `=== VERIFIED SOURCE DOCUMENTS ===`: Indexed `[1]..[N]` excerpts with `source`, `page`, `section_title`, and expanded parent context.
- `=== GENERATED INTERMEDIATE CONTEXT (UNVERIFIED) ===`: Query-to-document, hypothetical framing, terminology enrichments, and intermediate synthesis notes tagged `[GENERATED - UNVERIFIED]`.

The synthesizer is instructed to cite `[1]..[N]` strictly from verified sources and never attribute generated scaffolding as document citations. `SelfEvaluator` validates inline `[i]` indices against retrieved chunks and triggers explicit abstention when verified evidence is insufficient.
