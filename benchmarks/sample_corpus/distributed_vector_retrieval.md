# Distributed Vector Retrieval Systems

## Dense vs Sparse Retrieval
Dense vector retrieval encodes passages and queries into continuous low-dimensional embeddings (such as 384-dimensional SentenceTransformer vectors) and measures semantic closeness via cosine similarity or inner product in HNSW or FAISS indices. Sparse lexical retrieval (Okapi BM25) scores exact term matches weighted by inverse document frequency (IDF) and document length normalization, excelling on rare identifiers, formulas, and acronyms.

## Hybrid Fusion and Reranking
Reciprocal Rank Fusion (RRF) merges ranked lists from multiple retrieval legs using `1 / (k + rank)` without requiring score calibration across heterogeneous scales. A two-stage pipeline first retrieves broad candidates (top-20 to top-50) via fast bi-encoders and BM25, then applies a cross-encoder reranker that jointly attends over query and passage tokens to reorder the top-5 to top-10 results with significantly higher precision.
