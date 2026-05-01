# Architectural Decisions: Support Triage Agent

This document outlines the core technical decisions made during the development of the Support Triage Agent.

## 1. Hybrid Retrieval (Sparse + Dense)
**Decision**: Replaced naive vector search with a hybrid BM25 + Dense embedding pipeline.
- **Rationale**: Dense embeddings (e.g., MiniLM) are excellent at capturing semantic intent but often fail on specific "out-of-vocabulary" keywords like error codes (e.g., "Error 404") or unique product names. BM25 (sparse) ensures that exact keyword matches are never missed.
- **Fusion**: We use **Reciprocal Rank Fusion (RRF)** to combine the results. RRF is rank-based rather than score-based, which prevents one model's arbitrary score distribution from overwhelming the other.

## 2. Cross-Encoder Reranking
**Decision**: Added a mandatory reranking step using `ms-marco-MiniLM-L-6-v2`.
- **Rationale**: Bi-Encoders (the models used for initial retrieval) treat the query and document independently to allow for fast indexing. A Cross-Encoder, however, processes the query and document *together*, allowing it to capture much deeper semantic relationships.
- **Impact**: This significantly reduces "noise" in the context injected into the LLM, leading to higher accuracy and fewer hallucinations.

## 3. Deterministic Grounding Validation
**Decision**: Implemented an `O(1)` Python-based citation check instead of LLM-based self-verification.
- **Rationale**: Using an LLM to "verify" its own answer is slow, expensive, and non-deterministic. 
- **Implementation**: The agent is forced to return an array of `chunk_ids`. The Python code then cross-references these IDs against the actual chunks that were passed in the context window. If the LLM cites a chunk that wasn't there (hallucination) or fails to cite any chunk, the response is rejected and the ticket is escalated.

## 4. Chunking Strategy: Sentence-Boundary vs. Character-Offset
**Decision**: Migrated from fixed character-length chunks to Regex-based sentence-boundary chunking.
- **Rationale**: Fixed character offsets (e.g., "split every 800 chars") frequently cut sentences in half, destroying the semantic context for both the retriever and the LLM. 
- **Implementation**: We accumulate full sentences until the 800-character threshold is reached, ensuring every chunk is a coherent set of thoughts.

## 5. Local GPU Execution (RTX 4060)
**Decision**: Enforced local CUDA execution for all embedding and reranking tasks.
- **Rationale**: Moving retrieval to the GPU reduces the processing time for 29 tickets from minutes to seconds.
- **Environment Isolation**: Because CUDA support on Windows is version-sensitive (especially with the new Python 3.14), we isolated the project to **Python 3.12** and used **uv** with a dedicated PyTorch index to ensure the correct GPU binaries are always linked.

## 6. Confidence Gating
**Decision**: Implemented a hard "max score" gate at 0.45.
- **Rationale**: If the top-ranked document from the Cross-Encoder still has a low score, it means the knowledge base likely does not contain the answer. Instead of letting the LLM "guess" based on weak context, we trigger a safe escalation. This is critical for maintaining "Zero Hallucination" tolerance.
