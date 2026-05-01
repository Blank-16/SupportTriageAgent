Built for Hackerrank Orchestrate May 2026 24 Hr Hackathon,
Fork link -> [GitHub](https://github.com/Blank-16/hackerrank-orchestrate-may26)

# Support Triage Agent

A production-grade, deterministic RAG (Retrieval-Augmented Generation) pipeline designed for high-accuracy customer support triage across multiple product domains (HackerRank, Claude, and Visa).

## Key Features
- **Hybrid Retrieval**: Fuses BM25 keyword search with Dense `all-MiniLM-L6-v2` semantic embeddings.
- **Cross-Encoder Reranking**: Uses `ms-marco-MiniLM-L-6-v2` to verify semantic relevance before LLM generation.
- **GPU Accelerated**: Optimized for NVIDIA RTX GPUs (CUDA) via `uv` and PyTorch.
- **Zero-Hallucination Logic**: Deterministic citation validation ensures all answers are physically present in the corpus.
- **Standalone & Clean**: Minimal dependencies, isolated environment, and clean repository structure.

## Setup & Usage

### 1. Requirements
- **Python 3.12** (pinned via `.python-version`)
- **uv** (astral.sh)
- **NVIDIA GPU** (recommended for best performance)

### 2. Installation
```bash
# Install dependencies into an isolated venv
uv sync
```

### 3. Configuration
Copy `.example.env` to `.env` and add your API keys:
```bash
GEMINI_API_KEY=your_key_here
```

### 4. Running the Agent
```bash
# Run the triage pipeline
uv run python src/main.py
```

## Project Structure
```
.
├── data/               # Support corpus (Markdown/HTML/Text)
├── src/
│   ├── main.py        # Orchestrator & CLI entry point
│   ├── agent.py       # LLM Logic & Grounding Validation
│   └── retriever.py   # Hybrid Search & Reranking Engine
├── support_tickets/    # Input CSVs and Output results
├── pyproject.toml      # Dependency management via uv
└── doc.md              # Deep dive into architectural decisions
```

## 📖 Documentation
See [doc.md](doc.md) for a detailed breakdown of the technical decisions, retrieval strategy, and safety guardrails.
