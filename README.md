# LlamaIndex RAG Query Pipeline

> Build a vector-based Retrieval-Augmented Generation pipeline to query your documents with source-grounded LLM responses.

## Overview

### What is this?

This project sets up a complete question-answering system over your own documents. You point it at a folder of files, it reads and indexes them, and then you can ask natural-language questions. The answers come from your actual documents — not from the LLM's general training data — so they are grounded and verifiable.

### Why use this?

Large Language Models are powerful but they hallucinate — they can generate confident answers that are entirely wrong. RAG solves this by retrieving relevant passages from your documents first, then handing them to the LLM as context. This means answers are backed by real sources you can check.

Without this workflow you would need to manually search your documents, copy relevant passages, and paste them into a chat prompt — every single time.

### When to use this?

Use this when you have a collection of documents and need to answer questions about their content. It is the standard starting point for any LlamaIndex application.

**Example use cases:**

- Querying internal company documentation or knowledge bases
- Searching through research papers or technical manuals
- Building a customer-support bot grounded in product docs
- Exploring legal, medical, or financial document collections

---

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI API key (set as `OPENAI_API_KEY` environment variable)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-run-llama-llama-index-rag-query-pipeline.git
cd workflow-run-llama-llama-index-rag-query-pipeline
pip install -r requirements.txt
```

### Set your API key

```bash
export OPENAI_API_KEY="sk-..."
# Or create a .env file:
echo 'OPENAI_API_KEY=sk-...' > .env
```

### Basic Usage

```bash
# Run against the included sample document
python scripts/run_pipeline.py --query "What is RAG and how does it work?"

# Run against your own documents
python scripts/run_pipeline.py --input-dir /path/to/your/docs --query "Summarise the key points"

# Persist the index so you don't re-embed next time
python scripts/run_pipeline.py --input-dir /path/to/your/docs --query "first question" --persist

# Query the persisted index instantly
python scripts/query_persisted.py --query "follow-up question"

# Interactive session (ask multiple questions)
python scripts/interactive.py --input-dir /path/to/your/docs
```

---

## Project Structure

```
workflow-run-llama-llama-index-rag-query-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml            # Pipeline configuration (models, chunking, retrieval)
├── src/
│   ├── __init__.py
│   ├── ingestion/              # Step 1-2: Document loading
│   │   ├── __init__.py
│   │   └── loader.py           # SimpleDirectoryReader wrapper
│   ├── indexing/               # Step 3: Vector index construction
│   │   ├── __init__.py
│   │   └── vector_index.py     # VectorStoreIndex builder
│   ├── querying/               # Step 4-5: Query engine and execution
│   │   ├── __init__.py
│   │   └── engine.py           # Query engine factory + runner
│   └── storage/                # Step 6: Persistence and reload
│       ├── __init__.py
│       └── persistence.py      # Save/load index to/from disk
├── scripts/
│   ├── run_pipeline.py         # Full pipeline: load → index → query
│   ├── query_persisted.py      # Query a saved index without re-embedding
│   └── interactive.py          # Interactive multi-question session
├── data/
│   └── sample_docs/            # Example documents to get started
│       └── example.txt
└── tests/
    └── test_config.py          # Configuration loading tests
```

**Why this structure?** The pipeline has four distinct stages — ingestion, indexing, querying, and storage — each with different responsibilities. Separating them into sub-packages means you can modify one stage (e.g., swap the vector store) without touching the others. The `scripts/` directory provides clear entry points for different usage patterns.

---

## Configuration

All settings live in `config/default.yaml`. Pass a custom config with `--config`:

```bash
python scripts/run_pipeline.py --config config/my_custom.yaml --query "..."
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `llm.model` | OpenAI model for answer generation | `gpt-4o-mini` |
| `llm.temperature` | Sampling temperature (0 = deterministic) | `0.1` |
| `embedding.model` | Embedding model for vectorisation | `text-embedding-3-small` |
| `ingestion.input_dir` | Default document directory | `data/sample_docs` |
| `ingestion.recursive` | Recurse into sub-directories | `false` |
| `node_parser.chunk_size` | Max tokens per text chunk | `1024` |
| `node_parser.chunk_overlap` | Token overlap between chunks | `200` |
| `query_engine.similarity_top_k` | Number of chunks retrieved per query | `3` |
| `query_engine.response_mode` | Answer synthesis strategy | `compact` |
| `storage.persist_dir` | Directory for saved indices | `storage` |

### Response Modes

| Mode | Behaviour |
|------|-----------|
| `compact` | Packs as many chunks as possible into one LLM call, then refines if needed. Good default. |
| `refine` | Iterates through each chunk, refining the answer progressively. More thorough but slower. |
| `tree_summarize` | Builds a summary tree bottom-up. Best for summarisation tasks. |
| `simple_summarize` | Concatenates all chunks and summarises in one call. Fast but may truncate. |

---

## Detailed Usage

### Step-by-Step Guide

The pipeline follows six steps (matching the LlamaIndex RAG pattern):

1. **Configure Settings** — Set the LLM and embedding model via `config/default.yaml` or environment variables.
2. **Load Documents** — `SimpleDirectoryReader` reads files from disk into `Document` objects.
3. **Build Vector Index** — Documents are chunked, embedded, and stored in an in-memory vector index.
4. **Create Query Engine** — The index is wrapped in a retriever + response synthesiser.
5. **Execute Query** — Your question is embedded, matched against stored chunks, and answered by the LLM.
6. **Persist & Reload** — Optionally save the index so subsequent queries skip embedding entirely.

### Advanced Options

```bash
# Override top-k at query time
python scripts/query_persisted.py --query "..." --top-k 5

# Enable debug logging
python scripts/run_pipeline.py --query "..." --verbose

# Load from a custom persistence directory
python scripts/query_persisted.py --persist-dir /path/to/saved/index --query "..."
```

### Environment Variables

| Variable | Purpose |
|----------|---------|
| `OPENAI_API_KEY` | Required. Your OpenAI API key for LLM and embeddings. |

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/
```

### Code Style

The codebase uses type hints throughout and follows standard Python conventions. Modules have docstrings explaining their purpose.

---

## Pipeline Architecture

```
  Documents        Chunks (Nodes)        Embeddings         Vector Index
 ┌──────────┐     ┌──────────────┐     ┌────────────┐     ┌─────────────┐
 │  .txt    │     │  chunk 1     │     │  [0.12,..] │     │             │
 │  .pdf    │ ──▶ │  chunk 2     │ ──▶ │  [0.34,..] │ ──▶ │  Similarity │
 │  .md     │     │  chunk 3     │     │  [0.56,..] │     │   Search    │
 │  ...     │     │  ...         │     │  ...        │     │             │
 └──────────┘     └──────────────┘     └────────────┘     └──────┬──────┘
                                                                  │
                        ┌─────────────────────────────────────────┘
                        │
                        ▼
                  ┌─────────────┐     ┌──────────────┐     ┌────────────┐
                  │  Retrieved  │     │              │     │            │
                  │  Context    │ ──▶ │     LLM      │ ──▶ │   Answer   │
                  │  (top-k)    │     │              │     │ + Sources  │
                  └─────────────┘     └──────────────┘     └────────────┘
```

---

## References

- [LlamaIndex Documentation](https://docs.llamaindex.ai/en/stable/)
- [LlamaIndex GitHub Repository](https://github.com/run-llama/llama_index)
- [RAG concept — LlamaIndex guide](https://docs.llamaindex.ai/en/stable/getting_started/concepts/)

---

## License

MIT
