#!/usr/bin/env python3
"""Interactive query session against a document collection.

Builds (or reloads) an index and enters an interactive loop where
you can ask multiple questions without restarting.

Usage:
    python scripts/interactive.py --input-dir data/sample_docs
    python scripts/interactive.py --from-storage storage
    python scripts/interactive.py --help
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

from src.ingestion import load_documents
from src.indexing import build_vector_index
from src.querying import create_query_engine, execute_query
from src.storage import load_persisted_index, persist_index
from src.utils import load_config

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def configure_settings(config: dict) -> None:
    """Apply global LlamaIndex settings from the config dictionary."""
    from llama_index.core import Settings

    llm_cfg = config.get("llm", {})
    embed_cfg = config.get("embedding", {})

    if llm_cfg.get("model"):
        from llama_index.llms.openai import OpenAI

        Settings.llm = OpenAI(
            model=llm_cfg["model"],
            temperature=llm_cfg.get("temperature", 0.1),
        )

    if embed_cfg.get("model"):
        from llama_index.embeddings.openai import OpenAIEmbedding

        Settings.embed_model = OpenAIEmbedding(model=embed_cfg["model"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Directory of documents to index (builds fresh index)",
    )
    parser.add_argument(
        "--from-storage",
        type=str,
        default=None,
        help="Load a previously-persisted index from this directory",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    configure_settings(config)

    # Build or reload index
    if args.from_storage:
        index = load_persisted_index(args.from_storage)
    else:
        ingestion_cfg = config.get("ingestion", {})
        input_dir = args.input_dir or ingestion_cfg.get("input_dir", "data/sample_docs")
        documents = load_documents(
            input_dir=input_dir,
            recursive=ingestion_cfg.get("recursive", False),
            required_exts=ingestion_cfg.get("required_exts"),
            exclude_hidden=ingestion_cfg.get("exclude_hidden", True),
        )
        parser_cfg = config.get("node_parser", {})
        index_cfg = config.get("index", {})
        index = build_vector_index(
            documents,
            chunk_size=parser_cfg.get("chunk_size", 1024),
            chunk_overlap=parser_cfg.get("chunk_overlap", 200),
            insert_batch_size=index_cfg.get("insert_batch_size", 2048),
            show_progress=index_cfg.get("show_progress", True),
        )

    qe_cfg = config.get("query_engine", {})
    engine = create_query_engine(
        index,
        similarity_top_k=qe_cfg.get("similarity_top_k", 3),
        response_mode=qe_cfg.get("response_mode", "compact"),
    )

    print("\nRAG Query Pipeline — Interactive Mode")
    print("Type your question and press Enter. Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            query = input("Question> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        result = execute_query(engine, query)
        print(f"\n{result.response}\n")

        if result.source_nodes:
            print(f"  ({len(result.source_nodes)} source(s) used)\n")


if __name__ == "__main__":
    main()
