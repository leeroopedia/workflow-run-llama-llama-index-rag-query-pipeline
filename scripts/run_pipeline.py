#!/usr/bin/env python3
"""Run the full RAG Query Pipeline end-to-end.

Loads documents, builds a vector index, queries it, and optionally
persists the index for later reuse.

Usage:
    python scripts/run_pipeline.py --query "What is the main topic?"
    python scripts/run_pipeline.py --config config/default.yaml --query "Summarise the key points"
    python scripts/run_pipeline.py --help
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path so ``src`` is importable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

from src.ingestion import load_documents
from src.indexing import build_vector_index
from src.querying import create_query_engine, execute_query
from src.storage import persist_index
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
        "--query",
        type=str,
        required=True,
        help="Natural-language question to ask the documents",
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Override the document input directory from config",
    )
    parser.add_argument(
        "--persist",
        action="store_true",
        default=False,
        help="Persist the index to disk after building",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Enable debug-level logging",
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # 1. Load configuration
    config = load_config(args.config)
    logger.info("Pipeline configuration loaded")

    # 2. Configure global settings
    configure_settings(config)

    # 3. Load documents
    ingestion_cfg = config.get("ingestion", {})
    input_dir = args.input_dir or ingestion_cfg.get("input_dir", "data/sample_docs")
    documents = load_documents(
        input_dir=input_dir,
        recursive=ingestion_cfg.get("recursive", False),
        required_exts=ingestion_cfg.get("required_exts"),
        exclude_hidden=ingestion_cfg.get("exclude_hidden", True),
    )

    # 4. Build vector index
    parser_cfg = config.get("node_parser", {})
    index_cfg = config.get("index", {})
    index = build_vector_index(
        documents,
        chunk_size=parser_cfg.get("chunk_size", 1024),
        chunk_overlap=parser_cfg.get("chunk_overlap", 200),
        insert_batch_size=index_cfg.get("insert_batch_size", 2048),
        show_progress=index_cfg.get("show_progress", True),
    )

    # 5. Optionally persist the index
    if args.persist:
        storage_cfg = config.get("storage", {})
        persist_index(index, persist_dir=storage_cfg.get("persist_dir", "storage"))

    # 6. Create query engine and execute query
    qe_cfg = config.get("query_engine", {})
    engine = create_query_engine(
        index,
        similarity_top_k=qe_cfg.get("similarity_top_k", 3),
        response_mode=qe_cfg.get("response_mode", "compact"),
        streaming=qe_cfg.get("streaming", False),
    )

    result = execute_query(engine, args.query)

    # 7. Print results
    print("\n" + "=" * 60)
    print("QUERY:", result.query)
    print("=" * 60)
    print("\nRESPONSE:\n")
    print(result.response)

    if result.source_nodes:
        print("\n" + "-" * 60)
        print(f"SOURCE NODES ({len(result.source_nodes)}):\n")
        for i, node in enumerate(result.source_nodes, 1):
            score = getattr(node, "score", None)
            text_preview = node.get_content()[:200].replace("\n", " ")
            print(f"  [{i}] score={score:.4f}" if score else f"  [{i}]")
            print(f"      {text_preview}...")
            print()

    logger.info("Pipeline complete")


if __name__ == "__main__":
    main()
