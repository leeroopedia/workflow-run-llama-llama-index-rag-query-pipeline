#!/usr/bin/env python3
"""Query a previously-persisted index without re-embedding.

Use this after running ``run_pipeline.py --persist`` to query the
saved index instantly.

Usage:
    python scripts/query_persisted.py --query "What is discussed in the documents?"
    python scripts/query_persisted.py --persist-dir storage --query "key findings"
    python scripts/query_persisted.py --help
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

from src.querying import create_query_engine, execute_query
from src.storage import load_persisted_index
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
        help="Natural-language question to ask the persisted index",
    )
    parser.add_argument(
        "--persist-dir",
        type=str,
        default=None,
        help="Override the persistence directory from config",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Override similarity_top_k from config",
    )
    args = parser.parse_args()

    # 1. Load configuration
    config = load_config(args.config)

    # 2. Configure global settings
    configure_settings(config)

    # 3. Load persisted index
    storage_cfg = config.get("storage", {})
    persist_dir = args.persist_dir or storage_cfg.get("persist_dir", "storage")
    index = load_persisted_index(persist_dir)

    # 4. Create query engine
    qe_cfg = config.get("query_engine", {})
    engine = create_query_engine(
        index,
        similarity_top_k=args.top_k or qe_cfg.get("similarity_top_k", 3),
        response_mode=qe_cfg.get("response_mode", "compact"),
        streaming=qe_cfg.get("streaming", False),
    )

    # 5. Execute query
    result = execute_query(engine, args.query)

    # 6. Print results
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


if __name__ == "__main__":
    main()
