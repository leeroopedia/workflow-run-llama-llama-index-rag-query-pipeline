"""Query engine construction and execution.

Converts a ``VectorStoreIndex`` into a query engine and provides a
convenience wrapper for running queries and inspecting source nodes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from llama_index.core import VectorStoreIndex
from llama_index.core.base.base_query_engine import BaseQueryEngine
from llama_index.core.schema import NodeWithScore

logger = logging.getLogger(__name__)


@dataclass
class QueryResult:
    """Structured container for a query response.

    Attributes:
        query: The original query string.
        response: The synthesized answer text.
        source_nodes: Retrieved nodes with relevance scores.
        metadata: Extra information (e.g. response mode used).
    """

    query: str
    response: str
    source_nodes: List[NodeWithScore] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


def create_query_engine(
    index: VectorStoreIndex,
    similarity_top_k: int = 3,
    response_mode: str = "compact",
    streaming: bool = False,
) -> BaseQueryEngine:
    """Create a query engine from a vector index.

    Args:
        index: The vector index to query against.
        similarity_top_k: Number of top-matching chunks to retrieve.
        response_mode: How the LLM synthesizes answers from context.
            Options: ``compact``, ``refine``, ``tree_summarize``,
            ``simple_summarize``.
        streaming: Enable streaming token output.

    Returns:
        A configured ``BaseQueryEngine``.
    """
    engine = index.as_query_engine(
        similarity_top_k=similarity_top_k,
        response_mode=response_mode,
        streaming=streaming,
    )

    logger.info(
        "Query engine created — top_k=%d, response_mode=%s, streaming=%s",
        similarity_top_k,
        response_mode,
        streaming,
    )
    return engine


def execute_query(
    engine: BaseQueryEngine,
    query: str,
) -> QueryResult:
    """Run a natural-language query and return a structured result.

    Args:
        engine: A query engine obtained from :func:`create_query_engine`.
        query: The user's natural-language question.

    Returns:
        A :class:`QueryResult` with the answer and source nodes.
    """
    logger.info("Executing query: %s", query)

    response = engine.query(query)

    source_nodes: List[NodeWithScore] = getattr(response, "source_nodes", [])

    result = QueryResult(
        query=query,
        response=str(response),
        source_nodes=source_nodes,
    )

    logger.info(
        "Query complete — %d source node(s) retrieved",
        len(source_nodes),
    )
    return result
