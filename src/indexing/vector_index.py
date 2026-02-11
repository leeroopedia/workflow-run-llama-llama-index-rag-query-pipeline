"""Vector index construction.

Wraps ``VectorStoreIndex.from_documents()`` with sensible defaults
pulled from the pipeline configuration.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Sequence

from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter

logger = logging.getLogger(__name__)


def build_vector_index(
    documents: Sequence[Document],
    chunk_size: int = 1024,
    chunk_overlap: int = 200,
    insert_batch_size: int = 2048,
    storage_context: Optional[StorageContext] = None,
    show_progress: bool = True,
) -> VectorStoreIndex:
    """Build a ``VectorStoreIndex`` from a collection of documents.

    This function handles text splitting (node parsing), embedding
    generation, and vector storage in one call.

    Args:
        documents: Source documents to index.
        chunk_size: Maximum tokens per text chunk.
        chunk_overlap: Overlap tokens between consecutive chunks.
        insert_batch_size: Number of embeddings to generate per batch.
        storage_context: Optional pre-configured storage context.
            Defaults to an in-memory ``SimpleVectorStore``.
        show_progress: Show a progress bar during embedding.

    Returns:
        A ready-to-query ``VectorStoreIndex``.
    """
    splitter = SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    logger.info(
        "Building vector index — %d document(s), chunk_size=%d, overlap=%d",
        len(documents),
        chunk_size,
        chunk_overlap,
    )

    index = VectorStoreIndex.from_documents(
        documents,
        transformations=[splitter],
        storage_context=storage_context,
        insert_batch_size=insert_batch_size,
        show_progress=show_progress,
    )

    logger.info("Vector index built successfully")
    return index
