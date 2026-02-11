"""Document loader using LlamaIndex SimpleDirectoryReader.

Reads files from a local directory and converts them into
``Document`` objects that the rest of the pipeline consumes.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from llama_index.core import Document, SimpleDirectoryReader

logger = logging.getLogger(__name__)


def load_documents(
    input_dir: str | Path,
    recursive: bool = False,
    required_exts: Optional[Sequence[str]] = None,
    exclude_hidden: bool = True,
    show_progress: bool = False,
) -> List[Document]:
    """Load documents from a directory.

    Args:
        input_dir: Path to the directory containing source documents.
        recursive: Whether to recurse into sub-directories.
        required_exts: Restrict to these file extensions (e.g. ``[".txt", ".pdf"]``).
            ``None`` means all supported types.
        exclude_hidden: Skip dotfiles / hidden files.
        show_progress: Display a progress bar during loading.

    Returns:
        List of ``Document`` objects ready for indexing.

    Raises:
        FileNotFoundError: If *input_dir* does not exist.
    """
    input_path = Path(input_dir)
    if not input_path.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_path}")

    reader_kwargs: Dict[str, Any] = {
        "input_dir": str(input_path),
        "recursive": recursive,
        "exclude_hidden": exclude_hidden,
    }
    if required_exts:
        reader_kwargs["required_exts"] = list(required_exts)

    reader = SimpleDirectoryReader(**reader_kwargs)
    documents = reader.load_data(show_progress=show_progress)

    logger.info(
        "Loaded %d document(s) from %s",
        len(documents),
        input_path,
    )
    return documents
