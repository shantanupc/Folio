"""Shared encoder for questions and document passages."""

from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from config import BATCH_SIZE, EMBEDDING_MODEL

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=1)
def load_embedding_model() -> "SentenceTransformer":
    """Defer the torch import until a document needs indexing."""
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(EMBEDDING_MODEL, local_files_only=True)
    except OSError:
        return SentenceTransformer(EMBEDDING_MODEL)


def encode(texts: list[str]) -> np.ndarray:
    """Return a contiguous float32 matrix for FAISS."""
    vectors = load_embedding_model().encode(texts, batch_size=BATCH_SIZE, show_progress_bar=False)
    return np.ascontiguousarray(vectors, dtype=np.float32)
