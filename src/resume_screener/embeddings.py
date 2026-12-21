"""Document embeddings using Sentence Transformers."""

import logging
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_WORDS = 150
CHUNK_OVERLAP = 25
BATCH_SIZE = 32
SPECIAL_TOKENS = 2


class EmbeddingError(RuntimeError):
    """Raised when embeddings cannot be generated."""


@lru_cache(maxsize=2)
def load_embedding_model(model_name: str = DEFAULT_MODEL) -> SentenceTransformer:
    """Load and cache the Sentence Transformer model."""
    try:
        return SentenceTransformer(model_name)
    except Exception as exc:
        raise EmbeddingError(
            f"Could not load embedding model '{model_name}': {exc}"
        ) from exc


def split_into_chunks(
    text: str,
    chunk_words: int = CHUNK_WORDS,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping word chunks."""
    if not 0 <= overlap < chunk_words:
        raise ValueError("overlap must be between 0 and chunk_words - 1.")

    words = text.split()
    if len(words) <= chunk_words:
        return [" ".join(words)]

    step = chunk_words - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + chunk_words]))
        if start + chunk_words >= len(words):
            break
    return chunks


def _fit_to_token_limit(chunk: str, tokenizer, limit: int) -> list[str]:
    """Halve a chunk until each piece fits within the model's token limit."""
    words = chunk.split()
    if len(words) <= 1 or len(tokenizer.tokenize(chunk)) <= limit:
        return [chunk]

    middle = len(words) // 2
    return [
        piece
        for half in (words[:middle], words[middle:])
        for piece in _fit_to_token_limit(" ".join(half), tokenizer, limit)
    ]


def generate_embeddings(
    texts: Sequence[str],
    model_name: str = DEFAULT_MODEL,
) -> np.ndarray:
    """Return one L2-normalized embedding per document.

    Long documents are split into chunks that fit the model. Chunk embeddings
    are averaged by word count and renormalized, so cosine similarity between
    rows is a plain dot product.
    """
    if isinstance(texts, str):
        raise TypeError("texts must be a sequence of strings, not a string.")
    if not texts:
        raise ValueError("At least one text document is required.")

    for index, text in enumerate(texts):
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Document at index {index} is empty or not a string.")

    model = load_embedding_model(model_name)
    token_limit = model.max_seq_length - SPECIAL_TOKENS

    chunks: list[str] = []
    owners: list[int] = []
    for index, text in enumerate(texts):
        for chunk in split_into_chunks(text):
            for piece in _fit_to_token_limit(chunk, model.tokenizer, token_limit):
                chunks.append(piece)
                owners.append(index)

    chunk_embeddings = model.encode(
        chunks,
        batch_size=BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    owner_array = np.array(owners)
    weights = np.array([len(chunk.split()) for chunk in chunks])
    document_embeddings = np.vstack(
        [
            np.average(
                chunk_embeddings[owner_array == i],
                axis=0,
                weights=weights[owner_array == i],
            )
            for i in range(len(texts))
        ]
    )

    norms = np.linalg.norm(document_embeddings, axis=1, keepdims=True)
    document_embeddings = document_embeddings / np.clip(norms, 1e-12, None)

    if not np.isfinite(document_embeddings).all():
        raise EmbeddingError("Generated embeddings contain invalid values.")

    return document_embeddings
