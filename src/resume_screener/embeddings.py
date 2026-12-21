
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=2)
def load_embedding_model(model_name: str = DEFAULT_MODEL):
    """Load and cache the Sentence Transformer model."""
    return SentenceTransformer(model_name)


def generate_embeddings(
    texts: list[str],
    model_name: str = DEFAULT_MODEL,
) -> np.ndarray:
    """Convert text documents into normalized semantic embeddings."""

    if not texts:
        raise ValueError("At least one text document is required.")

    if not all(isinstance(text, str) and text.strip() for text in texts):
        raise ValueError("Every document must contain non-empty text.")

    model = load_embedding_model(model_name)

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    if not np.isfinite(embeddings).all():
        raise ValueError("Generated embeddings contain invalid values.")

    return embeddings
