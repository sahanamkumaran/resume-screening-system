
"""
Resume Screening System.

Core modules for PDF parsing, text processing,
semantic embeddings, similarity matching, and ranking.
"""

from importlib import import_module

from .matching import calculate_similarity
from .pdf_parser import extract_text_from_pdf
from .ranking import rank_candidates
from .text_processing import clean_text


def __getattr__(name):
    if name in ("generate_embeddings", "load_embedding_model"):
        module = import_module(".embeddings", __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value

    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}"
    )


__all__ = [
    "generate_embeddings",
    "load_embedding_model",
    "calculate_similarity",
    "extract_text_from_pdf",
    "rank_candidates",
    "clean_text",
]
