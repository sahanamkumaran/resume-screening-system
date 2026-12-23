"""Compare embedding models on the original and hard evaluation cases."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from evaluate import HARD_CASES, ORIGINAL_CASES, top_two_precision
from resume_screener.embeddings import DEFAULT_MODEL, generate_embeddings

MODELS = [
    DEFAULT_MODEL,
    "sentence-transformers/all-mpnet-base-v2",
    "BAAI/bge-small-en-v1.5",
]


def mean_precision(model_name, cases):
    total = 0.0
    for job, poor, good in cases:
        vectors = generate_embeddings([job, *poor, *good], model_name=model_name)
        total += top_two_precision(list(vectors[1:] @ vectors[0]))
    return total / len(cases)


def main():
    for model_name in dict.fromkeys(MODELS):
        original = mean_precision(model_name, ORIGINAL_CASES)
        hard = mean_precision(model_name, HARD_CASES)
        print(f"{model_name}: original = {original:.2f}, hard = {hard:.2f}")


if __name__ == "__main__":
    main()