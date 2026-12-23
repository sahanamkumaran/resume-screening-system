"""Compare embeddings with a cross-encoder on the hard evaluation cases."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from sentence_transformers import CrossEncoder

from evaluate import HARD_CASES, top_two_precision
from resume_screener.embeddings import generate_embeddings

MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def main():
    reranker = CrossEncoder(MODEL)
    totals = {"Embeddings": 0.0, "Cross-encoder": 0.0}

    for job, poor, good in HARD_CASES:
        resumes = [*poor, *good]
        vectors = generate_embeddings([job, *resumes])
        scores = {
            "Embeddings": list(vectors[1:] @ vectors[0]),
            "Cross-encoder": list(reranker.predict([(job, r) for r in resumes])),
        }

        print(f"\nJOB: {job}")
        for method, values in scores.items():
            precision = top_two_precision(values)
            totals[method] += precision / len(HARD_CASES)
            print(f"{method}: precision@2 = {precision:.2f}")

        ranked = sorted(zip(scores["Cross-encoder"], resumes), reverse=True)
        for score, text in ranked:
            label = "GOOD" if text in good else "POOR"
            print(f"  {score:8.3f}  {label}  {text}")

    print()
    for method, value in totals.items():
        print(f"{method}: mean precision@2 = {value:.2f}")


if __name__ == "__main__":
    main()