"""Show how embeddings rank each resume in the hard evaluation cases."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from evaluate import HARD_CASES, top_two_precision
from resume_screener.embeddings import generate_embeddings


def main():
    for job, poor, good in HARD_CASES:
        resumes = [*poor, *good]
        labels = ["POOR"] * len(poor) + ["GOOD"] * len(good)
        vectors = generate_embeddings([job, *resumes])
        scores = vectors[1:] @ vectors[0]

        print(f"\nJOB: {job}")
        ranked = sorted(zip(scores, labels, resumes), reverse=True)
        for rank, (score, label, text) in enumerate(ranked, start=1):
            print(f"{rank}. {score:.3f}  {label}  {text}")

        margin = min(scores[len(poor):]) - max(scores[:len(poor)])
        print(f"precision@2 = {top_two_precision(list(scores)):.2f}")
        print(f"margin (worst good - best poor) = {margin:+.3f}")


if __name__ == "__main__":
    main()