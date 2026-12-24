"""Score ranking methods against human labels.

Folder layout (keep it out of the public repo):
    datasets/real/jobs/<job_id>.txt
    datasets/real/resumes/<file>.pdf or .txt
    datasets/real/labels.csv      columns: job_id,resume,label
Labels: 2 = strong, 1 = partial, 0 = poor.

Run: python evaluate_dataset.py datasets/real
"""

import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).parent / "src"))

from resume_screener import embeddings
from resume_screener.pdf_parser import extract_text_from_pdf

RANDOM_RUNS = 2000


def metrics(ranked_labels):
    """Precision@3, nDCG@5 and reciprocal rank for labels in ranked order."""
    labels = np.asarray(ranked_labels, dtype=float)
    ideal = np.sort(labels)[::-1]

    def dcg(values):
        top = values[:5]
        return ((2**top - 1) / np.log2(np.arange(2, len(top) + 2))).sum()

    strong = np.flatnonzero(labels == 2)
    return np.array(
        [
            (labels[:3] == 2).sum() / 3,
            dcg(labels) / dcg(ideal) if dcg(ideal) else 0.0,
            1 / (strong[0] + 1) if strong.size else 0.0,
        ]
    )


def read_resume(path):
    if path.suffix.lower() == ".pdf":
        return extract_text_from_pdf(path.read_bytes())
    return path.read_text(encoding="utf-8-sig")


def evaluate(folder):
    folder = Path(folder)
    with open(folder / "labels.csv", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    totals = {}
    jobs = sorted({row["job_id"] for row in rows})
    for job_id in jobs:
        job = (folder / "jobs" / f"{job_id}.txt").read_text(encoding="utf-8-sig")
        group = [row for row in rows if row["job_id"] == job_id]
        texts = [job] + [read_resume(folder / "resumes" / r["resume"]) for r in group]
        labels = np.array([int(r["label"]) for r in group])

        vectors = embeddings.generate_embeddings(texts)
        tfidf = TfidfVectorizer(stop_words="english").fit_transform(texts)
        scores = {
            "TF-IDF": (tfidf[1:] @ tfidf[0].T).toarray().ravel(),
            "MiniLM": vectors[1:] @ vectors[0],
        }
        rng = np.random.default_rng(0)
        results = {
            "Random": np.mean(
                [metrics(rng.permutation(labels)) for _ in range(RANDOM_RUNS)], axis=0
            )
        }
        for name, values in scores.items():
            results[name] = metrics(labels[np.argsort(-values, kind="stable")])
        for name, values in results.items():
            totals[name] = totals.get(name, 0) + values / len(jobs)

    return len(jobs), len(rows), totals


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python evaluate_dataset.py <dataset folder>")
    jobs, pairs, totals = evaluate(sys.argv[1])
    print(f"{jobs} jobs, {pairs} labelled job-resume pairs")
    print(f"{'Method':8} {'P@3':>5} {'nDCG@5':>7} {'MRR':>5}")
    for name, (p3, ndcg, mrr) in totals.items():
        print(f"{name:8} {p3:5.2f} {ndcg:7.2f} {mrr:5.2f}")


if __name__ == "__main__":
    main()
