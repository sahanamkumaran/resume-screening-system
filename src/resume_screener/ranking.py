import numpy as np
import pandas as pd


def rank_candidates(
    candidate_names: list[str],
    similarity_scores: np.ndarray,
    top_n: int | None = None,
) -> pd.DataFrame:
    """
    Rank candidates by semantic similarity score.

    Highest score gets rank 1. Candidates with equal scores (to 6 decimal
    places) share a rank, e.g. 1, 1, 3. Ties keep their input order.
    Negative scores show as 0% in match_percentage but keep their raw value
    in similarity_score.

    Args:
        candidate_names: unique, non-empty names (e.g. resume file names).
        similarity_scores: 1D array, one score per candidate.
        top_n: if given, return only the best top_n rows.

    Raises:
        ValueError: on empty, mismatched, non-finite or duplicate input,
            or if top_n is less than 1.
    """
    scores = np.asarray(similarity_scores, dtype=float)

    if scores.ndim != 1:
        raise ValueError("Similarity scores must be a 1D array.")

    if len(candidate_names) != len(scores):
        raise ValueError(
            "Candidate names and similarity scores must have equal lengths."
        )

    if len(candidate_names) == 0:
        raise ValueError("At least one candidate is required.")

    if not np.isfinite(scores).all():
        raise ValueError("Similarity scores must be finite.")

    if not all(
        isinstance(name, str) and name.strip() for name in candidate_names
    ):
        raise ValueError("Every candidate must have a valid name.")

    names = [name.strip() for name in candidate_names]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Duplicate candidate names: {duplicates}")

    if top_n is not None and top_n < 1:
        raise ValueError("top_n must be at least 1.")

    results = pd.DataFrame({
        "candidate": names,
        "similarity_score": scores,
    })

    results["rank"] = (
        results["similarity_score"]
        .round(6)
        .rank(method="min", ascending=False)
        .astype(int)
    )

    results["match_percentage"] = (
        results["similarity_score"].clip(0, 1) * 100
    ).round(2)

    results = (
        results.sort_values(by="rank", kind="stable")
        .reset_index(drop=True)
        [["rank", "candidate", "similarity_score", "match_percentage"]]
    )

    if top_n is not None:
        results = results.head(top_n)

    return results
