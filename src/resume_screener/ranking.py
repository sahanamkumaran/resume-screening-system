
import numpy as np
import pandas as pd


def rank_candidates(
    candidate_names: list[str],
    similarity_scores: np.ndarray,
) -> pd.DataFrame:
    """
    Rank candidates by semantic similarity score.

    Highest matching candidate receives rank 1.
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
        isinstance(name, str) and name.strip()
        for name in candidate_names
    ):
        raise ValueError("Every candidate must have a valid name.")

    results = pd.DataFrame({
        "candidate": candidate_names,
        "similarity_score": scores,
    })

    results["match_percentage"] = (
        results["similarity_score"].clip(0, 1) * 100
    ).round(2)

    results = results.sort_values(
        by="similarity_score",
        ascending=False,
        kind="stable",
    ).reset_index(drop=True)

    results.insert(0, "rank", range(1, len(results) + 1))

    return results
