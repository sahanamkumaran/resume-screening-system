"""Rank several resumes against one job description."""

import pandas as pd

from resume_screener import embeddings
from resume_screener.ranking import rank_candidates


def score_resumes(job: str, resumes: dict[str, str]) -> pd.DataFrame:
    """Return resumes ordered by similarity to the job description."""
    vectors = embeddings.generate_embeddings([job, *resumes.values()])
    return rank_candidates(list(resumes), vectors[1:] @ vectors[0])