import numpy as np


def calculate_similarity(
    job_embedding: np.ndarray,
    resume_embeddings: np.ndarray,
) -> np.ndarray:
    """
    Cosine similarity between one job embedding and many resume embeddings.

    Args:
        job_embedding: shape (D,) or (1, D).
        resume_embeddings: shape (N, D), or (D,) for a single resume.

    Returns:
        1D float32 array of shape (N,), values in [-1, 1].
        Zero-norm resume vectors (e.g. empty resumes) score 0.0.

    Raises:
        ValueError: if shapes are invalid, dimensions differ, values are
            not finite, or the job embedding has zero norm.
    """
    job = np.asarray(job_embedding, dtype=np.float32)
    resumes = np.asarray(resume_embeddings, dtype=np.float32)

    if job.ndim == 2 and job.shape[0] == 1:
        job = job[0]
    if job.ndim != 1 or job.size == 0:
        raise ValueError("Job embedding must represent exactly one document.")

    if resumes.ndim == 1:
        resumes = resumes.reshape(1, -1)
    if resumes.ndim != 2 or resumes.shape[0] == 0:
        raise ValueError("At least one resume embedding is required.")

    if job.shape[0] != resumes.shape[1]:
        raise ValueError(
            f"Embedding dimensions do not match: job has {job.shape[0]}, "
            f"resumes have {resumes.shape[1]}."
        )

    if not np.isfinite(job).all():
        raise ValueError("Job embedding contains invalid values.")
    if not np.isfinite(resumes).all():
        raise ValueError("Resume embeddings contain invalid values.")

    job_norm = np.linalg.norm(job)
    if job_norm == 0:
        raise ValueError("Job embedding has zero norm and cannot be compared.")

    denominators = np.linalg.norm(resumes, axis=1) * job_norm
    dot_products = resumes @ job

    scores = np.zeros_like(dot_products, dtype=np.float32)
    np.divide(dot_products, denominators, out=scores, where=denominators > 0)

    return np.clip(scores, -1.0, 1.0)