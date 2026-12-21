
import numpy as np
import pytest

from src.resume_screener.matching import calculate_similarity


def test_calculate_similarity_returns_correct_scores():
    job = np.array([1.0, 0.0])
    resumes = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
    ])

    scores = calculate_similarity(job, resumes)

    np.testing.assert_allclose(
        scores,
        [1.0, 0.0, -1.0],
        atol=1e-6,
    )


def test_calculate_similarity_accepts_single_resume():
    job = np.array([1.0, 0.0])
    resume = np.array([1.0, 0.0])

    scores = calculate_similarity(job, resume)

    assert scores.shape == (1,)
    assert scores[0] == pytest.approx(1.0)


def test_calculate_similarity_rejects_multiple_job_documents():
    job = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
    ])
    resumes = np.array([[1.0, 0.0]])

    with pytest.raises(ValueError):
        calculate_similarity(job, resumes)


def test_calculate_similarity_rejects_empty_resumes():
    job = np.array([1.0, 0.0])
    resumes = np.empty((0, 2))

    with pytest.raises(ValueError):
        calculate_similarity(job, resumes)


def test_calculate_similarity_rejects_dimension_mismatch():
    job = np.array([1.0, 0.0])
    resumes = np.array([[1.0, 0.0, 1.0]])

    with pytest.raises(ValueError):
        calculate_similarity(job, resumes)


def test_calculate_similarity_rejects_nan_values():
    job = np.array([1.0, np.nan])
    resumes = np.array([[1.0, 0.0]])

    with pytest.raises(ValueError):
        calculate_similarity(job, resumes)


def test_zero_job_vector_raises():
    with pytest.raises(ValueError, match='zero norm'):
        calculate_similarity(np.zeros(2), np.ones((1, 2)))
