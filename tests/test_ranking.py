import numpy as np
import pytest

from resume_screener import screening
from resume_screener.ranking import rank_candidates


def test_ranks_by_score_with_ties():
    result = rank_candidates(["a", "b", "c"], [0.2, 0.9, 0.9])
    assert list(result["candidate"]) == ["b", "c", "a"]
    assert list(result["rank"]) == [1, 1, 3]


def test_negative_score_is_clipped_only_in_percentage():
    result = rank_candidates(["a"], [-0.5])
    assert result["similarity_score"][0] == -0.5
    assert result["match_percentage"][0] == 0


def test_top_n():
    assert len(rank_candidates(["a", "b"], [1, 0], top_n=1)) == 1
    with pytest.raises(ValueError):
        rank_candidates(["a"], [1], top_n=0)


@pytest.mark.parametrize(
    "names, scores",
    [
        (["a"], [[1]]),
        (["a"], [1, 2]),
        ([], []),
        (["a"], [np.nan]),
        ([" "], [1]),
        (["a", "a"], [1, 2]),
    ],
)
def test_invalid_input_is_rejected(names, scores):
    with pytest.raises(ValueError):
        rank_candidates(names, scores)


def test_score_resumes(monkeypatch):
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    monkeypatch.setattr(
        screening.embeddings, "generate_embeddings", lambda texts: vectors
    )
    result = screening.score_resumes("job", {"x.pdf": "x", "y.pdf": "y"})
    assert list(result["candidate"]) == ["y.pdf", "x.pdf"]
    

def test_names_are_returned_unchanged():
    result = rank_candidates([" cv.pdf"], [0.5])
    assert result["candidate"][0] == " cv.pdf"