import pytest

from resume_screener.skills import find_skills


@pytest.mark.parametrize(
    "text, expected",
    [
        ("I have no Python experience and never used Docker.", set()),
        ("I haven't used AWS.", set()),
        ("Not only Python but also SQL.", {"Python", "SQL"}),
        ("No backlogs\nPython developer", {"Python"}),
        ("No Java. Built apps in Python.", {"Python"}),
        ("Studied machine\nlearning", {"Machine Learning"}),
    ],
)
def test_negated_skills_are_skipped(text, expected):
    assert find_skills(text) == expected


def test_alternative_spellings_are_found():
    text = "Postgres, scikit learn and REST-APIs."
    assert find_skills(text) == {"SQL", "scikit-learn", "REST API"}
