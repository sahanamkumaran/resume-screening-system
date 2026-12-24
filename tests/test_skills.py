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


@pytest.mark.parametrize(
    "text, expected",
    [
        ("No experience in Python or SQL.", set()),
        ("Never used AWS, Docker", set()),
        ("Python: none", set()),
        ("I want to learn Docker.", set()),
        ("excel at react to incidents", set()),
        ("No Java, but strong Python.", {"Python"}),
        ("Without supervision, built Python tools", {"Python"}),
        ("No formal training. Python developer", {"Python"}),
        ("Never used Java, and built Python apps", {"Python"}),
        ("Node.js and 500 ml bottles", {"Node.js"}),
        ("JS, k8s, ML and AI",
         {"JavaScript", "Kubernetes", "Machine Learning", "Artificial Intelligence"}),
    ],
)
def test_difficult_mentions(text, expected):
    assert find_skills(text) == expected
