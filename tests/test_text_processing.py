import pytest

from resume_screener.text_processing import clean_text


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Skilled in Python.", "skilled in python"),
        ("C++, C#, .NET, Node.js.", "c++ c# .net node.js"),
        ("Résumé", "resume"),
        ("devel-\nopment", "development"),
        ("Call +91 98765 43210 now", "call now"),
        ("2020 - 2024", "2020 2024"),
        ("a@b.com github.com/user https://x.io", ""),
        ("#1 rank", "1 rank"),
        ("   ", ""),
    ],
)
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


def test_rejects_non_string():
    with pytest.raises(TypeError):
        clean_text(None)