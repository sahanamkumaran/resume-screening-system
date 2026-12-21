import numpy as np
from streamlit.testing.v1 import AppTest

from resume_screener import embeddings
from resume_screener.skills import find_skills


def run_app(job, resume):
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    app.text_area[0].input(job)
    app.text_area[1].input(resume)
    return app.button[0].click().run()


def test_skills_use_whole_words():
    assert find_skills("JavaScript and GitHub") == {"JavaScript", "Git"}


def test_empty_input_shows_warning():
    app = run_app("", "")
    assert len(app.warning) == 1
    assert len(app.metric) == 0


def test_dashboard_is_shown(monkeypatch):
    monkeypatch.setattr(
        embeddings,
        "generate_embeddings",
        lambda texts: np.array([[1.0, 0.0]] * len(texts)),
    )
    app = run_app("Python and SQL", "Python developer")
    assert not app.exception
    assert app.metric[0].value == "1"
    assert app.metric[2].value == "50%"
