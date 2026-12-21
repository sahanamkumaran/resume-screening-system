import numpy as np
from streamlit.testing.v1 import AppTest

from resume_screener import embeddings


def run_app(job, resume):
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    app.text_area[0].input(job)
    app.text_area[1].input(resume)
    return app.button[0].click().run()


def test_empty_input_shows_warning():
    app = run_app("", "")
    assert len(app.warning) == 1
    assert len(app.success) == 0


def test_similarity_is_shown(monkeypatch):
    monkeypatch.setattr(
        embeddings, "generate_embeddings", lambda texts: np.array([[1.0, 0.0]] * 2)
    )
    app = run_app("Python developer", "Python developer")
    assert "1.00" in app.success[0].value