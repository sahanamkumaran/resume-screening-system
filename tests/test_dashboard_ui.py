from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = str(Path(__file__).resolve().parents[1])


def render(cands):
    script = f"""
import sys
sys.path.insert(0, {ROOT!r})
from dashboard_ui import render_dashboard
render_dashboard({cands!r})
"""
    app = AppTest.from_string(script).run()
    assert not app.exception
    return " ".join(m.value for m in app.markdown)


def candidate(matched, missing, name="a.pdf"):
    return {"name": name, "score": 42.0, "matched": matched, "missing": missing}


def test_shows_score_and_heatmap():
    html = render([candidate(["Python"], ["Docker"])])
    assert "42% text similarity" in html
    assert '<td class="yes">Yes</td>' in html
    assert '<td class="no">No</td>' in html


def test_no_heatmap_without_skills():
    assert "<table>" not in render([candidate([], [])])


def test_file_name_is_escaped():
    html = render([candidate(["Python"], [], name="<b>.pdf")])
    assert "&lt;b&gt;.pdf" in html
    assert "<b>.pdf" not in html


def test_no_candidates_renders_nothing():
    assert render([]) == ""