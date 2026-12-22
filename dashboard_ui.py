"""Score gauge and skill heatmap for the resume screener."""

from html import escape

import streamlit as st

STYLE = """<style>
.hero{display:flex;gap:28px;align-items:center;flex-wrap:wrap;margin:8px 0 24px}
.gauge{width:180px;height:90px;overflow:hidden}
.dial{width:180px;height:180px;border-radius:50%;
 mask:radial-gradient(circle,transparent 62px,#000 63px);
 -webkit-mask:radial-gradient(circle,transparent 62px,#000 63px)}
.score{font-size:2rem;font-weight:700}
.heat{overflow-x:auto;margin-bottom:24px}
.heat table{border-collapse:separate;border-spacing:3px}
.heat th,.heat td{padding:8px 12px;text-align:center;border:0}
.yes{background:#1f9d73;color:#fff}
.no{background:#8f2442;color:#fff}
</style>"""


def render_dashboard(cands, job_title="Ranked candidates"):
    """Show the top candidate's gauge and a candidates-by-skills heatmap."""
    if not cands:
        return
    top = cands[0]
    fill = max(0.0, min(top["score"], 100.0)) * 1.8

    st.markdown(STYLE, unsafe_allow_html=True)
    st.subheader(job_title)
    st.markdown(
        '<div class="hero"><div class="gauge"><div class="dial" style="background:'
        f"conic-gradient(from 270deg,#2fbf8f {fill}deg,#2a3346 {fill}deg 180deg,"
        'transparent 180deg)"></div></div><div>'
        f'<div class="score">{top["score"]:.0f}% text similarity</div>'
                f"<div>Top ranked: {escape(top['name'])}</div>"
        f"<div>{len(top['matched'])} of {len(top['matched']) + len(top['missing'])}"
        " listed skills found</div></div></div>",
        unsafe_allow_html=True,
    )

    skills = sorted(set(top["matched"]) | set(top["missing"]))
    if not skills:
        return
    head = "".join(f"<th>{escape(s)}</th>" for s in skills)
    rows = ""
    for cand in cands:
        cells = "".join(
            '<td class="yes">Yes</td>'
            if s in cand["matched"]
            else '<td class="no">No</td>'
            for s in skills
        )
        rows += f"<tr><th>{escape(cand['name'])}</th>{cells}</tr>"
    st.markdown(
        f'<div class="heat"><table><tr><th>Candidate</th>{head}</tr>{rows}</table></div>',
        unsafe_allow_html=True,
    )