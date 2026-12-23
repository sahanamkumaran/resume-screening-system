"""Streamlit dashboard for the resume screener."""

import sys
from html import escape
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from resume_screener.embeddings import EmbeddingError
from resume_screener.evidence import find_evidence
from resume_screener.pdf_parser import extract_text_from_pdf
from resume_screener.screening import score_resumes
from resume_screener.skills import find_skills
from dashboard_ui import render_dashboard


def badges(skills, color):
    return " ".join(f":{color}-badge[{s}]" for s in sorted(skills)) or "None"


st.set_page_config(page_title="Resume Screening System", layout="wide")
st.title("Resume Screening System")

with st.sidebar:
    job = st.text_area("Job Description", height=200)
    pasted = st.text_area("Paste Resume Content (optional)")
    files = st.file_uploader("PDF resumes", type="pdf", accept_multiple_files=True)
    clicked = st.button("Match Resume", type="primary")

if clicked:
    st.session_state.pop("screening", None)
    resumes = {}
    if pasted.strip():
        resumes["Pasted resume"] = pasted
    for file in files or []:
        if file.name in resumes:
            st.warning(f"Skipped duplicate file name: {file.name}")
            continue
        try:
            resumes[file.name] = extract_text_from_pdf(file.getvalue())
        except ValueError as exc:
            st.warning(f"Skipped {file.name}: {exc}")

    if not job.strip() or not resumes:
        st.warning("Enter a job description and at least one readable resume.")
    else:
        try:
            with st.spinner("Comparing..."):
                table = score_resumes(job, resumes)
        except EmbeddingError as exc:
            st.error(str(exc))
        else:
            required = find_skills(job)
            found = {n: find_skills(t) & required for n, t in resumes.items()}
            table["coverage"] = [
                round(100 * len(found[n]) / len(required)) if required else None
                for n in table["candidate"]
            ]
            st.session_state["screening"] = (table, required, found, job, resumes)

if "screening" not in st.session_state:
    st.info("Add a job description and resumes in the sidebar.")
    st.stop()

table, required, found, screened_job, resumes = st.session_state["screening"]
names = list(table["candidate"])
cands = [
    {
        "name": row["candidate"],
        "score": float(row["match_percentage"]),
        "matched": sorted(found[row["candidate"]]),
        "missing": sorted(required - found[row["candidate"]]),
    }
    for _, row in table.iterrows()
]

first, second, third = st.columns(3)
first.metric("Resumes screened", len(names))
second.metric("Most similar resume", names[0])
third.metric(
    "Average skill coverage",
    f"{table['coverage'].mean():.0f}%" if required else "n/a",
)

render_dashboard(cands, job_title="Ranked candidates")

ranking, details, evidence, compare = st.tabs(
    ["Ranking", "Candidate", "Evidence", "Compare"]
)

with ranking:
    view = table[["rank", "candidate", "similarity_score", "coverage"]]
    st.dataframe(
        view,
        hide_index=True,
        column_config={
            "similarity_score": st.column_config.NumberColumn(
                "Similarity", format="%.2f"
            ),
            "coverage": st.column_config.ProgressColumn(
                "Skill coverage", format="%d%%", min_value=0, max_value=100
            ),
        },
    )
    export = view.copy()
    export["candidate"] = [
        f"'{n}" if n.startswith(("=", "+", "-", "@")) else n for n in names
    ]
    st.download_button(
        "Download CSV", export.to_csv(index=False), "ranking.csv", "text/csv"
    )

with details:
    name = st.selectbox("Candidate", names)
    if required:
        st.markdown("**Matched skills:** " + badges(found[name], "green"))
        st.markdown("**Missing skills:** " + badges(required - found[name], "red"))
    else:
        st.info("No listed skills were found in the job description.")

with evidence:
    person = st.selectbox("Show evidence for", names)
    try:
        rows = find_evidence(screened_job, resumes[person])
    except EmbeddingError as exc:
        st.error(str(exc))
        rows = []
    st.caption("The closest sentence is not proof that a requirement is met.")
    for requirement, sentence, score in rows:
        st.markdown(
            f"<div><b>{escape(requirement)}</b><br>{escape(sentence)}<br>"
            f"<small>similarity {score:.2f}</small></div>",
            unsafe_allow_html=True,
        )
        st.divider()

with compare:
    chosen = st.multiselect("Candidates to compare", names, default=names[:3])
    if chosen and required:
        st.dataframe(
            [
                {"Skill": s, **{n: "Yes" if s in found[n] else "No" for n in chosen}}
                for s in sorted(required)
            ],
            hide_index=True,
        )

st.caption(
    "Ranking uses text similarity. Skill coverage checks keywords from a fixed "
    "list. Neither is a hiring decision."
)