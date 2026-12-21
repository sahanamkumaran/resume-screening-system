"""Streamlit interface for the resume screener."""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from resume_screener.embeddings import EmbeddingError, generate_embeddings
from resume_screener.pdf_parser import extract_text_from_pdf
from resume_screener.screening import score_resumes

st.title("Resume Screening System")

job_description = st.text_area("Enter Job Description")
resume_text = st.text_area("Paste Resume Content")
files = st.file_uploader(
    "Or upload PDF resumes to rank", type="pdf", accept_multiple_files=True
)

if st.button("Match Resume"):
    if not job_description.strip() or not (files or resume_text.strip()):
        st.warning("Enter a job description and at least one resume.")
        st.stop()

    try:
        if files:
            resumes = {}
            for file in files:
                if file.name in resumes:
                    st.warning(f"Skipped duplicate file name: {file.name}")
                    continue
                try:
                    resumes[file.name] = extract_text_from_pdf(file.getvalue())
                except ValueError as exc:
                    st.warning(f"Skipped {file.name}: {exc}")
            if not resumes:
                st.stop()
            with st.spinner("Comparing..."):
                table = score_resumes(job_description, resumes)
            st.dataframe(
                table[["rank", "candidate", "similarity_score"]], hide_index=True
            )
        else:
            with st.spinner("Comparing..."):
                job, resume = generate_embeddings([job_description, resume_text])
            st.success(f"Semantic similarity: {float(job @ resume):.2f}")
    except EmbeddingError as exc:
        st.error(str(exc))
    else:
        st.caption(
            "Higher means the texts are more alike. This is not a hiring "
            "decision or a probability of being qualified."
        )