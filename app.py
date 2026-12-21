"""Streamlit interface for the resume screener."""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from resume_screener.embeddings import EmbeddingError, generate_embeddings

st.title("Resume Screening System")

job_description = st.text_area("Enter Job Description")
resume_text = st.text_area("Paste Resume Content")

if st.button("Match Resume"):
    if not job_description.strip() or not resume_text.strip():
        st.warning("Enter both a job description and a resume.")
    else:
        try:
            with st.spinner("Comparing..."):
                job, resume = generate_embeddings([job_description, resume_text])
        except EmbeddingError as exc:
            st.error(str(exc))
        else:
            st.success(f"Semantic similarity: {float(job @ resume):.2f}")
            st.caption(
                "Higher means the texts are more alike. This is not a hiring "
                "decision or a probability of being qualified."
            )