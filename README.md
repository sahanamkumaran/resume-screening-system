# Resume Screening System

![tests](https://github.com/sahanamkumaran/resume-screening-system/actions/workflows/tests.yml/badge.svg)

Ranks resumes against a job description using sentence embeddings.

**Live demo:** https://sahana-sri-resume-screener24254768768e576745.streamlit.app

## Features
- Ranks multiple PDF resumes by semantic similarity
- Shows matched and missing skills for each candidate
- Compares candidates side by side
- Exports the ranking as CSV

## How it works
1. Text is extracted from each PDF with `pypdf`.
2. Long documents are split into overlapping chunks that fit the model.
3. `all-MiniLM-L6-v2` embeds the chunks, which are combined into one vector per document.
4. Resumes are ranked by cosine similarity to the job description.
5. Skill coverage is calculated separately, by matching keywords from a fixed list.

## Run locally
Requires Python 3.12.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Run the tests:

```bash
pip install pytest
python -m pytest
```

## Evaluation
`evaluate.py` uses 3 job descriptions with 6 made-up resumes each (2 labelled good). Precision@2 is the share of the top 2 results that are good matches.

| Method | Mean precision@2 |
|---|---|
| Sentence embeddings | 0.83 |
| Keyword (word count) baseline | 0.17 |

This is a small sanity check, not proof of real-world accuracy. The author of the examples also wrote the labels, and the examples include deliberate keyword traps that disadvantage the baseline.

## Limitations
- Similarity is not a probability that a candidate is qualified.
- Skill matching ignores context ("no Python experience" still counts as Python) and misses some wording ("served it with Streamlit" is not counted as deployment).
- Scanned, image-only PDFs are not supported.
- Bias has not been tested. Do not use it to make hiring decisions.
- Do not upload real personal data to the public demo.
