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

Ranking was tested on synthetic data: 6 job descriptions, each with 6 short resumes (2 relevant). The metric is mean precision@2.

| Method | Original (3 jobs) | Hard (3 jobs) |
|---|---|---|
| Embeddings | 0.83 | 0.33 |
| TF-IDF | 0.23 | 0.00 |
| Keywords | 0.23 | 0.00 |
| Random (expected) | 0.33 | 0.33 |

### Limitations

- On hard cases, embeddings did no better than random. Resumes that reuse the job's words, such as a recruiter or course seller, can mislead the ranking.
- The data is small, synthetic and not independently labelled, so these numbers do not predict real-world performance.
- Skill coverage only matches keywords from a fixed list.
- This tool must not be used to make hiring decisions.

