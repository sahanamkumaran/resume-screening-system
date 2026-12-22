# Resume Screening System

![tests](https://github.com/sahanamkumaran/resume-screening-system/actions/workflows/tests.yml/badge.svg)

Ranks resumes against a job description using sentence embeddings, and shows which listed skills each resume mentions.

**Live demo:** https://sahana-sri-resume-screener24254768768e576745.streamlit.app
(the app may be asleep; click the button to wake it)

![Dashboard showing summary cards, similarity gauge and skill heatmap](dashboard.png)

## Features
- Ranks multiple PDF resumes, or pasted text, by semantic similarity
- Shows a similarity gauge for the top-ranked resume
- Shows a heatmap of matched and missing skills
- Compares candidates side by side
- Exports the ranking as CSV

## Architecture

```mermaid
flowchart LR
    A[PDF resumes] --> B[Text extraction]
    P[Pasted resume] --> C
    J[Job description] --> C[Chunking and embeddings]
    B --> C
    C --> D[Cosine similarity ranking]
    J --> E[Skill keyword matching]
    B --> E
    P --> E
    D --> F[Streamlit dashboard]
    E --> F
```

1. Text is extracted from each PDF with `pypdf`.
2. Long documents are split into overlapping chunks that fit the model.
3. `all-MiniLM-L6-v2` embeds the chunks, which are combined into one vector per document.
4. Resumes are ranked by cosine similarity to the job description.
5. Skill coverage is calculated separately, by matching keywords from a fixed list.

## Project structure

| Path | Purpose |
|---|---|
| `app.py` | Streamlit app |
| `dashboard_ui.py` | Gauge and skill heatmap |
| `src/resume_screener/` | Parsing, embeddings, ranking and skill matching |
| `tests/` | Automated tests, run by GitHub Actions |
| `evaluate.py` | Ranking evaluation against baselines |

## Run locally
Requires Python 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS/Linux (use instead of the line above)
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

The hard cases were written to mislead word matching.

## Limitations

- On hard cases, embeddings did no better than random. Resumes that reuse the job's words, such as a recruiter or course seller, can mislead the ranking.
- The data is small, synthetic and not independently labelled, so these numbers do not predict real-world performance.
- Skill coverage only matches keywords from a fixed list.
- Scanned, image-only PDFs may not yield readable text.
- This tool must not be used to make hiring decisions.