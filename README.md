# Resume Screening System

Ranks PDF resumes against a job description using semantic similarity, and shows matched and missing skills in a Streamlit dashboard.

**Live demo:** https://sahana-sri-resume-screener24254768768e576745.streamlit.app


## Features

- Upload and rank multiple PDF resumes
- Semantic matching with `all-MiniLM-L6-v2` sentence embeddings
- Long documents split into chunks that fit the model
- Matched and missing skills for each candidate
- Dashboard with score gauge, heatmap and candidate comparison
- Evidence view showing the closest resume sentence for each job requirement
## Screenshots

![Ranking dashboard](docs/dashboard.png)

![Evidence view](docs/evidence.png)

## How It Works
1. Text is extracted from each PDF.
2. The job description and resumes are converted into normalized embeddings. Long texts are embedded in chunks and averaged by word count.
3. Resumes are ranked by cosine similarity to the job description.
4. Skills found in the job description are compared with those in each resume.

## Project Structure

```text
├── app.py                  # Streamlit app
├── dashboard_ui.py         # Dashboard components
├── evaluate.py             # Baseline evaluation
├── error_analysis.py       # Per-resume scores on hard cases
├── compare_models.py       # Embedding model comparison
├── compare_reranker.py     # Cross-encoder experiment
├── unseen_eval.py          # Test on unseen jobs
├── src/resume_screener/    # Parsing, embeddings, ranking, skills
└── tests/                  # Automated tests
```

## Installation

Requires Python 3.12. Commands are for Windows PowerShell, run from the project folder.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt pytest
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Testing

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Tests also run on GitHub Actions.

## Evaluation

Mean precision@2 on synthetic cases, with 4 poor and 2 good resumes per job. Random ranking averages 0.33.

| Method | Original (3 jobs) | Hard (3 jobs) | Unseen (6 jobs) |
|---|---|---|---|
| all-MiniLM-L6-v2 (used) | 0.83 | 0.33 | 0.25 |
| all-mpnet-base-v2 | 0.83 | 0.50 | 0.33 |
| bge-small-en-v1.5 | 0.67 | 0.50 | not tested |
| ms-marco cross-encoder | not tested | 0.00 | not tested |
| TF-IDF | 0.23 | 0.00 | not tested |
| Keyword counts | 0.23 | 0.00 | not tested |

`all-mpnet-base-v2` was not adopted: its unseen-set gain was one resume, below the threshold of two set before testing.

## Limitations

- The ranking rewards shared vocabulary and can place a resume that only mentions a skill above one showing hands-on work.
- The evaluation cases are small, synthetic and AI-written, so they do not measure real hiring performance.
- Scores should assist human review, not reject candidates.
- Ranking uses whole-document embedding similarity, which does not verify that a candidate has a skill. In a small synthetic test (1 job, 10 resumes), MiniLM placed none of the 3 strong resumes in its top 3, and a resume stating it had no ML experience ranked above all of them.

## Future Work

- Evaluate on a larger, human-labelled dataset
- Handle negated statements in ranking
- Add PDF screening reports (CSV export is already available)
- Validate the evidence similarity cut-off (currently 0.30) on labelled data

## Architecture

```mermaid
flowchart LR
    A[PDF or pasted resume] --> B[Text extraction]
    B --> C[Embeddings]
    J[Job description] --> C
    C --> D[Similarity ranking]
    B --> E[Skill matching]
    J --> E
    C --> F[Evidence view]
    D --> G[Streamlit dashboard]
    E --> G
    F --> G
```