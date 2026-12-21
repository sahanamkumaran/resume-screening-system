"""Compare embedding ranking with a keyword baseline on made-up data.

Each job lists four poor resumes, then two good ones. The score is the share
of the top two results that are good matches.
"""

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from resume_screener.embeddings import generate_embeddings

CASES = [
    (
        "Machine learning intern: Python, NLP, model deployment.",
        [
            "Sales intern. Machine operator training and learning new products.",
            "Web developer using HTML, CSS and React.",
            "Python snake handler at a zoo, leading model animal care.",
            "Accountant skilled in tax filing and ledgers.",
        ],
        [
            "Built text classifiers with scikit-learn and served them as an API.",
            "Trained language models in Python and put them into production.",
        ],
    ),
    (
        "Frontend developer: React, JavaScript, responsive websites.",
        [
            "Chemistry lab assistant who documents reactions.",
            "Database administrator managing SQL backups.",
            "Website sales executive who is responsive to customer calls.",
            "Java developer writing banking batch jobs.",
        ],
        [
            "Created single-page apps with JSX that adapt to phone screens.",
            "Built a React shopping site using JavaScript and CSS.",
        ],
    ),
    (
        "Data analyst: SQL, dashboards, reporting business trends.",
        [
            "Car mechanic who reads dashboard warning lights.",
            "News reporter covering business trends.",
            "Graphic designer creating posters and logos.",
            "Network technician installing routers.",
        ],
        [
            "Wrote database queries and built Power BI charts for managers.",
            "Summarised monthly sales figures in Excel and Tableau views.",
        ],
    ),
]


def top_two_precision(scores):
    best = sorted(range(len(scores)), key=lambda i: -scores[i])[:2]
    return sum(i >= 4 for i in best) / 2


def main():
    totals = {"Embeddings": 0.0, "Keywords": 0.0}
    for job, poor, good in CASES:
        texts = [job, *poor, *good]
        vectors = generate_embeddings(texts)
        words = CountVectorizer(stop_words="english").fit_transform(texts)
        results = {
            "Embeddings": top_two_precision(vectors[1:] @ vectors[0]),
            "Keywords": top_two_precision(cosine_similarity(words[:1], words[1:])[0]),
        }
        print(job, results)
        for method, value in results.items():
            totals[method] += value / len(CASES)
    for method, value in totals.items():
        print(f"{method}: mean precision@2 = {value:.2f}")


if __name__ == "__main__":
    main()
