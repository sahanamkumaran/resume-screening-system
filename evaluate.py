"""Compare embedding ranking with TF-IDF and keyword baselines on made-up data.

Each job lists four poor resumes, then two good ones. The score is the share
of the top two results that are good matches (ties are averaged).
"""

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from resume_screener.embeddings import generate_embeddings

ORIGINAL_CASES = [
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

HARD_CASES = [
    (
        "Backend developer: Python, REST APIs, SQL databases.",
        [
            "Recruiter hiring Python, REST API and SQL database developers.",
            "Taught an introductory Python course to school students.",
            "Manual tester clicking through screens and logging bugs.",
            "Designed app mockups in Figma for developers to build.",
        ],
        [
            "Wrote Flask services that store orders in PostgreSQL.",
            "Built server endpoints in Django and tuned slow queries.",
        ],
    ),
    (
        "DevOps engineer: Docker, Kubernetes, CI/CD pipelines.",
        [
            "Dock worker loading shipping containers onto trucks.",
            "Project coordinator who scheduled meetings for a DevOps team.",
            "Sales representative selling Docker and Kubernetes training.",
            "Android developer building mobile screens in Kotlin.",
        ],
        [
            "Automated build and release steps with GitHub Actions.",
            "Packaged services into containers and ran them on a cluster.",
        ],
    ),
    (
        "Computer vision engineer: image classification, deep learning, PyTorch.",
        [
            "Photographer who edits and classifies wedding images.",
            "Optometrist testing patients' vision and prescribing lenses.",
            "Analyst forecasting sales with linear regression in Excel.",
            "Wrote blog articles about deep learning and PyTorch news.",
        ],
        [
            "Trained convolutional networks to detect defects in product photos.",
            "Fine-tuned a ResNet to recognise plant diseases from leaf pictures.",
        ],
    ),
]


def top_two_precision(scores):
    cutoff = sorted(scores, reverse=True)[1]
    above = [i for i, s in enumerate(scores) if s > cutoff]
    tied = [i for i, s in enumerate(scores) if s == cutoff]
    hits = sum(i >= 4 for i in above)
    hits += (2 - len(above)) * sum(i >= 4 for i in tied) / len(tied)
    return hits / 2


def word_scores(vectorizer, texts):
    matrix = vectorizer.fit_transform(texts)
    return list(cosine_similarity(matrix[:1], matrix[1:])[0])


def evaluate(label, cases):
    totals = {"Embeddings": 0.0, "TF-IDF": 0.0, "Keywords": 0.0}
    print(f"\n{label}")
    for job, poor, good in cases:
        texts = [job, *poor, *good]
        vectors = generate_embeddings(texts)
        scores = {
            "Embeddings": list(vectors[1:] @ vectors[0]),
            "TF-IDF": word_scores(TfidfVectorizer(stop_words="english"), texts),
            "Keywords": word_scores(CountVectorizer(stop_words="english"), texts),
        }
        results = {m: top_two_precision(s) for m, s in scores.items()}
        print(job, {m: round(v, 2) for m, v in results.items()})
        for method, value in results.items():
            totals[method] += value / len(cases)
    for method, value in totals.items():
        print(f"{method}: mean precision@2 = {value:.2f}")


def main():
    evaluate("Original cases", ORIGINAL_CASES)
    evaluate("Hard cases", HARD_CASES)


if __name__ == "__main__":
    main()