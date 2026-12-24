import numpy as np

from resume_screener import embeddings, evidence


def test_one_line_job_is_split_at_commas():
    parts = evidence.split_requirements("Developer: Python, SQL.")
    assert parts == ["Developer", "Python", "SQL"]


def test_closest_sentence_is_returned(monkeypatch):
    def fake(texts):
        return np.array([[1.0, 0.0] if "API" in t else [0.0, 1.0] for t in texts])

    monkeypatch.setattr(embeddings, "generate_embeddings", fake)
    rows = evidence.find_evidence(
        "Know Python.\nBuild REST APIs.",
        "Built APIs with Flask. Played chess on weekends.",
    )
    assert rows[1] == ("Build REST APIs.", "Built APIs with Flask.", 1.0)


def test_skill_lists_are_not_evidence(monkeypatch):
    monkeypatch.setattr(
        embeddings, "generate_embeddings", lambda texts: np.ones((len(texts), 2))
    )
    rows = evidence.find_evidence(
        "Know Python.", "Skills: Python, SQL, Git.\nBuilt a chatbot in Python."
    )
    assert rows[0][1] == "Built a chatbot in Python."
    

def test_degree_abbreviation_stays_in_one_sentence():
    text = "B.E. in AI and Machine Learning. Built a chatbot."
    assert evidence.split_sentences(text) == [
        "B.E. in AI and Machine Learning.",
        "Built a chatbot.",
    ]
    

def test_wrapped_lines_are_joined():
    text = "Built a classifier using\nPython and deployed it on\nAWS servers."
    assert evidence.split_sentences(text) == [
        "Built a classifier using Python and deployed it on AWS servers."
    ]
    

def test_list_sentence_is_split_into_skills():
    parts = evidence.split_requirements("We need Python, SQL and Docker.")
    assert parts == ["Python", "SQL", "Docker"]

def test_only_bullets_are_requirements():
    job = "ML Engineer\n\nWe are hiring.\n\nRequirements:\n- Python skills\n- SQL"
    assert evidence.split_requirements(job) == ["Python skills", "SQL"]


def test_headings_are_skipped_without_bullets():
    job = "Requirements:\nKnow Python.\nBuild REST APIs."
    assert evidence.split_requirements(job) == ["Know Python.", "Build REST APIs."]
