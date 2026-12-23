"""Keyword-based skill matching against a fixed list."""

import re

SKILLS = {
    "Python": ["python"],
    "Java": ["java"],
    "C++": ["c++"],
    "JavaScript": ["javascript"],
    "HTML": ["html"],
    "CSS": ["css"],
    "React": ["react", "react.js"],
    "Node.js": ["node.js", "nodejs"],
    "SQL": ["sql", "mysql", "postgresql", "postgres"],
    "Git": ["git", "github"],
    "Machine Learning": ["machine learning"],
    "Deep Learning": ["deep learning"],
    "NLP": ["nlp", "natural language processing"],
    "scikit-learn": ["scikit-learn", "scikit learn", "sklearn"],
    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Streamlit": ["streamlit"],
    "Docker": ["docker"],
    "AWS": ["aws", "amazon web services"],
    "Model Deployment": ["deploying models", "model deployment", "deployed model"],
    "Data Analysis": ["data analysis", "data analytics"],
    "REST API": ["rest api", "rest apis", "rest-api", "rest-apis"],
}

# A negation up to three words before a skill, on the same line.
_NEGATION = re.compile(
    r"(?:\b(?:no|not|never|without|lack of|lacks|lacking)|n't)"
    r"(?! only| limited)(?:[ \t]+[a-z]+){0,3}[ \t]+$"
)


def _is_claimed(alias: str, text: str) -> bool:
    """Return True if the alias appears at least once without a negation."""
    words = r"\s+".join(re.escape(word) for word in alias.split())
    return any(
        not _NEGATION.search(text[: match.start()])
        for match in re.finditer(rf"(?<![\w+]){words}(?![\w+])", text)
    )


def find_skills(text: str) -> set[str]:
    """Return the listed skills mentioned in the text, skipping negated ones."""
    lowered = text.lower()
    return {
        skill
        for skill, aliases in SKILLS.items()
        if any(_is_claimed(alias, lowered) for alias in aliases)
    }