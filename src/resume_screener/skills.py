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
    "SQL": ["sql", "mysql", "postgresql"],
    "Git": ["git", "github"],
    "Machine Learning": ["machine learning"],
    "Deep Learning": ["deep learning"],
    "NLP": ["nlp", "natural language processing"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Streamlit": ["streamlit"],
    "Docker": ["docker"],
    "AWS": ["aws", "amazon web services"],
    "Model Deployment": ["deploying models", "model deployment", "deployed model"],
    "Data Analysis": ["data analysis", "data analytics"],
    "REST API": ["rest api", "rest apis"],
}


def find_skills(text: str) -> set[str]:
    """Return the listed skills mentioned in the text."""
    lowered = " ".join(text.lower().split())
    return {
        skill
        for skill, aliases in SKILLS.items()
        if any(
            re.search(rf"(?<![\w+]){re.escape(alias)}(?![\w+])", lowered)
            for alias in aliases
        )
    }
