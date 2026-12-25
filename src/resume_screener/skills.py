"""Keyword-based skill matching against a fixed list."""

import re

SKILLS = {
    "Python": ["python"],
    "Java": ["java"],
    "C++": ["c++"],
    "JavaScript": ["javascript", "js"],
    "HTML": ["html"],
    "CSS": ["css"],
    "React": ["react", "react.js"],
    "Node.js": ["node.js", "nodejs"],
    "SQL": ["sql", "mysql", "postgresql", "postgres"],
    "Git": ["git", "github"],
    "Machine Learning": ["machine learning", "ml"],
    "Deep Learning": ["deep learning"],
    "Artificial Intelligence": ["artificial intelligence", "ai"],
    "NLP": ["nlp", "natural language processing"],
    "scikit-learn": ["scikit-learn", "scikit learn", "sklearn"],
    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Streamlit": ["streamlit"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "AWS": ["aws", "amazon web services"],
    "Model Deployment": ["deploying models", "model deployment", "deployed model"],
    "Data Analysis": ["data analysis", "data analytics"],
    "REST API": ["rest api", "rest apis", "rest-api", "rest-apis"],
}


def _pattern(alias: str) -> str:
    """Build a whole-word regex for one alias."""
    body = r"\s+".join(re.escape(word) for word in alias.split())
    before, after = r"(?<![\w+])", r"(?![\w+])"
    if alias == "js":
        before = r"(?<![\w+.])"  # not the ending of "node.js"
    if alias == "ml":
        before += r"(?<!\d )"  # "500 ml" is a volume
    if alias == "react":
        after += r"(?!\s+to\b)"  # "react to incidents"
    return before + body + after


_ANY_SKILL = "|".join(
    _pattern(alias) for aliases in SKILLS.values() for alias in aliases
)
_FILLER = (
    "experience|experienced|knowledge|exposure|in|with|of|to|used|using|use|"
    "worked|on|any|prior|hands-on|a|an|the|or|and|nor"
)
# A negation followed only by filler words and other skills, on the same line.
_NEGATED_BEFORE = re.compile(
    r"(?:\b(?:no|not|never|without|lack of|lacks|lacking)\b|n't\b|"
    r"\b(?:want|wants|hope|hopes|plan|plans|eager) to learn\b)"
    rf"(?:[ \t]*[,/]|[ \t]+(?:(?:{_FILLER})\b|{_ANY_SKILL}))*[ \t]*$"
)
_NEGATED_AFTER = re.compile(r"[ \t]*[:\-][ \t]*(?:none|no|nil)\b")


def _is_claimed(alias: str, text: str) -> bool:
    """Return True if the alias appears at least once without a negation."""
    return any(
        not _NEGATED_BEFORE.search(text[: match.start()])
        and not _NEGATED_AFTER.match(text, match.end())
        for match in re.finditer(_pattern(alias), text)
    )


def find_skills(text: str) -> set[str]:
    """Return the listed skills mentioned in the text, skipping negated ones."""
    lowered = text.lower()
    return {
        skill
        for skill, aliases in SKILLS.items()
        if any(_is_claimed(alias, lowered) for alias in aliases)
    }
