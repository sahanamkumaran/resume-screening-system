"""Find the resume sentence closest to each job requirement."""

import re

from resume_screener import embeddings

MIN_WORDS = 3
MIN_SIMILARITY = 0.30  # a rough cut-off, not validated
NO_EVIDENCE = "No clear evidence found."
# The second lookbehind keeps "B.E." and "e.g." from ending a sentence.
_BREAKS = re.compile(
    r"[•▪●◦]|;|(?<=[.!?])(?<!\.[A-Za-z]\.)\s+|\n(?=\s*[A-Z*\-])"
)
_SKILL_LIST = re.compile(r"^(technical |key )?skills\s*[:\-–]", re.IGNORECASE)
_LEAD_IN = re.compile(
    r"^(we need|we are looking for|looking for)\s+", re.IGNORECASE
)
_BULLET = re.compile(r"^[ \t]*(?:[-*•▪●◦]|\d+[.)])[ \t]+(.+)$", re.MULTILINE)
# A line ending in a comma or a linking word continues on the next line.
_WRAPPED = re.compile(
    r"(,|\b(?:a|an|the|and|or|of|to|with|using|for|in|on|that))"
    r"[ \t]*\r?\n[ \t]*(?![ \t•▪●◦*\-])"
)


def split_sentences(text: str) -> list[str]:
    """Split text into sentences and bullet points."""
    text = _WRAPPED.sub(r"\1 ", text)
    parts = (" ".join(part.split()).strip(" -*") for part in _BREAKS.split(text))
    return [part for part in parts if any(c.isalnum() for c in part)]


def split_requirements(job: str) -> list[str]:
    """Return bullet points if there are any, otherwise the sentences.

    Headings ending in a colon are skipped. A one-line description is split
    at commas.
    """
    bullets = _BULLET.findall(_WRAPPED.sub(r"\1 ", job))
    if bullets:
        return [" ".join(bullet.split()) for bullet in bullets]

    parts = [p for p in split_sentences(job) if not p.endswith(":")]
    if len(parts) != 1:
        return parts
    line = _LEAD_IN.sub("", parts[0])
    items = [p.strip(" .") for p in re.split(r"[:,]", line)]
    # "SQL and Docker" ends a list; longer phrases stay whole.
    if "," in line:
        pair = items[-1].split(" and ")
        if len(pair) == 2 and all(1 <= len(p.split()) <= 2 for p in pair):
            items[-1:] = pair
    return [item for item in items if item]


def find_evidence(job: str, resume: str) -> list[tuple[str, str, float]]:
    """Return (requirement, closest resume sentence, similarity) rows."""
    requirements = split_requirements(job)
    sentences = [s for s in split_sentences(resume) if not _SKILL_LIST.match(s)]
    sentences = [s for s in sentences if len(s.split()) >= MIN_WORDS] or sentences
    if not requirements or not sentences:
        return []

    vectors = embeddings.generate_embeddings([*requirements, *sentences])
    scores = vectors[: len(requirements)] @ vectors[len(requirements) :].T
    return [
        (
            requirement,
            sentences[row.argmax()] if row.max() >= MIN_SIMILARITY else NO_EVIDENCE,
            float(row.max()),
        )
        for requirement, row in zip(requirements, scores)
    ]