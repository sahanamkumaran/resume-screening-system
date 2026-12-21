"""Text normalization for resumes and job descriptions."""

import re
import unicodedata

_HYPHEN_BREAK = re.compile(r"(?<=[a-z])-[ \t]*\r?\n[ \t]*(?=[a-z])")
_EMAIL = re.compile(r"\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b")
_URL = re.compile(r"(?:https?://|www\.|\b(?:linkedin|github)\.com/)\S*")
_PHONE = re.compile(r"(?<![\w+])\+?\(?\d[\d ().-]{8,}\d(?!\w)")
_UNSUPPORTED = re.compile(r"[^a-z0-9+#.\s]")
_STRAY_SYMBOL = re.compile(r"(?<![a-z0-9+#])[+#]+")
_TRAILING_DOT = re.compile(r"\.(?![a-z0-9])")
_WHITESPACE = re.compile(r"\s+")


def _drop_phone(match: re.Match) -> str:
    """Remove only matches with 10+ digits, so year ranges survive."""
    digits = sum(char.isdigit() for char in match.group())
    return " " if digits >= 10 else match.group()


def _strip_accents(text: str) -> str:
    """Fold accented letters and ligatures to their plain forms."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def clean_text(text: str) -> str:
    """
    Normalize resume or job description text for matching.

    Keeps technical terms such as C++, C#, .NET and Node.js.
    Removes emails, URLs and phone numbers.

    Raises:
        TypeError: If text is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")

    text = _strip_accents(text).casefold().replace("\u00ad", "")
    text = _HYPHEN_BREAK.sub("", text)
    text = _EMAIL.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _PHONE.sub(_drop_phone, text)
    text = _UNSUPPORTED.sub(" ", text)
    text = _STRAY_SYMBOL.sub(" ", text)
    text = _TRAILING_DOT.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()