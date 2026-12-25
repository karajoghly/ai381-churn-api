"""Text normalisation shared by the retriever, the guardrails and the evaluation."""

import re
import unicodedata

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫", "01234567890123456789.")
_LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"})
_MARKS = re.compile(r"[\u064b-\u0652\u0670\u0640\u200b-\u200f\u202a-\u202e\u2066-\u2069]")


def normalize(text: str) -> str:
    """Lowercase, ASCII digits, and one spelling per Arabic letter family."""
    text = unicodedata.normalize("NFKC", text).translate(_DIGITS)
    text = _MARKS.sub("", text).translate(_LETTERS).lower()
    return re.sub(r"\s+", " ", text).strip()


def numbers(text: str) -> set[float]:
    return {float(n) for n in re.findall(r"\d+(?:\.\d+)?", normalize(text))}


def is_arabic(text: str) -> bool:
    arabic = len(re.findall(r"[\u0600-\u06ff]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    return arabic > latin
