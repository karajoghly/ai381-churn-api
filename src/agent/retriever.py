"""Small bilingual retriever: TF-IDF over the sections of kb/*.md.

Why not embeddings? The set is about 20 short sections, and an embedding model would
need another 0.5 GB of RAM. Character n-grams also cope with Arabic prefixes (ال، و، ب).
The trade-off: it matches wording, not meaning, so a paraphrase with no shared words
is missed.
"""

from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from src.agent.text import is_arabic, normalize

KB_DIR = Path(__file__).resolve().parents[2] / "kb"


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    score: float = 0.0


def load_chunks(kb_dir: Path = KB_DIR) -> list[Chunk]:
    chunks = []
    for path in sorted(kb_dir.glob("*.md")):
        for section in path.read_text(encoding="utf-8").split("\n## ")[1:]:
            title, _, body = section.partition("\n")
            chunks.append(Chunk(f"{path.stem}#{title.strip()}", f"{title}: {body.strip()}"))
    if not chunks:
        raise FileNotFoundError(f"No documents in {kb_dir}")
    return chunks


class Retriever:
    """min_score: unrelated questions score up to about 0.15, real ones from about 0.3."""

    def __init__(self, kb_dir: Path = KB_DIR, min_score: float = 0.18):
        self.chunks = load_chunks(kb_dir)
        self.min_score = min_score
        self._tfidf = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, preprocessor=normalize
        )
        self._matrix = self._tfidf.fit_transform([c.text for c in self.chunks])

    def search(self, query: str, k: int = 3) -> list[Chunk]:
        if k <= 0:
            return []
        scores = (self._matrix @ self._tfidf.transform([query]).T).toarray().ravel()
        prefix = "ar_" if is_arabic(query) else "en_"
        ranked = sorted(zip(scores, self.chunks, strict=True), key=lambda p: -p[0])
        hits = [
            Chunk(c.id, c.text, round(float(s), 4))
            for s, c in ranked
            if s >= self.min_score and c.id.startswith(prefix)
        ]
        # Sections that match much worse than the best one only distract a small model.
        return [h for h in hits[:k] if h.score >= 0.5 * hits[0].score]
