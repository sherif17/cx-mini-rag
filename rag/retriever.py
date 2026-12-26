"""Load the docs, chunk them by numbered section, and rank chunks with TF-IDF."""
import re
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# Section headings look like "2) Refund timelines" at the start of a line.
# Lettered sub-steps such as "  a) ..." are not matched, so they stay in their section.
SECTION_START = re.compile(r"^(?=\d+\)\s)", re.MULTILINE)


@dataclass(frozen=True)
class Chunk:
    doc: str
    title: str
    section: str
    text: str

    @property
    def search_text(self) -> str:
        """Section text plus the doc title, so each chunk keeps its topic."""
        return f"{self.title}\n{self.text}"


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def chunk_document(doc: str, text: str) -> list[Chunk]:
    preamble, *sections = SECTION_START.split(text.strip())
    title = preamble.strip().removeprefix("CX Knowledge Base:").strip()
    title = re.sub(r"\s*\(v\d+\)$", "", title)
    if not sections:  # no numbered headings: keep the whole doc as one chunk
        return [Chunk(doc, doc, doc, text.strip())] if text.strip() else []
    return [
        Chunk(doc, title, section.strip().splitlines()[0], section.strip())
        for section in sections
    ]


def load_chunks(docs_dir: str | Path) -> list[Chunk]:
    chunks = [
        chunk
        for path in sorted(Path(docs_dir).glob("*.txt"))
        for chunk in chunk_document(path.name, path.read_text(encoding="utf-8"))
    ]
    if not chunks:
        raise FileNotFoundError(f"No .txt documents with content found in {docs_dir}")
    return chunks


class TfidfRetriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True
        )
        self.matrix = self.vectorizer.fit_transform(c.search_text for c in chunks)

    def search(self, question: str, k: int = 2) -> list[Hit]:
        """Return the top k chunks, best first, or [] if no chunk shares a term."""
        scores = linear_kernel(self.vectorizer.transform([question]), self.matrix)[0]
        ranked = scores.argsort(kind="stable")[::-1][:k]
        if scores[ranked[0]] == 0:
            return []
        return [Hit(self.chunks[i], float(scores[i])) for i in ranked]
