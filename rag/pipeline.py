from dataclasses import dataclass
from pathlib import Path

from .generator import REFUSAL, OllamaGenerator
from .retriever import Hit, TfidfRetriever, load_chunks

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"


@dataclass(frozen=True)
class RAGResult:
    answer: str
    citations: list[str]
    hits: list[Hit]

    @property
    def top_docs(self) -> list[str]:
        """Filenames of the retrieved chunks, in rank order (may repeat)."""
        return [h.chunk.doc for h in self.hits]


class RAGPipeline:
    def __init__(self, docs_dir: str | Path = DOCS_DIR, k: int = 2, generator=None):
        self.k = k
        self.retriever = TfidfRetriever(load_chunks(docs_dir))
        self.generator = generator or OllamaGenerator()

    def retrieve(self, question: str) -> list[Hit]:
        return self.retriever.search(question, self.k)

    def ask(self, question: str) -> RAGResult:
        hits = self.retrieve(question)
        if not hits:  # nothing relevant to ground an answer on, so skip the model
            return RAGResult(REFUSAL, [], [])
        output = self.generator.generate(question, hits)
        return RAGResult(output["answer"], output["citations"], hits)
