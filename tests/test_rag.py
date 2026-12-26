import json

import pytest

from evaluate import keyword_recall, load_questions
from rag import REFUSAL, GenerationError, OllamaGenerator, RAGPipeline
from rag.generator import parse_answer
from rag.pipeline import DOCS_DIR
from rag.retriever import chunk_document, load_chunks

DOCS = ["refunds.txt"]


class ScriptedGenerator(OllamaGenerator):
    """Real validation and retry logic, with scripted model replies."""

    def __init__(self, *replies):
        super().__init__()
        self.replies = list(replies)

    def _chat(self, messages, schema):
        return self.replies.pop(0)


def reply(answer, citations):
    return json.dumps({"answer": answer, "citations": citations})


def test_chunks_follow_sections_and_keep_substeps():
    chunks = load_chunks(DOCS_DIR)
    assert len(chunks) == 24
    late = next(c for c in chunks if c.section == "2) Late delivery handling")
    assert "c) wait with proactive updates" in late.text
    assert "3) Failed" not in late.text


def test_document_without_sections_is_one_chunk():
    assert [c.text for c in chunk_document("x.txt", "plain text")] == ["plain text"]


@pytest.mark.parametrize("q", load_questions(), ids=lambda q: q["qid"])
def test_gold_doc_is_retrieved(q):
    hits = RAGPipeline().retrieve(q["question"])
    assert len(hits) == 2
    assert q["gold"] in [h.chunk.doc for h in hits]


def test_no_match_refuses_without_calling_model():
    result = RAGPipeline(generator=ScriptedGenerator()).ask("zzz qqq")
    assert (result.answer, result.citations, result.hits) == (REFUSAL, [], [])


def test_refusal_is_normalised():
    raw = reply("not enough information in the provided documents", DOCS)
    assert parse_answer(raw, DOCS) == {"answer": REFUSAL, "citations": []}


@pytest.mark.parametrize("raw", [
    "not json", "[]", '{"answer": "x"}', reply("", DOCS), reply("x", []),
    reply("x", ["other.txt"]), reply("x", "refunds.txt"),
    reply("One. Two. Three. Four.", DOCS),
])
def test_invalid_output_is_rejected(raw):
    with pytest.raises(ValueError):
        parse_answer(raw, DOCS)


def test_three_sentences_are_accepted():
    assert parse_answer(reply("One. Two. Three.", DOCS), DOCS)["citations"] == DOCS


def test_retry_then_success():
    pipeline = RAGPipeline(generator=ScriptedGenerator("oops", reply("5-10 days.", DOCS)))
    result = pipeline.ask("How long do refunds take for card payments?")
    assert result.answer == "5-10 days."
    assert result.citations == DOCS


def test_repeated_invalid_output_raises():
    with pytest.raises(GenerationError):
        RAGPipeline(generator=ScriptedGenerator("bad", "bad")).ask("refund timelines")


def test_unreachable_ollama_has_clear_error():
    generator = OllamaGenerator(host="http://127.0.0.1:9")
    with pytest.raises(GenerationError, match="Cannot reach Ollama"):
        RAGPipeline(generator=generator).ask("refund timelines")


def test_keyword_recall():
    assert keyword_recall("Offer cancellation after 15 days", ["cancel", "5"]) == 0.5
