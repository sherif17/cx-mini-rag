from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from rag import GenerationError, OllamaGenerator

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def app():
    st.cache_resource.clear()
    return AppTest.from_file(APP, default_timeout=30).run()


def test_chat_keeps_history_and_shows_sources(app, monkeypatch):
    monkeypatch.setattr(
        OllamaGenerator, "generate",
        lambda self, question, hits: {"answer": f"Re: {question}", "citations": [hits[0].chunk.doc]},
    )
    app.chat_input[0].set_value("card refund timelines").run()
    app.chat_input[0].set_value("password reset email").run()

    assert not app.exception
    assert [m.name for m in app.chat_message] == ["user", "assistant"] * 2
    assert "Re: card refund timelines" in [t.value for t in app.text]
    page = " ".join(m.value for m in app.markdown)
    assert "**Citations:** `refunds.txt`" in page
    assert "**Citations:** `account_access.txt`" in page
    assert [e.label for e in app.expander].count("Retrieved chunks (2)") == 2

    app.button[0].click().run()
    assert len(app.chat_message) == 0


def test_model_failure_is_shown_in_chat(app, monkeypatch):
    def fail(self, question, hits):
        raise GenerationError("Cannot reach Ollama")

    monkeypatch.setattr(OllamaGenerator, "generate", fail)
    app.chat_input[0].set_value("card refund timelines").run()
    assert not app.exception
    assert app.error[0].value == "Cannot reach Ollama"
