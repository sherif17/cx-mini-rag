"""Chat UI. Run with: streamlit run app.py"""
import json

import streamlit as st

from rag import GenerationError, RAGPipeline

st.set_page_config(page_title="CX Assistant", page_icon="💬")


@st.cache_resource
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


def render(message: dict) -> None:
    with st.chat_message(message["role"]):
        if message.get("error"):
            st.error(message["error"])
            return
        st.text(message["content"])
        if message["role"] == "user":
            return
        citations = message["citations"]
        st.markdown("**Citations:** " + (", ".join(f"`{c}`" for c in citations) or "none"))
        with st.expander(f"Retrieved chunks ({len(message['chunks'])})"):
            if not message["chunks"]:
                st.write("No chunk matched this question.")
            for rank, chunk in enumerate(message["chunks"], 1):
                st.markdown(f"**{rank}. `{chunk['doc']}`** · score {chunk['score']:.3f}")
                st.code(chunk["text"], language=None, wrap_lines=True)
        with st.expander("JSON output"):
            st.code(
                json.dumps({"answer": message["content"], "citations": citations},
                           indent=2, ensure_ascii=False),
                language="json",
            )


def answer(question: str) -> dict:
    try:
        result = pipeline.ask(question)
    except GenerationError as exc:
        return {"role": "assistant", "error": str(exc)}
    return {
        "role": "assistant",
        "content": result.answer,
        "citations": result.citations,
        "chunks": [
            {"doc": h.chunk.doc, "score": h.score, "text": h.chunk.text} for h in result.hits
        ],
    }


pipeline = get_pipeline()
history = st.session_state.setdefault("messages", [])

st.title("CX Assistant")
st.caption("Answers come only from the internal CX documents. Each question is answered on its own.")

with st.sidebar:
    st.markdown(f"**Model:** `{pipeline.generator.model}`")
    st.markdown(f"**Retriever:** TF-IDF, top {pipeline.k}")
    if st.button("Clear conversation"):
        history.clear()

for item in history:
    render(item)

if question := st.chat_input("Ask about refunds, delivery, returns, accounts or complaints"):
    history.append({"role": "user", "content": question})
    render(history[-1])
    with st.spinner("Searching the documents…"):
        reply = answer(question)
    history.append(reply)
    render(reply)
