# Mini RAG for Customer Experience

A chat app that answers customer-experience questions from the text files in `docs/`.
It retrieves the two most relevant sections with TF-IDF, then a local open-source LLM
answers from those sections only and cites its sources.

## Demo

![The app answering five questions in one session, shown at 2x speed](demo/demo.gif)

The preview runs at 2x speed. [Watch the full video in real time](demo/demo.mp4) (69 seconds).
It asks five questions in one session, opens the retrieved chunks and JSON output, and ends
with a question the documents do not cover.

## Run it

Requires Python 3.10+ and [Ollama](https://ollama.com/download).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

ollama serve                # skip if Ollama is already running; otherwise use a second terminal
ollama pull qwen2.5:3b      # about 2 GB

streamlit run app.py
```

Each reply shows the answer, the citations, the retrieved chunks with their scores,
and the JSON output.

To use another model, pull it and set `RAG_MODEL`, for example
`RAG_MODEL=llama3.2:3b streamlit run app.py`. Set `RAG_OLLAMA_URL` if Ollama is not on
`http://localhost:11434`.

## Evaluate and test

```bash
python evaluate.py                    # full pipeline on docs/questions.csv
python evaluate.py --retrieval-only   # no LLM needed
python -m pytest                      # no LLM needed
```

Retrieval results on the 10 supplied questions:

| Metric | Result |
|---|---|
| Hit@1 | 90% |
| Hit@2 | 100% |
| MRR | 0.95 |

The one question not ranked first is Q3: "first" and "hours" pull the complaints SLA
section above the late-delivery section, which comes second.

End-to-end results with `qwen2.5:3b` on an Apple M2 with 8 GB of memory:

| Metric | Result |
|---|---|
| Valid JSON output | 100% |
| Expected document cited | 100% |
| Keyword recall | 98% |
| Out-of-scope questions refused (4 added questions) | 100% |
| Mean latency | 4.6 s |

Keyword recall is a literal match: Q8 scores 80% because the answer says "3 or more times"
instead of "3+ times". The prompt was refined using these same 10 questions, so treat the
scores as a check on this set, not an estimate for unseen questions.

## Design choices

- **Chunking:** one chunk per numbered section. Each section covers one policy, so steps
  and exceptions stay together. The document title is added for search.
- **Retrieval:** TF-IDF cosine similarity over single words and word pairs, K=2.
- **Strict JSON:** Ollama constrains the output to a JSON schema in which only retrieved
  files can be cited. The app validates the result,
  including the three-sentence limit, and retries once if it is invalid.
- **Refusal:** if no section shares a term with the question, the app returns the
  "Not enough information" reply without calling the model. Otherwise the model decides.

## Limitations

- TF-IDF matches words, not meaning, so a question with no shared vocabulary can miss.
- The 3B model sometimes refuses a question the context does cover. For example, "I want my
  money back, I just changed my mind" is refused although the refund eligibility section is
  retrieved. A larger model may handle these better.
- Citations are checked against the retrieved files, but the app does not verify that
  every statement in an answer is supported by them.
- Each question is answered independently. Follow-ups such as "what about cash?" need to
  be asked in full.

The brief calls the expected-document column `gold_doc`, while the supplied CSV uses
`answer_doc`. The evaluation accepts either.
