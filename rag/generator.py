"""Generate a grounded, strictly validated JSON answer with a local Ollama model."""
import json
import os
import re

import requests

from .retriever import Hit

REFUSAL = "Not enough information in the provided documents."
MAX_SENTENCES = 3
SENTENCE_BREAK = re.compile(r"[.!?]\s+(?=[A-Z])")
DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_HOST = "http://localhost:11434"

SYSTEM_PROMPT = f"""You answer customer-experience questions using ONLY the context provided.

Rules:
- Use only facts stated in the context. Never use outside knowledge or guess.
- Do not add advice, steps or outcomes that the context does not state.
- Answer in at most 3 sentences. Include every relevant step, option, number and time limit.
- If the question describes a situation the context has a rule for, include the action that rule requires.
- "citations" lists the filenames of the context sources you used, and no others.
- The question may be worded differently from the context. If a rule in the context covers the
  situation, answer with that rule and its conditions.
- If no rule or fact in the context covers the question, return exactly:
  {{"answer": "{REFUSAL}", "citations": []}}
- Return only a JSON object with the keys "answer" and "citations"."""


class GenerationError(RuntimeError):
    """The model could not be reached or did not return a valid answer."""


def build_prompt(question: str, hits: list[Hit]) -> str:
    context = "\n\n".join(
        f"[Source: {h.chunk.doc}] {h.chunk.title}\n{h.chunk.text}" for h in hits
    )
    return f"Context:\n{context}\n\nQuestion: {question}"


def parse_answer(raw: str, allowed_docs: list[str]) -> dict:
    """Validate model output against the required schema; raise ValueError if it fails."""
    data = json.loads(raw)
    if not isinstance(data, dict) or set(data) != {"answer", "citations"}:
        raise ValueError("expected exactly the keys 'answer' and 'citations'")
    answer, citations = data["answer"], data["citations"]
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("'answer' must be a non-empty string")
    if not isinstance(citations, list) or not all(isinstance(c, str) for c in citations):
        raise ValueError("'citations' must be a list of strings")

    if answer.strip().rstrip(".").lower() == REFUSAL.rstrip(".").lower():
        return {"answer": REFUSAL, "citations": []}

    if len(SENTENCE_BREAK.findall(answer.strip())) >= MAX_SENTENCES:
        raise ValueError(f"'answer' must be at most {MAX_SENTENCES} sentences")
    citations = list(dict.fromkeys(citations))
    if not citations:
        raise ValueError("an answer must cite at least one source")
    if unknown := set(citations) - set(allowed_docs):
        raise ValueError(f"cited documents that were not retrieved: {sorted(unknown)}")
    return {"answer": answer.strip(), "citations": citations}


class OllamaGenerator:
    def __init__(self, model: str | None = None, host: str | None = None,
                 timeout: float = 120, attempts: int = 2):
        self.model = model or os.getenv("RAG_MODEL", DEFAULT_MODEL)
        self.host = (host or os.getenv("RAG_OLLAMA_URL", DEFAULT_HOST)).rstrip("/")
        self.timeout = timeout
        self.attempts = attempts

    def generate(self, question: str, hits: list[Hit]) -> dict:
        docs = list(dict.fromkeys(h.chunk.doc for h in hits))
        # Ollama constrains decoding to this schema, so only retrieved docs can be cited.
        schema = {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "citations": {"type": "array", "items": {"type": "string", "enum": docs}},
            },
            "required": ["answer", "citations"],
            "additionalProperties": False,
        }
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(question, hits)},
        ]
        error = None
        for _ in range(self.attempts):
            raw = self._chat(messages, schema)
            try:
                return parse_answer(raw, docs)
            except ValueError as exc:  # includes json.JSONDecodeError
                error = exc
                messages += [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": f"Invalid output: {exc}. Return corrected JSON only."},
                ]
        raise GenerationError(f"The model did not return a valid answer: {error}")

    def _chat(self, messages: list[dict], schema: dict) -> str:
        try:
            response = requests.post(
                f"{self.host}/api/chat",
                json={
                    "model": self.model,
                    "messages": messages,
                    "format": schema,
                    "stream": False,
                    "options": {"temperature": 0, "seed": 0, "num_predict": 400},
                },
                timeout=self.timeout,
            )
        except requests.ConnectionError as exc:
            raise GenerationError(
                f"Cannot reach Ollama at {self.host}. Start it with `ollama serve`."
            ) from exc
        except requests.RequestException as exc:
            raise GenerationError(f"Ollama request failed: {exc}") from exc
        if response.status_code == 404:
            raise GenerationError(
                f"Model '{self.model}' is not available. Run `ollama pull {self.model}`."
            )
        if not response.ok:
            raise GenerationError(f"Ollama returned HTTP {response.status_code}: {response.text[:200]}")
        try:
            return response.json()["message"]["content"]
        except (ValueError, KeyError, TypeError) as exc:
            raise GenerationError("Ollama returned an unexpected response.") from exc
