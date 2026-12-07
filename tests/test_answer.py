"""answer_question: model input format, citation enforcement, and abstention."""

import json

import pytest

from app.answer import ANSWER_SYSTEM_PROMPT, answer_question, format_answer_input
from app.llm import LLMError
from app.schemas import ABSTENTION_MESSAGE, AnswerTarget, CitationSource


class RecordingLLM:
    """Stands in for StructuredLLM: records calls and returns canned answers."""

    def __init__(self, *results):
        self.results = list(results)
        self.calls = []

    def generate(self, *, system, user, schema):
        self.calls.append({"system": system, "user": user, "schema": schema})
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


QUESTION = "How much does GaLore reduce optimizer state memory?"


def sources(n=3):
    return [
        CitationSource(
            source_id=f"S{i}", chunk_id=100 + i, document_id="2403.03507",
            title="GaLore", text=f"Passage {i} about memory.", similarity=1 - i / 10, page_num=i,
        )
        for i in range(1, n + 1)
    ]


def answered(*claims):
    return AnswerTarget(status="answered", claims=[{"text": t, "citations": c} for t, c in claims])


def test_model_input_matches_dataset_shape():
    """The model sees the training dataset's question/evidence fields."""
    text = format_answer_input(QUESTION, sources(2))
    assert text.startswith("<answer_input>")
    assert text.endswith("</answer_input>")
    payload = json.loads(text.removeprefix("<answer_input>").removesuffix("</answer_input>"))
    assert payload == {
        "question": QUESTION,
        "evidence": [
            {"source_id": "S1", "document_id": "2403.03507", "sentence_id": "chunk_101", "text": "Passage 1 about memory."},
            {"source_id": "S2", "document_id": "2403.03507", "sentence_id": "chunk_102", "text": "Passage 2 about memory."},
        ],
    }


def test_answer_calls_model_with_prompt_and_schema():
    llm = RecordingLLM(answered(("GaLore cuts optimizer memory by 65.5%.", ["S1"])))
    result = answer_question(QUESTION, sources(), llm)
    [call] = llm.calls
    assert call["system"] == ANSWER_SYSTEM_PROMPT
    assert call["schema"] is AnswerTarget
    assert QUESTION in call["user"]
    assert all(f'"S{i}"' in call["user"] for i in (1, 2, 3))
    assert result.status == "answered"
    assert result.claims[0].citations == ["S1"]
    assert result.abstention_message is None


def test_prompt_requires_exact_abstention_message():
    assert ABSTENTION_MESSAGE in ANSWER_SYSTEM_PROMPT


def test_unknown_citations_are_dropped_and_duplicates_removed():
    llm = RecordingLLM(answered(("Claim.", ["S9", "S2", "S2", "S1"])))
    result = answer_question(QUESTION, sources(), llm)
    assert result.claims[0].citations == ["S2", "S1"]


def test_claims_without_valid_citations_are_removed():
    llm = RecordingLLM(answered(("Supported.", ["S1"]), ("Invented.", ["S7"])))
    result = answer_question(QUESTION, sources(), llm)
    assert [c.text for c in result.claims] == ["Supported."]


def test_answer_with_no_supported_claims_becomes_abstention():
    llm = RecordingLLM(answered(("Invented.", ["S7"])))
    result = answer_question(QUESTION, sources(), llm)
    assert result.status == "abstained"
    assert result.claims == []
    assert result.abstention_message == ABSTENTION_MESSAGE


def test_model_abstention_uses_exact_message():
    llm = RecordingLLM(AnswerTarget(status="abstained", abstention_message="I don't know."))
    result = answer_question(QUESTION, sources(), llm)
    assert result.status == "abstained"
    assert result.abstention_message == ABSTENTION_MESSAGE


def test_no_evidence_abstains_without_calling_model():
    llm = RecordingLLM()
    result = answer_question(QUESTION, [], llm)
    assert result.status == "abstained"
    assert result.abstention_message == ABSTENTION_MESSAGE
    assert llm.calls == []


def test_model_errors_propagate():
    llm = RecordingLLM(LLMError("rate limited"))
    with pytest.raises(LLMError):
        answer_question(QUESTION, sources(), llm)


@pytest.mark.parametrize("payload", [
    {"status": "answered", "claims": []},
    {"status": "answered", "claims": [{"text": "x", "citations": []}]},
    {"status": "answered", "claims": [{"text": "  ", "citations": ["S1"]}]},
    {"status": "maybe"},
])
def test_invalid_model_output_is_rejected(payload):
    """These fail validation, so StructuredLLM retries instead of returning them."""
    with pytest.raises(ValueError):
        AnswerTarget.model_validate(payload)


def test_abstention_drops_stray_claims():
    result = AnswerTarget.model_validate({
        "status": "abstained", "claims": [{"text": "x", "citations": ["S1"]}],
    })
    assert result.claims == []
    assert result.abstention_message == ABSTENTION_MESSAGE


def test_model_facing_schema_requires_every_field():
    """Constrained decoders must not be able to skip `claims` (Python defaults still work)."""
    schema = AnswerTarget.model_json_schema()
    assert set(schema["required"]) == {"status", "claims", "abstention_message"}
    assert AnswerTarget(status="abstained").claims == []
