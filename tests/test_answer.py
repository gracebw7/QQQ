"""Answer generation: trained checkpoint vs. general-LLM fallback, and citation checks."""

import json
from unittest.mock import Mock

import pytest

from app import answer as answer_module
from app.answer import (
    ANSWER_SYSTEM_PROMPT,
    AnswerModelError,
    _parse_answer,
    answer_from_evidence,
    answer_with_llm,
    format_answer_input,
)
from app.llm import LLMError
from app.schemas import ABSTENTION_MESSAGE, AnswerTarget, Evidence, GroundedAnswer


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


def evidence(n=3):
    return [
        Evidence(
            source_id=f"S{i}", chunk_id=100 + i, document_id="2403.03507v2", arxiv_id="2403.03507v2",
            title="GaLore", content=f"Passage {i} about memory.", start_line=i, end_line=i,
            page_nums=[i], similarity=1 - i / 10,
        )
        for i in range(1, n + 1)
    ]


def answered(*claims):
    return AnswerTarget(status="answered", claims=[{"text": t, "citations": c} for t, c in claims])


@pytest.fixture(autouse=True)
def no_checkpoint(monkeypatch):
    monkeypatch.delenv("TINKER_ANSWER_CHECKPOINT", raising=False)


# --- Choosing the answer model --------------------------------------------------


def test_no_checkpoint_and_no_llm_gives_no_answer():
    assert answer_from_evidence(QUESTION, evidence()) is None


def test_no_checkpoint_falls_back_to_llm():
    llm = RecordingLLM(answered(("GaLore cuts optimizer memory by 65.5%.", ["S1"])))
    result = answer_from_evidence(QUESTION, evidence(), llm)
    assert result == GroundedAnswer(
        decision="answer", claims=[{"text": "GaLore cuts optimizer memory by 65.5%.", "citations": ["S1"]}]
    )
    assert len(llm.calls) == 1


def test_checkpoint_takes_precedence_over_llm(monkeypatch):
    monkeypatch.setenv("TINKER_ANSWER_CHECKPOINT", "tinker://run/sampler_weights/final")
    trained = GroundedAnswer(decision="abstain")
    checkpoint = Mock(return_value=trained)
    monkeypatch.setattr(answer_module, "_answer_with_checkpoint", checkpoint)
    llm = RecordingLLM()
    assert answer_from_evidence(QUESTION, evidence(2), llm) is trained
    checkpoint.assert_called_once()
    assert checkpoint.call_args.args[0] == "tinker://run/sampler_weights/final"
    assert llm.calls == []


def test_checkpoint_failure_is_reported(monkeypatch):
    monkeypatch.setenv("TINKER_ANSWER_CHECKPOINT", "tinker://run/sampler_weights/final")
    monkeypatch.setattr(answer_module, "_sampler", Mock(side_effect=RuntimeError("no access")))
    items, llm = evidence(), RecordingLLM()
    with pytest.raises(AnswerModelError):
        answer_from_evidence(QUESTION, items, llm)


def test_no_evidence_abstains_without_calling_a_model(monkeypatch):
    llm = RecordingLLM()
    assert answer_from_evidence(QUESTION, [], llm) == GroundedAnswer(decision="abstain")
    assert llm.calls == []


# --- General-LLM fallback ---------------------------------------------------------


def test_model_input_matches_dataset_shape():
    """The general LLM sees the training dataset's question/evidence fields."""
    text = format_answer_input(QUESTION, evidence(2))
    assert text.startswith("<answer_input>")
    assert text.endswith("</answer_input>")
    payload = json.loads(text.removeprefix("<answer_input>").removesuffix("</answer_input>"))
    assert payload == {
        "question": QUESTION,
        "evidence": [
            {"source_id": "S1", "document_id": "arxiv:2403.03507v2", "sentence_id": "chunk_101",
             "text": "Passage 1 about memory."},
            {"source_id": "S2", "document_id": "arxiv:2403.03507v2", "sentence_id": "chunk_102",
             "text": "Passage 2 about memory."},
        ],
    }


def test_llm_answer_uses_prompt_and_schema():
    llm = RecordingLLM(answered(("GaLore cuts optimizer memory by 65.5%.", ["S1"])))
    answer_with_llm(QUESTION, evidence(), llm)
    [call] = llm.calls
    assert call["system"] == ANSWER_SYSTEM_PROMPT
    assert call["schema"] is AnswerTarget
    assert QUESTION in call["user"]
    assert all(f'"S{i}"' in call["user"] for i in (1, 2, 3))
    assert ABSTENTION_MESSAGE in ANSWER_SYSTEM_PROMPT


def test_unknown_citations_are_dropped_and_duplicates_removed():
    llm = RecordingLLM(answered(("Claim.", ["S9", "S2", "S2", "S1"])))
    assert answer_with_llm(QUESTION, evidence(), llm).claims[0].citations == ["S2", "S1"]


def test_claims_without_valid_citations_are_removed():
    llm = RecordingLLM(answered(("Supported.", ["S1"]), ("Invented.", ["S7"])))
    assert [c.text for c in answer_with_llm(QUESTION, evidence(), llm).claims] == ["Supported."]


def test_answer_with_no_supported_claims_becomes_abstention():
    llm = RecordingLLM(answered(("Invented.", ["S7"])))
    assert answer_with_llm(QUESTION, evidence(), llm) == GroundedAnswer(decision="abstain")


def test_llm_abstention_is_passed_through():
    llm = RecordingLLM(AnswerTarget(status="abstained", abstention_message="I don't know."))
    assert answer_with_llm(QUESTION, evidence(), llm) == GroundedAnswer(decision="abstain")


def test_llm_errors_propagate():
    items, llm = evidence(), RecordingLLM(LLMError("rate limited"))
    with pytest.raises(LLMError):
        answer_with_llm(QUESTION, items, llm)


@pytest.mark.parametrize("payload", [
    {"status": "answered", "claims": []},
    {"status": "answered", "claims": [{"text": "x", "citations": []}]},
    {"status": "answered", "claims": [{"text": "  ", "citations": ["S1"]}]},
    {"status": "maybe"},
])
def test_invalid_llm_output_is_rejected(payload):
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


# --- Trained checkpoint output parsing ----------------------------------------------


SOURCES = {1: "S1", 2: "S2"}


def test_checkpoint_answer_maps_chunk_numbers_to_source_ids():
    text = json.dumps({"decision": "answer", "claims": [{"text": " A claim. ", "citations": [2, 1, 2]}]})
    assert _parse_answer(text, SOURCES) == GroundedAnswer(
        decision="answer", claims=[{"text": "A claim.", "citations": ["S2", "S1"]}]
    )


def test_checkpoint_abstention_is_parsed():
    assert _parse_answer('{"decision": "abstain", "claims": []}', SOURCES) == GroundedAnswer(decision="abstain")


@pytest.mark.parametrize("text", [
    "not json",
    '{"decision": "answer", "claims": []}',
    '{"decision": "answer", "claims": [{"text": "x", "citations": [3]}]}',
    '{"decision": "answer", "claims": [{"text": "x", "citations": ["S1"]}]}',
    '{"decision": "answer", "claims": [{"text": "", "citations": [1]}]}',
    '{"decision": "answer"}',
])
def test_malformed_checkpoint_output_is_rejected(text):
    with pytest.raises(ValueError):
        _parse_answer(text, SOURCES)
