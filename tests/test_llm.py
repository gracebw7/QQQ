"""StructuredLLM: LangChain structured output, validation, retries and errors.

Uses a fake chat model that emits real tool-call messages, so LangChain's own
with_structured_output parsing (and our Pydantic validators) run for real.
"""

import itertools

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.llm import TINKER_BASE_URL, LLMError, StructuredLLM, get_llm
from app.schemas import RouterDecision, RouterStatus


class FakeToolChatModel(GenericFakeChatModel):
    """GenericFakeChatModel that accepts bind_tools and records every input."""

    calls: list = []

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, *args, **kwargs):
        self.calls.append(messages)
        return super()._generate(messages, *args, **kwargs)


def tool_reply(args: dict, name: str = "RouterDecision") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "call_1"}])


def fake_model(*replies) -> FakeToolChatModel:
    return FakeToolChatModel(messages=iter(replies), calls=[])


DISTILLED = {
    "status": "distilled",
    "distilled_question": "How much memory does LoRA save?",
    "reason": "single question",
}


def generate(llm: StructuredLLM, user: str = "hi"):
    return llm.generate(system="SYS", user=user, schema=RouterDecision)


def test_generate_returns_validated_schema_instance():
    model = fake_model(tool_reply(DISTILLED))
    result = generate(StructuredLLM(model))
    assert isinstance(result, RouterDecision)
    assert result.status is RouterStatus.DISTILLED
    assert result.distilled_question == "How much memory does LoRA save?"


def test_generate_sends_system_then_user_message():
    model = fake_model(tool_reply(DISTILLED))
    generate(StructuredLLM(model), user="what is LoRA?")
    [messages] = model.calls
    assert [type(m) for m in messages] == [SystemMessage, HumanMessage]
    assert messages[0].content == "SYS"
    assert messages[1].content == "what is LoRA?"


@pytest.mark.parametrize("user", ["{question}", "use {{braces}} and {0}", "}{"])
def test_user_text_with_braces_is_passed_verbatim(user):
    """Braces must not be treated as prompt-template variables."""
    model = fake_model(tool_reply(DISTILLED))
    generate(StructuredLLM(model), user=user)
    assert model.calls[0][1].content == user


def test_generate_strips_whitespace_in_model_output():
    model = fake_model(tool_reply({**DISTILLED, "distilled_question": "  Why?  \n"}))
    assert generate(StructuredLLM(model)).distilled_question == "Why?"


@pytest.mark.parametrize(
    "bad_args",
    [
        {"status": "distilled"},  # missing required question
        {"status": "distilled", "distilled_question": "   "},  # blank after strip
        {"status": "needs_reframe"},  # missing reframe message
        {"status": "maybe", "distilled_question": "Why?"},  # unknown status
    ],
)
def test_invalid_output_is_retried_then_succeeds(bad_args):
    model = fake_model(tool_reply(bad_args), tool_reply(DISTILLED))
    result = generate(StructuredLLM(model, max_attempts=2))
    assert result.status is RouterStatus.DISTILLED
    assert len(model.calls) == 2


def test_invalid_output_on_every_attempt_raises_llm_error():
    model = fake_model(*itertools.repeat(tool_reply({"status": "distilled"}), 5))
    with pytest.raises(LLMError, match="after 3 attempts"):
        generate(StructuredLLM(model, max_attempts=3))
    assert len(model.calls) == 3  # no extra calls beyond the limit


def test_reply_without_tool_call_is_treated_as_invalid():
    """A plain-text answer (model ignored the tool) must not pass as a result."""
    model = fake_model(AIMessage(content="Sure! Here's the question..."), tool_reply(DISTILLED))
    assert generate(StructuredLLM(model)).status is RouterStatus.DISTILLED
    assert len(model.calls) == 2


def test_provider_error_is_wrapped_and_not_retried():
    class Boom(FakeToolChatModel):
        def _generate(self, messages, *args, **kwargs):
            self.calls.append(messages)
            raise ConnectionError("network down")

    model = Boom(messages=iter([]), calls=[])
    with pytest.raises(LLMError) as info:
        generate(StructuredLLM(model))
    assert isinstance(info.value.__cause__, ConnectionError)
    assert len(model.calls) == 1


def test_to_schema_rejects_result_flagged_with_parsing_error():
    """Never trust `parsed` when LangChain also reports a parsing error."""
    from app.llm import _to_schema

    ok = RouterDecision(**DISTILLED)
    with pytest.raises(ValueError, match="parsing error"):
        _to_schema({"raw": None, "parsed": ok, "parsing_error": Exception("bad")}, RouterDecision)
    with pytest.raises(ValueError, match="no structured output"):
        _to_schema({"raw": None, "parsed": None, "parsing_error": None}, RouterDecision)


def test_to_schema_validates_dict_output():
    """Providers using JSON mode return dicts; they must still be validated."""
    from app.llm import _to_schema

    assert _to_schema(DISTILLED, RouterDecision).status is RouterStatus.DISTILLED
    with pytest.raises(ValueError):
        _to_schema({"status": "distilled"}, RouterDecision)


def test_max_attempts_must_be_positive():
    with pytest.raises(ValueError):
        StructuredLLM(fake_model(), max_attempts=0)


def test_get_llm_targets_tinker_with_env_model(monkeypatch):
    monkeypatch.setenv("TINKER_API_KEY", "test-key")
    monkeypatch.setenv("QQQ_LLM_MODEL", "Qwen/Qwen-test")
    monkeypatch.delenv("TINKER_BASE_URL", raising=False)
    llm = get_llm()
    assert isinstance(llm, StructuredLLM)
    assert llm.chat_model.model_name == "Qwen/Qwen-test"
    assert llm.chat_model.openai_api_base == TINKER_BASE_URL
    assert llm.chat_model.openai_api_key.get_secret_value() == "test-key"
    # Tinker ignores response_format, so structured output must use tool calling.
    assert llm.structured_method == "function_calling"


def test_get_llm_explicit_model_overrides_env(monkeypatch):
    monkeypatch.setenv("TINKER_API_KEY", "test-key")
    monkeypatch.setenv("QQQ_LLM_MODEL", "Qwen/from-env")
    assert get_llm("tinker://run/sampler_weights/000080").chat_model.model_name == (
        "tinker://run/sampler_weights/000080"
    )


def test_structured_method_is_forwarded():
    seen = {}

    class Recording(FakeToolChatModel):
        def with_structured_output(self, schema, **kwargs):
            seen.update(kwargs)
            return super().with_structured_output(schema, include_raw=True)

    model = Recording(messages=iter([tool_reply(DISTILLED)]), calls=[])
    generate(StructuredLLM(model, structured_method="function_calling"))
    assert seen["method"] == "function_calling"


def test_get_llm_ollama_runs_locally_with_thinking_off(monkeypatch):
    """An ollama: model is served by local Ollama, not Tinker, with an output cap."""
    monkeypatch.setenv("QQQ_LLM_MODEL", "ollama:qwen3:8b")
    llm = get_llm()
    model = llm.chat_model
    assert type(model).__name__ == "ChatOllama"
    assert model.model == "qwen3:8b"
    assert model.temperature == 0
    assert model.num_predict == 4096
    assert model.reasoning is False
    # Local Qwen does not reliably call tools, so keep schema-constrained JSON.
    assert llm.structured_method is None


def test_get_llm_ollama_keeps_explicit_settings():
    model = get_llm("ollama:qwen3:8b", max_tokens=256, reasoning=True).chat_model
    assert model.num_predict == 256
    assert model.reasoning is True
