"""LangChain-backed structured LLM calls.

``StructuredLLM.generate(system=..., user=..., schema=...)`` sends one system and
one user message and returns an instance of ``schema`` (a Pydantic model).

Models are served by Tinker through its OpenAI-compatible endpoint, using
LangChain's ``ChatOpenAI`` client. ``QQQ_LLM_MODEL`` picks the model: a Tinker
base-model ID (e.g. ``"Qwen/Qwen3.5-9B"``) or a ``tinker://.../sampler_weights/...``
checkpoint path. Authentication uses ``TINKER_API_KEY``.
"""

from __future__ import annotations

import logging
import os
from typing import Any, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "Qwen/Qwen3.5-9B"
TINKER_BASE_URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """The LLM call failed or never produced output matching the schema."""


class StructuredLLM:
    """Thin wrapper around a LangChain chat model that returns validated Pydantic objects."""

    def __init__(
        self,
        chat_model: BaseChatModel,
        *,
        max_attempts: int = 2,
        structured_method: str | None = None,
    ):
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.chat_model = chat_model
        self.max_attempts = max_attempts
        # Passed to ``with_structured_output(method=...)`` when set; None keeps the
        # model class's default.
        self.structured_method = structured_method

    def generate(self, *, system: str, user: str, schema: type[T]) -> T:
        # Messages are built directly (not via ChatPromptTemplate) so braces in the
        # user's text are never interpreted as template variables.
        messages = [SystemMessage(content=system), HumanMessage(content=user)]
        extra = {"method": self.structured_method} if self.structured_method else {}
        runnable = self.chat_model.with_structured_output(schema, include_raw=True, **extra)

        last_error: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                result = runnable.invoke(messages)
            except Exception as exc:
                logger.exception(
                    "LLM call failed for schema %s. Response body: %r",
                    schema.__name__,
                    getattr(exc, "body", None),
                )
                raise LLMError(f"LLM call failed: {exc}") from exc

            try:
                return _to_schema(result, schema)
            except (ValidationError, ValueError) as exc:
                last_error = exc
                logger.warning(
                    "LLM output failed %s validation (attempt %d/%d): %s",
                    schema.__name__, attempt, self.max_attempts, exc,
                )

        raise LLMError(
            f"LLM returned invalid {schema.__name__} after {self.max_attempts} attempts"
        ) from last_error


def _to_schema(result: Any, schema: type[T]) -> T:
    """Unpack an ``include_raw=True`` result into a validated ``schema`` instance."""
    if isinstance(result, dict) and "parsed" in result:
        if result.get("parsing_error") is not None:
            raise ValueError(f"parsing error: {result['parsing_error']}")
        result = result["parsed"]
    if result is None:
        raise ValueError("model returned no structured output")
    if isinstance(result, schema):
        return result
    if isinstance(result, BaseModel):
        result = result.model_dump()
    return schema.model_validate(result)


def get_llm(model: str | None = None, **kwargs: Any) -> StructuredLLM:
    """Build the default StructuredLLM: a Tinker-hosted model via the OpenAI client.

    Structured output uses tool calling (``method="function_calling"``): Tinker's
    chat endpoint supports ``tools`` but ignores ``response_format``, which is
    ChatOpenAI's default structured-output method.
    """
    from langchain_openai import ChatOpenAI

    model = model or os.getenv("QQQ_LLM_MODEL", DEFAULT_MODEL)
    kwargs.setdefault("base_url", os.getenv("TINKER_BASE_URL", TINKER_BASE_URL))
    kwargs.setdefault("api_key", os.getenv("TINKER_API_KEY"))
    kwargs.setdefault("max_tokens", 4096)
    return StructuredLLM(
        ChatOpenAI(model=model, **kwargs), structured_method="function_calling"
    )
