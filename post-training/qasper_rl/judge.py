"""Fixed LLM judge, verdict validation, and provider-neutral adapter."""

import json
import os
from typing import Callable

from .settings import HERE, DEFAULT_JUDGE_MODEL
from .prompts import judge_prompt
from .validation import _unique_keys

Judge = Callable[[str, str, list[dict]], dict]
SUPPORT_LABELS = {"supported", "partial", "unsupported", "contradicted"}

class JudgeOutputError(ValueError):
    """Judge failed to provide a usable verdict; never a policy reward."""


class JudgeOutputTruncated(JudgeOutputError):
    """The judge exhausted its generation budget."""


class TinkerJudge:
    """Fixed Qwen sampling model, separate from the policy being trained.

    Usage: with TinkerJudge() as judge: reward_function(response, row, judge)
    Loads QQQ/.env without overwriting existing environment variables.
    Construction contacts Tinker; calling the judge incurs sampling usage.
    Based on tinker_examply.py and Tinker's SamplingClient documentation:
    https://tinker-docs.thinkingmachines.ai/tinker/api-reference/samplingclient/
    """

    def __init__(self, model: str | None = None, max_tokens: int = 1024):
        from dotenv import load_dotenv
        import tinker

        load_dotenv(HERE.parent / ".env", override=False)
        if not os.getenv("TINKER_API_KEY"):
            raise ValueError("Set TINKER_API_KEY in QQQ/.env or your environment")
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        self.model = model or os.getenv("TINKER_JUDGE_MODEL") or DEFAULT_JUDGE_MODEL
        self.max_tokens = max_tokens
        self.service = tinker.ServiceClient(display_name="qasper-semantic-judge")
        try:
            available = tinker.RestClient().get_server_capabilities().result(timeout=60).supported_models
            selected = next((m for m in available if m.model_name == self.model), None)
            if selected is None or selected.sampleable is False:
                raise ValueError(f"Judge model is not available for sampling: {self.model}")
            self.context_limit = selected.max_context_length
            self.sampler = self.service.create_sampling_client(base_model=self.model).result(timeout=60)
            self.tokenizer = self.sampler.get_tokenizer()
        except BaseException:
            try:
                self.service.close("errored").result(timeout=10)
            except Exception:
                pass  # Preserve the original connection/initialization error.
            raise

    def generate_text(self, prompt: str, *, max_tokens: int | None = None) -> str:
        """Chat formatting and non-thinking mode keep the output focused on JSON."""
        import tinker

        tokens = self.tokenizer.apply_chat_template(
            conversation=[{"role": "user", "content": prompt}],
            tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=False,
        )
        budget = self.max_tokens if max_tokens is None else max_tokens
        if self.context_limit:
            budget = min(budget, self.context_limit - len(tokens))
        if budget < 1:
            raise JudgeOutputError("Judge context exceeds model limit; evidence was not truncated")
        output = self.sampler.sample(
            prompt=tinker.types.ModelInput.from_ints(tokens), num_samples=1,
            sampling_params=tinker.types.SamplingParams(
                max_tokens=budget, temperature=0.0, seed=42,
            ),
        ).result(timeout=120)
        sample = output.sequences[0]
        if sample.stop_reason == "length":
            raise JudgeOutputTruncated("Judge output was truncated")
        return self.tokenizer.decode(sample.tokens, skip_special_tokens=True).strip()

    def __call__(self, question: str, claim: str, chunks: list[dict]) -> dict:
        """Judge one claim and reject unusable verdicts before reward calculation."""
        prompt = judge_prompt(question, claim, chunks)
        # Retry truncation only, at most three requests (1024/2048/4096 by default).
        # Never retry a valid adverse verdict in search of a favorable one.
        for attempt in range(3):
            try:
                text = self.generate_text(prompt, max_tokens=self.max_tokens * (2 ** attempt))
                break
            except JudgeOutputTruncated:
                if attempt == 2:
                    raise
        # Accept one outer JSON code fence, but never fish JSON out of reasoning/prose.
        if text.startswith("```json\n") and text.endswith("```"):
            text = text[len("```json\n"):-3].strip()
        try:
            verdict = json.loads(text, object_pairs_hook=_unique_keys)
            validate_judgment(verdict)
        except (ValueError, TypeError) as exc:
            raise JudgeOutputError("Qwen returned an invalid judge verdict; no reward assigned") from exc
        return verdict

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            self.service.close("success" if exc_type is None else "errored").result(timeout=10)
        except Exception:
            if exc_type is None:
                raise


def make_semantic_judge(generate_text: Callable[[str], str]) -> Judge:
    """Wrap any local/API text generator. No model runs until this judge is called."""
    def judge(question, claim, chunks):
        return json.loads(generate_text(judge_prompt(question, claim, chunks)), object_pairs_hook=_unique_keys)
    return judge


def validate_judgment(judgment: dict) -> None:
    """Require a recognized support label and a nonempty explanation."""
    if (not isinstance(judgment, dict) or set(judgment) != {"label", "reason"}
            or not isinstance(judgment.get("label"), str)
            or judgment["label"] not in SUPPORT_LABELS
            or not isinstance(judgment.get("reason"), str) or not judgment["reason"].strip()):
        raise ValueError("Invalid judge result; skip this rollout rather than train on it")
