"""Grounded rewards adapted from GRACE: https://arxiv.org/html/2601.04525v1#S3.SS2

Citation-ID F1, support gates, weights and pure abstention are project adaptations."""

import re
from functools import lru_cache

from .judge import Judge, validate_judgment
from .validation import reference_answers, validate_record, parse_response

@lru_cache(maxsize=1)
def _rouge_scorer():
    # Stemmed ROUGE-L scorer adapted from (GRACE RL github).
    # https://github.com/YiboZhao624/Grace/blob/master/src/custom_reward_v2.py
    try:
        from rouge_score import rouge_scorer
    except ImportError as exc:
        raise RuntimeError("Install rouge-score to compute answer rewards") from exc
    return rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def rouge_l_reward(generated_text: str, ground_truth_list: list[str]) -> float:
    """Maximum ROUGE-L F1, adapted from (GRACE RL github); scale is 0..1."""
    if not generated_text or not any(ground_truth_list):
        return 0.0
    return max(
        _rouge_scorer().score(gt, generated_text)["rougeL"].fmeasure
        for gt in ground_truth_list if gt
    )


def normalize_answer(text: str) -> str:
    """Normalize case and punctuation for whole-answer yes/no matching."""
    return re.sub(r"[^\w\s]", "", text.lower()).strip()


def answer_quality(claims: list[dict], references: list[str]) -> float:
    """ROUGE is an overlap proxy, not a semantic correctness guarantee."""
    answer = " ".join(c["text"].strip() for c in claims)
    if references and all(normalize_answer(r) in {"yes", "no"} for r in references):
        return float(normalize_answer(answer) in {normalize_answer(r) for r in references})
    return rouge_l_reward(answer, references)


def evidence_selection(claims: list[dict], gold_ids: list[int]) -> float:
    """Set F1 discourages citing every available chunk."""
    # Project adaptation: GRACE compares extracted evidence text with ROUGE-L.
    cited = {i for claim in claims for i in claim["citations"]}
    gold = set(gold_ids)
    return 2 * len(cited & gold) / (len(cited) + len(gold)) if cited or gold else 0.0


def citation_support(question: str, claims: list[dict], context: dict[int, str], judge: Judge) -> tuple[float, list[dict]]:
    """Score full support per claim; partial/uncited claims fail the grounding gate."""
    judgments = []
    for claim in claims:
        chunks = [{"chunk_id": i, "content": context[i]} for i in claim["citations"]]
        judgment = judge(question, claim["text"], chunks) if chunks else {
            "label": "unsupported", "reason": "No citations supplied"
        }
        validate_judgment(judgment)
        judgments.append({"text": claim["text"], "citations": claim["citations"],
                          "label": judgment["label"], "reason": judgment["reason"]})
    score = sum(j["label"] == "supported" for j in judgments) / len(judgments)
    return score, judgments


def reward_function(response: str, record: dict, judge: Judge | None = None) -> dict:
    """Component reporting adapted from (GRACE RL github); new reward in [-1, 1].

    Invalid format/decision: -1. Correct abstention: +0.5.
    Fully supported answers: .5 + .5 * (.7 answer + .3 evidence).
    Otherwise: -.5 + .5 * support. Judge/API errors propagate instead of
    rewarding the policy. These starting weights need calibration before RL.
    """
    context = validate_record(record)
    result = dict(score=-1.0, format=0.0, choice=0.0, answer=0.0,
                  evidence=0.0, support=0.0, judgments=[], reason="")
    # GRACE Section 3.2: gate content scoring on valid format and the correct path.
    # Our penalties and pure-abstention branch differ from GRACE's reward scale.
    try:
        parsed = parse_response(response, context)
    except (ValueError, TypeError) as exc:
        return {**result, "reason": str(exc)}
    result["format"] = 1.0
    expected = "answer" if record["scenario"] == "positive" else "abstain"
    if parsed["decision"] != expected:
        return {**result, "reason": "Incorrect answer/abstain decision"}
    result["choice"] = 1.0
    if expected == "abstain":
        return {**result, "score": 0.5, "reason": "Correct abstention"}
    if judge is None:
        raise ValueError("A semantic judge is required for positive answers")
    claims = parsed["claims"]
    result["answer"] = answer_quality(claims, reference_answers(record))
    result["evidence"] = evidence_selection(claims, record["reference"]["gold_chunk_ids"])
    result["support"], result["judgments"] = citation_support(record["question"], claims, context, judge)
    if result["support"] < 1.0:
        result.update(score=-0.5 + 0.5 * result["support"],
                      reason="Incomplete citation support; graded by fully supported claim fraction")
    else:
        result["score"] = 0.5 + 0.5 * (0.7 * result["answer"] + 0.3 * result["evidence"])
        result["reason"] = "All claims supported; graded by answer quality and evidence selection"
    return result
