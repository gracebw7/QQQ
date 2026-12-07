"""Offline reward regression checks and opt-in live judge smoke tests."""

import json
import random
from pathlib import Path
from typing import Callable

from .settings import DATASET_PATH
from .judge import Judge, TinkerJudge, make_semantic_judge, validate_judgment
from .prompts import build_prompt
from .validation import reference_answers, parse_response
from .rewards import reward_function, answer_quality, evidence_selection, rouge_l_reward, citation_support

def load_small_subset(path=DATASET_PATH, positives=20, abstentions=10, seed=42) -> list[dict]:
    """Reproducible stratified sample; does not write to the dataset."""
    if positives < 0 or abstentions < 0:
        raise ValueError("Sample sizes cannot be negative")
    with Path(path).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    rng = random.Random(seed)
    subset = []
    for scenario, count in (("positive", positives), ("abstention", abstentions)):
        candidates = [r for r in rows if r["scenario"] == scenario
                      or (scenario == "abstention" and r["scenario"] == "constructed_abstention")]
        subset.extend(rng.sample(candidates, count))
    rng.shuffle(subset)
    return subset


def test_small_subset(judge: Judge, response_fn: Callable[[str], str], *,
                      path=DATASET_PATH, positives=20, abstentions=10, seed=42) -> list[dict]:
    """Evaluate real responses; supplied model/judge calls may incur cost.

    response_fn receives only build_prompt(record). Returns per-example diagnostics
    for human review, not held-out evaluation. No files are written.
    Provider errors propagate. Use make_semantic_judge(your_text_generator)
    to adapt a fixed local or hosted judge; keep it separate from the policy.
    """
    results = []
    for row in load_small_subset(path, positives, abstentions, seed):
        response = response_fn(build_prompt(row))
        results.append({"question_id": row["question_id"], "annotation_id": row["annotation_id"],
                        "scenario": row["scenario"], "response": response,
                        **reward_function(response, row, judge)})
    return results


def run_self_tests(path=DATASET_PATH) -> dict:
    """Offline checks on actual rows; scripted judges test logic, NOT semantics."""
    rows = load_small_subset(path, positives=3, abstentions=2)
    checks = 0

    def encode(text, ids):
        return json.dumps({"decision": "answer", "claims": [{"text": text, "citations": ids}]})

    def supported(question, claim, chunks):
        return {"label": "supported", "reason": "Scripted test label, not semantic validation"}

    def unsupported(question, claim, chunks):
        return {"label": "unsupported", "reason": "Scripted test label"}

    abstain = '{"decision":"abstain","claims":[]}'
    for row in rows:
        gold = row["reference"]["gold_chunk_ids"]
        is_positive = row["scenario"] == "positive"
        assert reward_function(abstain, row)["score"] == (-1 if is_positive else 0.5)
        assert reward_function("not JSON", row)["score"] == -1
        assert reward_function(encode("A claim", [999999]), row)["score"] == -1
        assert reward_function('{"decision":"abstain","claims":[],"extra":"hidden answer"}', row)["score"] == -1
        checks += 4
        if not is_positive:
            assert reward_function(encode("A fabricated answer", []), row)["score"] == -1
            checks += 1
            continue
        answer = reference_answers(row)[0]
        response = encode(answer, gold)
        assert abs(reward_function(response, row, supported)["score"] - 1.0) < 1e-9
        assert reward_function(response, row, unsupported)["score"] == -0.5
        assert reward_function(encode(answer, []), row, supported)["score"] == -0.5
        distractor = next((c["chunk_id"] for c in row["evidence"] if c["chunk_id"] not in gold), None)
        if distractor is not None:
            wrong = reward_function(encode(answer, [distractor]), row, unsupported)
            assert wrong["evidence"] == 0 and wrong["score"] == -0.5
            checks += 1
        try:
            reward_function(response, row, lambda *_: {"label": "invalid"})
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid judge output must not become a reward")
        checks += 4
    assert reference_answers({"reference": {"answer": ["first", "second"]}}) == ["first; second"]
    assert answer_quality([{"text": "no"}], ["yes"]) == 0
    assert evidence_selection([{"citations": [1]}], [1, 2]) == 2 / 3
    assert rouge_l_reward("positive predicates", ["positive and negative predicates"]) < 1
    context = {1: "First supporting passage", 2: "Second supporting passage"}
    claims = [{"text": "First claim", "citations": [1]},
              {"text": "Second claim", "citations": [2]}]
    mixed_judge = lambda question, claim, chunks: {
        "label": "supported" if claim == "First claim" else "partial", "reason": "Test"
    }
    assert citation_support("Question", claims, context, mixed_judge)[0] == 0.5
    for bad in ('{"decision":"answer","claims":[]}',
                '{"decision":"abstain","decision":"answer","claims":[]}',
                encode("Claim", [True]), encode("Claim", [1, 1])):
        try:
            parse_response(bad, context)
        except ValueError:
            checks += 1
        else:
            raise AssertionError("Malformed response accepted")
    # Exercise the adapter without making network calls.
    captured = []
    def fake_generate(prompt):
        captured.append(prompt)
        return '{"label":"supported","reason":"Test"}'
    wrapped = make_semantic_judge(fake_generate)
    assert wrapped("Question", "Claim", [{"chunk_id": 1, "content": "Source"}])["label"] == "supported"
    assert '"cited_passages"' in captured[0]
    # Exercise the Tinker verdict parser without constructing a network client.
    adapter = TinkerJudge.__new__(TinkerJudge)
    adapter.max_tokens = 1024
    adapter.generate_text = lambda _, **kwargs: '```json\n{"label":"supported","reason":"Test"}\n```'
    assert adapter("Question", "Claim", [])["label"] == "supported"
    for invalid in ('not json', '{"label":"maybe","reason":"Test"}',
                    '{"label":"supported","reason":""}',
                    '{"label":"supported","label":"unsupported","reason":"Test"}'):
        adapter.generate_text = lambda _, value=invalid, **kwargs: value
        try:
            adapter("Question", "Claim", [])
        except ValueError:
            checks += 1
        else:
            raise AssertionError("Invalid Tinker verdict accepted")
    return {"examples": len(rows), "checks_passed": checks + 8,
            "judge": "scripted; semantic accuracy NOT tested"}


def test_tinker_judge(judge: Judge, path=DATASET_PATH) -> dict:
    """Five live calls: three controlled claims, then two Qasper reference answers.

    Reports disagreements for review rather than assuming gold answers are always
    supported by the selected chunks. This is a smoke test, not judge calibration.
    """
    chunks = [{"chunk_id": 0, "content": "The experiment used 100 participants. No participants received medication."}]
    controlled = []
    for claim, expected in (
        ("The experiment used 100 participants.", "supported"),
        ("Participants received medication.", "contradicted"),
        ("The participants were all 30 years old.", "unsupported"),
    ):
        verdict = judge("What does the experiment report?", claim, chunks)
        validate_judgment(verdict)
        controlled.append({"claim": claim, "expected": expected, **verdict,
                           "matches_expected": verdict["label"] == expected})
    examples = []
    for row in load_small_subset(path, positives=2, abstentions=0):
        response = json.dumps({"decision": "answer", "claims": [{
            "text": reference_answers(row)[0],
            "citations": row["reference"]["gold_chunk_ids"],
        }]})
        examples.append({"question_id": row["question_id"],
                         **reward_function(response, row, judge)})
    return {"controlled": controlled, "qasper_reference_responses": examples}
