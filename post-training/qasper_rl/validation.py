"""Dataset and policy response validation."""

import json

def reference_answers(record: dict) -> list[str]:
    """Join spans of ONE annotation; these are answer parts, not alternatives."""
    answer = record["reference"]["answer"]
    if answer is None:
        return []
    if isinstance(answer, list):
        answer = "; ".join(answer)
    return [answer.strip()] if answer.strip() else []


def validate_record(record: dict) -> dict[int, str]:
    """Dataset errors raise; they must not become negative policy rewards."""
    if record["scenario"] not in {"positive", "abstention", "constructed_abstention"}:
        raise ValueError("Unknown scenario")
    chunks = record["evidence"]
    if any(type(c["chunk_id"]) is not int or not isinstance(c["content"], str) for c in chunks):
        raise ValueError("Chunks require integer IDs and text")
    context = {c["chunk_id"]: c["content"] for c in chunks}
    gold = record["reference"]["gold_chunk_ids"]
    if len(context) != len(chunks) or any(type(i) is not int for i in gold):
        raise ValueError("Invalid or duplicate chunk IDs")
    if not set(gold) <= context.keys():
        raise ValueError("Gold evidence missing from context")
    if record["scenario"] == "positive" and (not gold or not reference_answers(record)):
        raise ValueError("Positive example needs gold evidence and an answer")
    if record["scenario"] in {"abstention", "constructed_abstention"} and gold:
        raise ValueError("Abstention example must not contain gold IDs")
    return context


def _unique_keys(pairs):
    """Reject ambiguous JSON instead of silently overwriting duplicate keys."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def parse_response(response: str, context: dict[int, str]) -> dict:
    """Strict structure; empty citations are allowed but receive zero support."""
    parsed = json.loads(response, object_pairs_hook=_unique_keys)
    if not isinstance(parsed, dict) or set(parsed) != {"decision", "claims"}:
        raise ValueError("Expected decision and claims only")
    if parsed["decision"] not in ("answer", "abstain") or not isinstance(parsed["claims"], list):
        raise ValueError("Invalid decision or claims")
    if parsed["decision"] == "abstain":
        if parsed["claims"]:
            raise ValueError("Abstention cannot contain claims")
        return parsed
    if not parsed["claims"]:
        raise ValueError("Answer needs at least one claim")
    for claim in parsed["claims"]:
        if not isinstance(claim, dict) or set(claim) != {"text", "citations"}:
            raise ValueError("Each claim needs text and citations only")
        if not isinstance(claim["text"], str) or not claim["text"].strip():
            raise ValueError("Empty claim")
        ids = claim["citations"]
        if not isinstance(ids, list) or any(type(i) is not int or i not in context for i in ids):
            raise ValueError("Citation IDs must refer to supplied chunks")
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate citations in a claim")
    return parsed
