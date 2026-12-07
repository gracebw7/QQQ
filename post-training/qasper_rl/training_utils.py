"""Run file I/O, data preparation, token alignment, and rollout scoring."""

import hashlib
import json
import math
import os
import random
from collections import Counter
from datetime import datetime, timezone
from uuid import uuid4

from qasper_test_data import prepare_test_candidates
from .validation import validate_record
from .prompts import build_prompt
from .rewards import reward_function
from .judge import JudgeOutputError

def utc_now():
    """Return a UTC timestamp for run metadata."""
    return datetime.now(timezone.utc).isoformat()


def new_folder(parent, prefix):
    """Create a unique directory for a run, resume attempt, or evaluation."""
    folder = parent / f"{prefix}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def write_json(path, value):
    """Atomically replace metadata so interruptions cannot leave a partial file."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def append_json(stream, value):
    """Write and flush one result so completed work remains inspectable."""
    stream.write(json.dumps(value, ensure_ascii=False) + "\n")
    stream.flush()


def read_jsonl(path):
    """Read nonempty JSON lines, accepting a UTF-8 byte-order mark."""
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def file_hash(path):
    """Fingerprint exact file bytes for resume and evaluation consistency checks."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tuple_tree(value):
    """Restore random.Random state from JSON without unsafe pickle deserialization."""
    return tuple(tuple_tree(v) for v in value) if isinstance(value, list) else value


def prepare_data(args, run_dir):
    """Validate split separation and save the exact test inputs used by this run."""
    train = read_jsonl(args.train_data)
    source = read_jsonl(args.test_data)
    if not train or not source:
        raise ValueError("Training and test inputs must be nonempty")
    # Reject leakage BEFORE filtering or applying a small evaluation limit.
    if {r["paper_id"] for r in train} & {r["paper_id"] for r in source}:
        raise ValueError("Training/test paper IDs overlap")
    for row in train:
        validate_record(row)
    if "scenario" in source[0]:
        test, report = source, {"candidate_count": len(source), "excluded": {}}
    else:
        test, report = prepare_test_candidates(source, seed=args.seed)
    if not test:
        raise ValueError("No usable test candidates")
    for row in test:
        validate_record(row)
    if args.eval_limit:
        test = random.Random(args.seed).sample(test, min(args.eval_limit, len(test)))
    report.update(evaluation_count=len(test), seed=args.seed,
                  train_source=str(args.train_data.resolve()), train_sha256=file_hash(args.train_data),
                  test_source=str(args.test_data.resolve()), test_sha256=file_hash(args.test_data),
                  evaluation_scenarios=dict(Counter(r["scenario"] for r in test)))
    with (run_dir / "evaluation_inputs.jsonl").open("w", encoding="utf-8") as stream:
        for row in test:
            append_json(stream, row)
    write_json(run_dir / "data_report.json", report)
    return train, test


def prompt_tokens(tokenizer, row, max_tokens, context_limit):
    """Apply the chat template and reject prompts that exceed the context budget."""
    tokens = tokenizer.apply_chat_template(
        [{"role": "user", "content": build_prompt(row)}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False, return_dict=False,
    )
    if not tokens or len(tokens) + max_tokens > context_limit:
        raise ValueError("Prompt and output budget exceed model context; no evidence was truncated")
    return tokens


def score_sample(sample, tokenizer, row, judge):
    """Decode a rollout and score it, penalizing unfinished generations."""
    response = tokenizer.decode(sample.tokens, skip_special_tokens=True).strip()
    if sample.stop_reason != "stop":
        scores = dict(score=-1.0, format=0.0, choice=0.0, answer=0.0, evidence=0.0,
                      support=0.0, judgments=[], reason="Generation did not finish normally")
    else:
        scores = reward_function(response, row, judge)
    return response, scores


def datum_arrays(prompt, tokens, logprobs, advantage):
    """Align next-token targets; train on completion tokens with one shared advantage."""
    # Target shifting and prompt masking follow Tinker's First RL tutorial (link above).
    if not prompt or not tokens or logprobs is None or len(tokens) != len(logprobs):
        raise ValueError("Sample needs tokens and aligned sampling log-probabilities")
    if not all(math.isfinite(value) for value in [advantage, *logprobs]):
        raise ValueError("Nonfinite training values")
    full = prompt + tokens
    padding = len(prompt) - 1
    return full[:-1], {
        "target_tokens": full[1:],
        "logprobs": [0.0] * padding + list(logprobs),
        "advantages": [0.0] * padding + [advantage] * len(tokens),
    }


def score_group(samples, tokenizer, row, judge, samples_log, step, group_index):
    """Log a complete group, or discard it if any judge call fails."""
    rewards, responses, group_log = [], [], []
    identity = dict(step=step + 1, group_index=group_index,
                    question_id=row["question_id"], annotation_id=row["annotation_id"])
    for sample in samples:
        try:
            response, scores = score_sample(sample, tokenizer, row, judge)
        except JudgeOutputError as exc:
            # A partial group would bias the group-relative baseline.
            append_json(samples_log, {**identity, "status": "skipped_judge_error",
                "error_type": type(exc).__name__,
                "responses": [tokenizer.decode(s.tokens, skip_special_tokens=True) for s in samples]})
            return None
        rewards.append(scores["score"])
        responses.append(response)
        group_log.append({**identity, "scenario": row["scenario"], "response": response,
                          "stop_reason": sample.stop_reason, **scores})
    for entry in group_log:
        append_json(samples_log, entry)
    return rewards, responses
