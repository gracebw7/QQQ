"""Train with rolling recovery checkpoints, save a final sampler, and evaluate.

From QQQ:
  uv run --extra post-training python post-training/train_qasper.py --dry-run
  uv run --extra post-training python post-training/train_qasper.py --steps 10
  uv run --extra post-training python post-training/train_qasper.py --eval-only
  uv run --extra post-training python post-training/train_qasper.py --resume

Training follows tinker_rl_example.py / Tinker's First RL tutorial:
https://tinker-docs.thinkingmachines.ai/tutorials/basics/first-rl/
Grouped rewards and token advantages also follow GRACE, Section 3.3:
https://arxiv.org/html/2601.04525v1#S3.SS3
Unlike GRACE, this loop omits standard-deviation normalization and clipping.
One named final sampler checkpoint is retained per successful training run.
One rolling recovery checkpoint retains weights, optimizer and local loop state.
Per-step sampling snapshots are ephemeral.
The final checkpoint is for inference/evaluation, NOT optimizer-state resumption.
Evaluation uses generated responses and the fixed Qwen judge, not copied answers.
"""

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from time import monotonic
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from RLtraining import (DATASET_PATH, DEFAULT_JUDGE_MODEL, JudgeOutputError, TinkerJudge, build_prompt,
                        parse_response, reward_function, validate_record)
from qasper_test_data import prepare_test_candidates

HERE = Path(__file__).resolve().parent

# Less frequently changed settings live here. Legacy CLI overrides still work.
DEFAULTS = dict(
    judge_model=None,
    train_data=DATASET_PATH,
    test_data=HERE / "data/qasper/processed/test.jsonl",
    baseline_output=None,
    checkpoint_every=None,  # Resuming inherits the saved interval; new runs use 10.
    batch_size=4,
    group_size=4,
    rank=16,
    learning_rate=5e-5,
    temperature=1.0,
    max_tokens=1024,
    eval_limit=0,
    eval_concurrency=4,
    seed=42,
)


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


def latest_checkpoint(runs_dir):
    """Most recent completed save from THIS script's local run registry."""
    manifests = []
    for path in runs_dir.glob("run-*/checkpoint.json"):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if metadata.get("checkpoint_path", "").startswith("tinker://"):
            manifests.append((metadata["saved_at"], path, metadata))
    if not manifests:
        raise FileNotFoundError(f"No saved checkpoint manifests under {runs_dir}")
    _, path, metadata = max(manifests, key=lambda item: (item[0], str(item[1])))
    return path, metadata


def load_recovery(runs_dir, selection="latest"):
    """Find an incomplete run's committed recovery state, never an inference checkpoint."""
    if selection == "latest":
        paths = [p for p in runs_dir.glob("run-*/recovery.json")
                 if not (p.parent / "checkpoint.json").exists()]
        if not paths:
            raise ValueError("No resumable recovery checkpoint found. Old runs cannot be recovered retroactively.")
        path = max(paths, key=lambda p: json.loads(p.read_text(encoding="utf-8"))["saved_at"])
    else:
        path = Path(selection)
        if path.is_dir():
            path /= "recovery.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    if state.get("kind") != "training_state" or "/weights/" not in state.get("checkpoint_path", ""):
        raise ValueError("Resume requires a recovery.json with model AND optimizer state")
    if (path.parent / "checkpoint.json").exists():
        raise ValueError("This run already has a final checkpoint; use --eval-only")
    if file_hash(Path(state["config"]["train_data"])) != state["train_sha256"]:
        raise ValueError("Training data changed since the recovery checkpoint")
    if file_hash(path.parent / "evaluation_inputs.jsonl") != state["evaluation_sha256"]:
        raise ValueError("Saved evaluation inputs changed since the recovery checkpoint")
    if file_hash(HERE / "RLtraining.py") != state["reward_sha256"]:
        raise ValueError("Reward code changed since checkpoint; restore it before resuming this run")
    return path.parent, state


def tuple_tree(value):
    """Restore random.Random state from JSON without unsafe pickle deserialization."""
    return tuple(tuple_tree(v) for v in value) if isinstance(value, list) else value


def save_recovery(service, trainer, judge, args, run_dir, next_step, updates, order, rng):
    """Commit new remote + local state BEFORE deleting the previous recovery save."""
    manifest_path = run_dir / "recovery.json"
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    saved = trainer.save_state(name=f"recovery-{updates}-{uuid4().hex[:8]}").result(timeout=300)
    keys = ("model", "rank", "seed", "max_tokens", "steps", "batch_size", "group_size",
            "temperature", "learning_rate", "checkpoint_every")
    config = {key: getattr(args, key, 10) for key in keys}
    config.update(judge_model=judge.model, train_data=str(args.train_data.resolve()))
    obsolete = list(previous.get("pending_deletions", []))
    if previous.get("checkpoint_path"):
        obsolete.append(previous["checkpoint_path"])
    state = dict(kind="training_state", checkpoint_path=saved.path, saved_at=utc_now(),
                 next_step=next_step, optimizer_updates=updates, remaining_order=list(order),
                 rng_state=rng.getstate(), config=config, pending_deletions=obsolete,
                 train_sha256=file_hash(args.train_data),
                 evaluation_sha256=file_hash(run_dir / "evaluation_inputs.jsonl"),
                 reward_sha256=file_hash(HERE / "RLtraining.py"))
    write_json(manifest_path, state)
    # If interrupted during cleanup, pending_deletions remain available for retry.
    remaining = []
    for old_path in obsolete:
        try:
            if old_path == saved.path or "/weights/" not in old_path:
                raise ValueError("Refusing to delete a non-recovery checkpoint")
            service.create_rest_client().delete_checkpoint_from_tinker_path(old_path).result(timeout=60)
        except Exception as exc:
            remaining.append(old_path)
            print(f"Recovery saved; old checkpoint cleanup failed ({type(exc).__name__}).", flush=True)
    state["pending_deletions"] = remaining
    write_json(manifest_path, state)
    print(f"Recovery saved after {updates} updates; next step {next_step + 1}: {manifest_path}", flush=True)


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


def train_policy(service, judge, rows, args, run_dir, context_limit, recovery=None):
    """Create or restore LoRA + optimizer; preserve data order and retained recovery."""
    import tinker

    if recovery:
        trainer = service.create_training_client_from_state_with_optimizer(
            recovery["checkpoint_path"]).result(timeout=300)
    else:
        trainer = service.create_lora_training_client(
            base_model=args.model, rank=args.rank, seed=args.seed,
        ).result(timeout=300)
    tokenizer = trainer.get_tokenizer()
    # Preflight every training prompt; never silently trim gold evidence.
    prompts = [prompt_tokens(tokenizer, row, args.max_tokens, context_limit) for row in rows]
    rng = random.Random(args.seed)
    order = list(recovery["remaining_order"]) if recovery else []
    updates = recovery["optimizer_updates"] if recovery else 0
    start_step = recovery["next_step"] if recovery else 0
    if recovery:
        rng.setstate(tuple_tree(recovery["rng_state"]))
    checkpoint_every = getattr(args, "checkpoint_every", 10)
    last_saved_step = start_step if recovery else -1
    last_saved_updates = updates
    # Separate attempts preserve logs beyond the checkpoint without double-counting them.
    logs_dir = new_folder(run_dir, "resume") if recovery else run_dir
    if recovery:
        write_json(logs_dir / "resume_from.json", recovery)
    with (logs_dir / "training_samples.jsonl").open("w", encoding="utf-8") as samples_log, \
            (logs_dir / "training_steps.jsonl").open("w", encoding="utf-8") as steps_log:
        for step in range(start_step, args.steps):
            # Tinker automatically expires old temporary snapshots; these are not retained checkpoints.
            sampler = trainer.save_weights_and_get_sampling_client().result(timeout=300)
            batch = []
            while len(batch) < args.batch_size:
                if not order:
                    order = list(range(len(rows)))
                    rng.shuffle(order)
                batch.append(order.pop())
            datums, rewards_seen, mixed_groups = [], [], 0
            unique_response_counts = []
            judge_error_groups = 0
            for group_index, index in enumerate(batch):
                row, prompt = rows[index], prompts[index]
                samples = sampler.sample(
                    prompt=tinker.ModelInput.from_ints(prompt), num_samples=args.group_size,
                    sampling_params=tinker.SamplingParams(
                        # Do not share a fixed sampling seed across a response group.
                        # The observed seeded batches returned identical completions.
                        # --seed still controls data order and LoRA initialization.
                        max_tokens=args.max_tokens, temperature=args.temperature),
                ).result(timeout=300).sequences
                if len(samples) != args.group_size:
                    raise ValueError("Sampler returned an incomplete response group")
                scored = score_group(samples, tokenizer, row, judge, samples_log, step, group_index)
                if scored is None:
                    judge_error_groups += 1
                    continue
                rewards, responses = scored
                rewards_seen.extend(rewards)
                unique_response_counts.append(len(set(responses)))
                if max(rewards) - min(rewards) < 1e-12:
                    # Equal rewards produce zero advantages and no learning signal.
                    continue
                mixed_groups += 1
                # GRACE Section 3.3 uses group-relative rewards for token advantages.
                # This Tinker variant subtracts the mean without dividing by std.
                baseline = sum(rewards) / len(rewards)
                for sample, reward in zip(samples, rewards, strict=True):
                    inputs, loss_inputs = datum_arrays(prompt, sample.tokens, sample.logprobs, reward - baseline)
                    datums.append(tinker.Datum(model_input=tinker.ModelInput.from_ints(inputs),
                                               loss_fn_inputs=loss_inputs))
            metrics = {}
            if datums:
                # Differentiate the token loss, then apply one update per fresh batch.
                # Tinker objective: https://tinker-docs.thinkingmachines.ai/tinker/losses/importance-sampling/
                result = trainer.forward_backward(datums, "importance_sampling").result(timeout=300)
                trainer.optim_step(tinker.AdamParams(learning_rate=args.learning_rate)).result(timeout=300)
                metrics = result.metrics
                updates += 1
            report = dict(step=step + 1, mean_reward=sum(rewards_seen) / len(rewards_seen) if rewards_seen else None,
                          judge_error_groups=judge_error_groups,
                          mixed_groups=mixed_groups, optimizer_updates=updates,
                          unique_responses_per_group=unique_response_counts,
                          duplicate_only_groups=sum(count == 1 for count in unique_response_counts),
                          training_sequences=len(datums), loss_metrics=metrics)
            append_json(steps_log, report)
            print(json.dumps(report), flush=True)
            if updates > last_saved_updates and updates % checkpoint_every == 0:
                save_recovery(service, trainer, judge, args, run_dir, step + 1, updates, order, rng)
                last_saved_updates, last_saved_step = updates, step + 1
            if not mixed_groups:
                print("No reward variation in this batch: no update. Check response diversity "
                      "and training_samples.jsonl before increasing the run size.", flush=True)
    if not updates:
        raise RuntimeError("No usable reward variation (identical rewards or judge errors); "
                           "no optimizer updates or checkpoint saved")
    # Protect the final interval too, even when it contains fewer than ten updates.
    if last_saved_step != args.steps:
        save_recovery(service, trainer, judge, args, run_dir, args.steps, updates, order, rng)
    # Exactly one permanent checkpoint per run, suitable for subsequent sampling.
    saved = trainer.save_weights_for_sampler(name="final").result(timeout=300)
    manifest = dict(checkpoint_path=saved.path, saved_at=utc_now(), base_model=args.model,
                    judge_model=judge.model, kind="sampler_weights", optimizer_updates=updates,
                    resumable_optimizer_state=False)
    write_json(run_dir / "checkpoint.json", manifest)
    return manifest


def summarize_evaluation(results):
    """Aggregate scored rows; keep infrastructure errors separate from model scores."""
    valid = [r for r in results if r["status"] == "scored"]
    summary = {"total": len(results), "scored": len(valid), "errors": len(results) - len(valid)}
    summary["mean_components"] = {
        key: sum(r[key] for r in valid) / len(valid) if valid else None
        for key in ("score", "format", "choice", "answer", "evidence", "support")
    }
    summary["by_scenario"] = {}
    for scenario in ("positive", "abstention"):
        subset = [r for r in valid if r["scenario"] == scenario]
        summary["by_scenario"][scenario] = {
            "scored": len(subset),
            "mean_reward": sum(r["score"] for r in subset) / len(subset) if subset else None,
            "abstention_rate": sum(r["decision"] == "abstain" for r in subset) / len(subset) if subset else None,
        }
    answered = [r for r in valid if r["decision"] == "answer" and r["judgments"]]
    summary["answers_with_judge_results"] = len(answered)
    summary["fully_supported_answer_rate"] = (
        sum(r["support"] == 1 for r in answered) / len(answered) if answered else None)
    positives = [r for r in valid if r["scenario"] == "positive"]
    negatives = [r for r in valid if r["scenario"] == "abstention"]
    counts = {
        "valid_format": (sum(r["format"] == 1 for r in valid), len(valid)),
        "correct_decision": (sum(r["choice"] == 1 for r in valid), len(valid)),
        "unnecessary_abstention": (sum(r["decision"] == "abstain" for r in positives), len(positives)),
        "correct_abstention": (sum(r["decision"] == "abstain" for r in negatives), len(negatives)),
        "fully_supported_judged_answers": (sum(r["support"] == 1 for r in answered), len(answered)),
    }
    summary["rates"] = {name: {"count": n, "denominator": d, "percent": 100 * n / d if d else None}
                        for name, (n, d) in counts.items()}
    return summary


def load_baseline_reference(evaluation_dir):
    """Reuse the exact test inputs, judge, token budget and seed of a completed evaluation."""
    reference = json.loads((evaluation_dir / "summary.json").read_text(encoding="utf-8"))
    if reference.get("status") != "complete" or not reference.get("checkpoint"):
        raise ValueError("Baseline comparison needs a completed fine-tuned evaluation")
    inputs = evaluation_dir.parent / "evaluation_inputs.jsonl"
    if file_hash(inputs) != reference["evaluation_inputs_sha256"]:
        raise ValueError("Evaluation inputs changed since the original evaluation")
    if file_hash(HERE / "RLtraining.py") != reference["reward_sha256"]:
        raise ValueError("Reward code changed; reevaluate the fine-tuned model before comparing")
    return reference


def bounded_results(function, items, workers):
    """Overlap remote waits; keep at most workers examples in flight.

    Only the caller writes files. Results arrive in completion order.
    """
    if workers < 1:
        raise ValueError("Concurrency must be positive")
    iterator = iter(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = set()
        for _ in range(workers):
            item = next(iterator, None)
            if item is not None:
                pending.add(pool.submit(function, item))
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                yield future.result()
                item = next(iterator, None)
                if item is not None:
                    pending.add(pool.submit(function, item))


def evaluate_checkpoint(service, judge, manifest_path, manifest, args, context_limit, baseline_reference=None):
    """Reload the saved checkpoint, generate answers, persist every evaluated row."""
    import tinker

    rows = read_jsonl(manifest_path.parent / "evaluation_inputs.jsonl")
    is_baseline = baseline_reference is not None or getattr(args, "eval_base_run", None) is not None
    concurrency = getattr(args, "eval_concurrency", 4)
    output_dir = getattr(args, "baseline_output", None) if is_baseline else None
    if output_dir is not None:
        # Never overwrite predictions from an earlier baseline.
        output_dir.mkdir(parents=True, exist_ok=False)
    else:
        output_dir = new_folder(manifest_path.parent, "baseline" if is_baseline else "eval")
    metadata = dict(checkpoint=None if is_baseline else manifest,
                    evaluated_model=manifest.get("base_model"),
                    evaluation_kind="base_model" if is_baseline else "fine_tuned",
                    started_at=utc_now(), judge_model=judge.model,
                    seed=args.seed, temperature=0.0, max_tokens=args.max_tokens,
                    eval_concurrency=concurrency,
                    evaluation_inputs_sha256=file_hash(manifest_path.parent / "evaluation_inputs.jsonl"),
                    reward_sha256=file_hash(HERE / "RLtraining.py"))
    write_json(output_dir / "evaluation_config.json", metadata)
    if is_baseline:
        sampler = service.create_sampling_client(base_model=manifest["base_model"]).result(timeout=300)
    else:
        sampler = service.create_sampling_client(model_path=manifest["checkpoint_path"]).result(timeout=300)
    tokenizer = sampler.get_tokenizer()
    def evaluate_one(item):
        index, row = item
        record = {**row, "checkpoint_path": None if is_baseline else manifest["checkpoint_path"],
                  "evaluation_kind": metadata["evaluation_kind"], "evaluation_index": index,
                  "response": None}
        try:
            prompt = prompt_tokens(tokenizer, row, args.max_tokens, context_limit)
            sample = sampler.sample(prompt=tinker.ModelInput.from_ints(prompt), num_samples=1,
                sampling_params=tinker.SamplingParams(max_tokens=args.max_tokens, temperature=0.0,
                                                     seed=args.seed + index)).result(timeout=300).sequences[0]
            record["response"] = tokenizer.decode(sample.tokens, skip_special_tokens=True).strip()
            record["stop_reason"] = sample.stop_reason
            response, scores = score_sample(sample, tokenizer, row, judge)
            try:
                decision = parse_response(response, validate_record(row))["decision"]
            except (ValueError, TypeError):
                decision = "invalid"
            record.update(status="scored", decision=decision, **scores)
        except Exception as exc:
            # Infrastructure/judge failures are not model errors or zero rewards.
            record.update(status="error", error_type=type(exc).__name__)
        return record

    results = []
    started = monotonic()
    print(f"Evaluating {len(rows)} examples with concurrency {concurrency}: {output_dir}", flush=True)
    with (output_dir / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for record in bounded_results(evaluate_one, enumerate(rows), concurrency):
            append_json(stream, record)
            results.append(record)
            completed = len(results)
            if completed % 10 == 0 or completed == len(rows):
                elapsed = monotonic() - started
                eta = elapsed / completed * (len(rows) - completed)
                print(f"Evaluated {completed}/{len(rows)}; {completed / max(elapsed, .001):.2f} examples/sec; "
                      f"estimated remaining {eta / 60:.1f} minutes", flush=True)
    summary = {**metadata, "finished_at": utc_now(), **summarize_evaluation(results)}
    summary["status"] = "complete" if summary["errors"] == 0 else "incomplete"
    write_json(output_dir / "summary.json", summary)
    if baseline_reference is not None:
        # Compare the same denominators; do not report deltas for incomplete evaluations.
        comparison = {"fine_tuned_evaluation": str(args.eval_base.resolve()),
                      "baseline_evaluation": str(output_dir.resolve()),
                      "status": summary["status"],
                      "note": "Differences are fine-tuned minus base; reward is not accuracy."}
        if not summary["errors"]:
            comparison["mean_components"] = {
                key: {"base": summary["mean_components"][key],
                      "fine_tuned": baseline_reference["mean_components"][key],
                      "difference": baseline_reference["mean_components"][key] - summary["mean_components"][key]}
                for key in summary["mean_components"]}
            comparison["abstention_rates"] = {
                scenario: {"base": summary["by_scenario"][scenario]["abstention_rate"],
                           "fine_tuned": baseline_reference["by_scenario"][scenario]["abstention_rate"]}
                for scenario in ("positive", "abstention")}
        write_json(output_dir / "comparison.json", comparison)
    print(f"Evaluation files: {output_dir}", flush=True)
    if summary["errors"]:
        raise RuntimeError(f"Evaluation had {summary['errors']} errors; inspect predictions.jsonl")
    return output_dir


def parse_args(argv=None):
    """Expose everyday options; retain advanced flags for existing commands."""
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description="Train QASPER, resume a run, or evaluate a checkpoint.",
                                     epilog="Tuning defaults are in DEFAULTS near the top of this file. Use --help-all for legacy overrides.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="Prepare and validate data; no API calls")
    modes.add_argument("--eval-only", action="store_true", help="Evaluate latest saved run; no training/checkpoint save")
    modes.add_argument("--eval-base", type=Path, nargs="?", const=Path("latest"), metavar="EVAL_DIR",
                       help="Evaluate original base model against a completed evaluation (default: latest under --runs-dir)")
    modes.add_argument("--eval-base-run", type=Path, nargs="?", const=Path("latest"), metavar="RUN_DIR",
                       help="Evaluate base model using a run's frozen test inputs, even before training finishes")
    modes.add_argument("--resume", nargs="?", const="latest", metavar="RUN_DIR",
                       help="Resume latest incomplete recovery, or the specified run folder")
    parser.add_argument("--model", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--runs-dir", type=Path, default=HERE / "runs")
    parser.add_argument("--steps", type=int, default=None,
                        help="Total target steps (new run: 10)")
    parser.add_argument("--help-all", action="store_true", help=argparse.SUPPRESS)
    advanced = parser.add_argument_group("Advanced overrides (normally edit DEFAULTS)")
    path_settings = {"train_data", "test_data", "baseline_output"}
    for name, default in DEFAULTS.items():
        value_type = Path if name in path_settings else int if name == "checkpoint_every" else type(default)
        if name == "judge_model":
            value_type = str
        advanced.add_argument(
            "--" + name.replace("_", "-"), type=value_type, default=default,
            help=f"Default: {default}" if "--help-all" in argv else argparse.SUPPRESS,
        )
    if "--help-all" in argv:
        parser.print_help()
        parser.exit()
    args = parser.parse_args(argv)
    return parser, args


def prepare_run(parser, args, argv=None):
    """Resolve saved settings and inputs before opening any remote clients."""
    train = manifest = manifest_path = None
    if args.baseline_output is not None and args.eval_base is None and args.eval_base_run is None:
        parser.error("--baseline-output requires --eval-base or --eval-base-run")
    if args.baseline_output is not None and args.baseline_output.exists():
        parser.error("--baseline-output must not already exist")
    if args.eval_base == Path("latest"):
        candidates = []
        for summary_path in args.runs_dir.glob("run-*/eval-*/summary.json"):
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if summary.get("status") == "complete" and summary.get("checkpoint"):
                candidates.append(summary_path)
        if not candidates:
            parser.error(f"No completed fine-tuned evaluation under {args.runs_dir}. Wait for training and evaluation to finish.")
        args.eval_base = max(candidates, key=lambda path: path.stat().st_mtime).parent
        print(f"Using completed evaluation: {args.eval_base}", flush=True)
    recovery = None
    baseline_reference = None
    if args.resume:
        allowed = {"--resume", "--runs-dir", "--steps", "--checkpoint-every", "--eval-concurrency"}
        if any(arg.split("=")[0] not in allowed for arg in (sys.argv[1:] if argv is None else argv) if arg.startswith("--")):
            parser.error("Resume restores run settings; only --steps, --checkpoint-every, --eval-concurrency and --runs-dir may be overridden")
        target, interval = args.steps, args.checkpoint_every
        try:
            run_dir, recovery = load_recovery(args.runs_dir, args.resume)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        for key, value in recovery["config"].items():
            setattr(args, key, Path(value) if key == "train_data" else value)
        if target is not None:
            args.steps = target
        if interval is not None:
            args.checkpoint_every = interval
        if args.steps < recovery["next_step"]:
            parser.error("--steps cannot be less than the saved completed step count")
        train = read_jsonl(args.train_data)
        for row in train:
            validate_record(row)
        print(f"Resuming {run_dir} after step {recovery['next_step']} "
              f"({recovery['optimizer_updates']} optimizer updates)", flush=True)
    args.steps = 10 if args.steps is None else args.steps
    args.checkpoint_every = 10 if args.checkpoint_every is None else args.checkpoint_every
    if args.checkpoint_every < 1 or args.eval_concurrency < 1:
        parser.error("--checkpoint-every and --eval-concurrency must be positive")
    if min(args.steps, args.batch_size, args.rank, args.max_tokens) < 1 or args.group_size < 2:
        parser.error("Positive sizes required; group-size must be at least 2")
    if args.eval_limit < 0 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0 \
            or not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("Invalid learning rate, temperature, or evaluation limit")
    if args.eval_base_run is not None:
        if args.eval_base_run == Path("latest"):
            candidates = [p.parent for p in args.runs_dir.glob("run-*/config.json")
                          if (p.parent / "evaluation_inputs.jsonl").is_file()]
            if not candidates:
                parser.error(f"No prepared training run under {args.runs_dir}")
            args.eval_base_run = max(candidates, key=lambda p: p.name)
        run_dir = args.eval_base_run
        try:
            config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
            rows = read_jsonl(run_dir / "evaluation_inputs.jsonl")
            if not rows:
                raise ValueError("Run has no frozen evaluation inputs")
            for row in rows:
                validate_record(row)
            for key in ("model", "seed", "max_tokens"):
                setattr(args, key, config[key])
            args.judge_model = args.judge_model or config.get("judge_model")
        except (OSError, ValueError, KeyError) as exc:
            parser.error(str(exc))
        manifest = {"base_model": args.model}
        manifest_path = run_dir / "checkpoint.json"
        print(f"Evaluating base model {args.model} using frozen inputs from {run_dir}", flush=True)
    elif args.eval_base:
        try:
            baseline_reference = load_baseline_reference(args.eval_base)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        manifest = baseline_reference["checkpoint"]
        run_dir = args.eval_base.parent
        manifest_path = run_dir / "checkpoint.json"
        args.model = manifest["base_model"]
        args.judge_model = baseline_reference["judge_model"]
        args.seed = baseline_reference["seed"]
        args.max_tokens = baseline_reference["max_tokens"]
    elif args.eval_only:
        try:
            manifest_path, manifest = latest_checkpoint(args.runs_dir)
        except FileNotFoundError:
            parser.error("No saved checkpoint found. First complete a training run with optimizer "
                         "updates, or point --runs-dir to an existing successful run collection. "
                         "Judge tests and dry runs do not create checkpoints.")
        args.model = manifest["base_model"]
        args.judge_model = args.judge_model or manifest["judge_model"]
        run_dir = manifest_path.parent
    elif not args.resume:
        run_dir = new_folder(args.runs_dir, "dry-run" if args.dry_run else "run")
        write_json(run_dir / "config.json", {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
        # Preserve the exact scripts used for later interpretation of scores.
        for name in ("RLtraining.py", "train_qasper.py", "qasper_test_data.py"):
            shutil.copy2(HERE / name, run_dir / name)
        train, _ = prepare_data(args, run_dir)
        if args.dry_run:
            print(f"Data validated without API calls. Inspect {run_dir / 'data_report.json'}")
            return None
    return run_dir, train, recovery, manifest_path, manifest, baseline_reference


def run_remote(args, run_dir, train, recovery, manifest_path, manifest, baseline_reference):
    """Train/evaluate with one service lifecycle and durable status reporting."""
    evaluation_only = args.eval_only or args.eval_base is not None or args.eval_base_run is not None
    from dotenv import load_dotenv
    import tinker

    load_dotenv(HERE.parent / ".env", override=False)
    status = "errored"
    service = tinker.ServiceClient(display_name="qasper-rl-evaluation" if evaluation_only else "qasper-rl")
    status_path = run_dir / ("latest_baseline_status.json" if args.eval_base or args.eval_base_run else
                            "latest_evaluation_status.json" if args.eval_only else "run_status.json")
    write_json(status_path, {"status": "running", "started_at": utc_now()})
    try:
        models = tinker.RestClient().get_server_capabilities().result(timeout=60).supported_models
        model = next((m for m in models if m.model_name == args.model), None)
        if model is None or model.sampleable is False or (not evaluation_only and model.trainable is False):
            raise ValueError("Policy model is unavailable for the requested operation")
        if not model.max_context_length:
            raise ValueError("Server did not supply the model context limit")
        with TinkerJudge(model=args.judge_model) as judge:
            if not evaluation_only:
                manifest = train_policy(service, judge, train, args, run_dir, model.max_context_length, recovery)
                manifest_path = run_dir / "checkpoint.json"
            evaluate_checkpoint(service, judge, manifest_path, manifest, args, model.max_context_length, baseline_reference)
        status = "success"
        write_json(status_path, {"status": "complete", "finished_at": utc_now()})
    except BaseException as exc:
        write_json(status_path, {"status": "failed", "finished_at": utc_now(),
                                 "error_type": type(exc).__name__,
                                 "checkpoint_saved": (run_dir / "checkpoint.json").exists(),
                                 "recovery_available": (run_dir / "recovery.json").exists()})
        raise
    finally:
        try:
            service.close(status).result(timeout=30)
        except Exception:
            if status == "success":
                raise


def main():
    parser, args = parse_args()
    run = prepare_run(parser, args)
    if run is not None:
        run_remote(args, *run)


if __name__ == "__main__":
    main()
