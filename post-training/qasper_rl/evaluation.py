"""Frozen-input evaluation, aggregate metrics, and base-model comparisons."""

import json
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from time import monotonic

from .training_utils import (file_hash, read_jsonl, new_folder, utc_now, write_json,
                             prompt_tokens, score_sample, append_json)
from .validation import parse_response, validate_record
from .provenance import reward_hash, reward_matches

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
    if not reward_matches(reference["reward_sha256"]):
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
                    reward_sha256=reward_hash())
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
