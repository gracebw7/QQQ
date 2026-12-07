"""Resolve training, resume, and evaluation inputs before connecting to Tinker."""

import json
import math
import sys
from pathlib import Path

from .settings import HERE
from .training_utils import read_jsonl, new_folder, write_json, prepare_data
from .validation import validate_record
from .checkpoints import latest_checkpoint, load_recovery
from .evaluation import load_baseline_reference
from .provenance import snapshot_sources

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
        snapshot_sources(run_dir)
        train, _ = prepare_data(args, run_dir)
        if args.dry_run:
            print(f"Data validated without API calls. Inspect {run_dir / 'data_report.json'}")
            return None
    return run_dir, train, recovery, manifest_path, manifest, baseline_reference
