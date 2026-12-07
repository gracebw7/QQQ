"""Command-line interfaces for training and reward checks."""

import argparse
import json
import sys
from pathlib import Path

from .settings import HERE, DATASET_PATH, DEFAULT_JUDGE_MODEL, DEFAULTS
from .run_setup import prepare_run
from .runner import run_remote

def parse_args(argv=None):
    """Expose everyday options; retain advanced flags for existing commands."""
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description="Train QASPER, resume a run, or evaluate a checkpoint.",
                                     epilog="Tuning defaults are in qasper_rl/settings.py. Use --help-all for legacy overrides.")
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


def main():
    parser, args = parse_args()
    run = prepare_run(parser, args)
    if run is not None:
        run_remote(args, *run)


def reward_main():
    from .judge import TinkerJudge
    from .reward_checks import run_self_tests, test_tinker_judge

    parser = argparse.ArgumentParser(description="Qasper grounded reward checks")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--self-test", action="store_true", help="Run offline scoring regression checks")
    modes.add_argument("--test-tinker-judge", action="store_true", help="Run five live judge calls (uses Tinker credits)")
    parser.add_argument("--judge-model", default=None, help="Override TINKER_JUDGE_MODEL / Qwen3.5-4B default")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(run_self_tests(args.dataset), indent=2))
    elif args.test_tinker_judge:
        with TinkerJudge(model=args.judge_model) as judge:
            print(json.dumps({"model": judge.model, **test_tinker_judge(judge, args.dataset)}, indent=2))
    else:
        parser.print_help()
