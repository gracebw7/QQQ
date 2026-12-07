"""Paths and defaults for new runs; resume restores saved training settings."""

from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
DATASET_PATH = HERE / "data/qasper/rl/train_candidates.jsonl"
DEFAULT_JUDGE_MODEL = "Qwen/Qwen3.5-4B"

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
