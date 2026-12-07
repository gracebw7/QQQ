"""Snapshot source files and verify scoring compatibility across the module split."""

import hashlib
import json
import shutil
from pathlib import Path

from .settings import HERE

PACKAGE = Path(__file__).resolve().parent
REWARD_FILES = (
    "__init__.py", "settings.py", "validation.py", "prompts.py", "judge.py", "rewards.py",
)


def reward_hash():
    """Fingerprint the complete scoring implementation, not the legacy wrapper."""
    digest = hashlib.sha256()
    for name in REWARD_FILES:
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update((PACKAGE / name).read_bytes())
    return digest.hexdigest()


def reward_matches(saved_hash):
    """Accept pre-split hashes only while the equivalent scoring bundle is unchanged.

    Already-running processes may record the wrapper's hash after the split.
    Both it and the original file are recognized without rewriting their manifests.
    Any subsequent scoring change disables this migration path.
    """
    current = reward_hash()
    if saved_hash == current:
        return True
    migration = json.loads((PACKAGE / "legacy_hashes.json").read_text(encoding="utf-8"))
    return (current == migration["refactored_reward_hash"]
            and saved_hash in migration["legacy_reward_hashes"])


def snapshot_sources(run_dir):
    """Keep a complete source snapshot for each new run, including the package."""
    for name in ("RLtraining.py", "train_qasper.py", "qasper_test_data.py"):
        shutil.copy2(HERE / name, run_dir / name)
    shutil.copytree(PACKAGE, run_dir / PACKAGE.name,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
