"""Final checkpoint discovery and rolling optimizer-state recovery."""

import json
from pathlib import Path
from uuid import uuid4

from .training_utils import file_hash, write_json, utc_now
from .provenance import reward_hash, reward_matches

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
    if not reward_matches(state["reward_sha256"]):
        raise ValueError("Reward code changed since checkpoint; restore it before resuming this run")
    return path.parent, state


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
                 reward_sha256=reward_hash())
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
