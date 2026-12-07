"""Orchestrate training and evaluation with durable status and client cleanup."""

from .settings import HERE
from .judge import TinkerJudge
from .training import train_policy
from .evaluation import evaluate_checkpoint
from .training_utils import utc_now, write_json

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
