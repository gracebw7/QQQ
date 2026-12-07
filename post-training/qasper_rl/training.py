"""Grouped rollouts and mean-centered token advantages with Tinker LoRA updates.

Follows Tinker First RL and GRACE section 3.3, without std normalization or clipping."""

import json
import random

from .training_utils import (prompt_tokens, tuple_tree, new_folder, write_json,
                             score_group, datum_arrays, append_json, utc_now)
from .checkpoints import save_recovery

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
