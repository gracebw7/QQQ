# Grounded QASPER RL training

This directory trains a Qwen model on Tinker to answer research questions using supplied evidence, attach chunk citations to individual claims, and abstain when the context is insufficient. Training updates LoRA adapters; a separate, fixed Qwen model judges citation support.

## Results and checkpoint

### Qwen3.5-4B grounded RL runs

Original run: `run-20261205T222442Z-d2efb971`.

**Published checkpoint** · [Open in Tinker Playground](https://tinker.thinkingmachines.ai/playground?mode=checkpoint&checkpoint=tinker%3A%2F%2F25533995-0bbd-55c5-85ea-24af12df6e1a%3Atrain%3A0%2Fsampler_weights%2Ffinal)

```text
tinker://25533995-0bbd-55c5-85ea-24af12df6e1a:train:0/sampler_weights/final
```

Latest run: `run-20261207T061914Z-f8609cba`, trained on 3,406 examples (1,703 answer / 1,703 abstain), with 852 steps and 433 optimizer updates.

**Latest published checkpoint** · [Open in Tinker Playground](https://tinker.thinkingmachines.ai/playground?mode=checkpoint&checkpoint=tinker%3A%2F%2F240edaae-9ada-5371-b6b0-8667026cf44c%3Atrain%3A0%2Fsampler_weights%2Ffinal)

```text
tinker://240edaae-9ada-5371-b6b0-8667026cf44c:train:0/sampler_weights/final
```

All four evaluations used the same 2,536 frozen test examples (matching input hashes). The original RL run improved the overall answer/abstain decision rate but lowered correct abstention. The latest run collapsed toward abstention: it answered only 10 examples and abstained on the other 2,526. Its evaluation completed with zero infrastructure/judge errors. The app continues to use the original checkpoint.

| Metric | Qwen/Qwen3.5-4B (baseline) | Qwen/Qwen3.5-9B (baseline) | Qwen/Qwen3.5-4B + project RL (original dataset, 85/15 answer/abstain) | Qwen/Qwen3.5-4B + project RL (latest dataset, 50/50 answer/abstain) | Qwen/Qwen3.5-4B + project RL (new reward, latest dataset, 50/50 answer/abstain) | Qwen/Qwen3.5-9B + project RL (new reward, latest dataset, 50/50 answer/abstain) |
|---|---:|---:|---:|---:|---:|---:|
| Reward function used (points earned/lost) | — | — | Invalid format or wrong decision: −1;<br>correct abstention: +1;<br>any unsupported claim: 0;<br>fully supported answer: 0.4A + 0.2E + 0.4S | Invalid format or wrong decision: −1;<br>correct abstention: +1;<br>any unsupported claim: 0;<br>fully supported answer: 0.4A + 0.2E + 0.4S | Invalid format or wrong decision: −1;<br>correct abstention: +0.5;<br>any unsupported claim: −0.5 + 0.5S;<br>fully supported answer: 0.5 + 0.35A + 0.15E | Invalid format or wrong decision: −1;<br>correct abstention: +0.5;<br>any unsupported claim: −0.5 + 0.5S;<br>fully supported answer: 0.5 + 0.35A + 0.15E |
| Mean reward (−1 to +1) | — | — | 0.5624 | -0.8149 |  |  |
| Correct answer/abstain decision, all examples | 62.97% (1,597/2,536) | 21.53% (546/2,536) | 94.09% (2,386/2,536) | 9.31% (236/2,536) |  |  |
| Unnecessary abstention, 2,310 positive examples | 39.00% (901/2,310) | 86.15% (1,990/2,310) | 1.04% (24/2,310) | 99.57% (2,300/2,310) |  |  |
| Correct abstention, 226 abstention examples | 96.46% (218/226) | 100.00% (226/226) | 44.69% (101/226) | 100.00% (226/226) |  |  |
| Answers fully supported by evidence (LLM-judged) | 95.94% (1,323/1,379) | 86.56% (277/320) | 94.09% (2,150/2,285) | 100.00% (10/10) |  |  |


## Files

| File | Purpose |
|---|---|
| `train_qasper.py` | Small entry point for training, resume, and evaluation; existing commands still work |
| `RLtraining.py` | Compatibility imports and entry point for reward/judge checks |
| `qasper_rl/prompts.py` | Policy and citation-judge prompts |
| `qasper_rl/judge.py` | Fixed Qwen judge, retries, and verdict validation |
| `qasper_rl/rewards.py` | Reward function and answer/evidence/support components |
| `qasper_rl/validation.py` | Dataset and policy-response validation |
| `qasper_rl/cli.py`, `settings.py` | Command-line parsing and editable defaults |
| `qasper_rl/training.py` | Rollout groups, advantages, optimizer updates, and final save |
| `qasper_rl/training_utils.py` | Data preparation, token alignment, scoring helpers, and file I/O |
| `qasper_rl/checkpoints.py`, `provenance.py` | Recovery, source snapshots, and scoring-code fingerprints |
| `qasper_rl/evaluation.py` | Evaluation, metrics, and baseline comparison |
| `qasper_rl/run_setup.py`, `runner.py` | Resolve run inputs and manage remote client lifecycle |
| `qasper_rl/reward_checks.py` | Offline regression checks and opt-in live judge checks |
| `qasper_test_data.py` | Converts processed test rows into evaluation examples with grading references |
| `qasper-convert.ipynb` | Prepares QASPER data and exports the training candidates |
| `runs/` | Local folder: Run settings, checkpoint manifests, logs, frozen evaluation inputs, and results |

## Datasets and split

The current experiment uses **QASPER only**, a question-answering dataset over research papers.

| Purpose | Input under this directory | Eligible examples | Answer / abstain |
|---|---|---:|---:|
| Original training | `data/qasper/rl/train_candidates.jsonl` | 1,979 | 1,703 / 276 |
| Latest training | `data/qasper/rl/train_candidates_augmented.jsonl` | 3,406 | 1,703 / 1,703 |
| Test | `data/qasper/processed/test.jsonl` | 2,536 | 2,310 / 226 |

Counts are annotation-level examples, not necessarily unique questions. The test source contains 3,554 annotations; 1,018 are excluded by eligibility checks. The run's `data_report.json` records exclusions and source hashes. Preparation rejects overlapping training/test paper IDs. The current runner does not use a separate validation split; use a validation set for future tuning rather than repeatedly choosing configurations against the test results.

Each RL example contains a question, six context chunks with IDs, a scenario (`positive`, `abstention`, or `constructed_abstention`), and a reference answer plus gold chunk IDs. The policy sees only the question and context. Reference answers and gold IDs are reserved for scoring. Evaluation uses constructed contexts with gold evidence present in positive examples: these results measure the generator under supplied context, **not end-to-end retrieval quality**.

The augmented training set adds 1,427 constructed abstentions to the original 276 abstentions.

## Dataset building

add info... its in the qasper-convert.ipynb

## Reward function

The reward design is based on Zhao et al.'s [GRACE research paper](https://arxiv.org/html/2601.04525v1#S3.SS2) and their source code **[GRACE RL github](https://github.com/YiboZhao624/Grace)**. In particular, their reward function code was used as a starting point for our reward function. It retains format/path gates and reference-based ROUGE-L (Recall-Oriented Understudy for Gisting Evaluation) scoring, then adapts the design for JSON citations, pure abstention, and a semantic support judge.

The policy returns either an answer with cited claims or an abstention:

```json
{"decision":"answer","claims":[{"text":"One supported factual sentence.","citations":[19]}]}
```

```json
{"decision":"abstain","claims":[]}
```

Both reward functions return a score between −1 and +1. Checks run in order, and the matching branch determines the final reward; points from separate branches are not added together.

### Original reward function

| Condition | Final reward |
|---|---:|
| Invalid structure/citation IDs, incomplete generation, or wrong answer/abstain choice | −1 |
| Correct abstention | +1 |
| Correct answer choice, but any claim lacks full citation support | 0 |
| Correct answer choice and every claim supported | `0.4 × answer + 0.2 × evidence + 0.4 × support` |

For fully supported answers, support = 1: the model earns a fixed +0.4 for support, up to +0.4 for answer quality, and up to +0.2 for evidence selection. Correct abstention earns the maximum +1. Any unsupported claim reduces an otherwise valid, correct answer to 0.

Issue here: model is gauranteed more points if it selects abstain correctly than if it answers correctly

### New reward function

Implemented in `qasper_rl/rewards.py` (also exported by `RLtraining.py`).

| Condition | Final reward |
|---|---:|
| Invalid structure/citation IDs, incomplete generation, or wrong answer/abstain choice | −1 |
| Correct abstention | +0.5 |
| Correct answer choice, but any claim lacks full citation support | `−0.5 + 0.5 × support` |
| Correct answer choice and every claim supported | `0.5 + 0.5 × (0.7 × answer + 0.3 × evidence)` |

Fully supported answers earn a fixed +0.5, up to +0.35 for answer quality, and up to +0.15 for evidence selection, for a total between +0.5 and +1. Correct abstention earns +0.5. Answers with incomplete support receive a negative reward between −0.5 and 0 (excluding 0): no supported claims earns −0.5, and half the claims supported earns −0.25. Answer quality and evidence selection do not add points in that branch.

Compared with the old function, the new function lowers the reward for correct abstention, raises the minimum reward for fully supported answers, and grades incomplete support instead of assigning it a flat 0. 

### Shared reward components

The three content components each range from 0 to 1:

- **Answer:** **ROUGE-L F1** compares the generated answer with the reference using the longest shared word sequence in the same order, with stemming. **Precision** is how much of the generated wording matches. **Recall** is how much reference wording was covered. F1 balances these to measure wording overlap, not guaranteed semantic correctness. Extractive spans from one annotation are joined into one reference. For yes/no reference questions, the entire normalized generated answer must match `yes` or `no`; an explanatory sentence can therefore receive zero answer credit (looking for an exact match on just `yes` or `no`).
- **Evidence:** set **F1** compares all cited chunk IDs with gold chunk IDs. **Precision** is how many selected chunks are annotated evidence. **Recall** is how much annotated evidence was selected. This penalizes both missing gold evidence and excessive citations. It does not check which claim each citation supports.
- **Support:** `number of fully supported claims / number of generated claims`. This is a precision-like measure: how much of what the model asserted is supported by its citations. Recall is not calculated because the judge does not compare against a complete set of required answer claims; omitted facts are not measured here. Support is therefore not an F1 score. For a valid answer with the correct decision, incomplete support gives a final reward of 0 under the old function and `−0.5 + 0.5 × support` under the new function.

For ROUGE-L, **L means longest common subsequence**: matching words in the same order, allowing gaps. For reference `the method reduces GPU memory` and answer `method reduces memory`, the shared sequence has three words: precision is 3/3, recall is 3/5, and F1 is 0.75. This gives partial credit for coverage rather than requiring identical wording. The stemmed scorer and maximum-over-references calculation come directly from the supplied GRACE code; this project keeps its result on a 0–1 scale rather than using their multiplier.

The gate order follows GRACE so invalid format or an incorrect decision cannot earn content rewards. Both versions' weights, abstention rewards, and support gates are project choices, not GRACE settings. They are starting settings, not established optimal weights. Pure abstention implements this project's requirement; GRACE permits a disclaimer plus an optional answer from internal knowledge.

Format and choice fields in logs are diagnostics, not additional +1 bonuses. Gold evidence may omit other valid supporting passages, and ROUGE can penalize good paraphrases. These limitations matter when interpreting reward.

## LLM as judge

A fixed `Qwen/Qwen3.5-4B` judge checks whether each generated claim is fully supported by the passages it cites.

## How learning and the loss work

Grouped responses and response-level advantages assigned to tokens follow [GRACE Section 3.3](https://arxiv.org/html/2601.04525v1#S3.SS3). The implementation follows the local Tinker example for mean-centering, LoRA, and the optimizer update; these are not an exact reproduction of GRACE's DAPO setup.

1. Sample `batch-size` questions and generate `group-size` responses per question.
2. Score each response using the reward above.
3. Compute each response's advantage: `reward − mean reward for that question's group`. Skip groups with identical rewards.
4. Assign that advantage to every generated token; prompt positions receive zero advantage.
5. Tinker computes gradients with `importance_sampling`, then Adam updates the LoRA weights once for the batch. Generate fresh responses for the next step.

For example, rewards `[1, 1, 0, 0]` become advantages `[0.5, 0.5, -0.5, -0.5]`. Positive advantages encourage the sampled tokens; negative ones discourage them. The reward function itself is not differentiated.

The current loss sums `−advantage × (current token probability / sampling token probability)`. The ratio accounts for differences between sampling and training probabilities. See [Tinker's importance-sampling loss](https://tinker-docs.thinkingmachines.ai/tinker/losses/importance-sampling/). Longer completions contribute more token terms.

- **Why importance sampling:** it follows Tinker's example and fits one update on freshly generated responses, keeping sampling and training policies close. Mean-centering provides a relative preference without a separate value model. GRACE additionally divides advantages by standard deviation and clips its objective; this implementation does neither.
- **Why not PPO here:** PPO adds clipping, which is especially useful when reusing responses for multiple updates. With one fresh-batch update, ratios may remain near 1 and clipping may have little effect. PPO is a valid alternative, not an inherently unsuitable loss; it is not currently implemented as a CLI option.
- **Why not ordinary cross-entropy:** supervised cross-entropy teaches imitation of a target answer. This workflow learns from graded model-generated responses, including discouraging relatively worse responses. Cross-entropy would fit a separate supervised stage with reliable target answers and citations, but does not directly replace this reward-based update.

These choices follow [Tinker's loss guidance](https://tinker-docs.thinkingmachines.ai/tutorials/core-concepts/loss-functions/), rather than GRACE's clipped DAPO objective. Rank 16, learning rate `5e-5`, and groups/batches of 4 are initial implementation settings based on the Tinker guidance.

## Setup and commands

From the `QQQ` repository root, set `TINKER_API_KEY` in `.env` or the environment. `--extra post-training` installs the optional training dependencies.

```powershell
# Train, save, and evaluate
uv run --extra post-training python post-training/train_qasper.py --steps 495

# Evaluate the latest checkpoint from a local run
uv run --extra post-training python post-training/train_qasper.py --eval-only

# Compare with the base model using a completed local evaluation folder
uv run --extra post-training python post-training/train_qasper.py --eval-base "PATH_TO_EVAL_FOLDER"
```

The runner defaults to 10 steps and evaluates all eligible test examples. With the default batch size of four, 495 steps covers roughly one pass through the original training data. Use `--resume` to continue an incomplete local run. `--help` shows the common options: modes, model, run directory, and step count.

Less frequently changed settings (batch/group size, learning rate, token budget, data paths, and evaluation concurrency) live in `DEFAULTS` in `qasper_rl/settings.py`. Existing command-line overrides still work; `--help-all` lists them. Resume restores the saved training settings, with the same allowed overrides as before. Editing defaults affects future launches, not an already running process.

New runs snapshot the entire `qasper_rl/` package along with the entry scripts. Scoring fingerprints cover the scoring modules; `legacy_hashes.json` recognizes the equivalent pre-split implementation and wrapper while that scoring bundle is unchanged. Existing run folders and manifests are not migrated or rewritten.

### Outputs

Local results go under `post-training/runs/`. `checkpoint.json` records the saved Tinker path, and `evaluation_inputs.jsonl` freezes the test examples and grading references. In each evaluation folder, `summary.json` reports aggregate scores and `predictions.jsonl` contains individual answers and judge verdicts. A baseline evaluation also writes `comparison.json`.

