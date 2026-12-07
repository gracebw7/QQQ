# Grounded QASPER RL training

This directory trains a Qwen model on Tinker to answer research questions using supplied evidence, attach chunk citations to individual claims, and abstain when the context is insufficient. Training updates LoRA adapters; a separate, fixed Qwen model judges citation support.

## Results and checkpoint

### Qwen3.5-4B grounded RL — run-20261205T222442Z-d2efb971

**Published checkpoint** · [Open in Tinker Playground](https://tinker.thinkingmachines.ai/playground?mode=checkpoint&checkpoint=tinker%3A%2F%2F25533995-0bbd-55c5-85ea-24af12df6e1a%3Atrain%3A0%2Fsampler_weights%2Ffinal)

```text
tinker://25533995-0bbd-55c5-85ea-24af12df6e1a:train:0/sampler_weights/final
```

Both models were evaluated on the same 2,536 examples. Fine-tuning improved the overall answer/abstain decision rate but lowered correct abstention on examples with insufficient evidence.

| Metric | Qwen/Qwen3.5-4B (baseline) | Qwen/Qwen3.5-4B + project RL |
|---|---:|---:|
| Mean reward (−1 to +1) | 0.0840 | 0.5624 |
| Correct answer/abstain decision, all examples | 62.97% | 94.09% |
| Unnecessary abstention, 2,310 positive examples | 39.00% | 1.04% |
| Correct abstention, 226 abstention examples | 96.46% | 44.69% |
| Fully supported among answers reaching the judge | 95.94% | 94.09% |
| Mean answer component, all examples | 0.1772 | 0.2721 |
| Mean evidence component, all examples | 0.4681 | 0.7193 |

Decision accuracy tracks the choice to answer or abstain. Component averages include zeros for responses that skip content scoring. The support rates cover 1,379 baseline answers and 2,285 fine-tuned answers that reached the judge.

## Files

| File | Purpose |
|---|---|
| `RLtraining.py` | Prompt, response validation, reward components, and Qwen judge |
| `train_qasper.py` | Sampling, RL updates, recovery checkpoints, evaluation, and baseline comparison |
| `qasper_test_data.py` | Converts processed test rows into evaluation examples with grading references |
| `qasper-convert.ipynb` | Prepares QASPER data and exports the training candidates |
| `tinker_rl_example.py`, `tinker_examply.py` | Reference examples for Tinker training and sampling |
| `runs/` | Local folder: Run settings, checkpoint manifests, logs, frozen evaluation inputs, and results |

## Datasets and split

The current experiment uses **QASPER only**, a question-answering dataset over research papers.

| Purpose | Input under this directory | Eligible examples | Answer / abstain |
|---|---|---:|---:|
| Training | `data/qasper/rl/train_candidates.jsonl` | 1,979 | 1,703 / 276 |
| Test | `data/qasper/processed/test.jsonl` | 2,536 | 2,310 / 226 |

Counts are annotation-level examples, not necessarily unique questions. The test source contains 3,554 annotations; 1,018 are excluded by eligibility checks. The run's `data_report.json` records exclusions and source hashes. Preparation rejects overlapping training/test paper IDs. The current runner does not use a separate validation split; use a validation set for future tuning rather than repeatedly choosing configurations against the test results.

Each RL example contains a question, six context chunks with IDs, a scenario (`positive` or `abstention`), and a reference answer plus gold chunk IDs. The policy sees only the question and context. Reference answers and gold IDs are reserved for scoring. Evaluation uses constructed contexts with gold evidence present in positive examples: these results measure the generator under supplied context, **not end-to-end retrieval quality**.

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

The reward is a score between −1 and +1. Checks run in order:

| Condition | Final reward |
|---|---:|
| Invalid structure/citation IDs, incomplete generation, or wrong answer/abstain choice | −1 |
| Correct abstention | +1 |
| Correct answer choice, but any claim lacks full citation support | 0 |
| Correct answer choice and every claim supported | `0.4 × answer + 0.2 × evidence + 0.4 × support` |

The three content components are:

- **Answer:** **ROUGE-L F1** compares the generated answer with the reference using the longest shared word sequence in the same order, with stemming. **Precision** is how much of the generated wording matches. **Recall** is how much reference wording was covered. F1 balances these to measure wording overlap, not guaranteed semantic correctness. Extractive spans from one annotation are joined into one reference. For yes/no reference questions, the entire normalized generated answer must match `yes` or `no`; an explanatory sentence can therefore receive zero answer credit (looking for an exact match on just `yes` or `no`).
- **Evidence:** set **F1** compares all cited chunk IDs with gold chunk IDs. **Precision** is how many selected chunks are annotated evidence. **Recall** is how much annotated evidence was selected. This penalizes both missing gold evidence and excessive citations. It does not check which claim each citation supports.
- **Support:** `number of fully supported claims / number of generated claims`. This is a precision-like measure: how much of what the model asserted is supported by its citations. Recall is not calculated because the judge does not compare against a complete set of required answer claims; omitted facts are not measured here. Support is therefore not an F1 score. The strict gate makes the final reward zero unless every claim is fully supported.

For ROUGE-L, **L means longest common subsequence**: matching words in the same order, allowing gaps. For reference `the method reduces GPU memory` and answer `method reduces memory`, the shared sequence has three words: precision is 3/3, recall is 3/5, and F1 is 0.75. This gives partial credit for coverage rather than requiring identical wording. The stemmed scorer and maximum-over-references calculation come directly from the supplied GRACE code; this project keeps its result on a 0–1 scale rather than using their multiplier.

The gate order follows GRACE so invalid format or an incorrect decision cannot earn content rewards. The 0.4/0.2/0.4 weights and all-claims-supported gate are project choices, not GRACE settings: they prioritize answer quality and grounding while giving evidence selection partial credit. They are starting settings, not established optimal weights. Pure abstention implements this project's requirement; GRACE permits a disclaimer plus an optional answer from internal knowledge.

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

The runner defaults to 10 steps and evaluates all eligible test examples. With the default batch size of four, 495 steps covers roughly one pass through the training data. Use `--resume` to continue an incomplete local run or `--help` for the full flag list.

### Outputs

Local results go under `post-training/runs/`. `checkpoint.json` records the saved Tinker path, and `evaluation_inputs.jsonl` freezes the test examples and grading references. In each evaluation folder, `summary.json` reports aggregate scores and `predictions.jsonl` contains individual answers and judge verdicts. A baseline evaluation also writes `comparison.json`.

