"""Compatibility imports and reward-check entry point. Implementation: qasper_rl/."""

from qasper_rl.settings import (DATASET_PATH, DEFAULT_JUDGE_MODEL)
from qasper_rl.judge import (Judge, SUPPORT_LABELS, JudgeOutputError, JudgeOutputTruncated, TinkerJudge, make_semantic_judge, validate_judgment)
from qasper_rl.prompts import (build_prompt, judge_prompt)
from qasper_rl.validation import (reference_answers, validate_record, _unique_keys, parse_response)
from qasper_rl.rewards import (_rouge_scorer, rouge_l_reward, normalize_answer, answer_quality, evidence_selection, citation_support, reward_function)
from qasper_rl.reward_checks import (load_small_subset, test_small_subset, run_self_tests, test_tinker_judge)
from qasper_rl.cli import reward_main


if __name__ == "__main__":
    reward_main()
