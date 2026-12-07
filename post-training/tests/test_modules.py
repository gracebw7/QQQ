"""Offline regression coverage for the modular runner; no remote clients."""

import io
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import RLtraining
from qasper_rl import checkpoints, cli, prompts, provenance, rewards, run_setup
from qasper_rl import training_utils, validation


class ModuleTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(
            question="Was medication administered?", scenario="positive",
            question_id="q", annotation_id="a", paper_id="paper",
            evidence=[dict(chunk_id=1, content="No medication was administered.")],
            reference=dict(answer="no", gold_chunk_ids=[1]),
        )
        self.answer = json.dumps(dict(decision="answer", claims=[dict(text="no", citations=[1])]))

    def test_compatibility_exports_and_prompt(self):
        self.assertIs(RLtraining.reward_function, rewards.reward_function)
        self.assertIs(RLtraining.build_prompt, prompts.build_prompt)
        prompt = prompts.build_prompt(self.row)
        self.assertIn(self.row["question"], prompt)
        self.assertNotIn("gold_chunk_ids", prompt)
        self.assertNotIn('"reference"', prompt)

    def test_reward_branches_without_rouge_dependency(self):
        supported = lambda *_: dict(label="supported", reason="Test")
        unsupported = lambda *_: dict(label="unsupported", reason="Test")
        self.assertEqual(rewards.reward_function(self.answer, self.row, supported)["score"], 1)
        self.assertEqual(rewards.reward_function(self.answer, self.row, unsupported)["score"], -0.5)
        self.assertEqual(rewards.reward_function("not JSON", self.row)["score"], -1)
        abstain = '{"decision":"abstain","claims":[]}'
        self.assertEqual(rewards.reward_function(abstain, self.row)["score"], -1)
        self.row.update(scenario="abstention", reference=dict(answer=None, gold_chunk_ids=[]))
        self.assertEqual(rewards.reward_function(abstain, self.row)["score"], 0.5)

    def test_duplicate_keys_are_rejected(self):
        with self.assertRaises(ValueError):
            validation.parse_response('{"decision":"answer","decision":"abstain","claims":[]}', {})

    def test_judge_error_discards_entire_group(self):
        sample = SimpleNamespace(tokens=[1], stop_reason="stop")
        tokenizer = SimpleNamespace(decode=lambda *a, **k: "response")
        log = io.StringIO()
        with patch.object(training_utils, "score_sample", side_effect=[
            ("response", dict(score=1)), RLtraining.JudgeOutputError("invalid verdict"),
        ]):
            result = training_utils.score_group([sample, sample], tokenizer, self.row, None, log, 0, 0)
        self.assertIsNone(result)
        entries = [json.loads(line) for line in log.getvalue().splitlines()]
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["status"], "skipped_judge_error")

    def test_token_alignment(self):
        inputs, loss = training_utils.datum_arrays([1, 2], [3, 4], [-0.1, -0.2], 0.5)
        self.assertEqual(inputs, [1, 2, 3])
        self.assertEqual(loss["target_tokens"], [2, 3, 4])
        self.assertEqual(loss["advantages"], [0, 0.5, 0.5])

    def test_legacy_hashes_only_match_unchanged_scoring(self):
        migration = json.loads((provenance.PACKAGE / "legacy_hashes.json").read_text())
        for digest in migration["legacy_reward_hashes"]:
            self.assertTrue(provenance.reward_matches(digest))
            with patch.object(provenance, "reward_hash", return_value="changed"):
                self.assertFalse(provenance.reward_matches(digest))
        self.assertFalse(provenance.reward_matches("unknown"))
        self.assertTrue(provenance.reward_matches(provenance.reward_hash()))

    def test_resume_preserves_settings_and_permitted_overrides(self):
        argv = ["--resume", "--steps", "20", "--eval-concurrency", "2"]
        parser, args = cli.parse_args(argv)
        state = dict(next_step=5, optimizer_updates=3, config=dict(
            model="saved-model", steps=10, checkpoint_every=7, seed=99,
            train_data="saved-data.jsonl", batch_size=8,
        ))
        with patch.object(run_setup, "load_recovery", return_value=(Path("saved-run"), state)), \
                patch.object(run_setup, "read_jsonl", return_value=[self.row]), patch("builtins.print"):
            run = run_setup.prepare_run(parser, args, argv)
        self.assertEqual(run[0], Path("saved-run"))
        self.assertEqual((args.model, args.steps, args.batch_size, args.seed), ("saved-model", 20, 8, 99))
        self.assertEqual((args.checkpoint_every, args.eval_concurrency), (7, 2))

    def test_resume_rejects_changed_scoring(self):
        state = dict(kind="training_state", checkpoint_path="tinker://fake/weights/recovery",
                     config=dict(train_data="data.jsonl"), train_sha256="hash",
                     evaluation_sha256="hash", reward_sha256="changed")
        with patch.object(Path, "read_text", return_value=json.dumps(state)), \
                patch.object(Path, "exists", return_value=False), \
                patch.object(Path, "is_dir", return_value=False), \
                patch.object(checkpoints, "reward_matches", return_value=False), \
                patch.object(checkpoints, "file_hash", return_value="hash"):
            with self.assertRaisesRegex(ValueError, "Reward code changed"):
                checkpoints.load_recovery(Path("unused"), "recovery.json")

    def test_snapshot_includes_package(self):
        with patch.object(provenance.shutil, "copy2") as scripts, \
                patch.object(provenance.shutil, "copytree") as package:
            provenance.snapshot_sources(Path("new-run"))
        self.assertEqual(scripts.call_count, 3)
        self.assertEqual(package.call_args.args, (provenance.PACKAGE, Path("new-run/qasper_rl")))


if __name__ == "__main__":
    unittest.main()
