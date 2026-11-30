"""Offline checks for the MNLI pilot; fake generation never downloads a model."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from datasets import Dataset

from pipeline.data import load_saved_folds, save_data_manifest
from pipeline.llm import parse_generated_string
from pipeline.llm import Generation
from pipeline.prompts import INSTRUCTION
import run_part3


class FakeGeneration:
    instances = []

    def __init__(self, *args, **kwargs):
        self.model_id = "fixture-model"
        self.model_revision = "fixture-commit"
        self.use_bf16 = False
        self.calls = []
        self.instances.append(self)

    def generate_greedy_batch(self, questions, instruction):
        assert instruction == INSTRUCTION
        assert all(isinstance(pair, tuple) and len(pair) == 2 for pair in questions)
        self.calls.append(questions)
        responses = {"Hypothesis 4": "A", "Hypothesis 5": "Answer: B",
                     "Hypothesis 6": "C", "Hypothesis 7": "B"}
        return None, [responses[hypothesis] for premise, hypothesis in questions]

    def generate_samples_batch(self, *args, **kwargs):
        raise AssertionError("The pilot must not retry invalid responses")


class Part3PilotTests(unittest.TestCase):
    def setUp(self):
        FakeGeneration.instances = []
        labels = [0, 1, 2, 0, 0, 1, 2, 0]
        self.dataset = Dataset.from_list([
            {"pairID": "repeated-id", "genre": "fiction", "label": label,
             "premise": f"Shared premise {index // 2}", "hypothesis": f"Hypothesis {index}"}
            for index, label in enumerate(labels)
        ])

    def prepare_manifest(self, directory):
        path = Path(directory) / "data"
        save_data_manifest(
            {"dataset": "offline-fixture", "n_examples": len(self.dataset), "seed": 0},
            self.dataset,
            {0: {"training_ids": [0, 1, 2, 3], "validation_ids": [4, 5, 6, 7]}},
            path,
        )
        return path

    def run_pilot(self, data_dir, output_dir, *extra):
        with (
            patch("run_part3.load_saved_folds", side_effect=lambda path: load_saved_folds(path, dataset=self.dataset)),
            patch("pipeline.llm.Generation", FakeGeneration),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            return run_part3.main([
                "--input_path", str(data_dir), "--output_path", str(output_dir),
                "--device", "cpu", "--batch_size", "2", *extra,
            ])

    def test_saved_ids_raw_responses_and_invalid_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = self.prepare_manifest(directory)
            output_dir = Path(directory) / "outputs"
            metrics = self.run_pilot(data_dir, output_dir)
            self.assertEqual(metrics["n_examples"], 4)  # Cap the pilot at the available rows.
            self.assertEqual(metrics["accuracy"], 0.5)
            self.assertEqual(metrics["invalid_count"], 1)
            self.assertEqual(metrics["invalid_rate"], 0.25)
            self.assertEqual(len(FakeGeneration.instances[0].calls), 2)

            prediction_path = next(output_dir.rglob("qwen-0.5b-instruct_0-shot_0.json"))
            predictions = json.loads(prediction_path.read_text(encoding="utf-8"))
            self.assertEqual([row["manifest_row_index"] for row in predictions.values()], [4, 5, 6, 7])
            self.assertEqual(predictions["1"]["generated_string"], "Answer: B")
            self.assertEqual(predictions["1"]["predicted_label"], -1)
            for row in predictions.values():
                original = self.dataset[row["manifest_row_index"]]
                self.assertEqual(row["premise"], original["premise"])
                self.assertEqual(row["hypothesis"], original["hypothesis"])
                self.assertEqual(row["label"], original["label"])
                self.assertEqual(row["pairID"], "repeated-id")
            config = json.loads((prediction_path.parent / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(config["resolved_model_revision"], "fixture-commit")
            self.assertEqual(config["instruction"], INSTRUCTION)

    def test_existing_run_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = self.prepare_manifest(directory)
            output_dir = Path(directory) / "outputs"
            self.run_pilot(data_dir, output_dir)
            with self.assertRaises(FileExistsError):
                self.run_pilot(data_dir, output_dir)
            self.assertEqual(len(FakeGeneration.instances), 1)

    def test_sample_is_reproducible(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = self.prepare_manifest(directory)
            identities = []
            for name in ["first", "second"]:
                output_dir = Path(directory) / name
                self.run_pilot(data_dir, output_dir, "--max_examples", "2")
                config_path = next(output_dir.rglob("config.json"))
                identities.append(json.loads(config_path.read_text(encoding="utf-8"))["manifest_row_indices"])
            self.assertEqual(identities[0], identities[1])

    def test_incomplete_batch_response_is_rejected(self):
        with self.assertRaises(ValueError):
            run_part3.generate_predictions(
                type("BrokenGeneration", (), {"generate_greedy_batch": lambda *args: (None, [])})(),
                [(("premise", "hypothesis"), 0)], {}, 0, INSTRUCTION, 1,
                [{"pairID": "one", "genre": "fiction"}], [0], parse_generated_string,
            )

    def test_revision_is_resolved_and_shared_by_model_and_tokenizer(self):
        commit = "a" * 40
        model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=64),
                                to=lambda device: None, eval=lambda: None)
        tokenizer = SimpleNamespace(model_max_length=128, pad_token=None, eos_token="eos")
        with (
            patch("pipeline.llm.resolve_revision", return_value=SimpleNamespace(resolved=commit)) as resolve,
            patch("pipeline.llm.AutoModelForCausalLM.from_pretrained", return_value=model) as load_model,
            patch("pipeline.llm.AutoTokenizer.from_pretrained", return_value=tokenizer) as load_tokenizer,
        ):
            generation = Generation("qwen-0.5b-instruct", "cpu", revision="main")
        self.assertEqual(generation.model_revision, commit)
        resolve.assert_called_once_with("Qwen/Qwen2.5-0.5B-Instruct", revision="main")
        self.assertEqual(load_model.call_args.kwargs["revision"], commit)
        self.assertEqual(load_tokenizer.call_args.kwargs["revision"], commit)


if __name__ == "__main__":
    unittest.main()
