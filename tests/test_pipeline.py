"""Offline check for the original data manifest reused by Project 3."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from datasets import Dataset
from pipeline.data import load_saved_folds
import run_data


class RetainedPipelineTests(unittest.TestCase):
    def setUp(self):
        # Each premise occurs twice; folds must keep those rows together.
        self.dataset = Dataset.from_list([
            {
                "pairID": f"pair-{group}-{variant}",
                "premise": f"Shared premise {group}.",
                "hypothesis": f"Hypothesis {variant} for {group}.",
                "label": group % 3,
                "genre": "fiction",
            }
            for group in range(15)
            for variant in range(2)
        ])

    def test_preparation_saves_manifest_without_bpe(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with (
                patch.object(run_data, "__file__", str(root / "run_data.py")),
                patch.object(run_data, "load_mnli", return_value={"train": self.dataset}),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                run_data.main()

            data_dir = root / "results" / "data" / "mnli-n50000-seed0"
            manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["num_examples"], len(self.dataset))
            self.assertEqual(len(manifest["folds"]), 5)
            self.assertNotIn("vocab_size", manifest["config"])
            self.assertNotIn("min_frequency", manifest["config"])
            self.assertEqual(list(data_dir.rglob("tokenizer.json")), [])

            subset, folds = load_saved_folds(data_dir, dataset=self.dataset)
            self.assertEqual(subset["pairID"][:], manifest["pair_ids"])
            for fold in folds.values():
                train_premises = {pair[0] for pair, label in fold["training"]}
                validation_premises = {pair[0] for pair, label in fold["validation"]}
                self.assertTrue(train_premises.isdisjoint(validation_premises))


if __name__ == "__main__":
    unittest.main()
