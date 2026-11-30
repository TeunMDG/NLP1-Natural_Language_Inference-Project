"""Our Project 3 data glue; reuse the Part 1/2 manifest and premise grouping.

No course replacement here: data.py remains the source of the saved folds.
Stable IDs include a manifest digest or original split row, since pairID repeats.
"""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random

from sklearn.model_selection import StratifiedGroupKFold

from .data import load_data_manifest, load_saved_folds, load_mnli, _premise_key, _is_valid_example


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read_records(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = list(data.values()) if isinstance(data, dict) else data
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Empty records or duplicate identities: {path}")
    return rows


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Don't replace previous experiments by accident.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, default=str)


def as_example(row, identity, split, row_index, dataset="nyu-mll/multi_nli"):
    return {"id": identity, "dataset": dataset, "dataset_split": split,
            "source_row_index": int(row_index), "pairID": row.get("pairID"),
            "genre": row.get("genre", "unknown"), "premise": row["premise"],
            "hypothesis": row["hypothesis"], "label": int(row["label"])}


def prepare_development(input_path, output_dir, fold=0, seed=0, dev_folds=10):
    """Inner development is disjoint by premise from its training/demo pool."""
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    subset, folds = load_saved_folds(input_path)
    manifest = load_data_manifest(input_path)
    fingerprint = digest(Path(input_path) / "manifest.json")
    outer = folds[fold]
    rows = [as_example(subset[i], f"mnli:{fingerprint}:{i}", "train", i,
                       manifest["config"]["dataset"]) for i in outer["training_ids"]]
    groups = [_premise_key(r["premise"]) for r in rows]
    splitter = StratifiedGroupKFold(n_splits=dev_folds, shuffle=True, random_state=seed)
    train_ids, dev_ids = next(splitter.split(groups, [r["label"] for r in rows], groups))
    training = [rows[int(i)] for i in train_ids]
    dev = [rows[int(i)] for i in dev_ids]
    historical = [as_example(subset[i], f"mnli:{fingerprint}:{i}", "train", i,
                             manifest["config"]["dataset"]) for i in outer["validation_ids"]]
    if {_premise_key(r["premise"]) for r in training} & {_premise_key(r["premise"]) for r in dev + historical}:
        raise ValueError("Training and evaluation premises overlap")
    for name, values in (("training", training), ("development", dev),
                         ("full_training", rows), ("historical", historical)):
        write_json(output / f"{name}.json", values)
    write_json(output / "config.json", {
        "manifest": str(Path(input_path).resolve()), "manifest_sha256": fingerprint,
        "dataset_config": manifest["config"], "fold": fold, "seed": seed,
        "dev_folds": dev_folds, "grouping": "whitespace-normalised premise",
        "counts": {"training": len(training), "development": len(dev), "historical": len(historical)},
    })


def prepare_final(input_path, output_dir, selection_path):
    """Fetch official matched/mismatched rows only after settings are frozen."""
    selection = json.loads(Path(selection_path).read_text(encoding="utf-8"))
    if selection.get("stage") != "frozen-development-selection":
        raise ValueError("Freeze development settings first")
    if Path(output_dir).exists():
        raise FileExistsError(output_dir)
    manifest = load_data_manifest(input_path)
    config = manifest["config"]
    dataset = load_mnli(config["dataset"], config.get("revision"))
    subset, folds = load_saved_folds(input_path, dataset=dataset["train"])
    train_premises = {_premise_key(subset[i]["premise"])
                      for i in folds[selection["fold"]]["training_ids"]}
    audit = {}
    for split in ("validation_matched", "validation_mismatched"):
        # Source indices survive cleaning, so repeated pairIDs stay distinct.
        fingerprint = dataset[split]._fingerprint
        rows = [as_example(r, f"mnli:{split}:{fingerprint}:{i}", split, i, config["dataset"])
                for i, r in enumerate(dataset[split]) if _is_valid_example(r)]
        for row in rows:
            row["seen_training_premise"] = _premise_key(row["premise"]) in train_premises
        audit[split] = {"n_examples": len(rows), "fingerprint": fingerprint,
                        "seen_training_premises": sum(r["seen_training_premise"] for r in rows)}
        write_json(Path(output_dir) / f"{split}.json", rows)
    write_json(Path(output_dir) / "config.json", {
        "selection_sha256": digest(selection_path), "dataset_config": config,
        "splits": ["validation_matched", "validation_mismatched"],
        "audit": audit,
        "note": "Official validation splits, previously evaluated in a local Project 1 notebook. No Project 3 tuning here; not hidden test data.",
    })


def fixed_sample(rows, n=None, seed=0):
    if n is None:
        return rows
    if n < 1:
        raise ValueError("Sample size must be positive")
    positions = sorted(random.Random(seed).sample(range(len(rows)), min(n, len(rows))))
    return [rows[i] for i in positions]


def balanced_sample(rows, per_class=100, seed=0, field="label"):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[field]].append(row)
    if per_class < 1 or not grouped:
        raise ValueError("A nonempty sample and positive size are required")
    chosen = []
    for key, pool in sorted(grouped.items()):
        if len(pool) < per_class:
            raise ValueError(f"Only {len(pool)} rows in stratum {key}; need {per_class}")
        chosen.extend(random.Random(f"{seed}:{key}").sample(pool, per_class))
    return sorted(chosen, key=lambda r: r["id"])
