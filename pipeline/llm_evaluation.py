"""Saved prediction evaluation for Project 3.

Source: nlp1-student/part3/utils/eval_analysis_utils.py:evaluate_predictions.
That file-loading helper is retained below with exact file selection and fixed
labels. Everything after it is our addition: invalid-aware metrics, alignment,
paired premise bootstrap, robustness comparisons and report exports.
Course license: licenses/NLP1-COURSE-LICENSE (Apache-2.0).
"""

from collections import defaultdict
import csv
import json
from pathlib import Path
from hashlib import sha256

import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from .part3_data import read_records, write_json


def evaluate_predictions(output_path, model_name, instruction_type, print_results=True):
    """Process the course prediction files and return scores for each fold."""
    #Load predictions
    prefix = f"{model_name}_{instruction_type}_"
    predictions_list = [(p.stem[len(prefix):], json.loads(p.read_text(encoding="utf-8")))
                        for p in sorted(Path(output_path).glob(f"{prefix}*.json"))
                        if p.stem[len(prefix):].isdigit()]
    dict_performance = {}
    for fold, predictions in predictions_list:
        preds = [v["predicted_label"] for v in predictions.values()]
        gold = [v["label"] for v in predictions.values()]
        # MNLI: -1 is wrong, but it is not a fourth gold class for macro scores.
        dict_performance[fold] = {
            "accuracy": accuracy_score(gold, preds),
            "precision": precision_score(gold, preds, labels=[0, 1, 2], average="macro", zero_division=0),
            "recall": recall_score(gold, preds, labels=[0, 1, 2], average="macro", zero_division=0),
            "f1": f1_score(gold, preds, labels=[0, 1, 2], average="macro", zero_division=0),
            "invalid_rate": sum(p == -1 for p in preds) / len(preds),
        }
    if print_results:
        for fold, result in dict_performance.items():
            print(f"Fold {fold}: {result}")
    return dict_performance


def prediction_label(row, binary=False):
    label = int(row["predicted_label"])
    if label not in (-1, 0, 1, 2):
        raise ValueError(f"Unknown prediction {label}")
    # HANS: neutral and contradiction both mean non-entailment; invalid stays invalid.
    return (0 if label == 0 else 1 if label in (1, 2) else -1) if binary else label


def metrics(rows):
    if not rows:
        raise ValueError("Cannot evaluate an empty prediction set")
    tasks = {r.get("task", "mnli") for r in rows}
    if len(tasks) != 1:
        raise ValueError("Evaluate HANS and MNLI separately")
    binary = tasks == {"hans"}
    labels = [0, 1] if binary else [0, 1, 2]
    gold = [int(r["label"]) for r in rows]
    pred = [prediction_label(r, binary) for r in rows]
    if any(g not in labels for g in gold):
        raise ValueError("Gold labels do not match the evaluation task")
    matrix = [[sum(g == a and p == b for g, p in zip(gold, pred))
               for b in labels + [-1]] for a in labels]
    return {"task": "hans" if binary else "mnli", "n_examples": len(rows),
            "accuracy": float(accuracy_score(gold, pred)),
            "macro_f1": float(f1_score(gold, pred, labels=labels, average="macro", zero_division=0)),
            "invalid_count": pred.count(-1), "invalid_rate": pred.count(-1) / len(rows),
            "confusion_matrix": matrix, "confusion_gold_labels": labels,
            "confusion_prediction_labels": labels + [-1],
            "per_class": {str(label): {
                "precision": float(precision_score(gold, pred, labels=[label], average="macro", zero_division=0)),
                "recall": float(recall_score(gold, pred, labels=[label], average="macro", zero_division=0)),
                "f1": float(f1_score(gold, pred, labels=[label], average="macro", zero_division=0)),
                "support": gold.count(label)} for label in labels}}


def align(left, right):
    a, b = {r["id"]: r for r in left}, {r["id"]: r for r in right}
    if len(a) != len(left) or len(b) != len(right) or a.keys() != b.keys():
        raise ValueError("Paired comparisons need identical, unique row IDs")
    pairs = [(a[key], b[key]) for key in sorted(a)]
    for x, y in pairs:
        if any(x.get(k) != y.get(k) for k in ("premise", "hypothesis", "label", "task", "dataset_split")):
            raise ValueError(f"Mismatched paired inputs: {x['id']}")
    return pairs


def _matrix_scores(matrix):
    diagonal = np.diag(matrix[:, :-1])
    support = matrix.sum(axis=1)
    predicted = matrix[:, :-1].sum(axis=0)
    denom = support + predicted
    f1 = np.divide(2 * diagonal, denom, out=np.zeros_like(diagonal), where=denom > 0).mean()
    return np.array([diagonal.sum() / matrix.sum(), f1])


def paired_bootstrap(left, right, n_bootstrap=2000, seed=0):
    """Resample whole premise groups, keeping both systems paired (right - left)."""
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    metrics(left)
    metrics(right)
    pairs = align(left, right)
    binary = left[0].get("task") == "hans"
    n_labels = 2 if binary else 3
    grouped = defaultdict(list)
    for x, y in pairs:
        grouped[" ".join(x["premise"].split())].append((x, y))
    matrices = np.zeros((len(grouped), 2, n_labels, n_labels + 1), dtype=float)
    for i, group in enumerate(grouped.values()):
        for pair in group:
            for j, row in enumerate(pair):
                prediction = prediction_label(row, binary)
                matrices[i, j, int(row["label"]), prediction if prediction >= 0 else n_labels] += 1
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_bootstrap):
        drawn = matrices[rng.integers(0, len(grouped), len(grouped))].sum(axis=0)
        samples.append(_matrix_scores(drawn[1]) - _matrix_scores(drawn[0]))
    observed = _matrix_scores(matrices[:, 1].sum(axis=0)) - _matrix_scores(matrices[:, 0].sum(axis=0))
    interval = np.quantile(samples, [0.025, 0.975], axis=0)
    return {"difference": "right minus left", "unit": "normalised premise",
            "n_groups": len(grouped), "n_bootstrap": n_bootstrap, "seed": seed,
            **{name: {"difference": float(observed[i]), "ci95": interval[:, i].tolist()}
               for i, name in enumerate(("accuracy", "macro_f1"))}}


def paraphrase_comparison(originals, paraphrases, n_bootstrap=2000, seed=0):
    """Only compare the shared, manually accepted subset; preserve invalid counts."""
    index = {r["id"]: r for r in originals}
    paired_originals, paired_paraphrases = [], []
    for row in paraphrases:
        if row.get("review_status") != "accepted" or row["original_id"] not in index:
            raise ValueError("Every paraphrase needs accepted review and its original prediction")
        original = index[row["original_id"]]
        if original["label"] != row["label"] or original["premise"] != row["premise"]:
            raise ValueError("Paraphrasing changed the premise or gold label")
        paired_originals.append(original)
        # Align under the original identity solely for the paired bootstrap.
        paired_paraphrases.append({**row, "id": original["id"], "hypothesis": original["hypothesis"]})
    pairs = list(zip(paired_originals, paired_paraphrases))
    n = len(pairs)
    if n == 0:
        raise ValueError("No accepted paraphrases")
    return {"original": metrics(paired_originals), "paraphrased": metrics(paired_paraphrases),
            "valid_prediction_consistency": sum(x["predicted_label"] == y["predicted_label"] != -1 for x, y in pairs) / n,
            "correct_to_wrong_count": sum(x["predicted_label"] == x["label"] and y["predicted_label"] != y["label"] for x, y in pairs),
            "wrong_to_correct_count": sum(x["predicted_label"] != x["label"] and y["predicted_label"] == y["label"] for x, y in pairs),
            "paired_uncertainty": paired_bootstrap(paired_originals, paired_paraphrases, n_bootstrap, seed)}


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_report(prediction_paths, output_dir, plots=True):
    """Tables, confusion plots, resource tradeoffs and unbiased error samples."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    summary, slices, errors = [], [], []
    for path in prediction_paths:
        path = Path(path)
        rows = read_records(path)
        scores = metrics(rows)
        name = str(path.parent)
        config_path = path.parent / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
        resource_path = path.parent / "resources.json"
        resources = json.loads(resource_path.read_text(encoding="utf-8")) if resource_path.exists() else {}
        signature = {k: config.get(k) for k in ("method", "prompt", "model_id", "stage", "device",
                                               "batch_size", "use_bf16", "resolved_model_revision", "model_settings")}
        signature["training_settings"] = config.get("provenance", {}).get("training_settings")
        configuration = sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:12]
        evaluation_set = sha256(json.dumps(sorted((r["id"], r["premise"], r["hypothesis"], r["label"])
                                                  for r in rows)).encode()).hexdigest()[:12]
        summary.append({"run": name, "configuration": configuration,
                        "evaluation": config.get("evaluation_name", path.parent.name), "evaluation_set": evaluation_set,
                        "task": scores["task"], "split": rows[0]["dataset_split"],
                        "method": config.get("method", "unknown"), "seed": config.get("seed"),
                        **{k: scores[k] for k in ("n_examples", "accuracy", "macro_f1", "invalid_rate")},
                        **{k: resources.get(k) for k in ("loading_seconds", "prediction_seconds", "training_seconds",
                                                       "trainable_parameters", "peak_gpu_memory_bytes")}})
        for field in ("genre", "heuristic", "subcase", "label", "seen_training_premise"):
            groups = defaultdict(list)
            for row in rows:
                if field in row:
                    groups[str(row[field])].append(row)
            for value, group in sorted(groups.items()):
                score = metrics(group)
                slices.append({"run": name, "slice": field, "value": value,
                               **{k: score[k] for k in ("n_examples", "accuracy", "macro_f1", "invalid_rate")}})
        # Our addition: random errors for manual inspection, without a handpicked story.
        incorrect = [r for r in rows if prediction_label(r, scores["task"] == "hans") != r["label"]]
        rng = np.random.default_rng(0)
        for i in rng.choice(len(incorrect), size=min(30, len(incorrect)), replace=False):
            row = incorrect[int(i)]
            errors.append({"run": name, **{k: row.get(k) for k in ("id", "premise", "hypothesis", "label", "predicted_label", "generated_string")},
                           "manual_error_category": "", "notes": ""})
        if plots:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(5, 4))
            matrix = np.asarray(scores["confusion_matrix"])
            ax.imshow(matrix, cmap="Blues")
            for (i, j), value in np.ndenumerate(matrix):
                ax.text(j, i, str(value), ha="center", va="center")
            ax.set(xticks=range(matrix.shape[1]), xticklabels=[*scores["confusion_gold_labels"], "invalid"],
                   yticks=range(matrix.shape[0]), yticklabels=scores["confusion_gold_labels"],
                   xlabel="Predicted label", ylabel="Gold label", title=f"Run {len(summary)}")
            fig.tight_layout()
            fig.savefig(output / f"confusion-{len(summary)}.png", dpi=160)
            plt.close(fig)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "slices.csv", slices)
    write_csv(output / "errors-for-review.csv", errors)
    # Seeds are descriptive repeats, separate from paired example uncertainty.
    groups = defaultdict(list)
    for row in summary:
        groups[(row["method"], row["task"], row["split"], row["configuration"], row["evaluation_set"])].append(row)
    write_csv(output / "seed-summary.csv", [
        {"method": key[0], "task": key[1], "split": key[2], "configuration": key[3],
         "evaluation_set": key[4],
         "runs": len(group), "unique_seeds": len({r["seed"] for r in group}),
         "accuracy_mean": float(np.mean([r["accuracy"] for r in group])),
         "accuracy_sd": float(np.std([r["accuracy"] for r in group], ddof=1))
                        if len(group) > 1 and len({r["seed"] for r in group}) == len(group) else None}
        for key, group in groups.items()])
    # Our addition: domain-shift deltas compare distinct datasets, so they are not paired tests.
    domains = defaultdict(dict)
    for row in summary:
        if row["evaluation"] == row["split"]:
            domains[(row["method"], row["configuration"], row["seed"])][row["split"]] = row
    write_csv(output / "domain-shift.csv", [
        {"method": key[0], "configuration": key[1], "seed": key[2],
         "matched_accuracy": splits["validation_matched"]["accuracy"],
         "mismatched_accuracy": splits["validation_mismatched"]["accuracy"],
         "accuracy_delta_ood_minus_id": splits["validation_mismatched"]["accuracy"] - splits["validation_matched"]["accuracy"]}
        for key, splits in domains.items() if "validation_matched" in splits and "validation_mismatched" in splits])
    if plots:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        for i, row in enumerate(summary, 1):
            seconds = row["prediction_seconds"]
            if seconds is not None:
                ax.scatter(seconds / row["n_examples"], row["accuracy"], label=f"{i}: {row['method']} ({row['split']})")
        ax.set(xlabel="Inference seconds per example", ylabel="Accuracy")
        if ax.collections:
            ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(output / "accuracy-runtime.png", dpi=160)
        plt.close(fig)
    write_json(output / "report-notes.json", {
        "run_order": [r["run"] for r in summary],
        "uncertainty": "Use compare for paired premise bootstrap. seed-summary is descriptive, not a confidence interval.",
        "seed_summary": "Group only identical configurations and evaluation rows; SD omitted for duplicate seeds.",
        "domain_shift": "Canonical validation_matched/validation_mismatched run folders only; excludes accepted-paraphrase subsets.",
        "slices": "Per-slice macro F1 uses the fixed task label set even when a slice lacks a class.",
        "resources": "Compare device, batch size and precision in each config before interpreting runtime.",
    })
