"""Run the MNLI pilot or a named Project 3 experiment command.

Source: nlp1-student/part3/utils/generate.py:__main__, especially the batched
prediction loop and per-fold JSON export. We reuse our saved MNLI folds and
shared instruction instead of the tutorial's news data and prompt. The pilot
uses one selected fold, keeps the first response, and records invalid answers.
Course comments are retained where their original code still applies.
Course license: licenses/NLP1-COURSE-LICENSE (Apache-2.0).
"""

# Import relevant packages
import argparse
import json
import os
import random
from pathlib import Path
from time import perf_counter

import torch
from tqdm import tqdm

from pipeline.data import load_data_manifest, load_saved_folds
from pipeline.llm_evaluation import metrics as evaluate_records
from pipeline.prompts import INSTRUCTION


def generate_predictions(gen, data, save_data_dict, fold: int, instruction: str,
                         batch_size: int, validation_rows, validation_ids, parse_response):
    """Keep the course batch loop and attach the original MNLI row information."""
    save_data_dict[fold] = {}
    data = list(data)
    n = len(data)
    if len(validation_rows) != n or len(validation_ids) != n:
        raise ValueError("Examples and saved row identities must have matching lengths")

    # Pass 1: batched greedy decoding
    for start in tqdm(range(0, n, batch_size), desc=f"fold {fold} greedy"):
        batch = data[start : start + batch_size]
        sentences = [s for s, _ in batch]  # MNLI: these are pairs; Generation formats both sentences.
        labels = [l for _, l in batch]

        _, generated_strings = gen.generate_greedy_batch(sentences, instruction)
        if len(generated_strings) != len(batch):
            raise ValueError("The model must return one response per example")

        for offset, (sentence, label, generated_string) in enumerate(
            zip(sentences, labels, generated_strings)
        ):
            idx = start + offset
            row = validation_rows[idx]
            save_data_dict[fold][idx] = {
                "dataset_split": "train",  # The CV folds come from the original MNLI training split.
                "evaluation_split": f"fold-{fold}-validation",
                "manifest_row_index": int(validation_ids[idx]),  # pairID alone is not unique.
                "pairID": row["pairID"],
                "genre": row["genre"],
                "sentence": sentence,  # Keep the course field for its saved-file evaluator.
                "premise": sentence[0],
                "hypothesis": sentence[1],
                "generated_string": generated_string,
                "predicted_label": parse_response(generated_string),
                "label": int(label),
            }
    # MNLI: stop after the first response, even if invalid. No sampling retries.
    return save_data_dict[fold]


def main(argv=None):
    # Our addition: keep the existing pilot CLI; named commands run the full project.
    import sys
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and not arguments[0].startswith("-"):
        from pipeline.part3_experiments import main as project_main
        return project_main(arguments)
    root = Path(__file__).resolve().parent

    # Parse arguments
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--fold", type=int, default=0)
    args.add_argument("--instruction_type", default="0-shot", choices=["0-shot"])
    args.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args.add_argument("--model_name", default="qwen-0.5b-instruct",
                      choices=["qwen-0.5b-instruct", "llama-3b-instruct"])
    args.add_argument("--input_path", type=Path,
                      default=root / "results" / "data" / "mnli-n50000-seed0")
    args.add_argument("--output_path", type=Path,
                      default=root / "results" / "part3" / "prompting" / "zero-shot-pilot")
    args.add_argument("--seed", type=int, default=0)
    args.add_argument("--batch_size", type=int, default=4)
    args.add_argument("--max_examples", type=int, default=30)
    args.add_argument("--max_new_tokens", type=int, default=8)
    args.add_argument("--revision", default=None)
    args = args.parse_args(argv)
    if args.batch_size < 1 or args.max_examples < 1 or args.max_new_tokens < 1:
        raise ValueError("batch_size, max_examples, and max_new_tokens must be positive")

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Load cross validation sets
    subset, folds = load_saved_folds(args.input_path)  # Reuse the manifest instead of the course pickle.
    manifest = load_data_manifest(args.input_path)
    if args.fold not in folds:
        raise ValueError(f"Fold {args.fold} is not in the saved manifest")
    fold = folds[args.fold]
    n_examples = min(args.max_examples, len(fold["validation"]))
    if n_examples == 0:
        raise ValueError("The selected validation fold is empty")
    # Pick a reproducible sample and keep its original order for the saved output.
    positions = sorted(random.Random(args.seed).sample(range(len(fold["validation"])), n_examples))
    data = [fold["validation"][i] for i in positions]
    validation_ids = [fold["validation_ids"][i] for i in positions]
    validation_rows = subset.select(validation_ids)

    output_dir = (args.output_path / args.model_name / f"fold-{args.fold}-validation"
                  / f"seed-{args.seed}-n{n_examples}")
    if output_dir.exists():
        raise FileExistsError(f"Run folder already exists: {output_dir}. Choose another --output_path.")

    # Load model dependencies only after parsing/validating the run settings.
    from pipeline.llm import Generation, parse_generated_string

    # Initialize generation
    start = perf_counter()
    gen = Generation(args.model_name, device=args.device,
                     max_new_tokens=args.max_new_tokens, revision=args.revision)
    loading_seconds = perf_counter() - start
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)  # Measure inference memory separately from loading.

    config = {
        "stage": "zero-shot-pilot",  # This small sample checks the pipeline, not final model performance.
        "dataset": manifest["config"]["dataset"],
        "dataset_revision": manifest["config"].get("revision"),
        "data_manifest": str((args.input_path / "manifest.json").resolve()),
        "fold": args.fold,
        "validation_positions": positions,
        "manifest_row_indices": validation_ids,
        "model_name": args.model_name,
        "model_id": gen.model_id,
        "requested_revision": args.revision,
        "resolved_model_revision": gen.model_revision,
        "instruction_type": args.instruction_type,
        "instruction": INSTRUCTION,
        "decoding": "greedy",
        "seed": args.seed,
        "batch_size": args.batch_size,
        "requested_examples": args.max_examples,
        "n_examples": n_examples,
        "max_new_tokens": args.max_new_tokens,
        "device": str(device),
        "use_bf16": gen.use_bf16,
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    predictions = {}
    start = perf_counter()
    records = generate_predictions(gen, data, predictions, args.fold, INSTRUCTION,
                                   args.batch_size, validation_rows, validation_ids,
                                   parse_generated_string)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    prediction_seconds = perf_counter() - start

    #Save the predictions for fold
    with open(os.path.join(output_dir, f"{args.model_name}_{args.instruction_type}_{args.fold}.json"),
              "w", encoding="utf-8") as f:
        # JSON keys must be strings
        json.dump({str(k): v for k, v in records.items()}, f, indent=4, ensure_ascii=False)

    # Our addition: use the shared Project 3 metrics, including the invalid column.
    scores = evaluate_records(list(records.values()))
    invalid_count = scores["invalid_count"]
    metrics = {
        **scores,
        "loading_seconds": loading_seconds,
        "prediction_seconds": prediction_seconds,
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Accuracy: {metrics['accuracy']:.3f}; invalid responses: {invalid_count}/{scores['n_examples']}")
    print("Saved to:", output_dir)
    return metrics


# Our addition: full experiments live in pipeline.part3_experiments; this keeps
# the original pilot and its course batch loop easy to read.

if __name__ == "__main__":
    main()
