"""Our MNLI experiment orchestration around the Part 3 course classes.

Generation batching/JSON saving follows nlp1-student/part3/utils/generate.py.
The staged grids, data guards, frozen selections and CLI are our additions.
Course license: licenses/NLP1-COURSE-LICENSE (Apache-2.0).
"""

import argparse
from dataclasses import asdict, dataclass, replace
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from tqdm import tqdm

from .part3_data import (read_records, write_json, digest, fixed_sample,
                         prepare_development, prepare_final)
from .prompts import INSTRUCTIONS, select_demonstrations
from .llm_evaluation import metrics, write_csv

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "part3" / "data"
RESULTS = ROOT / "results" / "part3"
MANIFEST = ROOT / "results" / "data" / "mnli-n50000-seed0"


@dataclass(frozen=True)
class PromptConfig:
    instruction: str = "direct"
    per_class: int = 0
    choice_seed: int = 0
    order_seed: int = 0
    decoding: str = "greedy"
    temperature: float = 0.7
    top_p: float = 0.9

    def key(self):
        return (f"{self.instruction}-k{self.per_class}-choice{self.choice_seed}-order{self.order_seed}"
                f"-{self.decoding}-t{self.temperature}-p{self.top_p}")


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _development_rows(data_dir):
    return read_records(Path(data_dir) / "development.json")


def _check_development(rows, data_dir):
    pool = {r["id"]: r for r in _development_rows(data_dir)}
    if any(r["id"] not in pool or r != pool[r["id"]] for r in rows):
        raise ValueError("Tuning accepts only unchanged inner-development records")


def _check_demos(training, evaluation):
    train_premises = {" ".join(r["premise"].split()) for r in training}
    if train_premises & {" ".join(r["premise"].split()) for r in evaluation}:
        raise ValueError("Demonstration pool overlaps evaluation premises")


def _load_generation(model_name, device, revision=None, adapter_path=None, max_new_tokens=8):
    from .llm import Generation
    start = perf_counter()
    gen = Generation(model_name, device, revision=revision, adapter_path=adapter_path,
                     max_new_tokens=max_new_tokens)
    _sync(device)
    return gen, perf_counter() - start


def predict(gen, rows, training, prompt, output_dir, seed=0, batch_size=4,
            method="zero-shot", stage="development", loading_seconds=None,
            provenance=None, frozen_demonstrations=None):
    """Course batch loop, with our fixed demonstrations, sampling and row metadata."""
    from .llm import parse_generated_string
    if batch_size < 1 or not rows:
        raise ValueError("Use nonempty data and a positive batch size")
    if prompt.decoding not in ("greedy", "sample") or prompt.instruction not in INSTRUCTIONS:
        raise ValueError("Unknown decoding or instruction")
    if prompt.temperature <= 0 or not 0 < prompt.top_p <= 1:
        raise ValueError("Invalid sampling parameters")
    if len({(r.get("task", "mnli"), r["dataset_split"]) for r in rows}) != 1:
        raise ValueError("Save each task and split in a separate run")
    if prompt.per_class:
        _check_demos(training, rows)
    demonstrations = (select_demonstrations(training, prompt.per_class,
                                             prompt.choice_seed, prompt.order_seed)
                      if frozen_demonstrations is None else frozen_demonstrations)
    gen.demonstrations = demonstrations
    instruction = INSTRUCTIONS[prompt.instruction]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    config = {"stage": stage, "method": method, "seed": seed, "prompt": asdict(prompt),
              "evaluation_name": (provenance or {}).get("evaluation_name", stage),
              "instruction": instruction, "demonstrations": demonstrations,
              "model_id": gen.model_id, "resolved_model_revision": gen.model_revision,
              "adapter_path": gen.adapter_path, "batch_size": batch_size,
              "device": str(gen.device), "use_bf16": gen.use_bf16,
              "max_new_tokens": gen.max_new_tokens, "row_ids": [r["id"] for r in rows],
              "sampling_seed_rule": "seed + batch start index; batch size is fixed",
              "provenance": provenance or {}}
    write_json(output / "config.json", config)
    # Our addition: measure the actual complete prompts, without truncation.
    lengths = [len(gen._prompt_ids((r["premise"], r["hypothesis"]), instruction)) for r in rows]
    _sync(gen.device)
    if gen.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(gen.device)
    start_time = perf_counter()
    predictions = []
    # Pass 1: batched greedy decoding
    for start in tqdm(range(0, len(rows), batch_size), desc=f"{method}: {stage}"):
        batch = rows[start:start + batch_size]
        sentences = [(r["premise"], r["hypothesis"]) for r in batch]
        if prompt.decoding == "greedy":
            _, generated_strings = gen.generate_greedy_batch(sentences, instruction)
        else:
            _, generated_strings = gen.generate_samples_batch(
                sentences, instruction, seed=seed + start, temperature=prompt.temperature,
                top_p=prompt.top_p, num_return_sequences=1)
        if len(generated_strings) != len(batch):
            raise ValueError("The model must return exactly one response per example")
        for row, generated_string in zip(batch, generated_strings):
            predictions.append({**row, "generated_string": generated_string,
                                "predicted_label": parse_generated_string(generated_string)})
    _sync(gen.device)
    resources = {"loading_seconds": loading_seconds, "prediction_seconds": perf_counter() - start_time,
                 "peak_gpu_memory_bytes": (torch.cuda.max_memory_allocated(gen.device)
                                           if gen.device.type == "cuda" else None),
                 "total_parameters": sum(p.numel() for p in gen.model.parameters()),
                 "prompt_tokens_min": min(lengths), "prompt_tokens_max": max(lengths),
                 "prompt_tokens_mean": float(np.mean(lengths))}
    #Save the predictions for fold
    write_json(output / "predictions.json", predictions)
    scores = metrics(predictions)
    write_json(output / "metrics.json", scores)
    write_json(output / "resources.json", resources)
    return {"path": str(output.resolve()), "config": config, "metrics": scores, "resources": resources}


def prompt_grid(args):
    """Staged experiments: change one factor at a time after the small base sweep."""
    rows = fixed_sample(_development_rows(args.data_dir), args.max_examples, 0)
    training = read_records(args.data_dir / "training.json")
    _check_demos(training, rows)
    output = args.output or RESULTS / "prompting" / "development"
    if output.exists():
        raise FileExistsError(output)
    gen, loading = _load_generation(args.model_name, args.device, args.revision)
    provenance = {"data_config_sha256": digest(args.data_dir / "config.json"),
                  "development_sha256": digest(args.data_dir / "development.json"),
                  "training_sha256": digest(args.data_dir / "training.json")}
    runs = []
    completed = {}

    def run(config, seed=0):
        key = (config.key(), seed)
        if key not in completed:
            result = predict(gen, rows, training, config, output / config.key() / f"seed-{seed}",
                             seed, args.batch_size, "few-shot" if config.per_class else "zero-shot",
                             loading_seconds=loading if not runs else None, provenance=provenance)
            runs.append(result)
            completed[key] = result
        return completed[key]

    # Our addition: wording x count first; later studies retain that winning few-shot setting.
    base = [run(PromptConfig(instruction=wording, per_class=k))
            for wording in INSTRUCTIONS for k in (0, 1, 3)]
    best_zero = max((r for r in base if r["config"]["prompt"]["per_class"] == 0),
                    key=lambda r: (r["metrics"]["accuracy"], r["metrics"]["macro_f1"]))
    best_few = max((r for r in base if r["config"]["prompt"]["per_class"] > 0),
                   key=lambda r: (r["metrics"]["accuracy"], r["metrics"]["macro_f1"]))
    winner = PromptConfig(**best_few["config"]["prompt"])
    for seed in (0, 100, 200):
        run(replace(winner, choice_seed=seed))
        run(replace(winner, order_seed=seed))
        run(replace(winner, decoding="sample"), seed)
    # No picking the luckiest sampling/demo seed: these are sensitivity studies.
    write_json(output / "candidates.json", {"zero-shot": best_zero, "few-shot": best_few,
               "selection_rule": "Base grid accuracy, then macro F1; ties retain first setting. Demo/order seed 0 and greedy fixed for final runs.",
               "sensitivity_runs": [r["path"] for r in runs]})
    write_csv(output / "grid.csv", [
        {"run": r["path"], **r["config"]["prompt"], "seed": r["config"]["seed"],
         **{k: r["metrics"][k] for k in ("accuracy", "macro_f1", "invalid_rate")}} for r in runs])


def train_one(args, output, rank=None, learning_rate=None, seed=None, full=False, frozen=None):
    from .lora import FineTuning
    seed = args.seed if seed is None else seed
    max_training = getattr(args, "max_train_examples", None)
    max_development = getattr(args, "max_dev_examples", None)
    limited = max_training is not None or max_development is not None
    if full and limited:
        raise ValueError("Sample limits are for development training checks only")
    training_path = args.data_dir / ("full_training.json" if full else "training.json")
    # Our addition: limit both sides for a small local check; leave the saved data intact.
    training = fixed_sample(read_records(training_path), max_training, seed)
    validation = [] if full else fixed_sample(_development_rows(args.data_dir), max_development, seed)
    if validation:
        _check_demos(training, validation)
    if output.exists():
        raise FileExistsError(output)
    rank = args.rank if rank is None else rank
    learning_rate = args.learning_rate if learning_rate is None else learning_rate
    settings = {"rank": rank, "alpha": 2 * rank, "learning_rate": learning_rate,
                "epochs": args.epochs, "batch_size": args.train_batch_size,
                "gradient_accumulation": args.gradient_accumulation, "max_length": args.max_length,
                "model_name": args.model_name, "instruction": "direct"}
    if frozen is not None:
        settings = frozen["settings"]
        rank, learning_rate = settings["rank"], settings["learning_rate"]
    start = perf_counter()
    ft = FineTuning(args.device, settings["model_name"], revision=(frozen["model_revision"] if frozen else args.revision),
                    seed=seed, max_length=settings["max_length"], instruction=INSTRUCTIONS[settings["instruction"]])
    settings = {**settings, "model_id": ft.model_id}
    loading = perf_counter() - start
    output.mkdir(parents=True, exist_ok=False)
    ft.load_lora_config(r=rank, lora_alpha=settings["alpha"])
    ft.load_training_arguments(output / "trainer", num_train_epochs=settings["epochs"],
                               per_device_train_batch_size=settings["batch_size"],
                               per_device_eval_batch_size=settings["batch_size"],
                               learning_rate=learning_rate, eval_strategy="no" if full else "epoch",
                               gradient_accumulation_steps=settings["gradient_accumulation"])
    stage = "local-training-check" if limited else "final-training" if full else "development-training"
    config = {"stage": stage, "method": "lora",
              "settings": settings, "seed": seed, "resolved_model_revision": ft.model_revision,
              "sample_limits": {"training": max_training, "development": max_development},
              "n_training": len(training), "n_development": len(validation),
              "training_sha256": digest(training_path), "data_config_sha256": digest(args.data_dir / "config.json"),
              "development_sha256": digest(args.data_dir / "development.json"),
              "training_ids": [r["id"] for r in training], "development_ids": [r["id"] for r in validation]}
    write_json(output / "config.json", config)
    fold = json.loads((args.data_dir / "config.json").read_text(encoding="utf-8"))["fold"]
    metadata = ft.train(training, validation, fold, output)
    metadata["loading_seconds"] = loading
    write_json(output / "resources.json", metadata)
    revision = ft.model_revision
    del ft
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if not full:
        gen, load_seconds = _load_generation(settings["model_name"], args.device, revision,
                                             str(output / "lora-adapter"))
        result = predict(gen, validation, [], PromptConfig(), output / "development",
                         seed, args.batch_size, "lora", stage="local-training-check" if limited else "development",
                         loading_seconds=load_seconds,
                         provenance={"training_run": str(output.resolve()), "training_settings": settings,
                                     "data_config_sha256": config["data_config_sha256"]})
        return {"path": str(output.resolve()), "stage": stage, "settings": settings,
                "model_revision": revision, "metrics": result["metrics"],
                "training_sha256": config["training_sha256"],
                "development_sha256": config["development_sha256"],
                "data_config_sha256": config["data_config_sha256"]}
    return config


def lora_grid(args):
    output = args.output or RESULTS / "lora" / "development"
    if output.exists():
        raise FileExistsError(output)
    results = []
    revision = args.revision
    for rank in (8, 16):
        for lr in (1e-4, 2e-4):
            args.revision = revision
            result = train_one(args, output / f"r{rank}-lr{lr}" / "seed-0", rank, lr, 0)
            revision = result["model_revision"]  # All grid points use the same base commit.
            results.append(result)
    best = max(results, key=lambda r: (r["metrics"]["accuracy"], r["metrics"]["macro_f1"]))
    write_json(output / "candidates.json", {"lora": best, "grid": results,
               "selection_rule": "Development accuracy, then macro F1; fixed one epoch and alpha/r=2"})


def freeze_selection(args):
    prompt = json.loads(args.prompt_candidates.read_text(encoding="utf-8"))
    lora = json.loads(args.lora_candidates.read_text(encoding="utf-8"))
    if lora["lora"].get("stage") != "development-training":
        raise ValueError("Final selection requires full development tuning, not a limited training check")
    data_hash = digest(args.data_dir / "config.json")
    for method in ("zero-shot", "few-shot"):
        run = prompt[method]
        predictions = read_records(Path(run["path"]) / "predictions.json")
        _check_development([{k: v for k, v in r.items() if k not in ("predicted_label", "generated_string")}
                            for r in predictions], args.data_dir)
        config = run["config"]
        if (config["stage"] != "development" or config["provenance"]["data_config_sha256"] != data_hash
                or config["model_id"] != lora["lora"]["settings"]["model_id"]):
            raise ValueError("Selection does not come from this development split")
        for name in ("training", "development"):
            if config["provenance"][f"{name}_sha256"] != digest(args.data_dir / f"{name}.json"):
                raise ValueError("Data changed after prompting experiments")
    if lora["lora"]["data_config_sha256"] != data_hash:
        raise ValueError("LoRA and prompting must share the same inner split")
    for name in ("training", "development"):
        if lora["lora"][f"{name}_sha256"] != digest(args.data_dir / f"{name}.json"):
            raise ValueError("Data changed after LoRA experiments")
    revisions = {prompt[m]["config"]["resolved_model_revision"] for m in ("zero-shot", "few-shot")}
    revisions.add(lora["lora"]["model_revision"])
    if len(revisions) != 1:
        raise ValueError("Prompting and LoRA must use the same model revision")
    write_json(args.output or RESULTS / "selection.json", {
        "stage": "frozen-development-selection", "data_config_sha256": data_hash,
        "data_files": {name: digest(args.data_dir / f"{name}.json")
                       for name in ("training", "development", "full_training", "historical")},
        "fold": json.loads((args.data_dir / "config.json").read_text(encoding="utf-8"))["fold"],
        "model_revision": revisions.pop(), "model_name": lora["lora"]["settings"]["model_name"],
        "prompts": {m: prompt[m]["config"]["prompt"] for m in ("zero-shot", "few-shot")},
        "demonstrations": {m: prompt[m]["config"]["demonstrations"] for m in ("zero-shot", "few-shot")},
        "lora": lora["lora"], "final_seeds": [0, 100, 200],
        "source_files": {str(p.resolve()): digest(p) for p in (args.prompt_candidates, args.lora_candidates)},
        "prior_use": "Official validation splits have earlier results in the local Project 1 notebook; treat as reused evaluation.",
    })


def load_selection(path, data_dir):
    selected = json.loads(Path(path).read_text(encoding="utf-8"))
    if selected.get("stage") != "frozen-development-selection" or selected["data_config_sha256"] != digest(Path(data_dir) / "config.json"):
        raise ValueError("Invalid selection or changed prepared data configuration")
    if any(digest(Path(data_dir) / f"{name}.json") != value for name, value in selected["data_files"].items()):
        raise ValueError("Prepared training/evaluation records changed after selection")
    return selected


def final_runs(args):
    selected = load_selection(args.selection, args.data_dir)
    # Data files are explicit, allowing matched, mismatched, accepted paraphrases or HANS.
    files = args.records or [DATA / "final" / f"{split}.json" for split in ("validation_matched", "validation_mismatched")]
    datasets = [(p, read_records(p)) for p in files]
    allowed = {"validation_matched", "validation_mismatched", "hans_evaluation", "train"}
    if any(r["dataset_split"] not in allowed for _, rows in datasets for r in rows):
        raise ValueError("Final command accepts only fixed evaluation/robustness data")
    if any(r.get("original_id") and (r.get("review_status") != "accepted" or
               r.get("meaning_preserved") is not True or r.get("label_preserved") is not True)
           for _, rows in datasets for r in rows):
        raise ValueError("Finish paraphrase review first")
    historical = {r["id"]: r for r in read_records(args.data_dir / "historical.json")}
    if any(r != historical.get(r["id"]) for _, rows in datasets for r in rows if r["dataset_split"] == "train"):
        raise ValueError("Historical evaluation must use the saved outer validation rows")
    output = args.output or RESULTS / "final"
    if args.method in ("zero-shot", "few-shot"):
        config = PromptConfig(**selected["prompts"][args.method])
        # Reuse the exact demonstration set; rebuilding from full_training would change it.
        demos = selected["demonstrations"][args.method]
        gen, loading = _load_generation(selected["model_name"], args.device, selected["model_revision"])
        for path, rows in datasets:
            predict(gen, rows, demos, config, output / args.method / path.stem / "seed-0",
                    0, args.batch_size, args.method, "final", loading,
                    {"selection_sha256": digest(args.selection), "records_sha256": digest(path),
                     "evaluation_name": path.stem},
                    frozen_demonstrations=demos)
        return
    for seed in selected["final_seeds"]:
        training_dir = (args.adapter_root or RESULTS / "lora" / "final") / f"seed-{seed}"
        if args.retrain:
            train_one(args, training_dir, seed=seed, full=True, frozen=selected["lora"])
        if not (training_dir / "lora-adapter").is_dir():
            raise FileNotFoundError(f"Missing final adapter: {training_dir}. Use final --method lora --retrain once.")
        training_config = json.loads((training_dir / "config.json").read_text(encoding="utf-8"))
        if (training_config["settings"] != selected["lora"]["settings"] or
                training_config["seed"] != seed or training_config["stage"] != "final-training" or
                training_config["resolved_model_revision"] != selected["model_revision"] or
                training_config["training_sha256"] != digest(args.data_dir / "full_training.json")):
            raise ValueError("Adapter does not match frozen settings, seed or full training data")
        gen, loading = _load_generation(selected["model_name"], args.device, selected["model_revision"],
                                         str(training_dir / "lora-adapter"))
        for path, rows in datasets:
            result = predict(gen, rows, [], PromptConfig(), output / "lora" / path.stem / f"seed-{seed}",
                             seed, args.batch_size, "lora", "final", loading,
                             {"selection_sha256": digest(args.selection), "records_sha256": digest(path),
                              "evaluation_name": path.stem,
                              "training_settings": selected["lora"]["settings"]})
            # Keep training and inference costs separate, but together in each final report.
            resource_path = Path(result["path"]) / "resources.json"
            resources = json.loads(resource_path.read_text(encoding="utf-8"))
            train_resources = json.loads((training_dir / "resources.json").read_text(encoding="utf-8"))
            resources.update({k: train_resources[k] for k in ("training_seconds", "trainable_parameters")})
            resources["training_peak_gpu_memory_bytes"] = train_resources["peak_gpu_memory_bytes"]
            resource_path.write_text(json.dumps(resources, indent=2), encoding="utf-8")
        del gen
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

COMMANDS = {"prepare", "predict", "prompt-grid", "train", "lora-grid", "select", "final",
            "baselines", "paraphrase", "review-export", "hans", "evaluate", "compare"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data_dir", type=Path, default=DATA / "development")
    common.add_argument("--output", type=Path)
    common.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    common.add_argument("--model_name", default="qwen-0.5b-instruct",
                        choices=["qwen-0.5b-instruct", "llama-3b-instruct"])
    common.add_argument("--revision")
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--batch_size", type=int, default=4)
    common.add_argument("--selection", type=Path, default=RESULTS / "selection.json")
    training = argparse.ArgumentParser(add_help=False)
    training.add_argument("--rank", type=int, default=8)
    training.add_argument("--learning_rate", type=float, default=2e-4)
    training.add_argument("--epochs", type=float, default=1)
    training.add_argument("--train_batch_size", type=int, default=4)
    training.add_argument("--gradient_accumulation", type=int, default=8)
    training.add_argument("--max_length", type=int, default=2048)
    subs = parser.add_subparsers(dest="command", required=True)
    prepare = subs.add_parser("prepare", parents=[common], help="Save grouped development or frozen final data")
    prepare.add_argument("--input_path", type=Path, default=MANIFEST)
    prepare.add_argument("--fold", type=int, default=0)
    prepare.add_argument("--dev_folds", type=int, default=10)
    prepare.add_argument("--final", action="store_true")
    grid = subs.add_parser("prompt-grid", parents=[common], help="Run staged prompt sensitivity studies on development")
    grid.add_argument("--max_examples", type=int, default=1000)
    prediction = subs.add_parser("predict", parents=[common], help="One custom development run")
    prediction.add_argument("--records", type=Path, required=True)
    prediction.add_argument("--prompt_config", type=Path)
    prediction.add_argument("--max_examples", type=int, default=1000)
    train = subs.add_parser("train", parents=[common, training], help="Train one development adapter")
    train.add_argument("--max_train_examples", type=int, help="Limit training rows for a small local check")
    train.add_argument("--max_dev_examples", type=int, help="Limit development rows for a small local check")
    subs.add_parser("lora-grid", parents=[common, training], help="Rank 8/16 x learning rate 1e-4/2e-4")
    select = subs.add_parser("select", parents=[common], help="Freeze development winners before evaluation")
    select.add_argument("--prompt_candidates", type=Path, required=True)
    select.add_argument("--lora_candidates", type=Path, required=True)
    final = subs.add_parser("final", parents=[common, training], help="Apply frozen settings to fixed evaluation files")
    final.add_argument("--method", choices=["zero-shot", "few-shot", "lora"], required=True)
    final.add_argument("--records", type=Path, nargs="+")
    final.add_argument("--adapter_root", type=Path)
    final.add_argument("--retrain", action="store_true", help="Train final adapters on the full outer training fold")
    baseline = subs.add_parser("baselines", parents=[common], help="Reuse or explicitly reproduce the earlier systems")
    baseline.add_argument("--system", choices=["majority", "overlap", "lstm"], required=True)
    baseline.add_argument("--records", type=Path, nargs="+", required=True)
    baseline.add_argument("--checkpoint", type=Path)
    baseline.add_argument("--tokenizer", type=Path)
    baseline.add_argument("--retrain", action="store_true")
    paraphrase = subs.add_parser("paraphrase", parents=[common], help="Create DIPPER candidates for blind manual review")
    paraphrase.add_argument("--records", type=Path, default=DATA / "final" / "validation_matched.json")
    paraphrase.add_argument("--per_class", type=int, default=100)
    paraphrase.add_argument("--lex_diversity", type=int, default=40)
    paraphrase.add_argument("--order_diversity", type=int, default=20)
    review = subs.add_parser("review-export", parents=[common], help="Export only completed, accepted paraphrase reviews")
    review.add_argument("--review", type=Path, required=True)
    review.add_argument("--originals", type=Path, default=DATA / "final" / "validation_matched.json")
    hans = subs.add_parser("hans", parents=[common], help="Prepare the fixed HANS evaluation subset")
    hans.add_argument("--tsv", type=Path)
    hans.add_argument("--per_subcase", type=int, default=100)
    report = subs.add_parser("evaluate", parents=[common], help="Export scores, slices, errors, resource tables and plots")
    report.add_argument("--predictions", type=Path, nargs="+", required=True)
    report.add_argument("--no_plots", action="store_true")
    compare = subs.add_parser("compare", parents=[common], help="Paired uncertainty, or accepted-paraphrase comparison")
    compare.add_argument("--left", type=Path, required=True)
    compare.add_argument("--right", type=Path, required=True)
    compare.add_argument("--paraphrase", action="store_true")
    compare.add_argument("--n_bootstrap", type=int, default=2000)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("batch_size must be positive")
    if args.command == "train" and any(value is not None and value < 1
                                       for value in (args.max_train_examples, args.max_dev_examples)):
        parser.error("Sample limits must be positive")
    if args.command in ("train", "lora-grid", "final") and (
            args.rank < 1 or args.learning_rate <= 0 or args.epochs <= 0 or
            args.train_batch_size < 1 or args.gradient_accumulation < 1 or args.max_length < 1):
        parser.error("Training settings must be positive")
    if args.command == "prepare":
        if args.final:
            load_selection(args.selection, args.data_dir)
            prepare_final(args.input_path, args.output or DATA / "final", args.selection)
        else:
            prepare_development(args.input_path, args.output or args.data_dir,
                                args.fold, args.seed, args.dev_folds)
    elif args.command == "predict":
        rows = fixed_sample(read_records(args.records), args.max_examples, 0)
        _check_development(rows, args.data_dir)
        training_rows = read_records(args.data_dir / "training.json")
        settings = json.loads(args.prompt_config.read_text(encoding="utf-8")) if args.prompt_config else {}
        config = PromptConfig(**settings.get("prompt", settings))
        gen, loading = _load_generation(args.model_name, args.device, args.revision)
        predict(gen, rows, training_rows, config,
                args.output or RESULTS / "prompting" / "custom" / config.key() / f"seed-{args.seed}",
                args.seed, args.batch_size, "few-shot" if config.per_class else "zero-shot",
                loading_seconds=loading, provenance={"data_config_sha256": digest(args.data_dir / "config.json")})
    elif args.command == "prompt-grid":
        prompt_grid(args)
    elif args.command == "train":
        train_one(args, args.output or RESULTS / "lora" / "custom" /
                  f"r{args.rank}-lr{args.learning_rate}" / f"seed-{args.seed}")
    elif args.command == "lora-grid":
        lora_grid(args)
    elif args.command == "select":
        freeze_selection(args)
    elif args.command == "final":
        final_runs(args)
    elif args.command == "baselines":
        from .part3_baselines import run_baseline
        run_baseline(args)
    elif args.command == "paraphrase":
        load_selection(args.selection, args.data_dir)
        from .robustness import generate_candidates
        generate_candidates(args.records, args.output or DATA / "paraphrase-candidates", args.device,
                            args.per_class, args.seed, args.lex_diversity, args.order_diversity, args.revision)
    elif args.command == "review-export":
        from .robustness import export_review
        export_review(args.review, args.originals, args.output or DATA / "paraphrases")
    elif args.command == "hans":
        load_selection(args.selection, args.data_dir)
        from .robustness import prepare_hans
        prepare_hans(args.output or DATA / "hans", args.per_subcase, args.seed, args.tsv, args.revision)
    elif args.command == "evaluate":
        from .llm_evaluation import export_report
        export_report(args.predictions, args.output or RESULTS / "reports", not args.no_plots)
    elif args.command == "compare":
        from .llm_evaluation import paired_bootstrap, paraphrase_comparison
        fn = paraphrase_comparison if args.paraphrase else paired_bootstrap
        result = fn(read_records(args.left), read_records(args.right), args.n_bootstrap, args.seed)
        write_json(args.output or RESULTS / "comparison.json", result)
    print(f"Completed {args.command}")


if __name__ == "__main__":
    main()
