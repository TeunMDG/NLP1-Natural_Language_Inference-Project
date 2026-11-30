"""Bridge Project 1/2 baselines to the same fixed Project 3 inputs.

OverlapEncoder is copied from our Project 1 pipeline/encoders.py at e55d959 (origin/main);
its unused course Encoder parent is removed to avoid importing the old package.
LSTM training/loading/prediction reuse the existing Part 2 modules unchanged.
The common exports, metadata and explicit reproduction option are our additions.
Course license: licenses/NLP1-COURSE-LICENSE (Apache-2.0).
"""

import json
from pathlib import Path
import pickle
from time import perf_counter

import numpy as np
import torch
from scipy.sparse import csr_matrix
from tokenizers import Tokenizer

from .part3_data import read_records, write_json, digest
from .llm_evaluation import metrics


class OverlapEncoder:
    """Token indicators for how premise and hypothesis relate:
    tokens in both, tokens only in the premise, tokens only in the hypothesis.
    Our third representation: unlike PairEncoder, it can see that a token
    occurs in both sentences.
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.vocab_size = tokenizer.get_vocab_size()

    def __len__(self):
        return 3 * self.vocab_size

    def __call__(self, pair):
        premise, hypothesis = pair
        P = set(self.tokenizer.encode(premise).ids)
        H = set(self.tokenizer.encode(hypothesis).ids)
        V = self.vocab_size

        vector = np.zeros(len(self), dtype=np.float32)
        vector[list(P & H)] = 1                       # block 1: in both
        vector[[V + i for i in P - H]] = 1            # block 2: only premise
        vector[[2 * V + i for i in H - P]] = 1        # block 3: only hypothesis
        return vector


def run_baseline(args):
    from .part3_experiments import ROOT, RESULTS, load_selection
    load_selection(args.selection, args.data_dir)
    prepared = json.loads((args.data_dir / "config.json").read_text(encoding="utf-8"))
    fold = prepared["fold"]
    training = read_records(args.data_dir / "full_training.json")
    output = args.output or RESULTS / "baselines" / args.system / f"seed-{args.seed}"
    if output.exists():
        raise FileExistsError(output)
    start = perf_counter()
    checkpoint = args.checkpoint
    training_seconds = None
    training_peak_memory = None
    tokenizer_hash = None
    model_settings = {}
    if args.system == "majority":
        majority = int(np.bincount([r["label"] for r in training], minlength=3).argmax())
    elif args.system == "overlap":
        checkpoint = checkpoint or ROOT / f"results proj 1/experiments/mnli-n50000-seed0/logistic_overlap/fold-{fold}/model.pickle"
        tokenizer_path = args.tokenizer or ROOT / f"results proj 1/data/mnli-n50000-seed0/fold-{fold}/tokenizer.json"
        if args.checkpoint is None and not args.retrain:
            # Our addition: verify that the reused model's saved fold matches this study.
            old = json.loads((ROOT / "results proj 1/data/mnli-n50000-seed0/manifest.json").read_text(encoding="utf-8"))
            current = json.loads(Path(prepared["manifest"]).read_text(encoding="utf-8"))
            if (old["pair_ids"] != current["pair_ids"] or
                    old["folds"][str(fold)] != current["folds"][str(fold)]):
                raise ValueError("Project 1 checkpoint and current fold assignments differ")
        # Same BPE vocabulary is essential: dimensions alone cannot check token ID meanings.
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        encoder = OverlapEncoder(tokenizer)
        tokenizer_hash = digest(tokenizer_path)
        if args.retrain:
            from sklearn.linear_model import LogisticRegression
            model = LogisticRegression(solver="saga", max_iter=1000, random_state=args.seed)
            fit_start = perf_counter()
            model.fit(csr_matrix([encoder((r["premise"], r["hypothesis"])) for r in training]),
                      [r["label"] for r in training])
            training_seconds = perf_counter() - fit_start
            output.mkdir(parents=True, exist_ok=False)
            checkpoint = output / "model.pickle"
            with checkpoint.open("xb") as stream:
                pickle.dump(model, stream)
        else:
            # Reuse the trusted local Project 1 checkpoint; don't replace its training.
            with checkpoint.open("rb") as stream:
                model = pickle.load(stream)
        if model.n_features_in_ != len(encoder):
            raise ValueError("Checkpoint and BPE vocabulary dimensions differ")
        model_settings = {"tokenizer_sha256": tokenizer_hash,
                          **{k: model.get_params()[k] for k in ("solver", "C", "max_iter")}}
    else:
        from . import models
        from .embeddings import download_pretrained, PretrainedEmbeddings
        from .tokenization import BasicTokenizer
        path, dims, skip_first = download_pretrained("glove")
        embeddings = PretrainedEmbeddings(path, dims, skip_first_line=skip_first)
        tokenizer = BasicTokenizer(lowercase=True, remove_punct=False,
                                   remove_stopwords=False, vocab=embeddings.vocab)
        checkpoint = checkpoint or ROOT / f"results/part2/final/lstm-frozen-h50-infersent/seed-{args.seed}/lstm/fold-{fold}/model"
        if args.retrain:
            output.mkdir(parents=True, exist_ok=False)
            checkpoint = output / "model"
            # Same selected P2 settings and fixed final epoch; historical fold only logs progress.
            historical = read_records(args.data_dir / "historical.json")
            pairs = lambda rows: [((r["premise"], r["hypothesis"]), r["label"]) for r in rows]
            fit_start = perf_counter()
            if torch.device(args.device).type == "cuda":
                torch.cuda.synchronize(args.device)
                torch.cuda.reset_peak_memory_stats(args.device)
            models.train(pairs(training), pairs(historical), tokenizer, embeddings,
                         num_classes=3, enc_type="lstm",
                         enc_kwargs={"freeze_embeddings": True, "hidden_size": 50,
                                     "word_dropout": 0.0, "pair_features": "infersent"},
                         regressor_kwargs={"hidden_size1": 50, "hidden_size2": 50, "dropout": 0.1},
                         opt_kwargs={"learning_rate": 1e-3, "weight_decay": 1e-4,
                                     "batch_size": 64, "num_epochs": 20},
                         device=args.device, save_to=checkpoint, seed=args.seed)
            if torch.device(args.device).type == "cuda":
                torch.cuda.synchronize(args.device)
                training_peak_memory = torch.cuda.max_memory_allocated(args.device)
            training_seconds = perf_counter() - fit_start
        if not Path(str(checkpoint) + ".pt").is_file():
            raise FileNotFoundError("Project 2 weights are missing locally; supply --checkpoint or reproduce with --retrain")
        model = models.load(checkpoint, embeddings, args.device)
        saved_settings = json.loads(Path(str(checkpoint) + ".json").read_text(encoding="utf-8"))
        model_settings = {k: saved_settings.get(k) for k in
                          ("enc_type", "enc_kwargs", "regressor_kwargs", "opt_kwargs", "tokenizer_kwargs")}
    if args.system == "lstm" and torch.device(args.device).type == "cuda":
        torch.cuda.synchronize(args.device)
    loading_seconds = perf_counter() - start - (training_seconds or 0)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_file = (Path(str(checkpoint) + ".pt") if args.system == "lstm" else checkpoint)
    write_json(output / "baseline.json", {"system": args.system, "seed": args.seed,
               "checkpoint": str(checkpoint) if checkpoint else None,
               "checkpoint_sha256": digest(checkpoint_file) if checkpoint_file else None,
               "tokenizer_sha256": tokenizer_hash, "reproduced": args.retrain,
               "training_sha256": digest(args.data_dir / "full_training.json"),
               "note": "Historical CV results informed prior choices; report them as reused evaluation."})
    for path in args.records:
        rows = read_records(path)
        if any(r.get("original_id") and (r.get("review_status") != "accepted" or
                   r.get("meaning_preserved") is not True or r.get("label_preserved") is not True) for r in rows):
            raise ValueError("Paraphrases require completed manual acceptance before baseline scoring")
        if len({r["dataset_split"] for r in rows}) != 1:
            raise ValueError("Evaluate one split per file")
        pairs = [(r["premise"], r["hypothesis"]) for r in rows]
        folder = output / path.stem
        folder.mkdir(exist_ok=False)
        if args.system == "lstm" and torch.device(args.device).type == "cuda":
            torch.cuda.synchronize(args.device)
            torch.cuda.reset_peak_memory_stats(args.device)
        start = perf_counter()
        if args.system == "majority":
            predicted = [majority] * len(rows)
        elif args.system == "overlap":
            # Reuse course sparse inference; batching bounds temporary dense feature storage.
            predicted = []
            for offset in range(0, len(pairs), 64):
                predicted.extend(model.predict(csr_matrix([encoder(p) for p in pairs[offset:offset + 64]])).tolist())
        else:
            predicted = models.predict_probabilities(model, tokenizer, pairs, 64, args.device).argmax(axis=1).tolist()
        if args.system == "lstm" and torch.device(args.device).type == "cuda":
            torch.cuda.synchronize(args.device)
        seconds = perf_counter() - start
        predictions = [{**r, "predicted_label": int(p)} for r, p in zip(rows, predicted)]
        write_json(folder / "predictions.json", predictions)
        write_json(folder / "metrics.json", metrics(predictions))
        effective_seed = (args.seed if args.system == "lstm" or args.retrain else
                          0 if args.system == "overlap" and args.checkpoint is None else None)
        write_json(folder / "config.json", {"method": args.system, "seed": effective_seed,
                   "requested_seed": args.seed, "stage": "final-baseline", "evaluation_name": path.stem,
                   "model_settings": model_settings,
                   "device": args.device if args.system == "lstm" else "cpu", "batch_size": 64,
                   "records_sha256": digest(path), "selection_sha256": digest(args.selection)})
        write_json(folder / "resources.json", {"loading_seconds": loading_seconds,
                   "prediction_seconds": seconds, "training_seconds": training_seconds,
                   "training_peak_gpu_memory_bytes": training_peak_memory,
                   "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(args.device)
                   if args.system == "lstm" and torch.device(args.device).type == "cuda" else None,
                   "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)
                   if args.system == "lstm" else None})
