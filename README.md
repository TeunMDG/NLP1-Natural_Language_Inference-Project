# NLP1 - Project 3

MNLI classification with zero-shot/few-shot prompting and LoRA, followed by
comparisons with the logged Project 1/2 results, domain shift, paraphrases and HANS.
The optional Extra Mile experiment is outside our scope.

## Setup

Use Python 3.14 or newer and `uv`, from the repository root:

```powershell
uv sync --locked --inexact --link-mode copy
uv run python -m nltk.downloader punkt_tab
```

`--inexact` retains extra installed packages, avoiding OneDrive permission errors
when removing old notebook dependencies. `--link-mode copy` avoids hardlink errors.

## Workflow

```powershell
uv run python run_part3.py prepare
uv run python run_part3.py prompt-grid --help
uv run python run_part3.py lora-grid --help
```

No-argument `run_part3.py` runs the 30-example zero-shot pilot. Named commands
cover prompt/LoRA grids, frozen development selection, final inference, baseline
inference, paraphrase generation/review, HANS and evaluation reports.
See [PROJECT3_PLAN.md](PROJECT3_PLAN.md) for the run order, sources and change log.
The full workflow still needs runtime validation; experiments remain deferred.

## Earlier results and retained helpers

Reuse the logged Project 1/2 scores and predictions for their original evaluation
sets. The old experiment runners, grids, notebooks and evaluation modules have
been removed from this branch. Results, manifests, tokenizers and checkpoints
remain in their existing locations.

For new robustness inputs, `baselines` loads the earlier trained models and makes
new predictions. Recover the Project 2 LSTM weights before running it. Only if
weights cannot be recovered, explicitly use its selected-model `--retrain` fallback;
it does not repeat the old grid or cross-validation experiments.

The retained `models.py`, `encoders.py`, `embeddings.py`, `tokenization.py` and
`sequences.py` provide that LSTM baseline. `data.py` restores the original folds;
`run_data.py` can rebuild their manifest if it is missing. Do not regenerate the
saved manifest for ordinary Project 3 runs. Pooling code has been removed.

## Outputs and checks

New outputs go under `results/part3/`; existing run folders are protected.
The earlier Project 1 notebook already evaluated matched/mismatched validation,
so their prior use is recorded. Paraphrases require manual acceptance before scoring.
Course sources are credited in each reused module; retain the course licence.

The remaining offline checks cover the shared data manifest and Project 3 pilot:

```powershell
uv run python -m unittest discover -s tests -v
```

They use local fixtures and fake generation. They do not run the full project.
## Running on Snellius

The runs reported in the slides were done on Snellius (`gpu_a100`). Order:

```bash
sbatch jobs/part3_generate.sh      # prompt grid
sbatch jobs/part3_train.sh         # LoRA grid
python run_part3.py select ...     # then prepare --final and final --method lora --retrain
sbatch jobs/p3_eval.sh             # 0-shot / few-shot / LoRA on matched, mismatched, fold 0, HANS
sbatch jobs/p3_paraphrase.sh       # DIPPER candidates (50 per label)
sbatch jobs/p3_extra.sh            # paraphrase scoring + P1/P2 baselines on all sets
```

Things we had to fix on the cluster:

- `uv pip install sentencepiece tiktoken protobuf` and `python -m nltk.downloader punkt_tab` (DIPPER tokenizer and sentence splitting).
- GloVe is not downloadable from the compute nodes, so copy `glove.2024.wikigiga.50d.zip` to `resources/embeddings/` yourself.
- `data/development/config.json` stores the manifest path from the machine that ran `prepare`. If that path does not exist, make a link with exactly that name to `results/data/mnli-n50000-seed0/manifest.json` in the repo root (the overlap baseline reads it to check the folds).
- `p3_extra.sh` marks every changed paraphrase as accepted so that all of them are scored (consistency as in the tutorial); unchanged ones are left out. Paraphrase quality was checked by hand on a small random sample.
