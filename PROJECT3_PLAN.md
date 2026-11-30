# Project 3 plan

Implement required questions 1–5 for MNLI: prompting, LoRA, earlier-project
comparisons, domain shift, paraphrases and HANS. No optional Extra Mile experiment.
Code is written. Syntax/import checks, the 30-example pilot, and a local CPU
LoRA check (100 training / 20 development examples) have completed. The full
experiment grids and robustness workflow remain to run.

## Concise change log

- Tightened the shared prompt to one bare A/B/C; kept strict parsing and raw invalid
  answers. Added two instruction variants and balanced, reproducible demonstrations.
- Reused the saved folds; added an inner premise-grouped development split, stable
  row IDs, fixed evaluation files, data hashes and training-premise overlap flags.
- Added the staged prompt study: 2 wordings × 0/1/3 examples per class, then separate
  choice, order and sampling studies (seeds 0/100/200) on the same ~1,000 dev rows.
- Adapted course LoRA training: answer/end-of-turn loss only, prompt/padding masks,
  no silent truncation, fresh base/adapter per run, rank 8/16 × LR 1e-4/2e-4,
  alpha/r=2, one epoch by default. Final fits use full outer training, seeds 0/100/200.
- Added development selection/freeze, exact demonstration reuse and final adapter
  checks; saved configuration, revisions, parameters, runtime and GPU memory.
- Reused the Project 1 overlap encoder/checkpoint and Project 2 LSTM functions via
  adapters; added majority and explicit reproduction when weights are unavailable.
- Kept the course DIPPER class/credit; added hypothesis-only candidates, mandatory
  manual acceptance, shared accepted pairs, and HANS sampling across all 30 subcases.
- Added fixed-label metrics, invalid confusion columns, paired premise bootstrap,
  paraphrase flips/consistency, domain deltas, seed summaries, CSVs and plots.
- Updated job paths and dependency declarations/lockfile (TRL, sentencepiece).
  TRL and sentencepiece are now installed locally and their imports were checked;
  no LoRA training was launched during setup.
- Cleanup: removed the three old P2 launchers, legacy `experiments.py`,
  `evaluation.py`, `comparison.py`, both P2 notebooks and `PROJECT2_PLAN.md`.
  The pilot now uses the shared P3 evaluator; old experiment tests and unused
  pooling code are removed. Dropped direct baycomp/Jupyter/ipywidgets/pandas/seaborn
  dependencies. Kept logged results, manifests, tokenizers and checkpoints.

- Local LoRA checks can limit training/development rows with `train
  --max_train_examples 100 --max_dev_examples 20`. Sampling is seeded, saved IDs
  record the actual subset, and limited runs are excluded from final selection.

- Installed missing LoRA dependencies (`trl`, `sentencepiece`); setup uses
  `uv sync --locked --inexact --link-mode copy` to avoid OneDrive uninstall errors.

- Local CPU LoRA check completed: 100 training steps, adapter saved/reloaded,
  and predictions exported for 20 development examples. Training stage took
  about 6m41s. This limited check is excluded from final model selection.

## Reuse and our additions

Course sources below are under `nlp1-student/part3/`; retain
`licenses/NLP1-COURSE-LICENSE`. Original comments remain where the code still applies;
changed blocks use short `MNLI:` / `Our addition:` comments. Retained baseline
code keeps the original LSTM computation; unused pooling branches were removed.

| File | Reused source / our new work |
| --- | --- |
| `run_part3.py` | Course `utils/generate.py` pilot batch loop/JSON export; dispatch to full commands added. |
| `pipeline/llm.py` | Course `Generation` and parser; MNLI formatting, strict labels, precision, revisions, context checks and adapter loading adapted. |
| `pipeline/prompts.py` | Course instruction/letter/message pattern; MNLI wording, variants and demonstration selection added. |
| `pipeline/lora.py` | Course `utils/fine_tuning.py:FineTuning`, LoRA setup and exports; data, masking, seeds, fresh runs and resource recording adapted. |
| `pipeline/robustness.py` | Course `utils/paraphrase.py:DipperParaphraser`, retaining DIPPER authors' credit; device/revisions, review and HANS workflow added. |
| `pipeline/llm_evaluation.py` | Course `utils/eval_analysis_utils.py` saved-file helper adapted; common metrics, pairing, bootstrap and reporting added. |
| `pipeline/part3_data.py` | Our glue around unchanged `data.py` manifest/fold helpers. |
| `pipeline/part3_experiments.py` | Our staged experiments, frozen selection and CLI. |
| `pipeline/part3_baselines.py` | Project 1 `OverlapEncoder` copied from commit `e55d959`; calls retained LSTM loading/prediction and the explicit missing-weights fallback. Common exports added. |
| `pipeline/models.py`, `encoders.py`, `embeddings.py`, `tokenization.py`, `sequences.py` | Retained only for the LSTM baseline on new inputs; no old grids or fold experiment orchestration. |
| `run_data.py`, `pipeline/data.py` | Retained to rebuild/restore the original data manifest. Ordinary P3 runs reuse the saved manifest. |
| `jobs/part3_*.sh` | Course `generate-0-shot.sh` / `fine-tuning.sh` resources and applicable comments retained; project paths, grid commands and argument forwarding adapted. |

Training uses pretokenized labels and a custom padding collator, with dataset
preparation disabled so TRL preserves our masks. API references:
[TRL SFT](https://huggingface.co/docs/trl/sft_trainer),
[HANS source and scoring](https://github.com/tommccoy1/hans).

## Run order later

From the repository root, after reviewing the code and checking small fixtures:

```powershell
uv sync --locked --inexact --link-mode copy
uv run python -m nltk.downloader punkt_tab
uv run python run_part3.py prepare
uv run python run_part3.py prompt-grid
uv run python run_part3.py lora-grid
uv run python run_part3.py select --prompt_candidates results/part3/prompting/development/candidates.json --lora_candidates results/part3/lora/development/candidates.json
uv run python run_part3.py prepare --final
uv run python run_part3.py final --method zero-shot
uv run python run_part3.py final --method few-shot
uv run python run_part3.py final --method lora --retrain
uv run python run_part3.py hans
uv run python run_part3.py paraphrase
```

`select` chooses base-grid development accuracy, then macro F1, with deterministic
first-setting ties. Choice/order/sampling are sensitivity studies; do not choose
the luckiest seed. Final prompting keeps greedy decoding and the exact selected demos.
Use `--revision` consistently for grids; frozen final runs use the recorded commit.

For paraphrases, edit `results/part3/data/paraphrase-candidates/review.json` before
viewing classifier predictions. Mark each row accepted/rejected/unchanged; accepted
rows require `meaning_preserved: true` and `label_preserved: true`. Then run
`review-export --review <review.json>`; only the accepted set is scored.

Pass `--records <file.json> ...` to `final` or `baselines` for historical, matched,
mismatched, accepted paraphrase and HANS files. Add a distinct `--output` for each
additional run. Reuse final LoRA adapters for robustness; omit `--retrain` afterwards.
For baselines use `baselines --system majority|overlap|lstm --records <files>`;
Reuse the logged scores/predictions for their original folds; do not rerun old
experiments. New robustness inputs need inference from saved weights. LSTM accepts
`--checkpoint <model-prefix>`; recover existing weights first. Only if recovery is
impossible, use explicit `--retrain` (selected LSTM, 20 fixed epochs) for the needed
seeds. The old grids and cross-validation launchers are gone.

`evaluate --predictions <prediction.json> ... --output <report-dir>` exports tables,
plots and error-review rows. `compare --left <predictions> --right <predictions>`
exports paired bootstrap intervals; add `--paraphrase` for accepted-pair consistency.
Per-command options: `python run_part3.py <command> --help`. No-argument invocation
still runs the original 30-row pilot. Generated files stay under `results/part3/`;
existing run folders are protected against overwriting.

## Interpretation and remaining work

- **Prior use:** the local `nlp1-student-tutorial1-2026/part1/MNLI_Project1.ipynb`
  already contains matched/mismatched scores. These and the historical fold are
  reused evaluation, not untouched test sets. Keep them out of Project 3 tuning.
  Report full-set and unseen-training-premise slices; OOD uses the same MNLI labels.
- HANS is a separate binary stress test: A→entailment, B/C→non-entailment,
  invalid→invalid. Do not mix its scores with three-class MNLI. Credit McCoy,
  Pavlick and Linzen (2019); data source, commit and content hash are recorded.
- Compare systems on identical row IDs; use paired premise intervals for example
  uncertainty and separate seed spread for training/sampling variation. Repeating
  deterministic zero-shot decoding does not create independent evidence.
- Resource reports separate loading, training and inference. Compare hardware,
  precision, batching and prompt lengths; DIPPER XXL needs suitable resources.
  Cluster environment/account/time limits still need checking before submission.
- Next: small offline checks, masking inspection, prompt pilot, then GPU runs;
  recover/reproduce missing P2 weights, manually review paraphrases and errors,
  inspect results and write the required discussion. No new analysis notebook.
- Q5 rationale to develop after inspecting failures: withhold invalid or conflicting
  outputs and route uncertain cases to human review. This is feasible without new
  task training data and avoids presenting an unsupported label as reliable;
  agreement can still be confidently wrong. No empirical mitigation experiment.
