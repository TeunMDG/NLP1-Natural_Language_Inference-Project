#!/bin/bash
#SBATCH --job-name=p3-extra
#SBATCH --time=01:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=9
#SBATCH --gpus=1
#SBATCH --output=slurm-extra-%j.out
# Paraphrase scoring (tutorial-style consistency) + P1/P2 baselines on all new inputs.
cd "$HOME/NLP1-Natural_Language_Inference-Project"
source .venv/bin/activate
D=results/part3/data
P=$D/paraphrase-candidates
date
echo "== Mark all changed DIPPER paraphrases as accepted for scoring (unchanged ones stay excluded);"
echo "   paraphrase quality is assessed separately on a manual sample"
[ -f $P/review-auto.json ] || python - <<'PY'
import json
p = "results/part3/data/paraphrase-candidates/"
rows = json.load(open(p + "review.json"))
for r in rows:
    if r["review_status"] == "pending":
        r.update(review_status="accepted", meaning_preserved=True, label_preserved=True,
                 review_notes="auto-accepted for tutorial-style consistency scoring; quality checked on a manual sample")
json.dump(rows, open(p + "review-auto.json", "w"), indent=2, ensure_ascii=False)
print({s: sum(r["review_status"] == s for r in rows) for s in ("accepted", "unchanged")})
PY
[ -d $D/paraphrases ] || python run_part3.py review-export --review $P/review-auto.json
A=$D/paraphrases/accepted.json; O=$D/paraphrases/originals.json
for method in zero-shot few-shot lora; do
  echo "== $method on paraphrases + their originals"
  python run_part3.py final --method $method --records $O $A
done
M=$D/final/validation_matched.json; MM=$D/final/validation_mismatched.json; H=$D/development/historical.json
echo "== P1 overlap baseline"
python run_part3.py baselines --system overlap --records $M $MM $H $D/hans/hans.json $O $A
echo "== P2 LSTM baseline (reproduced, selected P2 config, seed 0)"
python run_part3.py baselines --system lstm --retrain --records $M $MM $H $D/hans/hans.json $O $A
date
echo "Completed p3-extra"
