#!/bin/bash
#SBATCH --job-name=p3-eval
#SBATCH --time=02:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=9
#SBATCH --gpus=1
#SBATCH --output=slurm-eval-%j.out
# Remaining Project 3 evaluations (no new tuning; frozen selection.json).
cd "$HOME/NLP1-Natural_Language_Inference-Project"
source .venv/bin/activate
D=results/part3/data
M=$D/final/validation_matched.json; MM=$D/final/validation_mismatched.json; H=$D/development/historical.json
date
echo "== HANS subset (30 subcases x 100)"
[ -f $D/hans/hans.json ] || python run_part3.py hans
for method in zero-shot few-shot; do
  echo "== $method: matched, mismatched, historical fold 0, HANS"
  python run_part3.py final --method $method --records $M $MM $H $D/hans/hans.json
done
echo "== LoRA (3 final adapters): historical fold 0, HANS"
python run_part3.py final --method lora --records $H $D/hans/hans.json
echo "== P1 overlap baseline on new inputs"
python run_part3.py baselines --system overlap --records $M $MM $H $D/hans/hans.json
echo "== P2 LSTM baseline (reproduced, selected P2 config, seed 0)"
python run_part3.py baselines --system lstm --retrain --records $M $MM $H $D/hans/hans.json
date
echo "Completed p3-eval"
