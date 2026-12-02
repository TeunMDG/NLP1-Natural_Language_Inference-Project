#!/bin/bash
#SBATCH --job-name=p3-para
#SBATCH --time=03:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=9
#SBATCH --gpus=1
#SBATCH --output=slurm-para-%j.out
# DIPPER paraphrase candidates (hypothesis only), 50 per class = 150, for manual review.
cd "$HOME/NLP1-Natural_Language_Inference-Project"
source .venv/bin/activate
date
python run_part3.py paraphrase --per_class 50
date
echo "Completed p3-para"
