#!/bin/bash
# Source: nlp1-student/part3/fine-tuning.sh
# Course license: licenses/NLP1-COURSE-LICENSE (Apache-2.0).
# Our changes: project-relative paths, MNLI LoRA grid, forwarded arguments.
#SBATCH --time=02:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

set -euo pipefail
date '+[%H:%M:%S-%d/%m/%y]'
PROJECT_HOME="${PROJECT_HOME:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "${PROJECT_HOME}"

echo "Activating environment"
#Add the path to the virtual environment you have created
VENV_PATH="${VENV_PATH:-${PROJECT_HOME}/.venv}"
source "${VENV_PATH}/bin/activate"

echo "Starting fine-tuning"
python run_part3.py lora-grid --device cuda "$@"

date '+[%H:%M:%S-%d/%m/%y]'
