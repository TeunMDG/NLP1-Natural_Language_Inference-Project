#!/bin/bash
# Source: nlp1-student/part3/generate-0-shot.sh
# Course license: licenses/NLP1-COURSE-LICENSE (Apache-2.0).
# Our changes: project-relative paths, staged MNLI command, forwarded arguments.
#SBATCH --time=00:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

set -euo pipefail
date '+[%H:%M:%S-%d/%m/%y]'

#Change the directories to correspond to the ones you have saved the project and data
PROJECT_HOME="${PROJECT_HOME:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "${PROJECT_HOME}"

echo "Activating environment"
#Add the path to the virtual environment you have created
VENV_PATH="${VENV_PATH:-${PROJECT_HOME}/.venv}"
source "${VENV_PATH}/bin/activate"

echo "Executing python script"
#Generating the in-distribution predictions
python run_part3.py prompt-grid --device cuda "$@"

date '+[%H:%M:%S-%d/%m/%y]'
