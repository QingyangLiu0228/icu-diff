#!/usr/bin/env bash
#SBATCH --job-name=icu-diff-fit
#SBATCH --partition=T4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
export CUDA_VISIBLE_DEVICES="${GPU_ID:-${CUDA_VISIBLE_DEVICES:-0}}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=3
python_bin="${PYTHON_BIN:-python}"
settings=("$@" experiment.runtime.device=cuda)
for argument in "$@"; do
    if [[ "$argument" == "--task" ]]; then
        exec "$python_bin" scripts/02_train_generators.py "${settings[@]}"
    fi
done
jobs="$("$python_bin" -m icudiff.cli tasks "${settings[@]}")"
while read -r fraction method seed; do
    if [[ "$method" == "icudiff" ]]; then
        "$python_bin" scripts/02_train_generators.py "${settings[@]}" --task "$fraction" "$method" "$seed"
    fi
done <<< "$jobs"
