#!/usr/bin/env bash
#SBATCH --job-name=icu-diff
#SBATCH --partition=T4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=180G
#SBATCH --time=06:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=3 NUMBA_NUM_THREADS=2
python_bin="${PYTHON_BIN:-python}"
IFS=',' read -r -a devices <<< "${ICUDIFF_GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
settings=("$@" experiment.runtime.device=cuda)
export CUDA_VISIBLE_DEVICES="${devices[0]}"
"$python_bin" scripts/01_build_data.py "${settings[@]}"
jobs="$(mktemp)"
trap 'rm -f "$jobs"' EXIT
"$python_bin" -m icudiff.cli tasks "${settings[@]}" > "$jobs"
pids=()
slot=0
wait_group() {
    local code=0
    for pid in "${pids[@]}"; do wait "$pid" || code=1; done
    pids=()
    return "$code"
}
while read -r fraction method seed; do
    CUDA_VISIBLE_DEVICES="${devices[slot]}" "$python_bin" scripts/02_train_generators.py "${settings[@]}" \
        --task "$fraction" "$method" "$seed" &
    pids+=("$!")
    slot=$((slot + 1))
    if (( slot == ${#devices[@]} )); then
        wait_group
        slot=0
    fi
done < "$jobs"
wait_group
for script in scripts/0[3-5]_*.py; do
    "$python_bin" "$script" "${settings[@]}"
done
