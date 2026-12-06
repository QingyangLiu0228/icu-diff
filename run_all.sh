#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-3}"
for script in scripts/0[1-5]_*.py; do
    "${PYTHON_BIN:-python}" "$script" "$@"
done
