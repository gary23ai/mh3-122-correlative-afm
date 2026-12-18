#!/usr/bin/env bash
set -euo pipefail
DATA="$(cd "${1:?Pass the extracted data directory}" && pwd)"
cd "$(dirname "$0")"
if [ -e results ]; then echo "Use a fresh copy to avoid mixing outputs." >&2; exit 2; fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
mkdir -p results/figures
export MH122_DATA="$DATA"
python -B src/selfreg.py --procs 2
python -B src/selfreg.py --gate split --procs 2
python -B src/context122.py results
python -B check.py results
