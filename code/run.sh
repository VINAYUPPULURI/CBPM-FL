#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p results/final_review data/final results/figures
if ! python -c "import sys; sys.exit(not __debug__)"; then
  echo "Verification requires Python assertions enabled." >&2
  exit 1
fi
python code/test_updates.py
python code/panels.py
case "${1:-verify}" in
  rerun)
    python code/tune.py
    python code/run.py "${JOBS:-4}"
    python code/table_comparison.py --run
    python code/extend.py "${JOBS:-4}"
    ;;
  verify) ;;
  *) echo "Use bash code/run.sh verify or bash code/run.sh rerun"; exit 2;;
esac
python code/analyze.py
python code/check.py | tee results/validation_checks.txt
python code/evidence.py | tee -a results/validation_checks.txt
python code/table_comparison.py | tee -a results/validation_checks.txt
python code/report.py
