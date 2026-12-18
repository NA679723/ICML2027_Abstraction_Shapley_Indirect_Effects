#!/usr/bin/env bash
# Do the results depend on the initial partition into contiguous blocks?
#
# Reruns Algorithm 1 on the agreement task with low-level mediators that are
# random subsets of the 768 residual-stream coordinates (--basis permuted), next
# to a contiguous-block rerun with identical settings (the paper's references,
# N = 64, J = 3, lambda = 10).  Only the low-level mediators change.  After each
# layer, compare_abstractions.py writes output/additional/permuted_similarity.md.
#
#   bash run_permuted.sh                        # |I| = 16, layers 5, 0, 10 (about 3 h in total)
#   LAYERS=5 bash run_permuted.sh               # one layer first, to time it
#   SEEDS="0 1 2" LAYERS=5 bash run_permuted.sh # several random partitions
#   SIZES=32 LAYERS=5 bash run_permuted.sh      # the paper's main setting; much slower
#   PYTHON=~/miniforge3/envs/<env>/bin/python bash run_permuted.sh   # pick the interpreter
#
# For |I| = 32 the contiguous rerun is skipped: the paper's Table 3 partitions
# (in heldout_I32.json) are the reference.
set -euo pipefail
cd "$(dirname "$0")"

SIZES="${SIZES:-16}"
LAYERS="${LAYERS:-5 0 10}"
SEEDS="${SEEDS:-0}"
PY="${PYTHON:-python}"
if ! "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 9))' 2>/dev/null; then
  echo "Needs Python 3.9 or newer; found: $("$PY" --version 2>&1)." >&2
  echo "Activate a newer environment (conda activate ...) or run with PYTHON=/path/to/python." >&2
  exit 1
fi
if ! "$PY" -c 'import torch, transformers' 2>/dev/null; then
  echo "torch and transformers are not installed for $PY (pip install torch transformers)." >&2
  exit 1
fi
KEEP_AWAKE=""
if command -v caffeinate >/dev/null 2>&1; then KEEP_AWAKE="caffeinate -i"; fi

run() {
  $KEEP_AWAKE "$PY" additional_experiments.py compare --task agreement --references paper \
    --n-groups 3 --methods ours --null-samples 200 "$@"
}

for I in $SIZES; do
  for L in $LAYERS; do
    if [ "$I" != "32" ]; then
      echo "=== contiguous blocks: layer $L, |I| = $I"
      run --layer "$L" --n-mediators "$I" --basis contiguous --tag permcheck
    fi
    for S in $SEEDS; do
      echo "=== random coordinate subsets (seed $S): layer $L, |I| = $I"
      run --layer "$L" --n-mediators "$I" --basis permuted --basis-seed "$S" --tag "permcheck_bs$S"
    done
    "$PY" compare_abstractions.py > /dev/null && echo "Updated output/additional/permuted_similarity.md"
  done
done
"$PY" compare_abstractions.py
