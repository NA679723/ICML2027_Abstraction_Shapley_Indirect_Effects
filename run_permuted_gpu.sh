#!/usr/bin/env bash
# Do the results depend on the initial partition into contiguous blocks?
#
# Reruns Algorithm 1 on the agreement task with low-level mediators that are
# random subsets of the 768 residual-stream coordinates (--basis permuted), next
# to a contiguous-block rerun with identical settings (the paper's references,
# N = 64, J = 3, lambda = 10).  Only the low-level mediators change.  After each
# layer, compare_abstractions.py writes output/additional/permuted_similarity.md.
#
# On a CUDA GPU (e.g. H200), pass larger batches with EXTRA:
#   EXTRA="--device cuda --batch-size 2048" SIZES=32 SEEDS="0 1 2" LAYERS="5 10 0" bash run_permuted_gpu.sh
#   EXTRA="--device cuda --batch-size 2048" SIZES=64 SEEDS="" LAYERS="5 0 10" bash run_permuted_gpu.sh
#     (SEEDS="" runs only contiguous blocks; 64 vs 32 blocks tests whether finer blocks give the same abstraction)
#
#   bash run_permuted.sh                        # |I| = 16, layers 5, 0, 10 (about 3 h in total)
#   LAYERS=5 bash run_permuted.sh               # one layer first, to time it
#   SEEDS="1 2" LAYERS=5 bash run_permuted.sh   # more random partitions (finished runs are skipped)
#   SIZES=32 LAYERS=5 bash run_permuted.sh      # the paper's main setting; much slower
#   PYTHON=~/miniforge3/envs/<env>/bin/python bash run_permuted.sh   # pick the interpreter
#
# For |I| = 32 the contiguous rerun is skipped: the paper's Table 3 partitions
# (in heldout_I32.json) are the reference.
set -euo pipefail
cd "$(dirname "$0")"

SIZES="${SIZES:-16}"
LAYERS="${LAYERS:-5 0 10}"
SEEDS="${SEEDS-0}"   # SEEDS="" runs only the contiguous blocks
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
EXTRA="${EXTRA:-}"   # extra options for additional_experiments.py, e.g. "--device cuda --batch-size 2048"
KEEP_AWAKE=""
if command -v caffeinate >/dev/null 2>&1; then KEEP_AWAKE="caffeinate -i"; fi

run() {
  $KEEP_AWAKE "$PY" additional_experiments.py compare --task agreement --references paper \
    --n-groups 3 --methods ours --null-samples 200 $EXTRA "$@"
}
done_already() {  # $1 layer, $2 |I|, $3 basis, $4 tag: skip runs whose result file exists
  local f="output/additional/agreement_compare_L$1_I$2_J3_$3_pair-probability_seed0_$4.json"
  if [ -f "$f" ]; then echo "=== skip (exists): $f"; return 0; fi
  return 1
}

for I in $SIZES; do
  for L in $LAYERS; do
    if [ "$I" != "32" ] || [ -z "$SEEDS" ]; then
      done_already "$L" "$I" contiguous permcheck || {
      echo "=== contiguous blocks: layer $L, |I| = $I"
      run --layer "$L" --n-mediators "$I" --basis contiguous --tag permcheck; }
    fi
    for S in $SEEDS; do
      done_already "$L" "$I" permuted "permcheck_bs$S" && continue
      echo "=== random coordinate subsets (seed $S): layer $L, |I| = $I"
      run --layer "$L" --n-mediators "$I" --basis permuted --basis-seed "$S" --tag "permcheck_bs$S"
    done
    "$PY" compare_abstractions.py > /dev/null && echo "Updated output/additional/permuted_similarity.md"
  done
done
"$PY" compare_abstractions.py
