#!/usr/bin/env bash
# Additional experiments, in priority order.
#
#   STAGES="1" bash run_experiments.sh          # core comparison at layer 5: run this first
#   bash run_experiments.sh                     # stages 1-3
#   QUICK=1 bash run_experiments.sh             # smoke test (I=8, few samples)
#   EXTRA_ARGS="--n-mediators 16" STAGES="2 3" bash run_experiments.sh   # cheaper heavy stages
#   TASKS="agreement" PYTHON=../.venv/bin/python bash run_experiments.sh
#
# Stage 1: ours vs. baselines + random-partition null + held-out templates, layer 5.
# Stage 2: the same at layers 0 and 10, and the attribute-shuffled control at layer 5.
# Stage 3: sensitivity (random coordinate subsets, random rotation, logit outcome)
#          and cheap fine-grained baselines with I=96.
# The greedy search at I=32 is the expensive part (roughly I^4). After stage 1,
# check "search_compute.seconds" in the JSON before launching stages 2-3.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python}
TASKS=${TASKS:-"agreement gender"}
STAGES=${STAGES:-"1 2 3"}
SHUFFLES=${SHUFFLES:-3}
EXTRA=()
if [[ -n "${EXTRA_ARGS:-}" ]]; then read -r -a EXTRA <<< "$EXTRA_ARGS"; fi
NULL=(--null-samples 200)
FINE_I=96
if [[ "${QUICK:-0}" == "1" ]]; then
  EXTRA=(--n-mediators 8 --permutations 16)
  NULL=(--null-samples 50)
  SHUFFLES=2
  FINE_I=16
fi

run() { echo "+ $PY additional_experiments.py $*"; "$PY" additional_experiments.py "$@"; }
has_stage() { [[ " $STAGES " == *" $1 "* ]]; }

for task in $TASKS; do
  if has_stage 1; then
    run compare --task "$task" --layer 5 "${NULL[@]}" ${EXTRA[@]+"${EXTRA[@]}"}
  fi

  if has_stage 2; then
    for layer in 0 10; do
      run compare --task "$task" --layer "$layer" "${NULL[@]}" ${EXTRA[@]+"${EXTRA[@]}"}
    done
    run shuffle-control --task "$task" --layer 5 --shuffles "$SHUFFLES" ${EXTRA[@]+"${EXTRA[@]}"}
  fi

  if has_stage 3; then
    for layer in 5 10; do
      for basis in permuted rotation; do
        run compare --task "$task" --layer "$layer" --basis "$basis" --methods ours --no-heldout \
          "${NULL[@]}" ${EXTRA[@]+"${EXTRA[@]}"}
      done
    done
    run compare --task "$task" --layer 10 --outcome-mode logit-difference --methods ours --no-heldout \
      "${NULL[@]}" ${EXTRA[@]+"${EXTRA[@]}"}
    for layer in 0 5 10; do
      run compare --task "$task" --layer "$layer" --n-mediators "$FINE_I" \
        --methods kmeans-conventional,kmeans-shapley "${NULL[@]}"
    done
  fi
done

"$PY" summarize_experiments.py
