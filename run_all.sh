#!/usr/bin/env bash
# Reproduce the experiments of the paper.
#
#   bash run_all.sh                                   # every step below, in order
#   STEPS="tests synthetic" bash run_all.sh           # selected steps only
#   PYTHON=/path/to/python DEVICE=cuda bash run_all.sh
#
# Steps (paper item -> output):
#   tests         unit tests; tiny random GPT-2, no download
#   synthetic     Section 6.1, Appendix D, Tables 22-23      -> synthetic/results/
#   agreement     Tables 1 and 3; Figures 3-5 use "history"  -> output/agreement/
#   agreement_ie  Tables 4-6 (low-level Shapley IEs)         -> output/agreement/
#   gender        Table 8                                    -> output/gender/
#   gender_ie     Tables 9-11                                -> output/gender/
#   seed          Tables 7 and 12 (second seed, SEED2)       -> output/agreement/, output/gender/
#   validation    Table 2, Tables 16-18                      -> output/additional/
#   attributes    Table 19 (four input attributes)           -> output/additional/
#   permuted      Table 20 (random initial partitions, |I| = 16)
#   permuted32    Table 21 and the gender check of Appendix C.6 (|I| = 32, batched search; GPU)
#
# Every run writes one JSON file; a run whose file already exists is skipped,
# so the script can be stopped and restarted.  Defaults follow the paper:
# GPT-2 small, J = 3, N = 64, B = 8 (agreement) or 16 (gender), delta = 1,
# lambda = 10, seed 0.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python}"
DEVICE="${DEVICE:-auto}"                # auto, cuda, mps or cpu
LAYERS="${LAYERS:-0 5 10}"
SIZES="${SIZES:-4 8 12 16 24 32}"       # |I| for Tables 3-12
SEED2="${SEED2:-1}"                     # seed of the second run (Tables 7 and 12)
JOBS="${JOBS:-4}"                       # parallel processes for the synthetic study
FAST_ARGS="${FAST_ARGS:---device cuda --batch-size 4096}"   # batched search (permuted32)
STEPS="${STEPS:-tests synthetic agreement agreement_ie gender gender_ie seed validation attributes permuted permuted32}"

OUT=output
ADD="$OUT/additional"
KEEP_AWAKE=""
if command -v caffeinate >/dev/null 2>&1; then KEEP_AWAKE="caffeinate -i"; fi

has_step() { [[ " $STEPS " == *" $1 "* ]]; }

# run_to FILE command...   runs the command with --output FILE unless FILE exists
run_to() {
  local file="$1"; shift
  if [ -f "$file" ]; then echo "=== skip (exists): $file"; return; fi
  mkdir -p "$(dirname "$file")"
  echo "=== $*"
  $KEEP_AWAKE "$PY" "$@" --output "$file"
}

# run_add FILE command...  for additional_experiments.py / fast_search.py, which name their own files
run_add() {
  local file="$1"; shift
  if [ -f "$file" ]; then echo "=== skip (exists): $file"; return; fi
  echo "=== $*"
  $KEEP_AWAKE "$PY" "$@"
}

if ! "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 9))' 2>/dev/null; then
  echo "Needs Python 3.9 or newer; found: $("$PY" --version 2>&1)." >&2
  exit 1
fi
if ! "$PY" -c 'import numpy' 2>/dev/null; then
  echo "numpy is not installed for $PY (pip install numpy torch transformers)." >&2
  exit 1
fi
if [[ "$STEPS" != "synthetic" ]] && ! "$PY" -c 'import torch, transformers' 2>/dev/null; then
  echo "torch and transformers are not installed for $PY (pip install torch transformers)." >&2
  echo "Only the synthetic study runs without them: STEPS=synthetic bash run_all.sh" >&2
  exit 1
fi

# --------------------------------------------------------------------------
if has_step tests; then
  "$PY" -m unittest -v test_additional_experiments test_fast_search
  (cd synthetic && PAPER_CODE_DIR=.. "$PY" -m unittest -v test_synthetic_ground_truth)
fi

# Section 6.1 / Appendix D: planted abstraction, 20 draws per setting.
if has_step synthetic; then
  (cd synthetic \
    && "$PY" synthetic_ground_truth.py run --sweep all --seeds 20 --jobs "$JOBS" --out results/synthetic.jsonl \
    && "$PY" synthetic_ground_truth.py summarize results/synthetic.jsonl --latex results/synthetic_tables.tex)
fi

# Third-person singular -s: Algorithm 1 (Tables 1 and 3) and low-level IEs (Tables 4-6).
if has_step agreement; then
  for L in $LAYERS; do for I in $SIZES; do
    run_to "$OUT/agreement/abstraction_L${L}_I${I}_seed0.json" thirdperson_abstraction.py \
      --layer "$L" --n-mediators "$I" --n-groups 3 --seed 0 --device "$DEVICE"
  done; done
fi
if has_step agreement_ie; then
  for L in $LAYERS; do for I in $SIZES; do
    run_to "$OUT/agreement/low_level_L${L}_I${I}_seed0.json" third_person_without_abstraction.py \
      --layer "$L" --n-mediators "$I" --seed 0 --device "$DEVICE"
  done; done
fi

# Gender bias: Algorithm 1 (Table 8) and low-level IEs (Tables 9-11).
if has_step gender; then
  for L in $LAYERS; do for I in $SIZES; do
    run_to "$OUT/gender/abstraction_L${L}_I${I}_seed0.json" genderbias_abstraction.py \
      --layer "$L" --n-mediators "$I" --n-groups 3 --seed 0 --device "$DEVICE"
  done; done
fi
if has_step gender_ie; then
  for L in $LAYERS; do for I in $SIZES; do
    run_to "$OUT/gender/low_level_L${L}_I${I}_seed0.json" gender_bias_without_abstraction.py \
      --layer "$L" --n-mediators "$I" --seed 0 --device "$DEVICE"
  done; done
fi

# Second random seed (Tables 7 and 12).
if has_step seed; then
  for L in $LAYERS; do for I in $SIZES; do
    run_to "$OUT/agreement/abstraction_L${L}_I${I}_seed${SEED2}.json" thirdperson_abstraction.py \
      --layer "$L" --n-mediators "$I" --n-groups 3 --seed "$SEED2" --device "$DEVICE"
    run_to "$OUT/gender/abstraction_L${L}_I${I}_seed${SEED2}.json" genderbias_abstraction.py \
      --layer "$L" --n-mediators "$I" --n-groups 3 --seed "$SEED2" --device "$DEVICE"
  done; done
fi

# Validation of the |I| = 32 abstractions (Table 2, Appendices C.2-C.4):
# unseen templates, interchange-intervention scores with a 200-partition null,
# and the k-means baselines.
if has_step validation; then
  run_to "$ADD/cluster_I32_null_check.json" cluster_low_level_ies.py --layers 0 5 10 --sizes 32 \
    --exact --check-table3 --null-samples 200 --contexts paper --device "$DEVICE"
  run_to "$ADD/heldout_I32.json" cluster_low_level_ies.py --layers 0 5 10 --sizes 32 \
    --exact --check-table3 --null-samples 200 --contexts heldout --device "$DEVICE"
  run_add "$ADD/agreement_compare_L0_I32_J3_contiguous_pair-probability_seed0.json" \
    additional_experiments.py compare --task agreement --layer 0 --n-mediators 32 --n-groups 3 \
    --references paper --methods kmeans-conventional --null-samples 200 --device "$DEVICE"
fi

# Appendix C.5: four input attributes (Table 19).
if has_step attributes; then
  run_add "$ADD/gender_occupation+adjective+hobby+clothing_compare_L5_I16_J4_contiguous_pair-probability_seed0_ours.json" \
    additional_experiments.py compare --cues occupation,adjective,hobby,clothing --layer 5 \
    --n-mediators 16 --n-groups 4 --methods ours --null-samples 200 --tag ours --device "$DEVICE"
fi

# Appendix C.6: random initial partitions.  |I| = 16 (Table 20).
if has_step permuted; then
  SIZES=16 SEEDS="0 1 2" LAYERS="$LAYERS" PYTHON="$PY" bash run_permuted.sh
fi

# |I| = 32 (Table 21) with the batched search, which reproduces the partitions
# of Table 1 exactly; the |I| = 32 reference is heldout_I32.json (validation step).
# Then the gender-bias task at layer 5.
if has_step permuted32; then
  for L in $LAYERS; do for S in 0 1 2; do
    run_add "$ADD/agreement_compare_L${L}_I32_J3_permuted_pair-probability_seed0_permcheck_bs${S}.json" \
      fast_search.py compare --task agreement --layer "$L" --n-mediators 32 --n-groups 3 \
      --references paper --methods ours --null-samples 200 --basis permuted --basis-seed "$S" \
      --tag "permcheck_bs${S}" $FAST_ARGS
  done; done
  "$PY" compare_abstractions.py
  for S in 0 1 2; do
    run_add "$ADD/gender_compare_L5_I32_J3_permuted_pair-probability_seed0_permcheck_bs${S}.json" \
      fast_search.py compare --task gender --layer 5 --n-mediators 32 --n-groups 3 \
      --references paper --methods ours --null-samples 200 --basis permuted --basis-seed "$S" \
      --tag "permcheck_bs${S}" $FAST_ARGS
  done
fi

echo "Done: $STEPS"
