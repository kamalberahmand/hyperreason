#!/usr/bin/env bash
# Reproduce the ablation grid of Table IV for one dataset and one seed.
set -euo pipefail
DS=${1:-ccv}
SEED=${2:-0}
COMMON="--dataset $DS --seed $SEED --data-root data"

run () { echo "=== $1"; python train.py $COMMON --tag "${DS}_${SEED}_$1" ${@:2}; }

run full
run uniform          --weighting uniform
run global           --weighting global
run attention        --weighting attention
run closed_form      --weighting closed_form
run weighted_probe   --no-probe
run no_gates         --no-gates
run no_coherence     --no-coherence
run no_recurrence    --no-recurrence
run T1               --steps 1
run no_radius        --no-radius
run fixed_curvature  --fixed-curvature
run euclidean        --euclidean
run teacher_unw      --teacher unweighted
run teacher_loo      --teacher loo
