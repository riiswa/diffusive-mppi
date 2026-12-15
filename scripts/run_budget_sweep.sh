#!/usr/bin/env bash
# Budget sweep on point-mass: K rollouts per planning step, three independent seed sets (MPPI_KEYSEED = 0, 1, 2).
# Results: results_budget/PointMass/K<K>[_s<seed>]/ ; plot with scripts/plot_budget.py
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY="${PY:-python}"
for S in 0 1 2; do
  for K in 32 64 128 256 500 1024 2048 4096 8192; do
    MPPI_K=$K MPPI_KEYSEED=$S $PY mjp_budget.py --env PointMass --method all
  done
done
