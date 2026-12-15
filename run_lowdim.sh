#!/usr/bin/env bash
cd "$(dirname "$0")"
for s in exp_benchmark exp_psi_star exp_psi_curve exp_traj_viz; do
  echo "[start] $s $(date +%T)"; python3 $s.py > log_$s.txt 2>&1 && echo "[done] $s $(date +%T)" || echo "[FAILED] $s $(date +%T)"
done
