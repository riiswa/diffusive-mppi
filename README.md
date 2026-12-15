# Diffusive MPPI

Minimal research code for running Model Predictive Path Integral (MPPI) variants, including vanilla MPPI, low-frequency MPPI, and diffusive/adaptive state-noise MPPI, on toy control tasks, MuJoCo Playground tasks, and GCRL MuJoCo environments.

## Setup

Create and activate a Python environment, then install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For GPU runs, install the JAX build that matches your CUDA version before or after installing these requirements. See the JAX installation instructions for the correct wheel.

## Usage

Run the lightweight benchmark suite:

```bash
python exp_benchmark.py
```

Run a MuJoCo Playground or GCRL environment:

```bash
python mjp_mppi.py --env PointMass --method all
python mjp_mppi.py --env ant --method lf_dni
```

Run the batch experiment script:

```bash
bash run_experiments.sh --devices 0
```

Outputs are written to `figures/`, `results/`, and `logs/` depending on the script.

## Main files

- `planning.py` — core MPPI planning utilities for the toy experiments.
- `envs.py` — toy control environments and benchmark suites.
- `exp_benchmark.py` — sparse/dense benchmark runner and plots.
- `mjp_mppi.py` — MuJoCo Playground and GCRL experiment runner.
- `run_experiments.sh` — multi-environment batch runner.
- `gcrl/` — custom goal-conditioned robotics/locomotion environments and assets.

## Scripts added for the paper

- `run_lowdim.sh` — low-dimensional experiments (benchmark, ψ* sensitivity, ψ(σ) curve, trajectories); `exp_full_state.py` — noise on all state coordinates. Noise enters the state passed to the dynamics (`step_fn(s + d, u)`, Eq. 3).
- `mjp_budget.py`, `scripts/run_budget_sweep.sh`, `scripts/plot_budget.py` — planning-budget sweep on point-mass (`MPPI_K`, `MPPI_KEYSEED`).
- `make_table.py` — main results table with paired tests (exact McNemar for success rate, Wilcoxon signed-rank for cost; Holm correction).
- `scripts/compute_state_gpu_pre.py`, `scripts/plot_state_2x2_log.py` — Mountain Car success-probability maps (Figure 2).
- `scripts/mc_grid.py`, `scripts/plot_mc_grid.py` — action noise vs state noise on Mountain Car (supplementary figure).
- `scripts/plot_nu_highdim.py` — ν(t) reconstructed from the logged ψ of the high-dimensional runs.
- `scripts/plot_schematic.py` — schematic of Figure 1 (an illustration, not experimental data).
