# Levy-PIGNO

**Structure-Preserving Graph Neural Operators for Dynamic State Estimation and Rare-Event Stability Assessment Under Heavy-Tailed Disturbances**

Authors: **Huy Hoang Le**, **Guang Lin**, and **Kim-Anh Nguyen**

`levy_pigno_dse` (`v0.16.0`) provides an installable Python library and full reproducibility suite for label-free probabilistic dynamic state estimation (DSE), heavy-tailed Lévy disturbance identification, algebraic converter de-injection calibration, and rare-event stability-boundary forecasting under sparse synchrophasor (PMU) monitoring at physical 60 Hz synchronous frequency ($\omega_{\mathrm{b}} = 2\pi \cdot 60$~rad/s).

## Core Library Architecture (`src/levy_pigno_dse/`)

- [`power_grid_levy_sde.py`](src/levy_pigno_dse/power_grid_levy_sde.py): Coupled differential–algebraic equation (DAE) power-grid simulator and operators for **Kundur 11-bus (4-machine)**, **IEEE 39-bus (10-machine)**, **IEEE 68-bus (16-machine)**, **WECC 179-bus (29-machine)**, and **NPCC 140-bus (48-machine)** grids with $\alpha$-stable inverter-based resource (IBR) bursts; kinetic-capped boundary Laplace initialization; COI-invariant transient energy; and two-stage algebraic converter de-injection calibration (`calibrate_kirchhoff_grid_label_free`).
- [`graph_transport_operator.py`](src/levy_pigno_dse/graph_transport_operator.py): Permutation-equivariant, invertible graph transport operator (`LevyPIGNO`) featuring bipartite DAE graph-attention encoding, spectral Chebyshev Kirchhoff layers with positive eigenvalues, $\mathbb{Z}_2$-odd antithetic coupling, and exact center-of-inertia (COI) manifold trajectory Jacobians.
- [`variational_levy_loss.py`](src/levy_pigno_dse/variational_levy_loss.py): Normalized variational path ELBO (`LabelFreeVariationalSwingLoss`), Chambers–Mallows–Stuck dispersion-consistent Student-$t$ log-prior (`TailMatchedStableLogPrior`), and two-scale characteristic cross-ratio Lévy–Khintchine loss (`BatchMarginalLevyKhintchineLoss`) without hidden-state labels.
- [`tilted_rare_event_is.py`](src/levy_pigno_dse/tilted_rare_event_is.py): Defensive controlling-unstable-equilibrium-point (CUEP) big-jump mixture importance sampler (`CUEPBigJumpMixtureIS`) with bounded likelihood weights $w_{\mathrm{BJP}} \le (1-\eta)^{-1}$, antipodal Latin-hypercube background stratification, closed-form coherent rank-$\{1, 2\}$ union control variates, and cross-fitted estimation of crossing probabilities and conditional time-to-boundary distributions.

## Installation

Python $\ge 3.10$ is required. Install the package in editable mode from the repository root:

```bash
pip install -e .
```

To include the test suite dependencies (`pytest`):

```bash
pip install -e ".[dev]"
```

## Quick Start

```python
import levy_pigno_dse as lp

# 1. Build benchmark transmission grid and generate sparse noisy PMU windows
grid = lp.build_kundur_4machine_grid()
sim = lp.simulate_sparse_pmu_windows(
    grid,
    num_windows=4,
    window_steps_K=12,
    forecast_steps_Kf=8,
    observed_buses=(0, 2),
    seed=42,
)

# 2. Initialize Levy-PIGNO and infer posterior state trajectories (zero hidden-state labels)
model = lp.LevyPIGNO(
    grid=grid,
    window_steps_K=12,
    forecast_steps_Kf=8,
    encoder_hidden_dim=36,
    coupling_hidden_dim=32,
)
out = model(sim["y_pmu"], sim["obs_mask"], grid, num_samples_S=16)

# Estimated COI rotor angles & speed deviations: out["delta_est"], out["omega_est"]
# Blindly identified Levy parameters: out["alpha_hat"], out["gamma_hat"]

# 3. Run rare-event directional stability-boundary crossing & time-to-boundary estimation
sampler = lp.CUEPBigJumpMixtureIS(coherent_double_union_cv=True)
risk = sampler.estimate_rare_event(
    model,
    grid,
    out["x_last_nodes"][0:1],
    out["h_nodes"][0:1],
    num_is_samples=128,
    seed=42,
)
print(
    f"P_instab={float(risk['p_instab_est']):.5f}, "
    f"E[tau_bdry]={float(risk['expected_time_to_boundary']):.4f}s, "
    f"ESS={float(risk['ess']):.2f}"
)
```

For cross-grid operating-point mismatch transfer, calibrate the unknown grid equilibrium directly from terminal PMUs without hidden-state labels:

```python
calibrated_grid = lp.calibrate_kirchhoff_grid_label_free(
    sim["y_pmu"], sim["obs_mask"], mismatched_grid, deinject_ibr=True, laplacian_weight=0.022
)
```

## Verification & Reproducibility

1. **Mathematical Invariant Tests (48 checks covering COI manifold conservation, analytical Jacobian determinant, permutation equivariance, spectral invertibility, cross-ratio invariances, post-outage COI re-balancing, and IS weight/control-variate identities):**

   ```bash
   pytest -q
   ```

2. **Quick Kundur Sanity Check & Bayes Calibration:**

   ```bash
   python experiments/run_kundur_sanity.py
   ```

3. **Full Benchmark Reproduction (Kundur 11-bus, IEEE 39-bus mismatch transfer, IEEE 68-bus rare-event IS scaling, and baselines; writes `results/kundur_ieee39_ablation.json`):**

   ```bash
   python experiments/run_kundur_ieee39_benchmark.py
   ```

4. **Controlled Component Ablations & Physical LoS Validation (boundary Laplace self-calibration, kinetic cap, IBR de-injection, uncertainty slope, control-variate progression, and 300-run physical loss-of-synchronism validation; writes `results/paper_ablations.json`):**

   ```bash
   python experiments/run_paper_ablations.py
   ```

5. **Large Real-Grid Scaling (WECC 179-bus cross-grid DSE transfer and WECC 179-bus / NPCC 140-bus rare-event IS scaling; writes `results/wecc179_npcc140_benchmark.json`):**

   ```bash
   python experiments/run_wecc179_npcc140_benchmark.py
   ```

6. **Multi-Seed, Multi-Placement, Multi-Contingency & Sensitivity Suite (writes `results/reviewer_robustness_suite.json`):**

   ```bash
   python experiments/run_reviewer_robustness_suite.py
   ```

## Repository Structure

```text
.
├── configs/
│   ├── default.yaml                          # Kundur 11-bus default configuration
│   └── ieee39_sparse_pmu.yaml                # IEEE 39-bus transfer configuration
├── experiments/
│   ├── run_kundur_sanity.py                  # Minimal training & Bayes calibration sanity run
│   ├── run_kundur_ieee39_benchmark.py        # Kundur, IEEE 39-bus, IEEE 68-bus benchmarks
│   ├── run_paper_ablations.py                # Controlled ablations & physical LoS validation
│   ├── run_wecc179_npcc140_benchmark.py      # WECC 179-bus & NPCC 140-bus scaling benchmarks
│   └── run_reviewer_robustness_suite.py      # Multi-seed, placement, N-1 & sensitivity suite
├── src/levy_pigno_dse/
│   ├── __init__.py
│   ├── power_grid_levy_sde.py                # DAE grid models, Laplace anchor, IBR de-injection
│   ├── graph_transport_operator.py           # Levy-PIGNO invertible equivariant GNO
│   ├── variational_levy_loss.py              # Variational path ELBO & cross-ratio loss
│   └── tilted_rare_event_is.py               # CUEP BJP-IS & coherent rank-{1,2} union CV
├── tests/
│   └── test_pigno_invariants.py              # 48 automated mathematical invariant tests
├── LICENSE
├── pyproject.toml
└── README.md
```

## License

This project is released under the MIT License — see [LICENSE](LICENSE) for details.

## Citation

If you find this library or reproducibility code useful in your research, please cite:

```bibtex
@article{le2026levypigno,
  author  = {Le, Huy Hoang and Lin, Guang and Nguyen, Kim-Anh},
  title   = {Structure-Preserving Graph Neural Operators for Dynamic State Estimation and Rare-Event Stability Assessment Under Heavy-Tailed Disturbances},
  year    = {2026},
  note    = {Software and reproducibility code available at https://github.com/HuyHoangLe0201/Levy-PIGNO}
}
```
