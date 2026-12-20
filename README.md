# Levy-PIGNO

**Structure-Preserving Graph Neural Operators for Dynamic State Estimation and Rare-Event Stability Assessment Under Heavy-Tailed Disturbances**

Authors: **Huy Hoang Le**, **Guang Lin**, and **Kim-Anh Nguyen**

`levy_pigno_dse` (`v1.0.0`) is the official Python implementation and reproducibility suite accompanying the paper above. It provides label-free probabilistic dynamic state estimation (DSE), heavy-tailed Lévy disturbance estimation, algebraic equilibrium recalibration, leave-one-PMU-out conformal spread calibration, and bounded-weight rare-event stability-boundary screening for transmission grids operating at physical 60 Hz synchronous frequency ($\omega_{\mathrm{b}} = 2\pi \cdot 60$ rad/s, $\Delta t = 0.02$ s).

---

## 1. Background and Motivation

As inverter-based resources (IBRs) displace synchronous generation and grid inertia declines, transmission networks experience faster electromechanical transients and distinctly non-Gaussian power fluctuations. Wide-area monitoring relies on phasor measurement units (PMUs) to reconstruct internal generator rotor angles and speed deviations during transients, distinguish impulsive grid disturbances from sensor anomalies, and flag high-risk contingencies for detailed time-domain verification.

In practice, PMU deployments cover only a small fraction of buses while operating measurements suffer from packet dropouts, bad-data spikes, and converter-induced bursts. Classical DSE filters—including robust Kalman updates, maximum correntropy filters, moving horizon estimators, and particle filters—either lack visibility into unmetered machines or suffer from equilibrium drift, particle collapse, and interval miscalibration under dispatch mismatch and heavy-tailed forcing. Meanwhile, unconstrained generative surrogates can violate electromechanical conservation laws, and direct Monte Carlo rollout becomes prohibitively expensive for estimating infrequent stability-boundary crossings.

## 2. Core Challenges

Heavy-tailed trajectory inference from sparse PMUs presents three coupled difficulties:

1. **Constrained manifolds and discrete kinematics.** Center-of-inertia (COI) coordinates constrain rotor angles to the weighted hyperplane $\mathcal{H}_{\mathrm{COI}} = \{\tilde{\boldsymbol{\delta}} \in \mathbb{R}^{N_g} \mid \mathbf{w}_m^\top \tilde{\boldsymbol{\delta}} = 0\}$, rendering ambient trajectory densities singular. Standard neural flows lack exact reduced-space Jacobians and can drift off the discrete angle–speed kinematic manifold.
2. **Confounded disturbance identification and operating-point mismatch.** Finite-window reconstruction errors obscure heavy-tailed $\alpha$-stable jump statistics, making the jump stability index $\alpha_i \in (1, 2)$ difficult to isolate without hidden-state labels. Under cross-grid transfer or shifted dispatch, unknown equilibria and unmodeled parameter perturbations further degrade both point tracking and interval coverage.
3. **High-dimensional rare-event crossing estimation.** Short-horizon stability screening requires evaluating infrequent crossings of directional boundaries informed by the potential energy boundary surface (PEBS) over forecast dimension $D_{\mathrm{fut}} = N_g K_f$. Under tight rollout budgets, naive Monte Carlo misses tail excursions and standard Gaussian-tilted importance samplers suffer severe weight degeneracy.

## 3. Methodology

`Levy-PIGNO` addresses these three challenges through four integrated components built directly into the library:

1. **COI-Constrained Invertible Graph Neural Operator.** A bipartite DAE graph-attention encoder combines Cauchy gating, admittance parity checks, and kinetic-capped Laplace initialization to condition an equivariant normalizing flow over Chebyshev spectral Kirchhoff layers with strictly positive eigenvalues and $\mathbb{Z}_2$-odd estimation parity. A Störmer–Verlet-type rollout in reduced COI coordinates preserves discrete electromechanical kinematics by construction ($\Delta \mathbf{A}_k = \mathbf{0}$) and admits an exact analytical path log-determinant in $\mathcal{O}(K)$ steps via
   $$\log |\det \mathbf{J}_{\delta,0}| = \mathbf{1}_{N_g}^\top \mathbf{s}_0 + \log\!\left(\mathbf{w}_m^\top e^{-\mathbf{s}_0}\right).$$
2. **Two-Scale Characteristic Cross-Ratio and Variational Objective.** Training minimizes a label-free normalized variational path objective using Student-$t$ observation residuals and dispersion-consistent heavy-tailed innovation priors. To isolate the jump stability index $\alpha_i$ under independent Gaussian estimation noise, a quadratic annihilator $\mathcal{A}_c[\psi_i](u) = c^2\psi_i(u) - \psi_i(cu)$ cancels the Gaussian quadratic term and forms a strictly monotone population cross-ratio $\mathcal{R}_{2,1.5}^{\mathrm{U}}(\alpha_i) = (2^2 - 2^{\alpha_i})/(1.5^2 - 1.5^{\alpha_i})$.
3. **Algebraic Equilibrium and Conformal Spread Calibration.** For cross-grid deployment under dispatch mismatch, a regularized Gauss–Newton algebraic update recalibrates generator equilibria directly from terminal PMU windows using analytical PMU Jacobians (with optional algebraic non-generator current de-injection). A label-free, conformal-inspired leave-one-PMU-out step then dilates marginal predictive intervals around their posterior median while keeping uncalibrated trajectories for stability forecasting.
4. **Bounded-Weight Directional Importance Sampling (`CUEP BJP-IS`).** Stride-four directional energy and kinematic probes locate critical impulse thresholds aligned with the PEBS barrier to construct a defensive two-block big-jump mixture proposal with guaranteed weight bound $w_{\mathrm{BJP}} \le (1 - \eta)^{-1}$ and antipodal Latin-hypercube nominal stratification. A cross-fitted coherent rank-$\{1, 2\}$ union control variate evaluates its exact nominal expectation $\mu_{\tau_1,\tau_2}$ in closed form in $\mathcal{O}(N_g K_f)$ operations, estimating both crossing probabilities and conditional first-passage-time distributions.

## 4. Benchmark Scope and Highlights

All experiments train solely on unlabeled sparse PMU windows and evaluate transfer across five transmission-grid models:

- **Synthetic benchmarks:** Kundur 11-bus (4 machines, 2 PMUs, including unseen line-outage transfer), IEEE 39-bus (10 machines, 6 PMUs, $\pm 12\%$ inertia/damping mismatch and shifted dispatch), and IEEE 68-bus (16 machines, 7 PMUs).
- **Large real-grid equivalents:** WECC 179-bus (29 machines, 263 lines, 16 PMUs, $\pm 11\%$ mismatch) and NPCC 140-bus (48 machines, 233 lines, 19 PMUs).

Key validated findings:

- **Transferable label-free DSE:** A source operator trained on Kundur transfers zero-shot and with 12-step label-free adaptation to IEEE 39-bus and WECC 179-bus, outperforming recalibrated Huber-MHE, MCC-EnKF, Lévy particle filtering, and Flow Matching across sparse monitoring regimes while achieving lower CRPS and closer-to-nominal coverage after spread calibration.
- **Rare-event sampling efficiency:** At fixed budget $N_{\mathrm{IS}} = 128$ across 20 trials against $100\text{k}$–$200\text{k}$ Monte Carlo references, `CUEP BJP-IS` achieves the lowest relative RMSE on all six benchmarks—reaching up to a $10.2\times$ reduction over naive Monte Carlo on the low-probability stress test—with strictly bounded importance weights ($\max w \le 3.18 < 3.20$).
- **Physical screening validation:** Independent dynamic DAE simulations confirm that short-horizon directional screening identifies physical loss of synchronism at roughly $2.6\times$ higher prevalence among flagged contingencies than unflagged contingencies on both Kundur and IEEE 39-bus, supporting contingency prioritization prior to detailed time-domain verification.

## 5. Library Architecture (`src/levy_pigno_dse/`)

- [`power_grid_levy_sde.py`](src/levy_pigno_dse/power_grid_levy_sde.py): Coupled DAE power-grid simulator and operators for Kundur 11-bus, IEEE 39-bus, IEEE 68-bus, WECC 179-bus, and NPCC 140-bus grids with $\alpha$-stable IBR bursts; kinetic-capped boundary Laplace anchor; COI-invariant transient energy and PEBS barriers; and regularized algebraic equilibrium calibration (`calibrate_kirchhoff_grid_label_free`).
- [`graph_transport_operator.py`](src/levy_pigno_dse/graph_transport_operator.py): Permutation-equivariant, invertible graph transport operator (`LevyPIGNO`) featuring bipartite DAE graph-attention encoding, positive-definite Chebyshev Kirchhoff spectral layers, $\mathbb{Z}_2$-odd antithetic coupling, and exact COI-manifold trajectory Jacobians.
- [`variational_levy_loss.py`](src/levy_pigno_dse/variational_levy_loss.py): Normalized variational path ELBO (`LabelFreeVariationalSwingLoss`), dispersion-consistent Student-$t$ innovation prior (`TailMatchedStableLogPrior`), and two-scale characteristic cross-ratio loss (`BatchMarginalLevyKhintchineLoss`).
- [`spread_calibration.py`](src/levy_pigno_dse/spread_calibration.py): Label-free leave-one-PMU-out conformal spread calibration (`masked_pmu_spread_factor`) and COI-preserving posterior sample dilation (`dilate_posterior_samples`).
- [`tilted_rare_event_is.py`](src/levy_pigno_dse/tilted_rare_event_is.py): Defensive directional big-jump mixture importance sampler (`CUEPBigJumpMixtureIS`) with bounded likelihood weights, antipodal Latin-hypercube background stratification, closed-form coherent rank-$\{1, 2\}$ union control variates, and cross-fitted first-passage-time estimation.

## 6. Installation and Quick Start

Python $\ge 3.10$ is required. Install the package in editable mode from the repository root:

```bash
pip install -e .
```

To include test dependencies (`pytest`):

```bash
pip install -e ".[dev]"
```

Minimal end-to-end example covering sparse PMU simulation, label-free state estimation, equilibrium recalibration, conformal spread calibration, and rare-event stability-boundary crossing:

```python
import levy_pigno_dse as lp

# 1. Build benchmark transmission grid and generate sparse noisy PMU windows
grid = lp.build_kundur_4machine_grid()
obs_buses = (0, 2)
sim = lp.simulate_sparse_pmu_windows(
    grid,
    num_windows=4,
    window_steps_K=12,
    forecast_steps_Kf=8,
    observed_buses=obs_buses,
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

# Estimated COI rotor angles & speeds: out["delta_est"], out["omega_est"]
# Estimated Levy parameters: out["alpha_hat"], out["gamma_hat"]

# 3. Optional cross-grid equilibrium recalibration & marginal spread calibration
calibrated_grid = lp.calibrate_kirchhoff_grid_label_free(
    sim["y_pmu"], sim["obs_mask"], grid, deinject_ibr=True, laplacian_weight=0.022
)
c_cal = lp.masked_pmu_spread_factor(
    model, sim["y_pmu"], sim["obs_mask"], calibrated_grid, pmu_buses=obs_buses, num_samples_S=32
)

# 4. Run bounded-weight rare-event directional stability-boundary crossing estimation
sampler = lp.CUEPBigJumpMixtureIS(coherent_double_union_cv=True)
risk = sampler.estimate_rare_event(
    model,
    calibrated_grid,
    out["x_last_nodes"][0:1],
    out["h_nodes"][0:1],
    num_is_samples=128,
    seed=42,
)
print(
    f"P_cross={float(risk['p_instab_est']):.5f}, "
    f"E[tau_bdry]={float(risk['expected_time_to_boundary']):.4f}s, "
    f"ESS={float(risk['ess']):.2f}, "
    f"c_cal={c_cal:.3f}"
)
```

## 7. Verification and Reproducibility

1. **Automated mathematical invariant tests** (49 checks covering COI manifold conservation, analytical Jacobian determinant, permutation equivariance, spectral invertibility, cross-ratio invariances, post-outage COI re-balancing, and IS weight/control-variate identities):

   ```bash
   pytest -q
   ```

2. **Quick Kundur sanity training and calibration check:**

   ```bash
   python experiments/run_kundur_sanity.py
   ```

3. **Kundur 11-bus, IEEE 39-bus transfer, and IEEE 68-bus rare-event benchmarks** (writes `results/kundur_ieee39_ablation.json`):

   ```bash
   python experiments/run_kundur_ieee39_benchmark.py
   ```

4. **Controlled component ablations and physical loss-of-synchronism validation** (writes `results/paper_ablations.json`):

   ```bash
   python experiments/run_paper_ablations.py
   ```

5. **Large real-grid scaling on WECC 179-bus and NPCC 140-bus** (writes `results/wecc179_npcc140_benchmark.json`):

   ```bash
   python experiments/run_wecc179_npcc140_benchmark.py
   ```

6. **Multi-seed, multi-placement, contingency, and sensitivity robustness suite** (writes `results/reviewer_robustness_suite.json`):

   ```bash
   python experiments/run_reviewer_robustness_suite.py
   ```

| Paper Artifact | Primary Script | Output File |
| :--- | :--- | :--- |
| Table III (Kundur 11-bus DSE), Fig. 4 | `experiments/run_kundur_ieee39_benchmark.py` | `results/kundur_ieee39_ablation.json` |
| Table IV Panel A (IEEE 39-bus), Figs. 5(a,c), 6, 7 | `experiments/run_kundur_ieee39_benchmark.py` | `results/kundur_ieee39_ablation.json` |
| Table IV Panel B (WECC 179-bus), Fig. 5(b) | `experiments/run_wecc179_npcc140_benchmark.py` | `results/wecc179_npcc140_benchmark.json` |
| Table V (Rare-event IS), Fig. 9 | `experiments/run_kundur_ieee39_benchmark.py`, `experiments/run_wecc179_npcc140_benchmark.py` | `results/kundur_ieee39_ablation.json`, `results/wecc179_npcc140_benchmark.json` |
| Table VI (Ablations & physical LoS validation) | `experiments/run_paper_ablations.py` | `results/paper_ablations.json` |
| Fig. 8 (Lévy ID), multi-seed & placement checks | `experiments/run_reviewer_robustness_suite.py` | `results/reviewer_robustness_suite.json` |

## 8. Repository Structure

```text
.
├── .github/workflows/
│   └── ci.yml                                # Automated pytest & smoke-test workflow
├── configs/
│   ├── default.yaml                          # Kundur 11-bus default configuration
│   └── ieee39_sparse_pmu.yaml                # IEEE 39-bus transfer configuration
├── experiments/
│   ├── run_kundur_sanity.py                  # Minimal training & calibration sanity check
│   ├── run_kundur_ieee39_benchmark.py        # Kundur, IEEE 39-bus, IEEE 68-bus benchmarks
│   ├── run_paper_ablations.py                # Controlled ablations & physical LoS validation
│   ├── run_wecc179_npcc140_benchmark.py      # WECC 179-bus & NPCC 140-bus scaling benchmarks
│   └── run_reviewer_robustness_suite.py      # Multi-seed, placement, N-1 & sensitivity suite
├── src/levy_pigno_dse/
│   ├── __init__.py                           # Public package exports (v1.0.0)
│   ├── power_grid_levy_sde.py                # DAE grid models, Laplace anchor, equilibrium calibration
│   ├── graph_transport_operator.py           # Levy-PIGNO invertible equivariant GNO
│   ├── variational_levy_loss.py              # Variational path ELBO & cross-ratio loss
│   ├── spread_calibration.py                 # Leave-one-PMU-out conformal spread calibration
│   └── tilted_rare_event_is.py               # CUEP BJP-IS & coherent rank-{1,2} union CV
├── tests/
│   └── test_pigno_invariants.py              # 49 automated mathematical invariant tests
├── CITATION.cff
├── LICENSE
├── pyproject.toml
└── README.md
```

## 9. License

This project is released under the MIT License; see [LICENSE](LICENSE) for details.

## 10. Citation

If you find this library or reproducibility code useful in your research, please cite:

```bibtex
@article{le2026levypigno,
  author  = {Le, Huy Hoang and Lin, Guang and Nguyen, Kim-Anh},
  title   = {Structure-Preserving Graph Neural Operators for Dynamic State Estimation and Rare-Event Stability Assessment Under Heavy-Tailed Disturbances},
  year    = {2026},
  note    = {Software and reproducibility code available at https://github.com/HuyHoangLe0201/Levy-PIGNO}
}
```
