"""Reviewer Robustness Suite: Multi-Seed, Multi-PMU Placement, Target-Trained, MCC-EnKS, Multi-N-1, and Sensitivity."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

_ROOT_DIR = Path(__file__).resolve().parents[1]
_SRC_DIR = _ROOT_DIR / "src"
_EXP_DIR = _ROOT_DIR / "experiments"
for _p in (str(_SRC_DIR), str(_EXP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch

from levy_pigno_dse import (
    LabelFreeVariationalSwingLoss,
    LevyPIGNO,
    PowerGridParameters,
    build_ieee39_10machine_grid,
    build_kundur_4machine_grid,
    calibrate_kirchhoff_grid_label_free,
    compute_terminal_pmu_observables,
    drop_transmission_line,
    electrical_power,
    simulate_sparse_pmu_windows,
    to_coi_coordinates,
)
from run_kundur_ieee39_benchmark import (
    _evaluate_ens,
    _measure_single_window_ms,
    adapt_pigno_mismatch,
    evaluate_pigno,
    run_mcc_enkf_dae,
    train_pigno,
)


def _mean_sd(vals: Sequence[float], digits: int = 4) -> Dict[str, float]:
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": round(m, digits), "sd": round(sd, digits)}


def _build_model(grid: PowerGridParameters, mixture_pi: float = 0.85) -> LevyPIGNO:
    return LevyPIGNO(
        grid=grid,
        window_steps_K=12,
        forecast_steps_Kf=8,
        encoder_hidden_dim=36,
        gat_heads=4,
        gat_layers=3,
        coupling_layers=4,
        coupling_hidden_dim=32,
        coupling_scale_bound=1.6,
        mixture_nu=1.5,
        mixture_pi=mixture_pi,
        dt_pmu=0.02,
        use_anchor=True,
        parity_tail_isometry=True,
        tail_isometry_radius=3.0,
        est_odd_translation_only=True,
        init_odd_translation_only=True,
        laplace_active_p_weight=0.50,
        laplace_reactive_q_weight=0.15,
        laplace_cov_p_weight=0.045,
        init_sigma_scale=1.00,
        laplace_pass2_sigma_y=0.0135,
        laplace_mismatch_infl_weight=1.0,
        laplace_residual_noise_floor=0.0135,
        laplace_spectral_pass2=True,
        laplace_pass2_cal_sigma_0=0.35,
        laplace_pass2_cal_fisher_ref=4.0,
        laplace_zs_harmonic_weight=2.50,
        laplace_equipartition_prior=True,
        laplace_homotopy_thresh=0.35,
        laplace_self_cal_shift_deadzone=0.22,
        laplace_self_cal_shift_scale=0.035,
        laplace_self_cal_dirichlet_weight=0.025,
        laplace_self_cal_reg_weight=0.005,
        laplace_self_cal_iters=8,
        laplace_bdry_inertia_cap=13.5,
        init_excess_slope=22.0,
    )


def _build_ieee39_mismatched(grid39: PowerGridParameters) -> PowerGridParameters:
    m_pert = grid39.M * torch.tensor(
        [1.11, 0.89, 1.09, 0.90, 1.12, 0.88, 1.07, 0.91, 1.10, 0.92],
        device=grid39.M.device,
        dtype=grid39.M.dtype,
    )
    d_pert = grid39.D * torch.tensor(
        [0.90, 1.12, 0.89, 1.10, 0.88, 1.11, 0.91, 1.09, 0.92, 1.08],
        device=grid39.D.device,
        dtype=grid39.D.dtype,
    )
    d_eq_bias = torch.tensor(
        [0.34, 0.30, 0.26, -0.28, -0.32, -0.26, -0.24, 0.18, 0.22, 0.16],
        device=grid39.M.device,
        dtype=grid39.M.dtype,
    )
    deq_mis = to_coi_coordinates(grid39.delta_eq + d_eq_bias, m_pert)
    pm_mis = electrical_power(deq_mis, grid39.E, grid39.G, grid39.B)
    return PowerGridParameters(
        M=m_pert,
        D=d_pert,
        P_m=pm_mis,
        E=grid39.E,
        G=grid39.G,
        B=grid39.B,
        omega_0=grid39.omega_0,
        delta_eq=deq_mis,
        x_d_prime=grid39.x_d_prime,
        gen_buses=grid39.gen_buses,
        ibr_buses=grid39.ibr_buses,
        G_bus=grid39.G_bus,
        B_bus=grid39.B_bus,
        G_line=grid39.G_line,
        B_line=grid39.B_line,
        y_shunt_re=grid39.y_shunt_re,
        y_shunt_im=grid39.y_shunt_im,
        Z_aug_re=grid39.Z_aug_re,
        Z_aug_im=grid39.Z_aug_im,
        pebs_barriers=grid39.pebs_barriers,
        pebs_crit_angles=grid39.pebs_crit_angles,
    )


def run_mcc_enks_dae(
    y_pmu: torch.Tensor,
    obs_mask: torch.Tensor,
    grid: PowerGridParameters,
    dt: float = 0.02,
    n_ens: int = 256,
    meas_std: float = 0.015,
    mcc_sigma: float = 0.08,
    channel_scales: Optional[Sequence[float]] = None,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Forward MCC-EnKF followed by backward ensemble RTS smoothing (MCC-EnKS) on sparse PMUs."""
    gen = torch.Generator(device=y_pmu.device).manual_seed(seed)
    bsz, t_len, _, _ = y_pmu.shape
    n_g = grid.num_generators
    delta_eq = grid.delta_eq if grid.delta_eq is not None else torch.zeros(n_g, device=y_pmu.device, dtype=y_pmu.dtype)

    xf_hist = torch.zeros(bsz, n_ens, t_len, 2 * n_g, device=y_pmu.device, dtype=y_pmu.dtype)
    xa_hist = torch.zeros(bsz, n_ens, t_len, 2 * n_g, device=y_pmu.device, dtype=y_pmu.dtype)

    d_curr = to_coi_coordinates(
        delta_eq.view(1, 1, n_g) + 0.12 * torch.randn((bsz, n_ens, n_g), generator=gen, device=y_pmu.device, dtype=y_pmu.dtype),
        grid.M,
    )
    w_curr = (0.04 / math.sqrt(max(float(grid.omega_0), 1.0))) * torch.randn(
        (bsz, n_ens, n_g), generator=gen, device=y_pmu.device, dtype=y_pmu.dtype
    )

    for k in range(t_len):
        if k > 0:
            p_e = electrical_power(d_curr, grid.E, grid.G, grid.B)
            accel = (grid.P_m - p_e - grid.D * w_curr) / grid.M
            proc_noise = 0.03 * torch.randn((bsz, n_ens, n_g), generator=gen, device=y_pmu.device, dtype=y_pmu.dtype)
            w_curr = w_curr + dt * accel + proc_noise / grid.M
            d_curr = to_coi_coordinates(d_curr + grid.omega_0 * w_curr * dt, grid.M)

        xf_hist[:, :, k, :] = torch.cat([d_curr, w_curr], dim=-1)
        y_pred_k, _ = compute_terminal_pmu_observables(d_curr, grid)
        x_ens = xf_hist[:, :, k, :].clone()
        for b in range(bsz):
            obs_idx = torch.nonzero(obs_mask[b, k, :, 0] > 0.5, as_tuple=False).squeeze(-1)
            if obs_idx.numel() > 0:
                y_obs_vec = y_pmu[b, k, obs_idx, :].reshape(-1)
                y_p = y_pred_k[b, :, obs_idx, :].reshape(n_ens, -1)
                x_b = x_ens[b]
                dx = x_b - torch.mean(x_b, dim=0, keepdim=True)
                dy = y_p - torch.mean(y_p, dim=0, keepdim=True)
                innov = y_obs_vec.unsqueeze(0) - y_p
                if channel_scales is not None:
                    ch_scale = torch.tensor(
                        channel_scales, device=y_pmu.device, dtype=y_pmu.dtype
                    ).view(1, 4).expand(obs_idx.numel(), 4).reshape(-1)
                    meas_std_vec = meas_std * ch_scale
                    mcc_sigma_vec = mcc_sigma * ch_scale
                else:
                    meas_std_vec = y_obs_vec.new_full((y_obs_vec.numel(),), meas_std)
                    mcc_sigma_vec = y_obs_vec.new_full((y_obs_vec.numel(),), mcc_sigma)
                c_w = torch.clamp(torch.exp(-torch.mean(innov ** 2, dim=0) / (2.0 * (mcc_sigma_vec ** 2))), min=0.05)
                r_diag = (meas_std_vec ** 2) / c_w
                p_xy = (dx.T @ dy) / max(1, n_ens - 1)
                p_yy = (dy.T @ dy) / max(1, n_ens - 1) + torch.diag(r_diag)
                gain = torch.linalg.solve(p_yy.T, p_xy.T).T
                eps_obs = torch.sqrt(r_diag).unsqueeze(0) * torch.randn(
                    (n_ens, y_obs_vec.numel()), generator=gen, device=y_pmu.device, dtype=y_pmu.dtype
                )
                x_upd = x_b + ((y_obs_vec.unsqueeze(0) + eps_obs) - y_p) @ gain.T
                d_curr[b] = to_coi_coordinates(x_upd[:, :n_g], grid.M)
                w_curr[b] = x_upd[:, n_g:]

        xa_hist[:, :, k, :] = torch.cat([d_curr, w_curr], dim=-1)

    # Backward RTS smoothing pass
    xs_hist = xa_hist.clone()
    eye_2n = 1e-6 * torch.eye(2 * n_g, device=y_pmu.device, dtype=y_pmu.dtype)
    for k in range(t_len - 2, -1, -1):
        for b in range(bsz):
            xa_k = xa_hist[b, :, k, :]
            xf_next = xf_hist[b, :, k + 1, :]
            dxa = xa_k - torch.mean(xa_k, dim=0, keepdim=True)
            dxf = xf_next - torch.mean(xf_next, dim=0, keepdim=True)
            p_af = (dxa.T @ dxf) / max(1, n_ens - 1)
            p_ff = (dxf.T @ dxf) / max(1, n_ens - 1) + eye_2n
            g_smooth = torch.linalg.solve(p_ff.T, p_af.T).T
            xs_k = xa_k + (xs_hist[b, :, k + 1, :] - xf_next) @ g_smooth.T
            xs_hist[b, :, k, :n_g] = to_coi_coordinates(xs_k[:, :n_g], grid.M)
            xs_hist[b, :, k, n_g:] = xs_k[:, n_g:]

    return xs_hist[..., :n_g], xs_hist[..., n_g:]


def main() -> None:
    t0 = time.perf_counter()

    # Grids and datasets matching main benchmark
    grid4 = build_kundur_4machine_grid()
    obs_buses4 = (0, 2)
    hid_buses4 = (1, 3)
    sim_train4 = simulate_sparse_pmu_windows(
        grid4, num_windows=48, window_steps_K=12, forecast_steps_Kf=8,
        dt_pmu=0.02, alpha=1.40, brownian_sigma=0.025, levy_gamma=0.055,
        ibr_alpha=1.40, ibr_gamma=0.05, observed_buses=obs_buses4,
        packet_drop_prob=0.10, bad_data_prob=0.05, bad_data_scale=8.0, meas_noise_std=0.008, seed=42,
    )
    sim_test4 = simulate_sparse_pmu_windows(
        grid4, num_windows=12, window_steps_K=12, forecast_steps_Kf=8,
        dt_pmu=0.02, alpha=1.40, brownian_sigma=0.025, levy_gamma=0.055,
        ibr_alpha=1.40, ibr_gamma=0.05, observed_buses=obs_buses4,
        packet_drop_prob=0.10, bad_data_prob=0.05, bad_data_scale=8.0, meas_noise_std=0.008, seed=101,
    )

    grid39 = build_ieee39_10machine_grid()
    obs_buses39 = (29, 32, 36, 38, 3, 15)
    obs_gen39 = (0, 3, 7, 9)
    hid_gen39 = (1, 2, 4, 5, 6, 8)
    sim_train39 = simulate_sparse_pmu_windows(
        grid39, num_windows=24, window_steps_K=12, forecast_steps_Kf=8,
        dt_pmu=0.02, alpha=1.45, brownian_sigma=0.030, levy_gamma=0.055, ibr_alpha=1.45, ibr_gamma=0.05,
        observed_buses=obs_buses39, packet_drop_prob=0.12, bad_data_prob=0.05, seed=303,
    )
    sim_test39 = simulate_sparse_pmu_windows(
        grid39, num_windows=16, window_steps_K=12, forecast_steps_Kf=8,
        dt_pmu=0.02, alpha=1.45, brownian_sigma=0.030, levy_gamma=0.055, ibr_alpha=1.45, ibr_gamma=0.05,
        observed_buses=obs_buses39, packet_drop_prob=0.12, bad_data_prob=0.05, seed=404,
    )
    grid39_mis = _build_ieee39_mismatched(grid39)
    grid39_cal = calibrate_kirchhoff_grid_label_free(
        sim_train39["y_pmu"], sim_train39["obs_mask"], grid39_mis,
        reg_lambda=0.01, num_iters=10, laplacian_weight=0.022, reactive_q_weight=0.05,
        dynamic_refine=True, dynamic_blend=0.75, dt=0.02, deinject_ibr=True,
    )

    # =========================================================================
    # 1. Multi-seed DSE & Identification (M4, M8): seeds 42, 43, 44
    # =========================================================================
    print("[Suite 1/6] Multi-seed Levy-PIGNO vs Gaussian-Base (seeds 42, 43, 44)...", flush=True)
    seeds = (42, 43, 44)
    ms_levy_k4: List[Dict[str, float]] = []
    ms_gauss_k4: List[Dict[str, float]] = []
    ms_levy_i39_zs: List[Dict[str, float]] = []
    ms_levy_i39_ad: List[Dict[str, float]] = []
    trained_seed42: Optional[LevyPIGNO] = None

    for sd in seeds:
        torch.manual_seed(sd)
        m_levy = _build_model(grid4, mixture_pi=0.85)
        crit_k4 = LabelFreeVariationalSwingLoss(
            obs_nu=3.0, obs_scale=0.026, num_freqs_U=24, max_freq=180.0,
            lambda_obs=1.0, lambda_lk_batch=50.0, lambda_entropy=1.0, lambda_corr_reg=0.5,
            lambda_fut=0.4, blind_levy=True,
        )
        train_pigno(
            m_levy, crit_k4, sim_train4["y_pmu"], sim_train4["obs_mask"], grid4,
            steps=40, batch_size=10, lr=3.2e-3, num_samples_S=4, obs_scale_target=0.026,
        )
        rk_l = evaluate_pigno(m_levy, sim_test4, grid4, obs_buses4, hid_buses4, num_samples_S=256)
        ms_levy_k4.append(rk_l)
        if sd == 42:
            trained_seed42 = copy.deepcopy(m_levy)

        # IEEE-39 zero-shot & adapted from this seed
        m_i39 = copy.deepcopy(m_levy)
        r39_zs = evaluate_pigno(m_i39, sim_test39, grid39_mis, obs_gen39, hid_gen39, num_samples_S=256)
        ms_levy_i39_zs.append(r39_zs)
        crit_39 = LabelFreeVariationalSwingLoss(
            obs_nu=3.0, obs_scale=0.030, num_freqs_U=20, max_freq=180.0,
            lambda_obs=1.0, lambda_lk_batch=35.0, lambda_entropy=1.0, lambda_corr_reg=2.0,
            lambda_fut=0.0, blind_levy=True,
        )
        torch.manual_seed(sd)
        adapt_pigno_mismatch(
            m_i39, crit_39, sim_train39["y_pmu"], sim_train39["obs_mask"], grid39_cal,
            steps=12, batch_size=8, lr=4e-4, num_samples_S=6, obs_scale_target=0.030,
        )
        r39_ad = evaluate_pigno(m_i39, sim_test39, grid39_cal, obs_gen39, hid_gen39, num_samples_S=256)
        ms_levy_i39_ad.append(r39_ad)

        # Controlled Gaussian-base (strictly only pi=0.0 changed)
        torch.manual_seed(sd)
        m_gauss = _build_model(grid4, mixture_pi=0.0)
        crit_g4 = LabelFreeVariationalSwingLoss(
            obs_nu=3.0, obs_scale=0.026, num_freqs_U=24, max_freq=180.0,
            lambda_obs=1.0, lambda_lk_batch=50.0, lambda_entropy=1.0, lambda_corr_reg=0.5,
            lambda_fut=0.4, blind_levy=True,
        )
        train_pigno(
            m_gauss, crit_g4, sim_train4["y_pmu"], sim_train4["obs_mask"], grid4,
            steps=40, batch_size=10, lr=3.2e-3, num_samples_S=4, obs_scale_target=0.026, gaussian_base=False,
        )
        rk_g = evaluate_pigno(m_gauss, sim_test4, grid4, obs_buses4, hid_buses4, num_samples_S=256)
        ms_gauss_k4.append(rk_g)

    assert trained_seed42 is not None

    def _agg_metrics(rows: List[Dict[str, float]], keys: Sequence[str]) -> Dict[str, Any]:
        return {k: _mean_sd([r[k] for r in rows], 4) for k in keys}

    multi_seed_res = {
        "seeds": list(seeds),
        "kundur_levy_pigno": {
            "per_seed": {str(sd): r for sd, r in zip(seeds, ms_levy_k4)},
            "summary": _agg_metrics(
                ms_levy_k4,
                ("hidden_angle_rmse_rad", "hidden_angle_crps", "hidden_angle_ql99", "hidden_angle_cov90", "hidden_angle_mpiw90_rad", "alpha_hat_mean", "gamma_hat_mean"),
            ),
        },
        "kundur_gaussian_base": {
            "per_seed": {str(sd): r for sd, r in zip(seeds, ms_gauss_k4)},
            "summary": _agg_metrics(
                ms_gauss_k4,
                ("hidden_angle_rmse_rad", "hidden_angle_crps", "hidden_angle_ql99", "hidden_angle_cov90", "hidden_angle_mpiw90_rad"),
            ),
        },
        "ieee39_levy_zero_shot": {
            "per_seed": {str(sd): r for sd, r in zip(seeds, ms_levy_i39_zs)},
            "summary": _agg_metrics(
                ms_levy_i39_zs,
                ("hidden_angle_rmse_rad", "hidden_angle_crps", "hidden_angle_cov90", "hidden_angle_mpiw90_rad", "alpha_hat_mean", "gamma_hat_mean"),
            ),
        },
        "ieee39_levy_adapted": {
            "per_seed": {str(sd): r for sd, r in zip(seeds, ms_levy_i39_ad)},
            "summary": _agg_metrics(
                ms_levy_i39_ad,
                ("hidden_angle_rmse_rad", "hidden_angle_crps", "hidden_angle_cov90", "hidden_angle_mpiw90_rad", "alpha_hat_mean", "gamma_hat_mean"),
            ),
        },
    }

    # =========================================================================
    # 2. Repeated Random PMU Placements on IEEE-39 (3 configurations, 6 PMUs each)
    # =========================================================================
    print("[Suite 2/6] Repeated IEEE-39 PMU placements (3 placements)...", flush=True)
    # gen_buses = [29..38], ibr_buses = [3, 7, 15, 20, 25]
    placements = [
        {"name": "nominal", "obs_buses": (29, 32, 36, 38, 3, 15), "obs_gen": (0, 3, 7, 9), "hid_gen": (1, 2, 4, 5, 6, 8)},
        {"name": "placement_b", "obs_buses": (30, 33, 35, 37, 7, 20), "obs_gen": (1, 4, 6, 8), "hid_gen": (0, 2, 3, 5, 7, 9)},
        {"name": "placement_c", "obs_buses": (29, 31, 34, 38, 3, 25), "obs_gen": (0, 2, 5, 9), "hid_gen": (1, 3, 4, 6, 7, 8)},
    ]
    pmu_zs_rows: List[Dict[str, float]] = []
    pmu_ad_rows: List[Dict[str, float]] = []
    pmu_mcc_rows: List[Dict[str, float]] = []
    pmu_per_cfg: Dict[str, Any] = {}

    for idx_p, cfg in enumerate(placements):
        ob = cfg["obs_buses"]
        og = cfg["obs_gen"]
        hg = cfg["hid_gen"]
        st_tr = simulate_sparse_pmu_windows(
            grid39, num_windows=24, window_steps_K=12, forecast_steps_Kf=8,
            dt_pmu=0.02, alpha=1.45, brownian_sigma=0.030, levy_gamma=0.055, ibr_alpha=1.45, ibr_gamma=0.05,
            observed_buses=ob, packet_drop_prob=0.12, bad_data_prob=0.05, seed=303 + 10 * idx_p,
        )
        st_te = simulate_sparse_pmu_windows(
            grid39, num_windows=16, window_steps_K=12, forecast_steps_Kf=8,
            dt_pmu=0.02, alpha=1.45, brownian_sigma=0.030, levy_gamma=0.055, ibr_alpha=1.45, ibr_gamma=0.05,
            observed_buses=ob, packet_drop_prob=0.12, bad_data_prob=0.05, seed=404 + 10 * idx_p,
        )
        g_cal_p = calibrate_kirchhoff_grid_label_free(
            st_tr["y_pmu"], st_tr["obs_mask"], grid39_mis,
            reg_lambda=0.01, num_iters=10, laplacian_weight=0.022, reactive_q_weight=0.05,
            dynamic_refine=True, dynamic_blend=0.75, dt=0.02, deinject_ibr=True,
        )
        m_p = copy.deepcopy(trained_seed42)
        r_zs = evaluate_pigno(m_p, st_te, grid39_mis, og, hg, num_samples_S=256)
        crit_p = LabelFreeVariationalSwingLoss(
            obs_nu=3.0, obs_scale=0.030, num_freqs_U=20, max_freq=180.0,
            lambda_obs=1.0, lambda_lk_batch=35.0, lambda_entropy=1.0, lambda_corr_reg=2.0,
            lambda_fut=0.0, blind_levy=True,
        )
        torch.manual_seed(42)
        adapt_pigno_mismatch(
            m_p, crit_p, st_tr["y_pmu"], st_tr["obs_mask"], g_cal_p,
            steps=12, batch_size=8, lr=4e-4, num_samples_S=6, obs_scale_target=0.030,
        )
        r_ad = evaluate_pigno(m_p, st_te, g_cal_p, og, hg, num_samples_S=256)
        d_mc, w_mc = run_mcc_enkf_dae(st_te["y_pmu"], st_te["obs_mask"], g_cal_p, dt=0.02, n_ens=256)
        lat_mc = _measure_single_window_ms(
            lambda: run_mcc_enkf_dae(st_te["y_pmu"][:1], st_te["obs_mask"][:1], g_cal_p, dt=0.02, n_ens=256)
        )
        r_mc = _evaluate_ens(d_mc, w_mc, st_te["x_est_true"][..., 0], st_te["x_est_true"][..., 1], og, hg, lat_mc, coi_M=g_cal_p.M)
        pmu_zs_rows.append(r_zs)
        pmu_ad_rows.append(r_ad)
        pmu_mcc_rows.append(r_mc)
        pmu_per_cfg[cfg["name"]] = {"obs_buses": list(ob), "zero_shot": r_zs, "adapted": r_ad, "mcc_enkf_calibrated": r_mc}

    pmu_placement_res = {
        "per_placement": pmu_per_cfg,
        "summary": {
            "zero_shot": _agg_metrics(pmu_zs_rows, ("hidden_angle_rmse_rad", "hidden_angle_crps", "hidden_angle_cov90")),
            "adapted": _agg_metrics(pmu_ad_rows, ("hidden_angle_rmse_rad", "hidden_angle_crps", "hidden_angle_cov90")),
            "mcc_enkf_calibrated": _agg_metrics(pmu_mcc_rows, ("hidden_angle_rmse_rad", "hidden_angle_crps", "hidden_angle_cov90")),
        },
    }

    # =========================================================================
    # 3. Target-Trained PIGNO on IEEE-39 (Label-free direct target training)
    # =========================================================================
    print("[Suite 3/6] Target-trained Levy-PIGNO directly on IEEE-39...", flush=True)
    torch.manual_seed(42)
    m_target39 = _build_model(grid39_cal, mixture_pi=0.85)
    crit_target39 = LabelFreeVariationalSwingLoss(
        obs_nu=3.0, obs_scale=0.030, num_freqs_U=20, max_freq=180.0,
        lambda_obs=1.0, lambda_lk_batch=35.0, lambda_entropy=1.0, lambda_corr_reg=2.0,
        lambda_fut=0.0, blind_levy=True,
    )
    train_pigno(
        m_target39, crit_target39, sim_train39["y_pmu"], sim_train39["obs_mask"], grid39_cal,
        steps=40, batch_size=8, lr=3.2e-3, num_samples_S=4, obs_scale_target=0.030,
    )
    res_target39 = evaluate_pigno(m_target39, sim_test39, grid39_cal, obs_gen39, hid_gen39, num_samples_S=256)

    # =========================================================================
    # 4. Ensemble RTS Smoother (MCC-EnKS) on Kundur & IEEE-39
    # =========================================================================
    print("[Suite 4/6] Ensemble RTS Smoother (MCC-EnKS) on Kundur & IEEE-39...", flush=True)
    d_ks4, w_ks4 = run_mcc_enks_dae(sim_test4["y_pmu"], sim_test4["obs_mask"], grid4, dt=0.02, n_ens=256)
    lat_ks4 = _measure_single_window_ms(
        lambda: run_mcc_enks_dae(sim_test4["y_pmu"][:1], sim_test4["obs_mask"][:1], grid4, dt=0.02, n_ens=256)
    )
    res_enks_k4 = _evaluate_ens(d_ks4, w_ks4, sim_test4["x_est_true"][..., 0], sim_test4["x_est_true"][..., 1], obs_buses4, hid_buses4, lat_ks4, coi_M=grid4.M)

    d_ks39_m, w_ks39_m = run_mcc_enks_dae(sim_test39["y_pmu"], sim_test39["obs_mask"], grid39_mis, dt=0.02, n_ens=256)
    lat_ks39 = _measure_single_window_ms(
        lambda: run_mcc_enks_dae(sim_test39["y_pmu"][:1], sim_test39["obs_mask"][:1], grid39_mis, dt=0.02, n_ens=256)
    )
    res_enks_39_mis = _evaluate_ens(d_ks39_m, w_ks39_m, sim_test39["x_est_true"][..., 0], sim_test39["x_est_true"][..., 1], obs_gen39, hid_gen39, lat_ks39, coi_M=grid39_mis.M)

    d_ks39_c, w_ks39_c = run_mcc_enks_dae(sim_test39["y_pmu"], sim_test39["obs_mask"], grid39_cal, dt=0.02, n_ens=256)
    res_enks_39_cal = _evaluate_ens(d_ks39_c, w_ks39_c, sim_test39["x_est_true"][..., 0], sim_test39["x_est_true"][..., 1], obs_gen39, hid_gen39, lat_ks39, coi_M=grid39_cal.M)

    # =========================================================================
    # 5. Multi-Contingency N-1 Line Outages on Kundur
    # =========================================================================
    print("[Suite 5/6] Multi-contingency N-1 suite on Kundur...", flush=True)
    outage_lines = [(5, 6), (6, 7), (7, 8)]
    n1_per_line: Dict[str, Any] = {}
    n1_rows: List[Dict[str, float]] = []
    for idx_l, (u_bus, v_bus) in enumerate(outage_lines):
        g_out = drop_transmission_line(grid4, u_bus, v_bus, fraction=0.5)
        sim_out = simulate_sparse_pmu_windows(
            g_out, num_windows=6, window_steps_K=12, forecast_steps_Kf=8,
            alpha=1.40, brownian_sigma=0.025, levy_gamma=0.055, ibr_alpha=1.40, ibr_gamma=0.05,
            observed_buses=obs_buses4, packet_drop_prob=0.10, bad_data_prob=0.05, seed=202 + idx_l,
        )
        r_out = evaluate_pigno(trained_seed42, sim_out, g_out, obs_buses4, hid_buses4, num_samples_S=256)
        key = f"line_{u_bus}_{v_bus}"
        n1_per_line[key] = r_out
        n1_rows.append(r_out)
    multi_n1_res = {
        "per_outage": n1_per_line,
        "summary": _agg_metrics(n1_rows, ("hidden_angle_rmse_rad", "hidden_angle_crps", "hidden_angle_cov90", "hidden_angle_mpiw90_rad")),
    }

    # =========================================================================
    # 6. Hyperparameter Sensitivity Sweep on IEEE-39 (M_cap, slope, lambda_K)
    # =========================================================================
    print("[Suite 6/6] Hyperparameter sensitivity sweep on IEEE-39...", flush=True)
    mcap_sweep: Dict[str, Any] = {}
    for mcap in (10.0, 13.5, 20.0):
        m_sw = copy.deepcopy(trained_seed42)
        m_sw.encoder.laplace_bdry_inertia_cap = mcap
        r_zs_mc = evaluate_pigno(m_sw, sim_test39, grid39_mis, obs_gen39, hid_gen39, num_samples_S=256)
        mcap_sweep[str(mcap)] = {
            "hidden_angle_rmse_rad": r_zs_mc["hidden_angle_rmse_rad"],
            "hidden_speed_rmse": r_zs_mc["hidden_speed_rmse"],
            "hidden_angle_crps": r_zs_mc["hidden_angle_crps"],
        }

    slope_sweep: Dict[str, Any] = {}
    # Evaluate on adapted operator with baseline seed-42 weights
    m_base_ad = copy.deepcopy(trained_seed42)
    crit_sw = LabelFreeVariationalSwingLoss(
        obs_nu=3.0, obs_scale=0.030, num_freqs_U=20, max_freq=180.0,
        lambda_obs=1.0, lambda_lk_batch=35.0, lambda_entropy=1.0, lambda_corr_reg=2.0,
        lambda_fut=0.0, blind_levy=True,
    )
    torch.manual_seed(42)
    adapt_pigno_mismatch(
        m_base_ad, crit_sw, sim_train39["y_pmu"], sim_train39["obs_mask"], grid39_cal,
        steps=12, batch_size=8, lr=4e-4, num_samples_S=6, obs_scale_target=0.030,
    )
    for sl in (5.0, 9.0, 22.0):
        m_sl = copy.deepcopy(m_base_ad)
        m_sl.init_excess_slope = sl
        r_sl = evaluate_pigno(m_sl, sim_test39, grid39_cal, obs_gen39, hid_gen39, num_samples_S=256)
        slope_sweep[str(sl)] = {
            "hidden_angle_rmse_rad": r_sl["hidden_angle_rmse_rad"],
            "hidden_angle_crps": r_sl["hidden_angle_crps"],
            "hidden_angle_cov90": r_sl["hidden_angle_cov90"],
            "hidden_angle_cov99": r_sl["hidden_angle_cov99"],
            "hidden_angle_mpiw90_rad": r_sl["hidden_angle_mpiw90_rad"],
        }

    deq_true_coi = to_coi_coordinates(grid39.delta_eq, grid39_mis.M)
    lambda_k_sweep: Dict[str, Any] = {}
    for lk in (0.010, 0.022, 0.050):
        g_lk = calibrate_kirchhoff_grid_label_free(
            sim_train39["y_pmu"], sim_train39["obs_mask"], grid39_mis,
            reg_lambda=0.01, num_iters=10, laplacian_weight=lk, reactive_q_weight=0.05,
            dynamic_refine=True, dynamic_blend=0.75, dt=0.02, deinject_ibr=True,
        )
        eq_err = float(torch.sqrt(torch.mean((g_lk.delta_eq[list(hid_gen39)] - deq_true_coi[list(hid_gen39)]) ** 2)).item())
        m_lk = copy.deepcopy(trained_seed42)
        torch.manual_seed(42)
        adapt_pigno_mismatch(
            m_lk, crit_sw, sim_train39["y_pmu"], sim_train39["obs_mask"], g_lk,
            steps=12, batch_size=8, lr=4e-4, num_samples_S=6, obs_scale_target=0.030,
        )
        r_lk = evaluate_pigno(m_lk, sim_test39, g_lk, obs_gen39, hid_gen39, num_samples_S=256)
        lambda_k_sweep[f"{lk:.3f}"] = {
            "calibrated_hidden_eq_rmse_rad": round(eq_err, 4),
            "hidden_angle_rmse_rad": r_lk["hidden_angle_rmse_rad"],
            "hidden_angle_crps": r_lk["hidden_angle_crps"],
            "hidden_angle_cov90": r_lk["hidden_angle_cov90"],
        }

    report = {
        "multi_seed_dse_and_identification": multi_seed_res,
        "ieee39_repeated_pmu_placements": pmu_placement_res,
        "ieee39_target_trained_levy_pigno": res_target39,
        "mcc_enks_rts_smoother": {
            "kundur": res_enks_k4,
            "ieee39_nominal_mismatch": res_enks_39_mis,
            "ieee39_calibrated": res_enks_39_cal,
        },
        "kundur_multi_contingency_n1": multi_n1_res,
        "ieee39_sensitivity_sweep": {
            "bdry_inertia_cap": mcap_sweep,
            "init_excess_slope": slope_sweep,
            "laplacian_weight_lambda_K": lambda_k_sweep,
        },
        "runtime_s": round(time.perf_counter() - t0, 2),
    }

    out_path = _ROOT_DIR / "results" / "reviewer_robustness_suite.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {report['runtime_s']}s")


if __name__ == "__main__":
    main()
