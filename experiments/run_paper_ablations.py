"""Deterministic controlled ablation script for the IEEE TPWRS manuscript (results/paper_ablations.json)."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, Sequence

import torch

_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _ROOT / "src"
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from experiments.run_kundur_ieee39_benchmark import (
    _wasserstein_1d,
    adapt_pigno_mismatch,
    evaluate_pigno,
    train_pigno,
)
from levy_pigno_dse import (
    CUEPBigJumpMixtureIS,
    LabelFreeVariationalSwingLoss,
    LevyPIGNO,
    PowerGridParameters,
    build_ieee39_10machine_grid,
    build_ieee68_16machine_grid,
    build_kundur_4machine_grid,
    calibrate_kirchhoff_grid_label_free,
    electrical_power,
    simulate_sparse_pmu_windows,
    to_coi_coordinates,
)


def _eval_rare_ablation(
    model: LevyPIGNO,
    grid: PowerGridParameters,
    obs_buses: Sequence[int],
    label: str,
    seed: int,
) -> Dict[str, object]:
    """Compare 4 CUEP BJP-IS control-variate variants at N=128 against 24k MC GT."""
    sim = simulate_sparse_pmu_windows(
        grid, num_windows=1, window_steps_K=12, forecast_steps_Kf=8, observed_buses=obs_buses, seed=seed
    )
    orig_scale = float(model.log_innov_scale.item())
    with torch.no_grad():
        model.log_innov_scale.copy_(torch.tensor(-2.25, device=model.log_innov_scale.device, dtype=model.log_innov_scale.dtype))
        _, h_sum, _ = model.encoder(sim["y_pmu"], sim["obs_mask"], grid)
        x_last = torch.stack(
            [grid.delta_eq.unsqueeze(0), torch.zeros(1, grid.num_generators, device=h_sum.device, dtype=h_sum.dtype)],
            dim=-1,
        )
        gt_ev, gt_tau = [], []
        gt_gen = torch.Generator(device=h_sum.device).manual_seed(seed + 9000)
        eval_helper = CUEPBigJumpMixtureIS(dt_pmu=0.02)
        for _ in range(12):
            z_mc = model.base_dist.sample(
                (1, 2000, grid.num_generators * model.k_fut),
                device=h_sum.device,
                dtype=h_sum.dtype,
                generator=gt_gen,
            )
            d_mc, w_mc, _ = model.forward_fut(z_mc, x_last, h_sum, grid)
            _, ev, tau = eval_helper._evaluate_boundary_crossing(d_mc.squeeze(0), w_mc.squeeze(0), grid)
            gt_ev.append(ev)
            gt_tau.append(tau)
        ev_all = torch.cat(gt_ev, dim=0)
        tau_all = torch.cat(gt_tau, dim=0)
        p_true = float(torch.mean(ev_all).item())
        tau_ev = tau_all[ev_all > 0.5]
        tau_true = float(torch.mean(tau_ev).item()) if tau_ev.numel() > 0 else float(model.k_fut * 0.02)

    base_kw = dict(
        tilted_nu=1.35, shift_step=1.20, defensive_eta=0.70, mode="bjp_mixture",
        dimension_adaptive_scale=True, stratum_lhs_background=True,
        rank2_weight_fraction=0.25, generator_scaled_rank2=True, coherent_gen_boost=0.50,
        chord_probe_z=35.0, dimension_adaptive_rank2=True, single_gen_chord_probe=True,
        coherent_stride4_probe=True, coherent_temporal_decay=0.92, pebs_ray_blend=0.15,
        latent_tail_hazard=True, dimension_adaptive_shift=True, shift_dim_exponent=0.16,
        dt_pmu=0.02,
    )
    configs = {
        "bjp_no_cv": CUEPBigJumpMixtureIS(**base_kw, owen_zhou_cv=False, analytical_union_cv=False, coherent_double_union_cv=False),
        "bjp_w_minus_1_cv": CUEPBigJumpMixtureIS(**base_kw, owen_zhou_cv=True, analytical_union_cv=False, coherent_double_union_cv=False),
        "bjp_rank1_union_cv": CUEPBigJumpMixtureIS(
            **base_kw, owen_zhou_cv=True, analytical_union_cv=True, union_cv_tau=0.95, coherent_double_union_cv=False
        ),
        "bjp_coherent_rank12_cv_v16": CUEPBigJumpMixtureIS(
            **base_kw, owen_zhou_cv=True, analytical_union_cv=True, union_cv_tau=0.95,
            coherent_double_union_cv=True, union_cv_tau_base=0.910, union_cv_tau_span=0.040,
            union_cv_tau_power=0.5, coherent_double_cv_tau=0.50,
        ),
    }

    out_variants = {}
    n_trials = 6
    for name, sampler in configs.items():
        ests, ess_l, w1_l = [], [], []
        for tr in range(n_trials):
            res = sampler.estimate_rare_event(model, grid, x_last, h_sum, num_is_samples=128, seed=100 + tr)
            p_m = float(res["p_instab_est"].item())
            ests.append(p_m)
            ess_l.append(float(res["ess"].item()))
            _, ev_m, _ = sampler._evaluate_boundary_crossing(res["delta_fut_samples"], res["omega_fut_samples"], grid)
            ev_w = ev_m * res["weights"]
            if torch.sum(ev_w) > 1e-12 and tau_ev.numel() > 0:
                w1_l.append(_wasserstein_1d(res["tau_bdry_samples"][ev_m > 0.5], ev_w[ev_m > 0.5], tau_ev))
        mean_est = sum(ests) / n_trials
        rel_rmse = math.sqrt(sum((e - p_true) ** 2 for e in ests) / n_trials) / max(p_true, 1e-8)
        log10_err = abs(math.log10(max(mean_est, 1e-7)) - math.log10(max(p_true, 1e-7)))
        out_variants[name] = {
            "mean_p_est": round(mean_est, 6),
            "rel_rmse_6trials": round(rel_rmse, 4),
            "log10_rel_error": round(log10_err, 4),
            "ess_over_128": round(sum(ess_l) / n_trials, 2),
            "tau_w1_error_s": round(sum(w1_l) / max(1, len(w1_l)), 4),
        }

    with torch.no_grad():
        model.log_innov_scale.copy_(torch.tensor(orig_scale, device=model.log_innov_scale.device, dtype=model.log_innov_scale.dtype))

    return {
        "grid": label,
        "Ng": grid.num_generators,
        "D_fut": grid.num_generators * model.k_fut,
        "p_instab_true_24k": round(p_true, 6),
        "tau_bdry_true_s": round(tau_true, 4),
        "variants": out_variants,
    }


def main() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(42)

    grid4 = build_kundur_4machine_grid()
    obs_buses4 = (0, 2)
    sim_train4 = simulate_sparse_pmu_windows(
        grid4, num_windows=48, window_steps_K=12, forecast_steps_Kf=8,
        dt_pmu=0.02, alpha=1.40, brownian_sigma=0.04, levy_gamma=0.14,
        ibr_alpha=1.40, ibr_gamma=0.07, observed_buses=obs_buses4,
        packet_drop_prob=0.10, bad_data_prob=0.05, bad_data_scale=8.0, meas_noise_std=0.008, seed=42,
    )
    torch.manual_seed(42)
    model_base = LevyPIGNO(
        grid=grid4, window_steps_K=12, forecast_steps_Kf=8,
        encoder_hidden_dim=36, gat_heads=4, gat_layers=3,
        coupling_layers=4, coupling_hidden_dim=32, coupling_scale_bound=1.6,
        mixture_nu=1.5, mixture_pi=0.85, dt_pmu=0.02, use_anchor=True,
        parity_tail_isometry=True, tail_isometry_radius=3.0,
        est_odd_translation_only=True, init_odd_translation_only=True,
        laplace_active_p_weight=0.50, laplace_reactive_q_weight=0.0, laplace_cov_p_weight=0.045,
        init_sigma_scale=1.00, laplace_pass2_sigma_y=0.0135,
        laplace_mismatch_infl_weight=1.0, laplace_residual_noise_floor=0.0135,
        laplace_spectral_pass2=True, laplace_pass2_cal_sigma_0=0.75, laplace_pass2_cal_fisher_ref=4.0,
        laplace_zs_harmonic_weight=2.50, laplace_equipartition_prior=True, laplace_homotopy_thresh=0.35,
        laplace_self_cal_shift_deadzone=0.175, laplace_self_cal_shift_scale=0.035,
        laplace_self_cal_dirichlet_weight=0.025, laplace_self_cal_reg_weight=0.005, laplace_self_cal_iters=8,
        laplace_bdry_inertia_cap=13.5, init_excess_slope=7.4,
    )
    crit4 = LabelFreeVariationalSwingLoss(
        obs_nu=3.0, obs_scale=0.026, num_freqs_U=24, max_freq=180.0,
        lambda_obs=1.0, lambda_lk_batch=50.0, lambda_entropy=1.0, lambda_corr_reg=0.5,
        lambda_fut=0.4, blind_levy=True, pivot_attenuation=0.96,
    )
    init_l, final_l = train_pigno(
        model_base, crit4, sim_train4["y_pmu"], sim_train4["obs_mask"], grid4,
        steps=26, batch_size=10, lr=3.2e-3, num_samples_S=4, obs_scale_target=0.026,
    )

    # IEEE-39 mismatch protocol
    grid39 = build_ieee39_10machine_grid()
    obs_buses39 = (29, 32, 36, 38, 3, 15)
    obs_gen39 = (0, 3, 7, 9)
    hid_gen39 = (1, 2, 4, 5, 6, 8)
    sim_train39 = simulate_sparse_pmu_windows(
        grid39, num_windows=24, window_steps_K=12, forecast_steps_Kf=8,
        dt_pmu=0.02, alpha=1.45, brownian_sigma=0.05, levy_gamma=0.13,
        observed_buses=obs_buses39, packet_drop_prob=0.12, bad_data_prob=0.05, seed=303,
    )
    sim_test39 = simulate_sparse_pmu_windows(
        grid39, num_windows=16, window_steps_K=12, forecast_steps_Kf=8,
        dt_pmu=0.02, alpha=1.45, brownian_sigma=0.05, levy_gamma=0.13,
        observed_buses=obs_buses39, packet_drop_prob=0.12, bad_data_prob=0.05, seed=404,
    )
    m_pert = grid39.M * torch.tensor([1.11, 0.89, 1.09, 0.90, 1.12, 0.88, 1.07, 0.91, 1.10, 0.92])
    d_pert = grid39.D * torch.tensor([0.90, 1.12, 0.89, 1.10, 0.88, 1.11, 0.91, 1.09, 0.92, 1.08])
    d_eq_bias = torch.tensor([0.34, 0.30, 0.26, -0.28, -0.32, -0.26, -0.24, 0.18, 0.22, 0.16])
    deq_mis = to_coi_coordinates(grid39.delta_eq + d_eq_bias, m_pert)
    pm_mis = electrical_power(deq_mis, grid39.E, grid39.G, grid39.B)
    grid39_mis = PowerGridParameters(
        M=m_pert, D=d_pert, P_m=pm_mis, E=grid39.E, G=grid39.G, B=grid39.B,
        omega_0=grid39.omega_0, delta_eq=deq_mis, x_d_prime=grid39.x_d_prime,
        gen_buses=grid39.gen_buses, ibr_buses=grid39.ibr_buses, G_bus=grid39.G_bus, B_bus=grid39.B_bus,
        G_line=grid39.G_line, B_line=grid39.B_line, y_shunt_re=grid39.y_shunt_re, y_shunt_im=grid39.y_shunt_im,
        Z_aug_re=grid39.Z_aug_re, Z_aug_im=grid39.Z_aug_im,
        pebs_barriers=grid39.pebs_barriers, pebs_crit_angles=grid39.pebs_crit_angles,
    )

    deq_true_coi = to_coi_coordinates(grid39.delta_eq, grid39_mis.M)
    eq_before = float(torch.sqrt(torch.mean((deq_mis[list(hid_gen39)] - deq_true_coi[list(hid_gen39)]) ** 2)).item())

    grid39_cal_nodeinj = calibrate_kirchhoff_grid_label_free(
        sim_train39["y_pmu"], sim_train39["obs_mask"], grid39_mis,
        reg_lambda=0.01, num_iters=10, laplacian_weight=0.015, reactive_q_weight=0.05,
        dynamic_refine=True, dynamic_blend=0.75, dt=0.02, deinject_ibr=False,
    )
    eq_nodeinj = float(torch.sqrt(torch.mean((grid39_cal_nodeinj.delta_eq[list(hid_gen39)] - deq_true_coi[list(hid_gen39)]) ** 2)).item())

    grid39_cal_deinj = calibrate_kirchhoff_grid_label_free(
        sim_train39["y_pmu"], sim_train39["obs_mask"], grid39_mis,
        reg_lambda=0.01, num_iters=10, laplacian_weight=0.022, reactive_q_weight=0.05,
        dynamic_refine=True, dynamic_blend=0.75, dt=0.02, deinject_ibr=True,
    )
    eq_deinj = float(torch.sqrt(torch.mean((grid39_cal_deinj.delta_eq[list(hid_gen39)] - deq_true_coi[list(hid_gen39)]) ** 2)).item())

    ieee39_dse_ablations = {}

    # Zero-shot variants (deterministic seed reset inside evaluate_pigno? Reset seed 777 around each!)
    for tag, dz, bcap, slp in (
        ("zs_no_self_cal", 10.0, None, 9.0),
        ("zs_self_cal_uncapped", 0.175, None, 9.0),
        ("zs_full_v16", 0.175, 13.5, 7.4),
    ):
        m_z = copy.deepcopy(model_base)
        m_z.encoder.laplace_self_cal_shift_deadzone = dz
        m_z.encoder.laplace_bdry_inertia_cap = bcap
        m_z.init_excess_slope = slp
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            ieee39_dse_ablations[tag] = evaluate_pigno(m_z, sim_test39, grid39_mis, obs_gen39, hid_gen39, num_samples_S=24)

    # Adapted variants
    crit_39 = LabelFreeVariationalSwingLoss(
        obs_nu=3.0, obs_scale=0.030, num_freqs_U=20, max_freq=180.0,
        lambda_obs=1.0, lambda_lk_batch=35.0, lambda_entropy=1.0, lambda_corr_reg=0.25,
        lambda_fut=0.0, blind_levy=True, pivot_attenuation=0.96,
    )
    for tag, cal_grid, bcap, slp in (
        ("ad_no_deinj_uncapped_s90", grid39_cal_nodeinj, None, 9.0),
        ("ad_deinj_uncapped_s90", grid39_cal_deinj, None, 9.0),
        ("ad_deinj_capped_s90", grid39_cal_deinj, 13.5, 9.0),
        ("ad_full_v16", grid39_cal_deinj, 13.5, 7.4),
    ):
        m_a = copy.deepcopy(model_base)
        m_a.encoder.laplace_bdry_inertia_cap = bcap
        m_a.init_excess_slope = slp
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            adapt_pigno_mismatch(
                m_a, crit_39, sim_train39["y_pmu"], sim_train39["obs_mask"], cal_grid,
                steps=14, batch_size=8, lr=1.2e-3, num_samples_S=6, obs_scale_target=0.030,
            )
            ieee39_dse_ablations[tag] = evaluate_pigno(m_a, sim_test39, cal_grid, obs_gen39, hid_gen39, num_samples_S=24)

    grid68 = build_ieee68_16machine_grid()
    rare_abl = {
        "kundur": _eval_rare_ablation(model_base, grid4, obs_buses4, "kundur_4machine_11bus", seed=42),
        "ieee39": _eval_rare_ablation(model_base, grid39, obs_buses39, "ieee39_10machine_39bus", seed=303),
        "ieee68": _eval_rare_ablation(model_base, grid68, (52, 56, 60, 64, 67, 8, 26), "ieee68_16machine_68bus", seed=505),
    }

    report = {
        "kundur_loss": {"initial_loss": round(init_l, 4), "final_loss": round(final_l, 4)},
        "ieee39_calibration_eq_rmse_rad": {
            "before": round(eq_before, 4),
            "after_no_deinject_ibr": round(eq_nodeinj, 4),
            "after_deinject_ibr_v16": round(eq_deinj, 4),
        },
        "ieee39_dse_ablations": ieee39_dse_ablations,
        "rare_event_cv_ablations": rare_abl,
        "runtime_s": round(time.perf_counter() - t0, 2),
    }
    out_path = _ROOT / "results" / "paper_ablations.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
