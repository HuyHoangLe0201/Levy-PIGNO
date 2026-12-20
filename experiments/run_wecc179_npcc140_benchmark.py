"""Real-Grid-Derived Scaling Benchmark: WECC 179-Bus (29-Gen) DSE Transfer & WECC-179/NPCC-140 Rare-Event IS."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, Optional, Sequence

_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _ROOT / "src"
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import torch

from experiments.run_kundur_ieee39_benchmark import (
    ConditionalFlowMatchingDAE,
    _evaluate_ens,
    _measure_single_window_ms,
    _wasserstein_1d,
    adapt_pigno_mismatch,
    evaluate_pigno,
    run_defensive_cem_is_128,
    run_huber_mhe_dae,
    run_levy_pf_dae,
    run_mcc_enkf_dae,
    run_subset_simulation_128,
    train_pigno,
)
from levy_pigno_dse import (
    CUEPBigJumpMixtureIS,
    LabelFreeVariationalSwingLoss,
    LevyPIGNO,
    PowerGridParameters,
    _kron_sync_laplacian_f64,
    build_kundur_4machine_grid,
    build_npcc140_48machine_grid,
    build_wecc179_29machine_grid,
    calibrate_kirchhoff_grid_label_free,
    electrical_power,
    masked_pmu_spread_factor,
    simulate_sparse_pmu_windows,
    to_coi_coordinates,
)


import os

# Unmodified learned scale unless an override is explicitly requested via environment
NPCC_LOG_INNOV_SCALE: Optional[float] = (
    float(os.environ["NPCC_LOG_INNOV_SCALE"]) if os.environ.get("NPCC_LOG_INNOV_SCALE") else None
)


def _run_rare_event_comparison(
    model: LevyPIGNO,
    grid: PowerGridParameters,
    obs_buses: Sequence[int],
    label: str,
    log_innov_scale: Optional[float],
    seed: int,
    mc_batches: int = 50,
    mc_batch_size: int = 2000,
    n_trials: int = 20,
    sim_kwargs: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    """Run all 6 N=128 rare-event estimators + 5 Panel-B CV variants vs seeded 100k MC ground truth.

    Conditioned on the reconstructed terminal state x_hat_K (Algorithm 1), not on the equilibrium.
    """
    sim = simulate_sparse_pmu_windows(
        grid, num_windows=1, window_steps_K=12, forecast_steps_Kf=8, observed_buses=obs_buses, seed=seed,
        **(sim_kwargs or {}),
    )
    orig_scale = float(model.log_innov_scale.item())
    eff_scale = orig_scale if log_innov_scale is None else float(log_innov_scale)
    try:
        with torch.no_grad():
            if log_innov_scale is not None:
                model.log_innov_scale.copy_(
                    torch.tensor(eff_scale, device=model.log_innov_scale.device, dtype=model.log_innov_scale.dtype)
                )
            _, h_sum, _ = model.encoder(sim["y_pmu"], sim["obs_mask"], grid)
            torch.manual_seed(seed)
            out_rec = model(sim["y_pmu"], sim["obs_mask"], grid, num_samples_S=256, compute_fut=False)
            d_hat_k = to_coi_coordinates(out_rec["delta_est"][:, :, -1, :].mean(dim=1), grid.M)
            w_hat_k = to_coi_coordinates(out_rec["omega_est"][:, :, -1, :].mean(dim=1), grid.M)
            x_last = torch.stack([d_hat_k, w_hat_k], dim=-1)

            gt_ev, gt_tau = [], []
            gt_gen = torch.Generator(device=h_sum.device).manual_seed(seed + 9000)
            eval_helper = CUEPBigJumpMixtureIS(dt_pmu=0.02)
            for _ in range(mc_batches):
                z_mc = model.base_dist.sample(
                    (1, mc_batch_size, grid.num_generators * model.k_fut),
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
            n_mc_total = int(ev_all.numel())
            p_true = float(torch.mean(ev_all).item())
            mc_se = math.sqrt(max(p_true * (1.0 - p_true), 1e-12) / max(1, n_mc_total))
            mc_rel_se = mc_se / max(p_true, 1e-8)
            mc_log10_se = mc_se / (max(p_true, 1e-8) * math.log(10.0))
            tau_ev = tau_all[ev_all > 0.5]
            tau_true = float(torch.mean(tau_ev).item()) if tau_ev.numel() > 0 else float(model.k_fut * 0.02)

        tau1_matched = min(
            0.99,
            max(0.910 + 0.040 * ((max(0.0, float(grid.num_generators) - 4.0) / 12.0) ** 0.5), 0.1),
        )
        base_kw = dict(
            tilted_nu=1.35, shift_step=1.20, defensive_eta=0.70, mode="bjp_mixture",
            dimension_adaptive_scale=True, stratum_lhs_background=True,
            rank2_weight_fraction=0.25, generator_scaled_rank2=True, coherent_gen_boost=0.50,
            chord_probe_z=35.0, dimension_adaptive_rank2=True, single_gen_chord_probe=True,
            coherent_stride4_probe=True, coherent_temporal_decay=0.92, pebs_ray_blend=0.15,
            latent_tail_hazard=True, dimension_adaptive_shift=True, shift_dim_exponent=0.16,
            dt_pmu=0.02,
        )
        method_names = [
            "naive_mc_128",
            "full_space_is_128",
            "fixed_subspace_v1_128",
            "defensive_cem_is_128",
            "subset_simulation_128",
            "cuep_bjp_is_v16_ours_128",
        ]
        samplers = {
            "full_space_is_128": CUEPBigJumpMixtureIS(tilted_nu=1.35, mode="full_space", dt_pmu=0.02),
            "fixed_subspace_v1_128": CUEPBigJumpMixtureIS(tilted_nu=1.35, subspace_rank_rc=4, mode="fixed_subspace", dt_pmu=0.02),
            "cuep_bjp_is_v16_ours_128": CUEPBigJumpMixtureIS(
                **base_kw, owen_zhou_cv=True, analytical_union_cv=True, union_cv_tau=0.95,
                coherent_double_union_cv=True, union_cv_tau_base=0.910, union_cv_tau_span=0.040,
                union_cv_tau_power=0.5, coherent_double_cv_tau=0.50,
            ),
        }
        ablation_samplers = {
            "bjp_no_cv": CUEPBigJumpMixtureIS(**base_kw, owen_zhou_cv=False, analytical_union_cv=False, coherent_double_union_cv=False),
            "bjp_w_minus_1_cv": CUEPBigJumpMixtureIS(**base_kw, owen_zhou_cv=True, analytical_union_cv=False, coherent_double_union_cv=False),
            "bjp_rank1_union_cv": CUEPBigJumpMixtureIS(
                **base_kw, owen_zhou_cv=True, analytical_union_cv=True, union_cv_tau=0.95, coherent_double_union_cv=False
            ),
            "bjp_rank1_union_cv_matched_tau1": CUEPBigJumpMixtureIS(
                **base_kw, owen_zhou_cv=True, analytical_union_cv=True, union_cv_tau=tau1_matched, coherent_double_union_cv=False
            ),
            "bjp_coherent_rank12_cv_v16": samplers["cuep_bjp_is_v16_ours_128"],
        }

        methods_out: Dict[str, Dict[str, object]] = {}
        for name in method_names:
            ests, ests_untrunc, trunc_flags, ess_list, wmax_list, lats, w1_list = [], [], [], [], [], [], []
            log_errs = []
            for tr in range(n_trials):
                t0 = time.perf_counter()
                if name == "naive_mc_128":
                    with torch.no_grad():
                        mc_gen = torch.Generator(device=h_sum.device).manual_seed(100 + tr)
                        z_m = model.base_dist.sample(
                            (1, 128, grid.num_generators * model.k_fut),
                            device=h_sum.device, dtype=h_sum.dtype, generator=mc_gen,
                        )
                        d_m, w_m, _ = model.forward_fut(z_m, x_last, h_sum, grid)
                        _, ev_m, tau_m = eval_helper._evaluate_boundary_crossing(d_m.squeeze(0), w_m.squeeze(0), grid)
                        p_m = float(torch.mean(ev_m).item())
                        p_untrunc, trunc_f = p_m, False
                        ess_v, wmax_v, ev_w = 128.0, 1.0, ev_m
                elif name == "defensive_cem_is_128":
                    p_m, ess_v, wmax_v, tau_m, ev_m, w_ce = run_defensive_cem_is_128(
                        model, grid, x_last, h_sum, eval_helper, seed=100 + tr
                    )
                    p_untrunc, trunc_f = p_m, False
                    ev_w = ev_m * w_ce
                elif name == "subset_simulation_128":
                    p_m, tau_m, ev_m = run_subset_simulation_128(
                        model, grid, x_last, h_sum, eval_helper, seed=100 + tr
                    )
                    p_untrunc, trunc_f = p_m, False
                    ess_v, wmax_v, ev_w = float("nan"), 1.0, ev_m
                else:
                    res = samplers[name].estimate_rare_event(model, grid, x_last, h_sum, num_is_samples=128, seed=100 + tr)
                    p_m = float(res["p_instab_est"].item())
                    p_untrunc = float(res.get("p_instab_est_untruncated", res["p_instab_est"]).item())
                    trunc_f = bool(res.get("truncation_triggered", False))
                    ess_v = float(res["ess"].item())
                    wmax_v = float(res["max_weight"].item())
                    tau_m = res["tau_bdry_samples"]
                    _, ev_m, _ = samplers[name]._evaluate_boundary_crossing(res["delta_fut_samples"], res["omega_fut_samples"], grid)
                    ev_w = ev_m * res["weights"]
                lats.append((time.perf_counter() - t0) * 1000.0)
                ests.append(p_m)
                log_errs.append(abs(math.log10(max(p_m, 1e-7)) - math.log10(max(p_true, 1e-7))))
                ests_untrunc.append(p_untrunc)
                trunc_flags.append(1.0 if trunc_f else 0.0)
                ess_list.append(ess_v)
                wmax_list.append(wmax_v)
                if torch.sum(ev_w) > 1e-12 and tau_ev.numel() > 0:
                    w1_list.append(_wasserstein_1d(tau_m[ev_m > 0.5], ev_w[ev_m > 0.5], tau_ev))

            mean_est = sum(ests) / n_trials
            p_std = math.sqrt(sum((e - mean_est) ** 2 for e in ests) / n_trials)
            rel_rmse = math.sqrt(sum((e - p_true) ** 2 for e in ests) / n_trials) / max(p_true, 1e-8)
            rel_rmse_untrunc = math.sqrt(sum((e - p_true) ** 2 for e in ests_untrunc) / n_trials) / max(p_true, 1e-8)
            log10_err = abs(math.log10(max(mean_est, 1e-7)) - math.log10(max(p_true, 1e-7)))
            methods_out[name] = {
                "mean_p_est": round(mean_est, 6),
                "p_est_std": round(p_std, 6),
                "rel_rmse": round(rel_rmse, 6),
                "rel_rmse_untruncated": round(rel_rmse_untrunc, 6),
                "truncation_rate": round(sum(trunc_flags) / n_trials, 4),
                "log10_rel_error": round(log10_err, 6),
                "mean_abs_log10_ratio_per_trial": round(sum(log_errs) / n_trials, 6),
                "ess_over_128": (round(sum(ess_list) / n_trials, 2) if not any(math.isnan(e) for e in ess_list) else None),
                "max_weight": round(max(wmax_list), 3),
                "tau_w1_error_s": round(sum(w1_list) / len(w1_list), 6) if len(w1_list) > 0 else None,
                "tau_w1_trials_used": len(w1_list),
                "latency_ms": round(sum(lats) / n_trials, 2),
            }

        cv_variants: Dict[str, Dict[str, object]] = {}
        for v_name, sampler in ablation_samplers.items():
            if v_name == "bjp_coherent_rank12_cv_v16":
                m_ref = methods_out["cuep_bjp_is_v16_ours_128"]
                cv_variants[v_name] = {
                    "mean_p_est": m_ref["mean_p_est"],
                    "p_est_std": m_ref["p_est_std"],
                    "rel_rmse": m_ref["rel_rmse"],
                    "rel_rmse_untruncated": m_ref["rel_rmse_untruncated"],
                    "truncation_rate": m_ref["truncation_rate"],
                    "log10_rel_error": m_ref["log10_rel_error"],
                    "ess_over_128": m_ref["ess_over_128"],
                    "tau_w1_error_s": m_ref["tau_w1_error_s"],
                }
                continue
            ests, ests_untrunc, trunc_flags, ess_l, w1_l = [], [], [], [], []
            for tr in range(n_trials):
                res = sampler.estimate_rare_event(model, grid, x_last, h_sum, num_is_samples=128, seed=100 + tr)
                p_m = float(res["p_instab_est"].item())
                p_untrunc = float(res.get("p_instab_est_untruncated", res["p_instab_est"]).item())
                trunc_f = bool(res.get("truncation_triggered", False))
                ests.append(p_m)
                ests_untrunc.append(p_untrunc)
                trunc_flags.append(1.0 if trunc_f else 0.0)
                ess_l.append(float(res["ess"].item()))
                _, ev_m, _ = sampler._evaluate_boundary_crossing(res["delta_fut_samples"], res["omega_fut_samples"], grid)
                ev_w = ev_m * res["weights"]
                if torch.sum(ev_w) > 1e-12 and tau_ev.numel() > 0:
                    w1_l.append(_wasserstein_1d(res["tau_bdry_samples"][ev_m > 0.5], ev_w[ev_m > 0.5], tau_ev))
            mean_est = sum(ests) / n_trials
            p_std = math.sqrt(sum((e - mean_est) ** 2 for e in ests) / n_trials)
            rel_rmse = math.sqrt(sum((e - p_true) ** 2 for e in ests) / n_trials) / max(p_true, 1e-8)
            rel_rmse_untrunc = math.sqrt(sum((e - p_true) ** 2 for e in ests_untrunc) / n_trials) / max(p_true, 1e-8)
            log10_err = abs(math.log10(max(mean_est, 1e-7)) - math.log10(max(p_true, 1e-7)))
            cv_variants[v_name] = {
                "mean_p_est": round(mean_est, 6),
                "p_est_std": round(p_std, 6),
                "rel_rmse": round(rel_rmse, 6),
                "rel_rmse_untruncated": round(rel_rmse_untrunc, 6),
                "truncation_rate": round(sum(trunc_flags) / n_trials, 4),
                "log10_rel_error": round(log10_err, 6),
                "ess_over_128": round(sum(ess_l) / n_trials, 2),
                "tau_w1_error_s": round(sum(w1_l) / len(w1_l), 6) if len(w1_l) > 0 else None,
            }
    finally:
        with torch.no_grad():
            model.log_innov_scale.copy_(
                torch.tensor(orig_scale, device=model.log_innov_scale.device, dtype=model.log_innov_scale.dtype)
            )

    return {
        "grid": label,
        "Ng": grid.num_generators,
        "Nb": grid.num_buses,
        "D_fut": grid.num_generators * model.k_fut,
        "log_innov_scale": round(eff_scale, 4),
        "scale_overridden": log_innov_scale is not None,
        "mc_gt_samples": n_mc_total,
        "num_trials": n_trials,
        "p_instab_true_mc": round(p_true, 6),
        "mc_gt_se": round(mc_se, 6),
        "mc_gt_rel_se": round(mc_rel_se, 4),
        "mc_gt_log10_se": round(mc_log10_se, 4),
        "tau_bdry_true_s": round(tau_true, 4),
        "methods": methods_out,
        "cv_ablation_variants": cv_variants,
    }


def main() -> None:
    t_start = time.perf_counter()
    torch.manual_seed(42)

    # Train exact Kundur Levy-PIGNO checkpoint (zero hidden labels)
    grid4 = build_kundur_4machine_grid()
    obs_buses4 = (0, 2)
    sim_train4 = simulate_sparse_pmu_windows(
        grid4, num_windows=48, window_steps_K=12, forecast_steps_Kf=8,
        dt_pmu=0.02, alpha=1.40, brownian_sigma=0.025, levy_gamma=0.055,
        ibr_alpha=1.40, ibr_gamma=0.05, observed_buses=obs_buses4,
        packet_drop_prob=0.10, bad_data_prob=0.05, bad_data_scale=8.0, meas_noise_std=0.008, seed=42,
    )
    torch.manual_seed(42)
    model_v16 = LevyPIGNO(
        grid=grid4, window_steps_K=12, forecast_steps_Kf=8,
        encoder_hidden_dim=36, gat_heads=4, gat_layers=3,
        coupling_layers=4, coupling_hidden_dim=32, coupling_scale_bound=1.6,
        mixture_nu=1.5, mixture_pi=0.85, dt_pmu=0.02, use_anchor=True,
        parity_tail_isometry=True, tail_isometry_radius=3.0,
        est_odd_translation_only=True, init_odd_translation_only=True,
        laplace_active_p_weight=0.50, laplace_reactive_q_weight=0.15, laplace_cov_p_weight=0.045,
        init_sigma_scale=1.00, laplace_pass2_sigma_y=0.0135,
        laplace_mismatch_infl_weight=1.0, laplace_residual_noise_floor=0.0135,
        laplace_spectral_pass2=True, laplace_pass2_cal_sigma_0=0.35, laplace_pass2_cal_fisher_ref=4.0,
        laplace_zs_harmonic_weight=2.50, laplace_equipartition_prior=True, laplace_homotopy_thresh=0.35,
        laplace_self_cal_shift_deadzone=0.22, laplace_self_cal_shift_scale=0.035,
        laplace_self_cal_dirichlet_weight=0.025, laplace_self_cal_reg_weight=0.005, laplace_self_cal_iters=8,
        laplace_bdry_inertia_cap=13.5, init_excess_slope=22.0,
    )
    crit_v16 = LabelFreeVariationalSwingLoss(
        obs_nu=3.0, obs_scale=0.026, num_freqs_U=24, max_freq=180.0,
        lambda_obs=1.0, lambda_lk_batch=50.0, lambda_entropy=1.0, lambda_corr_reg=0.5,
        lambda_fut=0.4, blind_levy=True,
    )
    init_l, final_l = train_pigno(
        model_v16, crit_v16, sim_train4["y_pmu"], sim_train4["obs_mask"], grid4,
        steps=40, batch_size=10, lr=3.2e-3, num_samples_S=4, obs_scale_target=0.026,
    )
    print(f"[ANDES Benchmark] Kundur Levy-PIGNO trained ({init_l:.4f} -> {final_l:.4f}) in {time.perf_counter()-t_start:.1f}s", flush=True)

    # Stage 1: WECC 179-bus (29-gen) Cross-Grid DSE Transfer & Adaptation under +-12% M, D + Dispatch Shift
    print("[ANDES Benchmark] Stage 1/2: WECC 179-bus DSE transfer & mismatch (6 methods)...", flush=True)
    wecc = build_wecc179_29machine_grid()
    obs_gen_w = tuple(list(range(0, 29, 3)) + [2, 28])  # 12 unique observed generators (41.4%), 17 hidden (58.6%)
    hid_gen_w = tuple(i for i in range(29) if i not in obs_gen_w)
    obs_buses_w = tuple(int(wecc.gen_buses[i].item()) for i in obs_gen_w) + tuple(int(x) for x in wecc.ibr_buses[:4].tolist())

    sim_train_w = simulate_sparse_pmu_windows(
        wecc, num_windows=24, window_steps_K=12, forecast_steps_Kf=8,
        dt_pmu=0.02, alpha=1.45, brownian_sigma=0.030, levy_gamma=0.055, ibr_alpha=1.45, ibr_gamma=0.05,
        observed_buses=obs_buses_w, packet_drop_prob=0.12, bad_data_prob=0.05, seed=603,
    )
    sim_test_w = simulate_sparse_pmu_windows(
        wecc, num_windows=16, window_steps_K=12, forecast_steps_Kf=8,
        dt_pmu=0.02, alpha=1.45, brownian_sigma=0.030, levy_gamma=0.055, ibr_alpha=1.45, ibr_gamma=0.05,
        observed_buses=obs_buses_w, packet_drop_prob=0.12, bad_data_prob=0.05, seed=704,
    )
    m_mult_w = torch.tensor([1.11 if i % 2 == 0 else 0.89 for i in range(29)], device=wecc.M.device, dtype=wecc.M.dtype)
    d_mult_w = torch.tensor([0.90 if i % 2 == 0 else 1.11 for i in range(29)], device=wecc.D.device, dtype=wecc.D.dtype)
    bias_w = torch.tensor([0.12 * ((-1) ** i) * (0.6 + 0.4 * ((i % 5) / 4.0)) for i in range(29)], device=wecc.M.device, dtype=wecc.M.dtype)
    deq_mis_w = to_coi_coordinates(wecc.delta_eq + bias_w, wecc.M * m_mult_w)
    pm_mis_w = electrical_power(deq_mis_w, wecc.E, wecc.G, wecc.B)
    wecc_mis = PowerGridParameters(
        M=wecc.M * m_mult_w, D=wecc.D * d_mult_w, P_m=pm_mis_w, E=wecc.E, G=wecc.G, B=wecc.B,
        omega_0=wecc.omega_0, delta_eq=deq_mis_w, x_d_prime=wecc.x_d_prime,
        gen_buses=wecc.gen_buses, ibr_buses=wecc.ibr_buses, G_bus=wecc.G_bus, B_bus=wecc.B_bus,
        G_line=wecc.G_line, B_line=wecc.B_line, y_shunt_re=wecc.y_shunt_re, y_shunt_im=wecc.y_shunt_im,
        Z_aug_re=wecc.Z_aug_re, Z_aug_im=wecc.Z_aug_im, pebs_barriers=wecc.pebs_barriers, pebs_crit_angles=wecc.pebs_crit_angles,
    )

    k_wecc = _kron_sync_laplacian_f64(wecc_mis.delta_eq.to(torch.float64), wecc_mis).squeeze(0)
    k_trace_mean = float(torch.trace(k_wecc).item()) / float(wecc_mis.num_generators)
    k_ratio = max(1.0, k_trace_mean / 1.50)

    model_w = copy.deepcopy(model_v16)
    model_w.encoder.laplace_zs_harmonic_weight = 2.50 / (k_ratio ** 2)
    model_w.encoder.laplace_active_p_weight = 0.50 / (k_ratio ** 2)
    model_w.encoder.laplace_reactive_q_weight = 0.15 / (k_ratio ** 2)
    model_w.encoder.laplace_cov_p_weight = 0.045 / (k_ratio ** 2)
    model_w.encoder.laplace_self_cal_shift_deadzone = 0.0
    model_w.encoder.laplace_cov_use_pass2_infl = True
    pmu_gen_buses_w = tuple(int(wecc.gen_buses[i].item()) for i in obs_gen_w)
    c_w_zs = masked_pmu_spread_factor(model_w, sim_train_w["y_pmu"], sim_train_w["obs_mask"], wecc_mis, pmu_gen_buses_w)
    res_w_zs = evaluate_pigno(model_w, sim_test_w, wecc_mis, obs_gen_w, hid_gen_w, num_samples_S=256, spread_scale=c_w_zs)

    wecc_cal = calibrate_kirchhoff_grid_label_free(
        sim_train_w["y_pmu"], sim_train_w["obs_mask"], wecc_mis,
        reg_lambda=0.01 * (k_ratio ** 2), num_iters=15, laplacian_weight=0.0,
        reactive_q_weight=0.05, dynamic_refine=True, dynamic_blend=0.75,
        stage2_active_p_weight=0.50 / (k_ratio ** 2), dt=0.02, deinject_ibr=True,
    )
    obs_scale_w = (0.030, 0.030, 0.030 * k_ratio, 0.030 * k_ratio)
    crit_w = LabelFreeVariationalSwingLoss(
        obs_nu=3.0, obs_scale=obs_scale_w, num_freqs_U=20, max_freq=180.0,
        lambda_obs=1.0, lambda_lk_batch=35.0, lambda_entropy=1.0, lambda_corr_reg=2.0,
        lambda_fut=0.0, blind_levy=True,
    )
    adapt_pigno_mismatch(
        model_w, crit_w, sim_train_w["y_pmu"], sim_train_w["obs_mask"], wecc_cal,
        steps=12, batch_size=8, lr=4e-4, num_samples_S=6, obs_scale_target=obs_scale_w,
    )
    c_w_ft = masked_pmu_spread_factor(model_w, sim_train_w["y_pmu"], sim_train_w["obs_mask"], wecc_cal, pmu_gen_buses_w)
    res_w_ft = evaluate_pigno(model_w, sim_test_w, wecc_cal, obs_gen_w, hid_gen_w, num_samples_S=256, spread_scale=c_w_ft)

    deq_true_coi_w = to_coi_coordinates(wecc.delta_eq, wecc_mis.M)
    eq_hid_before = float(torch.sqrt(torch.mean((deq_mis_w[list(hid_gen_w)] - deq_true_coi_w[list(hid_gen_w)]) ** 2)).item())
    eq_hid_after = float(torch.sqrt(torch.mean((wecc_cal.delta_eq[list(hid_gen_w)] - deq_true_coi_w[list(hid_gen_w)]) ** 2)).item())
    res_w_ft["calibrated_hidden_eq_rmse_before"] = round(eq_hid_before, 4)
    res_w_ft["calibrated_hidden_eq_rmse_after"] = round(eq_hid_after, 4)
    res_w_zs["k_kron_trace_ratio"] = round(k_ratio, 2)
    print(
        f"[ANDES Benchmark] WECC-179 DSE ({time.perf_counter()-t_start:.1f}s): "
        f"eq {eq_hid_before:.4f}->{eq_hid_after:.4f} | zs obs={res_w_zs['observed_angle_rmse_rad']} hid={res_w_zs['hidden_angle_rmse_rad']} crps={res_w_zs['hidden_angle_crps']} "
        f"-> ft obs={res_w_ft['observed_angle_rmse_rad']} hid={res_w_ft['hidden_angle_rmse_rad']} crps={res_w_ft['hidden_angle_crps']} cov90={res_w_ft['hidden_angle_cov90']}",
        flush=True,
    )

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        fm_w = ConditionalFlowMatchingDAE(hidden_dim=40)
        fm_w.fit_prior(obs_buses_w, wecc_mis, num_prior_windows=24, t_len=13, steps=20, batch_size=8)
        d_fm_w, w_fm_w = fm_w.sample_posterior(sim_test_w["y_pmu"], sim_test_w["obs_mask"], wecc_mis, num_samples=256, ode_steps=8)
    fm_w_lat = _measure_single_window_ms(
        lambda: fm_w.sample_posterior(sim_test_w["y_pmu"][:1], sim_test_w["obs_mask"][:1], wecc_mis, num_samples=256, ode_steps=8)
    )
    res_w_fm = _evaluate_ens(d_fm_w, w_fm_w, sim_test_w["x_est_true"][..., 0], sim_test_w["x_est_true"][..., 1], obs_gen_w, hid_gen_w, fm_w_lat, coi_M=wecc_mis.M)

    ch_scales_w = (1.0, 1.0, k_ratio, k_ratio)
    d_mhe_w, w_mhe_w = run_huber_mhe_dae(
        sim_test_w["y_pmu"], sim_test_w["obs_mask"], wecc_mis, dt=0.02, iters=200, channel_scales=ch_scales_w
    )
    mhe_w_lat = _measure_single_window_ms(
        lambda: run_huber_mhe_dae(
            sim_test_w["y_pmu"][:1], sim_test_w["obs_mask"][:1], wecc_mis, dt=0.02, iters=200, channel_scales=ch_scales_w
        )
    )
    res_w_mhe = _evaluate_ens(d_mhe_w, w_mhe_w, sim_test_w["x_est_true"][..., 0], sim_test_w["x_est_true"][..., 1], obs_gen_w, hid_gen_w, mhe_w_lat, coi_M=wecc_mis.M)

    d_mcc_w, w_mcc_w = run_mcc_enkf_dae(
        sim_test_w["y_pmu"], sim_test_w["obs_mask"], wecc_mis, dt=0.02, n_ens=256, channel_scales=ch_scales_w
    )
    mcc_w_lat = _measure_single_window_ms(
        lambda: run_mcc_enkf_dae(
            sim_test_w["y_pmu"][:1], sim_test_w["obs_mask"][:1], wecc_mis, dt=0.02, n_ens=256, channel_scales=ch_scales_w
        )
    )
    res_w_mcc = _evaluate_ens(d_mcc_w, w_mcc_w, sim_test_w["x_est_true"][..., 0], sim_test_w["x_est_true"][..., 1], obs_gen_w, hid_gen_w, mcc_w_lat, coi_M=wecc_mis.M)

    d_pf_w, w_pf_w = run_levy_pf_dae(
        sim_test_w["y_pmu"], sim_test_w["obs_mask"], wecc_mis, dt=0.02, n_particles=256, channel_scales=ch_scales_w
    )
    pf_w_lat = _measure_single_window_ms(
        lambda: run_levy_pf_dae(
            sim_test_w["y_pmu"][:1], sim_test_w["obs_mask"][:1], wecc_mis, dt=0.02, n_particles=256, channel_scales=ch_scales_w
        )
    )
    res_w_pf = _evaluate_ens(d_pf_w, w_pf_w, sim_test_w["x_est_true"][..., 0], sim_test_w["x_est_true"][..., 1], obs_gen_w, hid_gen_w, pf_w_lat, coi_M=wecc_mis.M)
    print(f"[ANDES Benchmark] WECC-179 baselines done ({time.perf_counter()-t_start:.1f}s)", flush=True)

    # Baselines on the identical label-free calibrated grid used by the adapted operator (fair comparison)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        fm_wc = ConditionalFlowMatchingDAE(hidden_dim=40)
        fm_wc.fit_prior(obs_buses_w, wecc_cal, num_prior_windows=24, t_len=13, steps=20, batch_size=8)
        d_fm_wc, w_fm_wc = fm_wc.sample_posterior(sim_test_w["y_pmu"], sim_test_w["obs_mask"], wecc_cal, num_samples=256, ode_steps=8)
    res_wc_fm = _evaluate_ens(d_fm_wc, w_fm_wc, sim_test_w["x_est_true"][..., 0], sim_test_w["x_est_true"][..., 1], obs_gen_w, hid_gen_w, fm_w_lat, coi_M=wecc_cal.M)
    d_mhe_wc, w_mhe_wc = run_huber_mhe_dae(sim_test_w["y_pmu"], sim_test_w["obs_mask"], wecc_cal, dt=0.02, iters=200, channel_scales=ch_scales_w)
    res_wc_mhe = _evaluate_ens(d_mhe_wc, w_mhe_wc, sim_test_w["x_est_true"][..., 0], sim_test_w["x_est_true"][..., 1], obs_gen_w, hid_gen_w, mhe_w_lat, coi_M=wecc_cal.M)
    d_mcc_wc, w_mcc_wc = run_mcc_enkf_dae(sim_test_w["y_pmu"], sim_test_w["obs_mask"], wecc_cal, dt=0.02, n_ens=256, channel_scales=ch_scales_w)
    res_wc_mcc = _evaluate_ens(d_mcc_wc, w_mcc_wc, sim_test_w["x_est_true"][..., 0], sim_test_w["x_est_true"][..., 1], obs_gen_w, hid_gen_w, mcc_w_lat, coi_M=wecc_cal.M)
    d_pf_wc, w_pf_wc = run_levy_pf_dae(sim_test_w["y_pmu"], sim_test_w["obs_mask"], wecc_cal, dt=0.02, n_particles=256, channel_scales=ch_scales_w)
    res_wc_pf = _evaluate_ens(d_pf_wc, w_pf_wc, sim_test_w["x_est_true"][..., 0], sim_test_w["x_est_true"][..., 1], obs_gen_w, hid_gen_w, pf_w_lat, coi_M=wecc_cal.M)

    # Stage 2: High-Dimensional Rare-Event IS Scaling on WECC-179 (D_fut=232) & NPCC-140 (D_fut=384)
    print(f"[ANDES Benchmark] Stage 2/2: Rare-event IS scaling on WECC-179 & NPCC-140 ({time.perf_counter()-t_start:.1f}s)...", flush=True)
    is_wecc = _run_rare_event_comparison(
        model_v16, wecc, obs_buses_w, "wecc179_29machine_179bus", log_innov_scale=None, seed=606,
        sim_kwargs=dict(alpha=1.45, brownian_sigma=0.030, levy_gamma=0.055, ibr_alpha=1.45, ibr_gamma=0.05, packet_drop_prob=0.12, init_angle_std=0.02, init_omega_std=0.0004),
    )
    print(f"[ANDES Benchmark] Rare-event WECC-179 done ({time.perf_counter()-t_start:.1f}s)", flush=True)

    npcc = build_npcc140_48machine_grid()
    obs_buses_npcc = tuple(int(x) for x in npcc.gen_buses[::3][:16].tolist()) + tuple(int(x) for x in npcc.ibr_buses[:4].tolist())
    is_npcc = _run_rare_event_comparison(
        model_v16, npcc, obs_buses_npcc, "npcc140_48machine_140bus", log_innov_scale=NPCC_LOG_INNOV_SCALE, seed=707,
        sim_kwargs=dict(alpha=1.45, brownian_sigma=0.030, levy_gamma=0.055, ibr_alpha=1.45, ibr_gamma=0.05, packet_drop_prob=0.12, init_angle_std=0.02, init_omega_std=0.0004),
    )
    print(f"[ANDES Benchmark] Rare-event NPCC-140 done ({time.perf_counter()-t_start:.1f}s)", flush=True)

    total_runtime_s = round(time.perf_counter() - t_start, 2)
    report = {
        "training_kundur_v16": {
            "initial_loss": round(init_l, 4),
            "final_loss": round(final_l, 4),
        },
        "wecc179_dae_dse_mismatch": {
            "meta": {
                "Nb": wecc.num_buses,
                "Ng": wecc.num_generators,
                "observed_gen_count": len(obs_gen_w),
                "hidden_gen_count": len(hid_gen_w),
                "observed_bus_count": len(obs_buses_w),
                "k_kron_trace_ratio": round(k_ratio, 2),
                "zs_harmonic_weight_scaled": round(2.50 / (k_ratio ** 2), 6),
                "active_p_weight_scaled": round(0.50 / (k_ratio ** 2), 6),
                "cov_p_weight_scaled": round(0.045 / (k_ratio ** 2), 6),
                "calib_stage2_active_p_weight_scaled": round(0.50 / (k_ratio ** 2), 6),
                "obs_scale_wecc": [round(x, 4) for x in obs_scale_w],
                "cov_use_pass2_infl": True,
                "self_cal_shift_deadzone": 0.0,
                "laplacian_weight_calib": 0.0,
                "reg_lambda_calib": round(0.01 * (k_ratio ** 2), 4),
            },
            "levy_pigno_v16_zero_shot": res_w_zs,
            "levy_pigno_v16_label_free_adapted": res_w_ft,
            "flow_matching_dae": res_w_fm,
            "huber_mhe_dae": res_w_mhe,
            "mcc_enkf_dae": res_w_mcc,
            "levy_pf_dae": res_w_pf,
            "calibrated_grid_baselines": {
                "flow_matching_dae": res_wc_fm,
                "huber_mhe_dae": res_wc_mhe,
                "mcc_enkf_dae": res_wc_mcc,
                "levy_pf_dae": res_wc_pf,
            },
        },
        "rare_event_is_scaling": {
            "wecc179_29machine": is_wecc,
            "npcc140_48machine": is_npcc,
        },
        "total_benchmark_runtime_s": total_runtime_s,
    }

    out_dir = _ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "wecc179_npcc140_benchmark.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
