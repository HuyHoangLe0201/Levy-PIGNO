"""Deterministic controlled ablation script for the IEEE TPWRS manuscript (results/paper_ablations.json)."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, Optional, Sequence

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
    run_defensive_cem_is_128,
    run_subset_simulation_128,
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


SIM_K4 = dict(alpha=1.40, brownian_sigma=0.025, levy_gamma=0.055, ibr_alpha=1.40, ibr_gamma=0.05, packet_drop_prob=0.10)
SIM_39 = dict(alpha=1.45, brownian_sigma=0.030, levy_gamma=0.055, ibr_alpha=1.45, ibr_gamma=0.05, packet_drop_prob=0.12)
SIM_68 = dict(alpha=1.45, brownian_sigma=0.030, levy_gamma=0.055, ibr_alpha=1.45, ibr_gamma=0.05, packet_drop_prob=0.10, init_angle_std=0.02, init_omega_std=0.0004)
import os
RARE_LOWP_LOG_SCALE = float(os.environ.get("RARE_LOWP_LOG_SCALE", "-8.10"))


def _eval_rare_ablation(
    model: LevyPIGNO,
    grid: PowerGridParameters,
    obs_buses: Sequence[int],
    label: str,
    seed: int,
    log_innov_scale: Optional[float] = None,
    mc_batches: int = 60,
    mc_batch_size: int = 2000,
    n_trials: int = 20,
    sim_kwargs: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    """Compare 5 CUEP BJP-IS control-variate variants at N=128 against 120,000-sample MC GT."""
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
            # Algorithm 1: condition on the reconstructed terminal state x_hat_K (posterior mean)
            torch.manual_seed(seed)
            out_rec = model(sim["y_pmu"], sim["obs_mask"], grid, num_samples_S=256, compute_fut=False)
            x_last = torch.stack(
                [
                    to_coi_coordinates(out_rec["delta_est"][:, :, -1, :].mean(dim=1), grid.M),
                    to_coi_coordinates(out_rec["omega_est"][:, :, -1, :].mean(dim=1), grid.M),
                ],
                dim=-1,
            )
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
        configs = {
            "bjp_no_cv": CUEPBigJumpMixtureIS(**base_kw, owen_zhou_cv=False, analytical_union_cv=False, coherent_double_union_cv=False),
            "bjp_w_minus_1_cv": CUEPBigJumpMixtureIS(**base_kw, owen_zhou_cv=True, analytical_union_cv=False, coherent_double_union_cv=False),
            "bjp_rank1_union_cv": CUEPBigJumpMixtureIS(
                **base_kw, owen_zhou_cv=True, analytical_union_cv=True, union_cv_tau=0.95, coherent_double_union_cv=False
            ),
            "bjp_rank1_union_cv_matched_tau1": CUEPBigJumpMixtureIS(
                **base_kw, owen_zhou_cv=True, analytical_union_cv=True, union_cv_tau=tau1_matched, coherent_double_union_cv=False
            ),
            "bjp_coherent_rank12_cv_v16": CUEPBigJumpMixtureIS(
                **base_kw, owen_zhou_cv=True, analytical_union_cv=True, union_cv_tau=0.95,
                coherent_double_union_cv=True, union_cv_tau_base=0.910, union_cv_tau_span=0.040,
                union_cv_tau_power=0.5, coherent_double_cv_tau=0.50,
            ),
        }

        out_variants = {}
        for name, sampler in configs.items():
            ests, ests_untrunc, ests_nocv, trunc_flags, ess_l, w1_l, log_errs = [], [], [], [], [], [], []
            for tr in range(n_trials):
                res = sampler.estimate_rare_event(model, grid, x_last, h_sum, num_is_samples=128, seed=100 + tr)
                p_m = float(res["p_instab_est"].item())
                p_untrunc = float(res.get("p_instab_est_untruncated", res["p_instab_est"]).item())
                p_nocv = float(res.get("p_instab_est_nocv", res["p_instab_est"]).item())
                trunc_f = bool(res.get("truncation_triggered", False))
                ests.append(p_m)
                ests_untrunc.append(p_untrunc)
                ests_nocv.append(p_nocv)
                log_errs.append(abs(math.log10(max(p_m, 1e-7)) - math.log10(max(p_true, 1e-7))))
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
            out_variants[name] = {
                "mean_p_est": round(mean_est, 6),
                "p_est_std": round(p_std, 6),
                "rel_rmse": round(rel_rmse, 6),
                "rel_rmse_untruncated": round(rel_rmse_untrunc, 6),
                "truncation_rate": round(sum(trunc_flags) / n_trials, 4),
                "log10_rel_error": round(log10_err, 6),
                "mean_abs_log10_ratio_per_trial": round(sum(log_errs) / n_trials, 6),
                "ess_over_128": round(sum(ess_l) / n_trials, 2),
                "tau_w1_error_s": round(sum(w1_l) / len(w1_l), 6) if len(w1_l) > 0 else None,
                "tau_w1_trials_used": len(w1_l),
            }
            if name == "bjp_coherent_rank12_cv_v16":
                mean_nc = sum(ests_nocv) / n_trials
                rrmse_nc = math.sqrt(sum((e - p_true) ** 2 for e in ests_nocv) / n_trials) / max(p_true, 1e-8)
                log_nc = abs(math.log10(max(mean_nc, 1e-7)) - math.log10(max(p_true, 1e-7)))
                out_variants["bjp_no_cv_2x64"] = {
                    "mean_p_est": round(mean_nc, 6),
                    "p_est_std": round(math.sqrt(sum((e - mean_nc) ** 2 for e in ests_nocv) / n_trials), 6),
                    "rel_rmse": round(rrmse_nc, 6),
                    "rel_rmse_untruncated": round(rrmse_nc, 6),
                    "truncation_rate": 0.0,
                    "log10_rel_error": round(log_nc, 6),
                    "ess_over_128": round(sum(ess_l) / n_trials, 2),
                }
    finally:
        with torch.no_grad():
            model.log_innov_scale.copy_(torch.tensor(orig_scale, device=model.log_innov_scale.device, dtype=model.log_innov_scale.dtype))

    return {
        "grid": label,
        "Ng": grid.num_generators,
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
        "variants": out_variants,
    }


def _eval_rare_regime_1e3(
    model: LevyPIGNO,
    grid: PowerGridParameters,
    obs_buses: Sequence[int],
    seed: int = 42,
    log_innov_scale: float = -7.8,
    mc_batches: int = 100,
    mc_batch_size: int = 2000,
    n_trials: int = 20,
    sim_kwargs: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    """Lower-probability (~1e-3) Kundur benchmark against 200,000-sample MC GT at equal N=128 budget."""
    sim = simulate_sparse_pmu_windows(
        grid, num_windows=1, window_steps_K=12, forecast_steps_Kf=8, observed_buses=obs_buses, seed=seed,
        **(sim_kwargs or {}),
    )
    orig_scale = float(model.log_innov_scale.item())
    try:
        with torch.no_grad():
            model.log_innov_scale.copy_(torch.tensor(log_innov_scale, device=model.log_innov_scale.device, dtype=model.log_innov_scale.dtype))
            _, h_sum, _ = model.encoder(sim["y_pmu"], sim["obs_mask"], grid)
            # Algorithm 1: condition on the reconstructed terminal state x_hat_K (posterior mean)
            torch.manual_seed(seed)
            out_rec = model(sim["y_pmu"], sim["obs_mask"], grid, num_samples_S=256, compute_fut=False)
            x_last = torch.stack(
                [
                    to_coi_coordinates(out_rec["delta_est"][:, :, -1, :].mean(dim=1), grid.M),
                    to_coi_coordinates(out_rec["omega_est"][:, :, -1, :].mean(dim=1), grid.M),
                ],
                dim=-1,
            )
            gt_ev, gt_tau = [], []
            gt_gen = torch.Generator(device=h_sum.device).manual_seed(seed + 9500)
            eval_helper = CUEPBigJumpMixtureIS(dt_pmu=0.02)
            for _ in range(mc_batches):
                z_mc = model.base_dist.sample(
                    (1, mc_batch_size, grid.num_generators * model.k_fut),
                    device=h_sum.device, dtype=h_sum.dtype, generator=gt_gen,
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

        samplers = {
            "full_space_is_128": CUEPBigJumpMixtureIS(tilted_nu=1.35, mode="full_space", dt_pmu=0.02),
            "fixed_subspace_v1_128": CUEPBigJumpMixtureIS(tilted_nu=1.35, subspace_rank_rc=4, mode="fixed_subspace", dt_pmu=0.02),
            "cuep_bjp_is_v16_ours_128": CUEPBigJumpMixtureIS(
                tilted_nu=1.35, shift_step=1.20, defensive_eta=0.70, mode="bjp_mixture",
                dimension_adaptive_scale=True, stratum_lhs_background=True,
                rank2_weight_fraction=0.25, generator_scaled_rank2=True, coherent_gen_boost=0.50,
                chord_probe_z=35.0, dimension_adaptive_rank2=True, single_gen_chord_probe=True,
                coherent_stride4_probe=True, coherent_temporal_decay=0.92, pebs_ray_blend=0.15,
                latent_tail_hazard=True, dimension_adaptive_shift=True, shift_dim_exponent=0.16,
                owen_zhou_cv=True, analytical_union_cv=True, union_cv_tau=0.95,
                coherent_double_union_cv=True, union_cv_tau_base=0.910, union_cv_tau_span=0.040,
                union_cv_tau_power=0.5, coherent_double_cv_tau=0.50, dt_pmu=0.02,
            ),
        }
        method_names = [
            "naive_mc_128",
            "full_space_is_128",
            "fixed_subspace_v1_128",
            "defensive_cem_is_128",
            "subset_simulation_128",
            "cuep_bjp_is_v16_ours_128",
        ]
        methods_out = {}
        for name in method_names:
            ests, ests_untrunc, trunc_flags, ess_list, wmax_list, lats, w1_list, log_errs = [], [], [], [], [], [], [], []
            for tr in range(n_trials):
                t0_m = time.perf_counter()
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
                        p_untrunc, trunc_f, ess_v, wmax_v, ev_w = p_m, False, 128.0, 1.0, ev_m
                elif name == "defensive_cem_is_128":
                    p_m, ess_v, wmax_v, tau_m, ev_m, w_ce = run_defensive_cem_is_128(
                        model, grid, x_last, h_sum, eval_helper, seed=100 + tr
                    )
                    p_untrunc, trunc_f, ev_w = p_m, False, ev_m * w_ce
                elif name == "subset_simulation_128":
                    p_m, tau_m, ev_m = run_subset_simulation_128(
                        model, grid, x_last, h_sum, eval_helper, seed=100 + tr
                    )
                    p_untrunc, trunc_f, ess_v, wmax_v, ev_w = p_m, False, float("nan"), 1.0, ev_m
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
                lats.append((time.perf_counter() - t0_m) * 1000.0)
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
            log_rel_err = abs(math.log10(max(mean_est, 1e-7)) - math.log10(max(p_true, 1e-7)))
            methods_out[name] = {
                "mean_p_est": round(mean_est, 6),
                "p_est_std": round(p_std, 6),
                "rel_rmse": round(rel_rmse, 6),
                "rel_rmse_untruncated": round(rel_rmse_untrunc, 6),
                "truncation_rate": round(sum(trunc_flags) / n_trials, 4),
                "log10_rel_error": round(log_rel_err, 6),
                "mean_abs_log10_ratio_per_trial": round(sum(log_errs) / n_trials, 6),
                "ess_over_128": (round(sum(ess_list) / n_trials, 2) if not any(math.isnan(e) for e in ess_list) else None),
                "max_weight": round(max(wmax_list), 3),
                "tau_w1_error_s": round(sum(w1_list) / len(w1_list), 6) if len(w1_list) > 0 else None,
                "tau_w1_trials_used": len(w1_list),
                "latency_ms": round(sum(lats) / n_trials, 2),
            }
    finally:
        with torch.no_grad():
            model.log_innov_scale.copy_(torch.tensor(orig_scale, device=model.log_innov_scale.device, dtype=model.log_innov_scale.dtype))

    return {
        "grid": "kundur_rare_1e3",
        "log_innov_scale": log_innov_scale,
        "mc_gt_samples": n_mc_total,
        "num_trials": n_trials,
        "p_instab_true_mc": round(p_true, 6),
        "mc_gt_se": round(mc_se, 6),
        "mc_gt_rel_se": round(mc_rel_se, 4),
        "mc_gt_log10_se": round(mc_log10_se, 4),
        "tau_bdry_true_s": round(tau_true, 4),
        "methods": methods_out,
    }


def _estimate_cross_ratio_direct(d_u: torch.Tensor, dt: float) -> Dict[str, float]:
    """Invert Eq. (9) empirical U-statistic cross-ratio & amplitude directly on innovation tensor [B,S,K,Ng]."""
    with torch.no_grad():
        flat = d_u.detach().reshape(-1, d_u.shape[-1]).to(torch.float64)
        n_samp = flat.shape[0]
        q_emp = torch.quantile(flat.abs(), 0.52, dim=0, keepdim=True).clamp(min=1e-4)
        u_piv = torch.linspace(0.22, 0.58, 16, device=flat.device, dtype=torch.float64)

        def _ustat_psi(mult: float) -> torch.Tensor:
            ph = (mult * u_piv).view(-1, 1, 1) * (flat / q_emp).unsqueeze(0)
            re = torch.mean(torch.cos(ph), dim=1)
            im = torch.mean(torch.sin(ph), dim=1)
            mag_sq = torch.clamp((n_samp * (re * re + im * im) - 1.0) / max(1.0, float(n_samp - 1)), min=0.02)
            return -0.5 * torch.log(mag_sq)

        psi_1 = _ustat_psi(1.0)
        psi_15 = _ustat_psi(1.5)
        psi_2 = _ustat_psi(2.0)
        a2_15 = torch.clamp(2.25 * psi_1 - psi_15, min=1e-5)
        a2_20 = torch.clamp(4.0 * psi_1 - psi_2, min=1e-5)
        r_min = (4.0 - (2.0 ** 1.01)) / (2.25 - (1.5 ** 1.01))
        r_max = (4.0 - (2.0 ** 1.99)) / (2.25 - (1.5 ** 1.99))
        emp_ratio = torch.clamp(torch.mean(a2_20) / torch.clamp(torch.mean(a2_15), min=1e-5), min=r_min, max=r_max)

        lo, hi = 1.01, 1.99
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            r_mid = (4.0 - (2.0 ** mid)) / max(1e-8, 2.25 - (1.5 ** mid))
            if r_mid < float(emp_ratio.item()):
                lo = mid
            else:
                hi = mid
        a_hat = 0.5 * (lo + hi)
        u_phys = (u_piv.view(-1, 1) / q_emp).clamp(min=1e-5)
        denom = max(1e-6, (2.25 - (1.5 ** a_hat)) * dt)
        gam_est = float(torch.median(((a2_15 / denom) ** (1.0 / a_hat)) / u_phys).item())
    return {"alpha_hat": round(a_hat, 3), "gamma_hat": round(gam_est, 4)}


def _estimate_multifreq_ecf(d_u: torch.Tensor, dt: float) -> Dict[str, float]:
    """Fit weighted nonlinear ECF log-modulus psi(u) ~ dt*(gamma^alpha*|u|^alpha + b*u^2) baseline."""
    with torch.no_grad():
        flat = d_u.detach().reshape(-1, d_u.shape[-1]).to(torch.float64)
        n_samp = flat.shape[0]
        q_emp = torch.quantile(flat.abs(), 0.52, dim=0, keepdim=True).clamp(min=1e-4)
        u_piv = torch.linspace(0.22, 0.90, 20, device=flat.device, dtype=torch.float64)
        ph = u_piv.view(-1, 1, 1) * (flat / q_emp).unsqueeze(0)
        re = torch.mean(torch.cos(ph), dim=1)
        im = torch.mean(torch.sin(ph), dim=1)
        mag_sq = torch.clamp((n_samp * (re * re + im * im) - 1.0) / max(1.0, float(n_samp - 1)), min=0.02)
        psi_obs = (-0.5 * torch.log(mag_sq))  # [U, Ng]
        u_phys = u_piv.view(-1, 1) / q_emp

        best_loss = float("inf")
        best_a, best_g = 1.5, 0.10
        a_grid = torch.linspace(1.05, 1.95, 37, device=flat.device, dtype=torch.float64)
        for a_val in a_grid:
            a_f = float(a_val.item())
            x1 = dt * (u_phys ** a_f)
            x2 = dt * (u_phys ** 2)
            # Closed-form bounded 2-param NNLS per alpha across nodes pooled
            x1_f, x2_f, y_f = x1.reshape(-1), x2.reshape(-1), psi_obs.reshape(-1)
            g11 = torch.dot(x1_f, x1_f) + 1e-12
            g12 = torch.dot(x1_f, x2_f)
            g22 = torch.dot(x2_f, x2_f) + 1e-12
            det = max(float((g11 * g22 - g12 * g12).item()), 1e-12)
            r1, r2 = torch.dot(x1_f, y_f), torch.dot(x2_f, y_f)
            c1 = max(0.0, float(((g22 * r1 - g12 * r2) / det).item()))
            c2 = max(0.0, float(((g11 * r2 - g12 * r1) / det).item()))
            pred = c1 * x1_f + c2 * x2_f
            loss = float(torch.mean((pred - y_f) ** 2).item())
            if loss < best_loss:
                best_loss = loss
                best_a = a_f
                best_g = (max(c1, 1e-12)) ** (1.0 / a_f)
    return {"alpha_hat": round(best_a, 3), "gamma_hat": round(best_g, 4)}


def _eval_identification_diagnostics(
    model_kundur: LevyPIGNO,
    crit_kundur: LabelFreeVariationalSwingLoss,
    grid4: PowerGridParameters,
    sim4: Dict[str, torch.Tensor],
    model_39_adapted: LevyPIGNO,
    grid39_cal: PowerGridParameters,
    sim39_test: Dict[str, torch.Tensor],
    obs_gen39: Sequence[int],
    hid_gen39: Sequence[int],
) -> Dict[str, object]:
    """Compare Oracle true vs Reconstructed innovations + Multifreq ECF + Unmonitored IBR stress test."""
    results = {}
    for name, mod, gr, sim_d in (
        ("kundur", model_kundur, grid4, sim4),
        ("ieee39_adapted", model_39_adapted, grid39_cal, sim39_test),
    ):
        with torch.no_grad():
            out = mod(sim_d["y_pmu"], sim_d["obs_mask"], gr, num_samples_S=12, compute_fut=False)
            d_u_hat = out["du_est"]
            a_head = float(out["alpha_hat"].mean().item())
            g_head = float(out["gamma_hat"].mean().item())

            d_true = sim_d["x_est_true"][..., 0].unsqueeze(1)
            w_true = sim_d["x_est_true"][..., 1].unsqueeze(1)
            zeros = torch.zeros_like(d_true)
            d_u_true, _ = crit_kundur.compute_integrated_swing_innovations(d_true, w_true, zeros, gr, dt=0.02)

            results[name] = {
                "cross_ratio_oracle_true_innov": _estimate_cross_ratio_direct(d_u_true, 0.02),
                "cross_ratio_reconstructed_innov": _estimate_cross_ratio_direct(d_u_hat, 0.02),
                "multifreq_ecf_oracle_true_innov": _estimate_multifreq_ecf(d_u_true, 0.02),
                "multifreq_ecf_reconstructed_innov": _estimate_multifreq_ecf(d_u_hat, 0.02),
                "operator_head_output": {"alpha_hat": round(a_head, 3), "gamma_hat": round(g_head, 4)},
            }

    # Unmonitored IBR stress test on IEEE-39: mask out monitored IBR buses (3 and 15) -> 0 monitored IBRs
    mask_no_ibr = sim39_test["obs_mask"].clone()
    y_no_ibr = sim39_test["y_pmu"].clone()
    ibr_set = set(int(b) for b in grid39_cal.ibr_buses.tolist())
    for b in ibr_set:
        mask_no_ibr[:, :, b, :] = 0.0
        y_no_ibr[:, :, b, :] = 0.0
    sim39_no_ibr = {**sim39_test, "y_pmu": y_no_ibr, "obs_mask": mask_no_ibr}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        dse_no_ibr = evaluate_pigno(model_39_adapted, sim39_no_ibr, grid39_cal, obs_gen39, hid_gen39, num_samples_S=256)
    results["ieee39_unmonitored_ibr_stress"] = dse_no_ibr
    return results


def _eval_physical_stability_validation(
    model_kundur: LevyPIGNO,
    model_39_adapted: LevyPIGNO,
    grid4: PowerGridParameters,
    grid39_cal: PowerGridParameters,
    sim4_test: Dict[str, torch.Tensor],
    sim39_test: Dict[str, torch.Tensor],
    obs_buses4: Sequence[int],
    obs_buses39: Sequence[int],
) -> Dict[str, object]:
    """Validate B>=1 screening against extended 1.20s physical LoS and compare estimated vs oracle x_K."""
    eval_helper = CUEPBigJumpMixtureIS(dt_pmu=0.02)
    out = {}
    for label, gr, obs_b, iang, iw, lg_v, a_v, s_v in (
        ("kundur", grid4, obs_buses4, 0.50, 0.018, 0.08, 1.40, 0.025),
        ("ieee39", grid39_cal, obs_buses39, 0.17, 0.0055, 0.055, 1.45, 0.030),
    ):
        s_val = simulate_sparse_pmu_windows(
            gr, num_windows=300, window_steps_K=0, forecast_steps_Kf=60, dt_pmu=0.02,
            alpha=a_v, brownian_sigma=s_v, levy_gamma=lg_v, ibr_alpha=a_v, ibr_gamma=0.05,
            observed_buses=obs_b, init_angle_std=iang, init_omega_std=iw, seed=777,
        )
        d_f = s_val["x_fut_true"][..., 0]
        w_f = s_val["x_fut_true"][..., 1]
        spread = d_f.max(dim=-1).values - d_f.min(dim=-1).values
        los = spread.max(dim=-1).values > math.pi
        _, ev8, tau8 = eval_helper._evaluate_boundary_crossing(d_f[:, :8, :], w_f[:, :8, :], gr)
        tp = int(((ev8 > 0.5) & los).sum().item())
        fp = int(((ev8 > 0.5) & (~los)).sum().item())
        fn = int(((ev8 <= 0.5) & los).sum().item())
        tn = int(((ev8 <= 0.5) & (~los)).sum().item())

        # Lead time: first step where spread > pi minus first step where B >= 1 on TP trajectories
        tp_mask = (ev8 > 0.5) & los
        lead_steps = []
        if tp_mask.any():
            for idx in torch.nonzero(tp_mask, as_tuple=False).squeeze(-1).tolist():
                cross_k = int(round(float(tau8[idx].item()) / 0.02))
                los_k = int(torch.nonzero(spread[idx] > math.pi, as_tuple=False)[0].item()) + 1
                lead_steps.append(max(0, los_k - cross_k))

        out[label] = {
            "num_trajectories": 300,
            "horizon_steps_short": 8,
            "horizon_steps_physical": 60,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "sensitivity": round(tp / max(1, tp + fn), 4),
            "specificity": round(tn / max(1, tn + fp), 4),
            "false_alarm_rate": round(fp / max(1, tn + fp), 4),
            "missed_instability_rate": round(fn / max(1, tp + fn), 4),
            "mean_lead_time_s": round((sum(lead_steps) / len(lead_steps)) * 0.02, 4) if lead_steps else None,
        }

    # End-to-end assessment directly from reconstructed posterior x_K_hat (NO log_innov_scale override!)
    bjp_v16 = CUEPBigJumpMixtureIS(
        tilted_nu=1.35, shift_step=1.20, defensive_eta=0.70, mode="bjp_mixture",
        dimension_adaptive_scale=True, stratum_lhs_background=True,
        rank2_weight_fraction=0.25, generator_scaled_rank2=True, coherent_gen_boost=0.50,
        chord_probe_z=35.0, dimension_adaptive_rank2=True, single_gen_chord_probe=True,
        coherent_stride4_probe=True, coherent_temporal_decay=0.92, pebs_ray_blend=0.15,
        latent_tail_hazard=True, dimension_adaptive_shift=True, shift_dim_exponent=0.16,
        owen_zhou_cv=True, analytical_union_cv=True, union_cv_tau=0.95,
        coherent_double_union_cv=True, union_cv_tau_base=0.910, union_cv_tau_span=0.040,
        union_cv_tau_power=0.5, coherent_double_cv_tau=0.50, dt_pmu=0.02,
    )
    xk_cmp = {}
    for label, mod, gr, sim_d, obs_b, w_i, a_ibr in (
        ("kundur", model_kundur, grid4, sim4_test, obs_buses4, 0, 1.40),
        ("ieee39", model_39_adapted, grid39_cal, sim39_test, obs_buses39, 2, 1.45),
    ):
        with torch.no_grad():
            y_w = sim_d["y_pmu"][w_i : w_i + 1]
            m_w = sim_d["obs_mask"][w_i : w_i + 1]
            out_dse = mod(y_w, m_w, gr, num_samples_S=256, compute_fut=False)
            _, h_sum, _ = mod.encoder(y_w, m_w, gr)
            x_post = torch.stack(
                [out_dse["delta_est"][:1, :16, -1, :], out_dse["omega_est"][:1, :16, -1, :]],
                dim=-1,
            )  # [1, 16, Ng, 2]
            xk_hat = torch.stack(
                [out_dse["delta_est"][:1, :, -1, :].mean(dim=1), out_dse["omega_est"][:1, :, -1, :].mean(dim=1)],
                dim=-1,
            )
            xk_oracle = sim_d["x_est_true"][w_i : w_i + 1, -1, :, :].clone()
            # Oracle state expressed in the estimator's COI frame
            xk_oracle[..., 0] = to_coi_coordinates(xk_oracle[..., 0], gr.M)
            xk_oracle[..., 1] = to_coi_coordinates(xk_oracle[..., 1], gr.M)
            a_id = out_dse["alpha_hat"][0].detach()
            s_id = out_dse["sigma_hat"][0].detach()
            g_id = out_dse["gamma_hat"][0].detach()
        est_hat = [float(bjp_v16.estimate_rare_event(mod, gr, xk_hat, h_sum, num_is_samples=128, seed=900 + tr)["p_instab_est"].item()) for tr in range(20)]
        est_ora = [float(bjp_v16.estimate_rare_event(mod, gr, xk_oracle, h_sum, num_is_samples=128, seed=900 + tr)["p_instab_est"].item()) for tr in range(20)]
        marg_res = bjp_v16.estimate_marginal_rare_event(mod, gr, x_post, h_sum, num_is_per_post=64, seed=950)
        # 50k MC GT on the learned forecast law (no override) from both xk_hat & xk_oracle + 2000 physical DAE runs
        with torch.no_grad():
            mc_h, mc_o = [], []
            g_h = torch.Generator(device=h_sum.device).manual_seed(9901)
            for _ in range(25):
                zh = mod.base_dist.sample((1, 2000, gr.num_generators * mod.k_fut), device=h_sum.device, dtype=h_sum.dtype, generator=g_h)
                dh, wh, _ = mod.forward_fut(zh, xk_hat, h_sum, gr)
                _, evh, _ = eval_helper._evaluate_boundary_crossing(dh.squeeze(0), wh.squeeze(0), gr)
                mc_h.append(evh)
                do, wo, _ = mod.forward_fut(zh, xk_oracle, h_sum, gr)
                _, evo, _ = eval_helper._evaluate_boundary_crossing(do.squeeze(0), wo.squeeze(0), gr)
                mc_o.append(evo)
            p_mc_h = float(torch.cat(mc_h).mean().item())
            p_mc_o = float(torch.cat(mc_o).mean().item())

            # Exact 60Hz physical DAE trajectories initialized at oracle x_K driven by identified (alpha_hat, sigma_hat, gamma_hat)
            from levy_pigno_dse.power_grid_levy_sde import _sample_cms_symmetric_stable, compute_terminal_pmu_observables
            g_dae = torch.Generator(device=h_sum.device).manual_seed(9801)
            n_dae, sub_n = 2000, 4
            dt_sub = 0.02 / sub_n
            d_d = xk_oracle[0, :, 0].unsqueeze(0).expand(n_dae, -1).clone()
            w_d = xk_oracle[0, :, 1].unsqueeze(0).expand(n_dae, -1).clone()
            n_ibr = gr.ibr_buses.numel() if gr.ibr_buses is not None else 0
            df_list, wf_list = [], []
            for _ in range(mod.k_fut):
                # Converter bursts held over the PMU interval (substep-invariant, matches the simulator)
                i_re = (0.05 * _sample_cms_symmetric_stable((n_dae, n_ibr), a_ibr, generator=g_dae, device=d_d.device, dtype=d_d.dtype) * (0.02 ** (1.0 / a_ibr))) if n_ibr > 0 else None
                i_im = (0.025 * _sample_cms_symmetric_stable((n_dae, n_ibr), a_ibr, generator=g_dae, device=d_d.device, dtype=d_d.dtype) * (0.02 ** (1.0 / a_ibr))) if n_ibr > 0 else None
                for _ in range(sub_n):
                    _, p_e = compute_terminal_pmu_observables(d_d, gr, i_ibr_re=i_re, i_ibr_im=i_im)
                    dw = torch.randn((n_dae, gr.num_generators), generator=g_dae, device=d_d.device, dtype=d_d.dtype) * math.sqrt(dt_sub)
                    dl = _sample_cms_symmetric_stable((n_dae, gr.num_generators), a_id.unsqueeze(0), generator=g_dae, device=d_d.device, dtype=d_d.dtype) * (dt_sub ** (1.0 / a_id.unsqueeze(0)))
                    w_d = to_coi_coordinates(w_d + ((gr.P_m - p_e - gr.D * w_d) / gr.M) * dt_sub + (s_id / gr.M) * dw + (g_id / gr.M) * dl, gr.M)
                    d_d = to_coi_coordinates(d_d + gr.omega_0 * w_d * dt_sub, gr.M)
                df_list.append(d_d)
                wf_list.append(w_d)
            _, ev_dae, _ = eval_helper._evaluate_boundary_crossing(torch.stack(df_list, dim=1), torch.stack(wf_list, dim=1), gr)
            p_dae_phys = float(ev_dae.mean().item())
        m_hat = sum(est_hat) / 20.0
        m_ora = sum(est_ora) / 20.0
        xk_cmp[label] = {
            "window_index": int(w_i),
            "log_innov_scale_unmodified": round(float(mod.log_innov_scale.item()), 4),
            "p_mc_50k_reconstructed_xK": round(p_mc_h, 6),
            "p_mc_50k_oracle_xK": round(p_mc_o, 6),
            "p_physical_dae_2k_identified": round(p_dae_phys, 6),
            "p_is_mean_reconstructed_xK": round(m_hat, 6),
            "p_is_marginal_posterior_xK": round(float(marg_res["p_instab_marginal"].item()), 6),
            "p_is_mean_oracle_xK": round(m_ora, 6),
            "rel_gap_reconstructed_vs_oracle": round(abs(m_hat - m_ora) / max(m_ora, 1e-6), 4),
        }
    out["estimated_vs_oracle_xK"] = xk_cmp
    return out


def main() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(42)

    grid4 = build_kundur_4machine_grid()
    obs_buses4 = (0, 2)
    sim_train4 = simulate_sparse_pmu_windows(
        grid4, num_windows=48, window_steps_K=12, forecast_steps_Kf=8,
        dt_pmu=0.02, alpha=1.40, brownian_sigma=0.025, levy_gamma=0.055,
        ibr_alpha=1.40, ibr_gamma=0.05, observed_buses=obs_buses4,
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
        laplace_active_p_weight=0.50, laplace_reactive_q_weight=0.15, laplace_cov_p_weight=0.045,
        init_sigma_scale=1.00, laplace_pass2_sigma_y=0.0135,
        laplace_mismatch_infl_weight=1.0, laplace_residual_noise_floor=0.0135,
        laplace_spectral_pass2=True, laplace_pass2_cal_sigma_0=0.35, laplace_pass2_cal_fisher_ref=4.0,
        laplace_zs_harmonic_weight=2.50, laplace_equipartition_prior=True, laplace_homotopy_thresh=0.35,
        laplace_self_cal_shift_deadzone=0.22, laplace_self_cal_shift_scale=0.035,
        laplace_self_cal_dirichlet_weight=0.025, laplace_self_cal_reg_weight=0.005, laplace_self_cal_iters=8,
        laplace_bdry_inertia_cap=13.5, init_excess_slope=22.0,
    )
    crit4 = LabelFreeVariationalSwingLoss(
        obs_nu=3.0, obs_scale=0.026, num_freqs_U=24, max_freq=180.0,
        lambda_obs=1.0, lambda_lk_batch=50.0, lambda_entropy=1.0, lambda_corr_reg=0.5,
        lambda_fut=0.4, blind_levy=True, enable_pivot_loss=True,
    )
    init_l, final_l = train_pigno(
        model_base, crit4, sim_train4["y_pmu"], sim_train4["obs_mask"], grid4,
        steps=40, batch_size=10, lr=3.2e-3, num_samples_S=4, obs_scale_target=0.026,
    )

    # M4 ablation: pure L_ECF without quantile-matching pivot loss (enable_pivot_loss=False)
    torch.manual_seed(42)
    model_nopiv = LevyPIGNO(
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
    crit4_nopiv = LabelFreeVariationalSwingLoss(
        obs_nu=3.0, obs_scale=0.026, num_freqs_U=24, max_freq=180.0,
        lambda_obs=1.0, lambda_lk_batch=50.0, lambda_entropy=1.0, lambda_corr_reg=0.5,
        lambda_fut=0.4, blind_levy=True, enable_pivot_loss=False,
    )
    train_pigno(
        model_nopiv, crit4_nopiv, sim_train4["y_pmu"], sim_train4["obs_mask"], grid4,
        steps=40, batch_size=10, lr=3.2e-3, num_samples_S=4, obs_scale_target=0.026,
    )

    # IEEE-39 mismatch protocol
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
        reg_lambda=0.01, num_iters=10, laplacian_weight=0.022, reactive_q_weight=0.05,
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

    # Zero-shot variants (evaluated at S=256)
    for tag, dz, bcap, slp in (
        ("zs_no_self_cal", 10.0, None, 9.0),
        ("zs_self_cal_uncapped", 0.22, None, 9.0),
        ("zs_self_cal_capped_s90", 0.22, 13.5, 9.0),
        ("zs_full_v16", 0.22, 13.5, 22.0),
    ):
        m_z = copy.deepcopy(model_base)
        m_z.encoder.laplace_self_cal_shift_deadzone = dz
        m_z.encoder.laplace_bdry_inertia_cap = bcap
        m_z.init_excess_slope = slp
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            ieee39_dse_ablations[tag] = evaluate_pigno(m_z, sim_test39, grid39_mis, obs_gen39, hid_gen39, num_samples_S=256)

    # Adapted variants
    crit_39 = LabelFreeVariationalSwingLoss(
        obs_nu=3.0, obs_scale=0.030, num_freqs_U=20, max_freq=180.0,
        lambda_obs=1.0, lambda_lk_batch=35.0, lambda_entropy=1.0, lambda_corr_reg=2.0,
        lambda_fut=0.0, blind_levy=True, enable_pivot_loss=True,
    )
    for tag, cal_grid, bcap, slp in (
        ("ad_no_deinj_uncapped_s90", grid39_cal_nodeinj, None, 9.0),
        ("ad_deinj_uncapped_s90", grid39_cal_deinj, None, 9.0),
        ("ad_deinj_capped_s90", grid39_cal_deinj, 13.5, 9.0),
        ("ad_full_v16", grid39_cal_deinj, 13.5, 22.0),
    ):
        m_a = copy.deepcopy(model_base)
        m_a.encoder.laplace_bdry_inertia_cap = bcap
        m_a.init_excess_slope = slp
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            adapt_pigno_mismatch(
                m_a, crit_39, sim_train39["y_pmu"], sim_train39["obs_mask"], cal_grid,
                steps=12, batch_size=8, lr=4e-4, num_samples_S=6, obs_scale_target=0.030,
            )
            ieee39_dse_ablations[tag] = evaluate_pigno(m_a, sim_test39, cal_grid, obs_gen39, hid_gen39, num_samples_S=256)

        if tag == "ad_full_v16":
            model_39_adapted = m_a

    # M4 no-pivot IEEE-39 adapted model
    crit_39_nopiv = LabelFreeVariationalSwingLoss(
        obs_nu=3.0, obs_scale=0.030, num_freqs_U=20, max_freq=180.0,
        lambda_obs=1.0, lambda_lk_batch=35.0, lambda_entropy=1.0, lambda_corr_reg=2.0,
        lambda_fut=0.0, blind_levy=True, enable_pivot_loss=False,
    )
    m39_nopiv = copy.deepcopy(model_nopiv)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        adapt_pigno_mismatch(
            m39_nopiv, crit_39_nopiv, sim_train39["y_pmu"], sim_train39["obs_mask"], grid39_cal_deinj,
            steps=12, batch_size=8, lr=4e-4, num_samples_S=6, obs_scale_target=0.030,
        )

    grid68 = build_ieee68_16machine_grid()
    rare_abl = {
        "kundur": _eval_rare_ablation(model_base, grid4, obs_buses4, "kundur_4machine_11bus", seed=42, log_innov_scale=None, sim_kwargs=SIM_K4),
        "ieee39": _eval_rare_ablation(model_base, grid39, obs_buses39, "ieee39_10machine_39bus", seed=303, log_innov_scale=None, sim_kwargs=SIM_39),
        "ieee68": _eval_rare_ablation(model_base, grid68, (52, 56, 60, 64, 67, 8, 26), "ieee68_16machine_68bus", seed=505, log_innov_scale=None, sim_kwargs=SIM_68),
    }

    sim_test4 = simulate_sparse_pmu_windows(
        grid4, num_windows=16, window_steps_K=12, forecast_steps_Kf=8,
        dt_pmu=0.02, alpha=1.40, brownian_sigma=0.025, levy_gamma=0.055,
        ibr_alpha=1.40, ibr_gamma=0.05, observed_buses=obs_buses4,
        packet_drop_prob=0.10, bad_data_prob=0.05, bad_data_scale=8.0, meas_noise_std=0.008, seed=99,
    )
    rare_1e3 = _eval_rare_regime_1e3(model_base, grid4, obs_buses4, seed=42, log_innov_scale=RARE_LOWP_LOG_SCALE, sim_kwargs=SIM_K4)
    id_diag = _eval_identification_diagnostics(
        model_base, crit4, grid4, sim_test4, model_39_adapted, grid39_cal_deinj, sim_test39, obs_gen39, hid_gen39
    )
    with torch.no_grad():
        rk_full = evaluate_pigno(model_base, sim_test4, grid4, obs_buses4, hid_buses=(1, 3), num_samples_S=256)
        rk_nopiv = evaluate_pigno(model_nopiv, sim_test4, grid4, obs_buses4, hid_buses=(1, 3), num_samples_S=256)
        r39_full = ieee39_dse_ablations["ad_full_v16"]
        r39_nopiv = evaluate_pigno(m39_nopiv, sim_test39, grid39_cal_deinj, obs_gen39, hid_gen39, num_samples_S=256)
    id_diag["pivot_loss_ablation"] = {
        "kundur_with_pivot": {"alpha_hat": rk_full["alpha_hat_mean"], "gamma_hat": rk_full["gamma_hat_mean"], "hid_rmse": rk_full["hidden_angle_rmse_rad"]},
        "kundur_no_pivot_pure_lecf": {"alpha_hat": rk_nopiv["alpha_hat_mean"], "gamma_hat": rk_nopiv["gamma_hat_mean"], "hid_rmse": rk_nopiv["hidden_angle_rmse_rad"]},
        "ieee39_with_pivot": {"alpha_hat": r39_full["alpha_hat_mean"], "gamma_hat": r39_full["gamma_hat_mean"], "hid_rmse": r39_full["hidden_angle_rmse_rad"]},
        "ieee39_no_pivot_pure_lecf": {"alpha_hat": r39_nopiv["alpha_hat_mean"], "gamma_hat": r39_nopiv["gamma_hat_mean"], "hid_rmse": r39_nopiv["hidden_angle_rmse_rad"]},
    }
    phys_val = _eval_physical_stability_validation(
        model_base, model_39_adapted, grid4, grid39_cal_deinj, sim_test4, sim_test39, obs_buses4, obs_buses39
    )

    report = {
        "kundur_loss": {"initial_loss": round(init_l, 4), "final_loss": round(final_l, 4)},
        "ieee39_calibration_eq_rmse_rad": {
            "before": round(eq_before, 4),
            "after_no_deinject_ibr": round(eq_nodeinj, 4),
            "after_deinject_ibr_v16": round(eq_deinj, 4),
        },
        "ieee39_dse_ablations": ieee39_dse_ablations,
        "rare_event_cv_ablations": rare_abl,
        "rare_regime_1e3": rare_1e3,
        "identification_diagnostics": id_diag,
        "physical_stability_validation": phys_val,
        "runtime_s": round(time.perf_counter() - t0, 2),
    }
    out_path = _ROOT / "results" / "paper_ablations.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
