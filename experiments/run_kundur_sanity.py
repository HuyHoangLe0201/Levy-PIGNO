"""Kundur 4-machine 11-bus DAE mini-batch sanity training & held-out Bayes calibration check (Levy-PIGNO v16)."""

from __future__ import annotations

from pathlib import Path
import sys
import time
import yaml
import torch

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from levy_pigno_dse import (
    CUEPBigJumpMixtureIS,
    LabelFreeVariationalSwingLoss,
    LevyPIGNO,
    build_kundur_4machine_grid,
    simulate_sparse_pmu_windows,
)


def main() -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    torch.manual_seed(cfg["seed"])
    grid = build_kundur_4machine_grid()
    g_cfg = cfg["grid"]
    s_cfg = cfg["stochastic_disturbance"]
    m_cfg = cfg["model"]
    t_cfg = cfg["training"]
    is_cfg = cfg["rare_event_is"]

    sim_train = simulate_sparse_pmu_windows(
        grid=grid,
        num_windows=96,
        window_steps_K=g_cfg["window_steps_K"],
        forecast_steps_Kf=g_cfg["forecast_steps_Kf"],
        dt_pmu=g_cfg["dt_pmu"],
        alpha=s_cfg["levy_alpha"],
        brownian_sigma=s_cfg["brownian_sigma"],
        levy_gamma=s_cfg["levy_gamma"],
        ibr_alpha=s_cfg["ibr_alpha"],
        ibr_gamma=s_cfg["ibr_gamma"],
        observed_buses=g_cfg["observed_pmu_buses"],
        packet_drop_prob=g_cfg["pmu_packet_drop_prob"],
        bad_data_prob=g_cfg["pmu_bad_data_prob"],
        bad_data_scale=g_cfg["bad_data_scale"],
        meas_noise_std=g_cfg["meas_noise_std"],
        seed=cfg["seed"],
    )
    sim_test = simulate_sparse_pmu_windows(
        grid=grid,
        num_windows=16,
        window_steps_K=g_cfg["window_steps_K"],
        forecast_steps_Kf=g_cfg["forecast_steps_Kf"],
        dt_pmu=g_cfg["dt_pmu"],
        alpha=s_cfg["levy_alpha"],
        brownian_sigma=s_cfg["brownian_sigma"],
        levy_gamma=s_cfg["levy_gamma"],
        ibr_alpha=s_cfg["ibr_alpha"],
        ibr_gamma=s_cfg["ibr_gamma"],
        observed_buses=g_cfg["observed_pmu_buses"],
        packet_drop_prob=g_cfg["pmu_packet_drop_prob"],
        bad_data_prob=g_cfg["pmu_bad_data_prob"],
        bad_data_scale=g_cfg["bad_data_scale"],
        meas_noise_std=g_cfg["meas_noise_std"],
        seed=101,
    )

    model = LevyPIGNO(
        grid=grid,
        window_steps_K=g_cfg["window_steps_K"],
        forecast_steps_Kf=g_cfg["forecast_steps_Kf"],
        encoder_hidden_dim=m_cfg["encoder_hidden_dim"],
        gat_heads=m_cfg["gat_heads"],
        gat_layers=m_cfg["gat_layers"],
        cauchy_scale=m_cfg["robust_attention_cauchy_scale"],
        coupling_layers=m_cfg["coupling_layers"],
        coupling_hidden_dim=m_cfg["coupling_hidden_dim"],
        coupling_scale_bound=m_cfg["coupling_scale_bound"],
        mixture_nu=m_cfg["mixture_student_t_nu"],
        mixture_pi=m_cfg["mixture_pi"],
        model_correction_bound=m_cfg["model_correction_bound"],
        dt_pmu=g_cfg["dt_pmu"],
        spatial_coupling_layers=m_cfg["spatial_kirchhoff_coupling_layers"],
        spatial_beta_bound=m_cfg["spatial_beta_bound"],
        spatial_scale_bound=m_cfg["anisotropic_spatial_scale_bound"],
        antithetic_sampling=m_cfg["antithetic_sampling"],
        parity_tail_isometry=m_cfg["parity_tail_isometry"],
        tail_isometry_radius=m_cfg["tail_isometry_radius"],
        est_odd_translation_only=m_cfg.get("est_odd_translation_only", True),
        init_odd_translation_only=m_cfg.get("init_odd_translation_only", True),
        laplace_sigma_u=m_cfg.get("laplace_sigma_u", 0.06),
        laplace_jump_scale=m_cfg.get("laplace_jump_scale", 0.09),
        laplace_sigma_0=m_cfg.get("laplace_sigma_0", 0.54),
        laplace_sigma_high=m_cfg.get("laplace_sigma_high", 1.60),
        laplace_fisher_ref=m_cfg.get("laplace_fisher_ref", 300.0),
        laplace_active_p_weight=m_cfg.get("laplace_active_p_weight", 0.50),
        laplace_reactive_q_weight=m_cfg.get("laplace_reactive_q_weight", 0.0),
        laplace_cov_p_weight=m_cfg.get("laplace_cov_p_weight", 0.045),
        parity_boundary_weight=m_cfg.get("parity_boundary_weight", 0.25),
        init_sigma_scale=m_cfg.get("init_sigma_scale", 1.00),
        laplace_pass2_sigma_y=m_cfg.get("laplace_pass2_sigma_y", 0.0135),
        laplace_mismatch_infl_weight=m_cfg.get("laplace_mismatch_infl_weight", 1.0),
        laplace_residual_noise_floor=m_cfg.get("laplace_residual_noise_floor", 0.0135),
        laplace_spectral_pass2=m_cfg.get("laplace_spectral_pass2", True),
        laplace_pass2_cal_sigma_0=m_cfg.get("laplace_pass2_cal_sigma_0", 0.75),
        laplace_pass2_cal_fisher_ref=m_cfg.get("laplace_pass2_cal_fisher_ref", 4.0),
        laplace_zs_harmonic_weight=m_cfg.get("laplace_zs_harmonic_weight", 2.50),
        laplace_equipartition_prior=m_cfg.get("laplace_equipartition_prior", True),
        laplace_homotopy_thresh=m_cfg.get("laplace_homotopy_thresh", 0.35),
        laplace_self_cal_shift_deadzone=m_cfg.get("laplace_self_cal_shift_deadzone", 0.175),
        laplace_self_cal_shift_scale=m_cfg.get("laplace_self_cal_shift_scale", 0.035),
        laplace_self_cal_dirichlet_weight=m_cfg.get("laplace_self_cal_dirichlet_weight", 0.025),
        laplace_self_cal_reg_weight=m_cfg.get("laplace_self_cal_reg_weight", 0.005),
        laplace_self_cal_iters=m_cfg.get("laplace_self_cal_iters", 8),
        laplace_bdry_inertia_cap=m_cfg.get("laplace_bdry_inertia_cap", 13.5),
        init_excess_slope=m_cfg.get("init_excess_slope", 7.4),
    )
    criterion = LabelFreeVariationalSwingLoss(
        obs_nu=t_cfg["student_t_obs_nu"],
        obs_scale=t_cfg["student_t_obs_scale"],
        num_freqs_U=t_cfg["ecf_num_freqs_U"],
        max_freq=t_cfg["ecf_max_freq"],
        lambda_obs=t_cfg["lambda_obs"],
        lambda_angle=t_cfg["lambda_angle_kinematic"],
        lambda_lk_batch=t_cfg["lambda_lk_batch"],
        lambda_entropy=t_cfg["lambda_entropy"],
        lambda_corr_reg=t_cfg["lambda_correction_reg"],
        lambda_fut=t_cfg["lambda_fut"],
        blind_levy=t_cfg["blind_levy"],
        obs_mult_ref=t_cfg["obs_mult_ref"],
        pivot_attenuation=t_cfg.get("pivot_attenuation", 0.96),
    )

    n_train = sim_train["y_pmu"].shape[0]
    batch_size = t_cfg["batch_size_windows"]
    total_steps = t_cfg["steps"]
    warmup_steps = max(1, int(0.35 * total_steps))
    train_samples_s = t_cfg["posterior_samples_S"]
    eval_samples_s = t_cfg["eval_samples_S"]
    levy_params = list(model.levy_head.parameters())
    levy_ids = {id(p) for p in levy_params}
    base_params = [p for p in model.parameters() if id(p) not in levy_ids]
    lr = t_cfg["learning_rate"]
    lr_mult = t_cfg.get("levy_head_lr_multiplier", 1.8)
    opt = torch.optim.Adam(
        [{"params": base_params, "lr": lr}, {"params": levy_params, "lr": lr_mult * lr}]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=3e-4)

    log_every = max(1, total_steps // 4)
    for step in range(total_steps):
        perm = torch.randint(0, n_train, (min(batch_size, n_train),))
        frac = min(1.0, step / float(warmup_steps))
        obs_sc = 0.055 + (t_cfg["student_t_obs_scale"] - 0.055) * frac

        opt.zero_grad()
        out = model(
            sim_train["y_pmu"][perm], sim_train["obs_mask"][perm], grid, num_samples_S=train_samples_s, dt=g_cfg["dt_pmu"]
        )
        losses = criterion(
            out, sim_train["y_pmu"][perm], sim_train["obs_mask"][perm], grid, dt=g_cfg["dt_pmu"], obs_scale_override=obs_sc
        )
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        if (step + 1) % log_every == 0 or step == total_steps - 1:
            print(
                f"[Step {step+1}] loss={losses['loss']:.4f}, obs={losses['l_obs']:.4f}, "
                f"prior={losses['l_prior']:.4f}, ent={losses['l_entropy']:.4f}, lk={losses['l_lk_batch']:.4f}"
            )

    model.eval()
    with torch.no_grad():
        out_te = model(
            sim_test["y_pmu"], sim_test["obs_mask"], grid, num_samples_S=eval_samples_s, dt=g_cfg["dt_pmu"]
        )
    d_true = sim_test["x_est_true"][..., 0]
    d_est = out_te["delta_est"]
    d_mean = torch.mean(d_est, dim=1)
    obs_rmse = float(torch.sqrt(torch.mean((d_mean[..., (0, 2)] - d_true[..., (0, 2)]) ** 2)).item())
    hid_rmse = float(torch.sqrt(torch.mean((d_mean[..., (1, 3)] - d_true[..., (1, 3)]) ** 2)).item())
    q05 = torch.quantile(d_est[..., (1, 3)], 0.05, dim=1)
    q95 = torch.quantile(d_est[..., (1, 3)], 0.95, dim=1)
    cov90 = float(torch.mean(((d_true[..., (1, 3)] >= q05) & (d_true[..., (1, 3)] <= q95)).to(torch.float32)).item())
    print(
        f"[Held-Out Test] obs_rmse={obs_rmse:.4f} rad, hid_rmse={hid_rmse:.4f} rad, "
        f"hid_cov90={cov90:.4f}, alpha_hat={out_te['alpha_hat'].mean().item():.3f}, "
        f"gamma_hat={out_te['gamma_hat'].mean().item():.4f}, sigma_hat={out_te['sigma_hat'].mean().item():.4f}"
    )

    is_sampler = CUEPBigJumpMixtureIS(
        tilted_nu=is_cfg["tilted_nu"],
        scale_multiplier=is_cfg["tilted_scale_multiplier"],
        shift_step=is_cfg["tilted_shift_step"],
        critical_angle_rad=g_cfg["critical_coi_angle_rad"],
        dt_pmu=g_cfg["dt_pmu"],
        defensive_eta=is_cfg["defensive_eta"],
        mode=is_cfg["mode"],
        dimension_adaptive_scale=is_cfg["dimension_adaptive_pareto_scale"],
        stratum_lhs_background=is_cfg["stratum_lhs_background"],
        rank2_weight_fraction=is_cfg.get("rank2_weight_fraction", 0.25),
        generator_scaled_rank2=is_cfg.get("generator_scaled_rank2", True),
        coherent_gen_boost=is_cfg.get("coherent_gen_boost", 0.50),
        chord_probe_z=is_cfg.get("chord_probe_z", 35.0),
        dimension_adaptive_rank2=is_cfg.get("dimension_adaptive_rank2", True),
        single_gen_chord_probe=is_cfg.get("single_gen_chord_probe", True),
        coherent_stride4_probe=is_cfg.get("coherent_stride4_probe", True),
        coherent_temporal_decay=is_cfg.get("coherent_temporal_decay", 0.92),
        pebs_ray_blend=is_cfg.get("pebs_ray_blend", 0.15),
        latent_tail_hazard=is_cfg.get("latent_tail_hazard", True),
        dimension_adaptive_shift=is_cfg.get("dimension_adaptive_shift", True),
        shift_dim_exponent=is_cfg.get("shift_dim_exponent", 0.16),
        owen_zhou_cv=is_cfg.get("owen_zhou_cv", True),
        analytical_union_cv=is_cfg.get("analytical_union_cv", True),
        union_cv_tau=is_cfg.get("union_cv_tau", 0.95),
        coherent_double_union_cv=is_cfg.get("coherent_double_union_cv", True),
        union_cv_tau_base=is_cfg.get("union_cv_tau_base", 0.910),
        union_cv_tau_span=is_cfg.get("union_cv_tau_span", 0.040),
        union_cv_tau_power=is_cfg.get("union_cv_tau_power", 0.5),
        coherent_double_cv_tau=is_cfg.get("coherent_double_cv_tau", 0.50),
    )
    t0 = time.perf_counter()
    res_is = is_sampler.estimate_rare_event(
        model,
        grid,
        out_te["x_last_nodes"][:1],
        out_te["h_nodes"][:1],
        num_is_samples=is_cfg["num_is_samples"],
        seed=cfg["seed"],
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"[CUEP BJP-IS] p_instab={res_is['p_instab_est']:.6f}, "
        f"tau_bdry={res_is['expected_time_to_boundary']:.4f}s, "
        f"ess={res_is['ess']:.2f}/128, max_w={res_is['max_weight']:.3f}, latency={elapsed_ms:.2f} ms"
    )


if __name__ == "__main__":
    main()
