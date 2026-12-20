"""Comprehensive SOTA Benchmark: Levy-PIGNO vs. 7 DSE & 6 Rare-Event Baselines across Kundur, IEEE-39 & IEEE-68."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import torch
import torch.nn as nn
import torch.nn.functional as F

from levy_pigno_dse import (
    CUEPBigJumpMixtureIS,
    LabelFreeVariationalSwingLoss,
    LevyPIGNO,
    PowerGridParameters,
    build_ieee39_10machine_grid,
    build_ieee68_16machine_grid,
    build_kundur_4machine_grid,
    calibrate_kirchhoff_grid_label_free,
    compute_pebs_energy_barriers,
    compute_terminal_pmu_observables,
    compute_transient_energy,
    dilate_posterior_samples,
    drop_transmission_line,
    masked_pmu_spread_factor,
    electrical_power,
    simulate_sparse_pmu_windows,
    to_coi_coordinates,
)


def _crps_ensemble(samples: torch.Tensor, target: torch.Tensor) -> float:
    """Fair (unbiased) ensemble CRPS: pair term averaged over S(S-1) off-diagonal pairs."""
    s = samples.shape[1]
    term1 = torch.mean(torch.abs(samples - target.unsqueeze(1)), dim=1)
    if s < 2:
        return float(torch.mean(term1).item())
    diff = torch.abs(samples.unsqueeze(2) - samples.unsqueeze(1))
    term2 = 0.5 * torch.sum(diff, dim=(1, 2)) / float(s * (s - 1))
    return float(torch.mean(term1 - term2).item())


def _coverage(samples: torch.Tensor, target: torch.Tensor, level: float = 0.90) -> float:
    alpha_q = 0.5 * (1.0 - level)
    q_low = torch.quantile(samples, alpha_q, dim=1)
    q_high = torch.quantile(samples, 1.0 - alpha_q, dim=1)
    return float(torch.mean(((target >= q_low) & (target <= q_high)).to(torch.float32)).item())


def _interval_width(samples: torch.Tensor, level: float = 0.90) -> float:
    """Mean predictive interval width (MPIW) over all windows, steps, and generators."""
    alpha_q = 0.5 * (1.0 - level)
    q_low = torch.quantile(samples, alpha_q, dim=1)
    q_high = torch.quantile(samples, 1.0 - alpha_q, dim=1)
    return float(torch.mean(q_high - q_low).item())


def _tail_pinball_ql99(samples: torch.Tensor, target: torch.Tensor) -> float:
    """Symmetric 99% tail quantile pinball loss averaged over tau=0.01 and tau=0.99."""
    q01 = torch.quantile(samples, 0.01, dim=1)
    q99 = torch.quantile(samples, 0.99, dim=1)
    e01 = target - q01
    e99 = target - q99
    l01 = torch.maximum(0.01 * e01, (0.01 - 1.0) * e01)
    l99 = torch.maximum(0.99 * e99, (0.99 - 1.0) * e99)
    return float(0.5 * torch.mean(l01 + l99).item())


def _wasserstein_1d(u: torch.Tensor, w_u: torch.Tensor, v: torch.Tensor) -> float:
    u_sorted, idx = torch.sort(u)
    w_sorted = w_u[idx]
    w_sorted = w_sorted / torch.clamp(torch.sum(w_sorted), min=1e-12)
    cdf_u = torch.cumsum(w_sorted, dim=0)
    v_sorted, _ = torch.sort(v)
    grid_vals = torch.unique(torch.sort(torch.cat([u_sorted, v_sorted]))[0])
    if grid_vals.numel() < 2:
        return 0.0
    mids = 0.5 * (grid_vals[:-1] + grid_vals[1:])
    idx_u = torch.searchsorted(u_sorted, mids, right=True) - 1
    cdf_u_eval = torch.where(idx_u >= 0, cdf_u[torch.clamp(idx_u, min=0)], torch.zeros_like(mids))
    idx_v = torch.searchsorted(v_sorted, mids, right=True)
    cdf_v_eval = idx_v.to(mids.dtype) / max(1, v_sorted.numel())
    diffs = grid_vals[1:] - grid_vals[:-1]
    return float(torch.sum(torch.abs(cdf_u_eval - cdf_v_eval) * diffs).item())


def _evaluate_ens(
    d_est: torch.Tensor,
    w_est: torch.Tensor,
    d_true: torch.Tensor,
    w_true: torch.Tensor,
    obs_buses: Sequence[int],
    hid_buses: Sequence[int],
    lat_ms: float,
    alpha_hat: float = float("nan"),
    gamma_hat: float = float("nan"),
    coi_M: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    if coi_M is not None:
        # Score in the estimator's COI frame: only relative angles/speeds are identifiable
        d_est = to_coi_coordinates(d_est, coi_M)
        w_est = to_coi_coordinates(w_est, coi_M)
        d_true = to_coi_coordinates(d_true, coi_M)
        w_true = to_coi_coordinates(w_true, coi_M)
    d_mean = torch.mean(d_est, dim=1)
    w_mean = torch.mean(w_est, dim=1)
    obs_d_rmse = float(torch.sqrt(torch.mean((d_mean[..., obs_buses] - d_true[..., obs_buses]) ** 2)).item())
    hid_d_rmse = float(torch.sqrt(torch.mean((d_mean[..., hid_buses] - d_true[..., hid_buses]) ** 2)).item())
    hid_w_rmse = float(torch.sqrt(torch.mean((w_mean[..., hid_buses] - w_true[..., hid_buses]) ** 2)).item())
    hid_crps = _crps_ensemble(d_est[..., hid_buses], d_true[..., hid_buses])
    hid_ql99 = _tail_pinball_ql99(d_est[..., hid_buses], d_true[..., hid_buses])
    hid_cov90 = _coverage(d_est[..., hid_buses], d_true[..., hid_buses], 0.90)
    hid_cov99 = _coverage(d_est[..., hid_buses], d_true[..., hid_buses], 0.99)
    hid_mpiw90 = _interval_width(d_est[..., hid_buses], 0.90)
    hid_mpiw99 = _interval_width(d_est[..., hid_buses], 0.99)
    out = {
        "observed_angle_rmse_rad": round(obs_d_rmse, 6),
        "observed_angle_rmse_deg": round(obs_d_rmse * 180.0 / math.pi, 2),
        "hidden_angle_rmse_rad": round(hid_d_rmse, 6),
        "hidden_angle_rmse_deg": round(hid_d_rmse * 180.0 / math.pi, 2),
        "hidden_speed_rmse": round(hid_w_rmse, 6),
        "hidden_angle_crps": round(hid_crps, 6),
        "hidden_angle_ql99": round(hid_ql99, 6),
        "hidden_angle_cov90": round(hid_cov90, 6),
        "hidden_angle_cov99": round(hid_cov99, 6),
        "hidden_angle_mpiw90_rad": round(hid_mpiw90, 6),
        "hidden_angle_mpiw99_rad": round(hid_mpiw99, 6),
        "single_window_latency_ms": round(lat_ms, 2),
    }
    if not math.isnan(alpha_hat):
        out["alpha_hat_mean"] = round(alpha_hat, 3)
        out["gamma_hat_mean"] = round(gamma_hat, 4)
    return out


# ============================================================================
# Strongest External 2025-2026 DSE Baselines (Zero Hidden-State Label Leakage)
# ============================================================================


def run_mcc_enkf_dae(
    y_pmu: torch.Tensor,
    obs_mask: torch.Tensor,
    grid: PowerGridParameters,
    dt: float = 0.02,
    n_ens: int = 32,
    meas_std: float = 0.015,
    mcc_sigma: float = 0.08,
    channel_scales: Optional[Sequence[float]] = None,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Maximum-Correntropy Ensemble Kalman Filter (MCC-EnKF-DAE) on sparse 4-ch bus PMUs."""
    gen = torch.Generator(device=y_pmu.device).manual_seed(seed)
    bsz, t_len, _, _ = y_pmu.shape
    n_g = grid.num_generators
    delta_eq = grid.delta_eq if grid.delta_eq is not None else torch.zeros(n_g, device=y_pmu.device, dtype=y_pmu.dtype)

    d_hist = torch.zeros(bsz, n_ens, t_len, n_g, device=y_pmu.device, dtype=y_pmu.dtype)
    w_hist = torch.zeros(bsz, n_ens, t_len, n_g, device=y_pmu.device, dtype=y_pmu.dtype)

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

        y_pred_k, _ = compute_terminal_pmu_observables(d_curr, grid)
        x_ens = torch.cat([d_curr, w_curr], dim=-1)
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
                # MCC Gaussian correntropy weight per observation channel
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

        d_hist[:, :, k, :] = d_curr
        w_hist[:, :, k, :] = w_curr
    return d_hist, w_hist


def run_levy_pf_dae(
    y_pmu: torch.Tensor,
    obs_mask: torch.Tensor,
    grid: PowerGridParameters,
    dt: float = 0.02,
    n_particles: int = 128,
    alpha: float = 1.45,
    gamma: float = 0.12,
    obs_scale: float = 0.035,
    channel_scales: Optional[Sequence[float]] = None,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sequential Monte Carlo Bootstrap Levy Particle Filter (Levy-PF-DAE) baseline."""
    from levy_pigno_dse.power_grid_levy_sde import _sample_cms_symmetric_stable

    gen = torch.Generator(device=y_pmu.device).manual_seed(seed)
    bsz, t_len, _, _ = y_pmu.shape
    n_g = grid.num_generators
    delta_eq = grid.delta_eq if grid.delta_eq is not None else torch.zeros(n_g, device=y_pmu.device, dtype=y_pmu.dtype)
    ch_scale_pf = (
        torch.tensor(channel_scales, device=y_pmu.device, dtype=y_pmu.dtype).view(1, 1, 4)
        if channel_scales is not None
        else None
    )

    d_hist = torch.zeros(bsz, n_particles, t_len, n_g, device=y_pmu.device, dtype=y_pmu.dtype)
    w_hist = torch.zeros(bsz, n_particles, t_len, n_g, device=y_pmu.device, dtype=y_pmu.dtype)

    d_curr = to_coi_coordinates(
        delta_eq.view(1, 1, n_g) + 0.12 * torch.randn((bsz, n_particles, n_g), generator=gen, device=y_pmu.device, dtype=y_pmu.dtype),
        grid.M,
    )
    inv_sqrt_w0 = 1.0 / math.sqrt(max(float(grid.omega_0), 1.0))
    w_curr = (0.04 * inv_sqrt_w0) * torch.randn((bsz, n_particles, n_g), generator=gen, device=y_pmu.device, dtype=y_pmu.dtype)
    dt_alpha = dt ** (1.0 / alpha)

    for k in range(t_len):
        if k > 0:
            p_e = electrical_power(d_curr, grid.E, grid.G, grid.B)
            accel = (grid.P_m - p_e - grid.D * w_curr) / grid.M
            d_l = gamma * _sample_cms_symmetric_stable((bsz, n_particles, n_g), alpha, generator=gen, device=y_pmu.device, dtype=y_pmu.dtype) * dt_alpha
            w_curr = w_curr + dt * accel + d_l / grid.M
            d_curr = to_coi_coordinates(d_curr + grid.omega_0 * w_curr * dt, grid.M)

        y_pred_k, _ = compute_terminal_pmu_observables(d_curr, grid)
        for b in range(bsz):
            obs_idx = torch.nonzero(obs_mask[b, k, :, 0] > 0.5, as_tuple=False).squeeze(-1)
            if obs_idx.numel() > 0:
                diff_k = y_pred_k[b, :, obs_idx, :] - y_pmu[b, k, obs_idx, :].unsqueeze(0)
                if ch_scale_pf is not None:
                    diff_k = diff_k / ch_scale_pf
                err_sq = (diff_k ** 2).reshape(n_particles, -1)
                # Student-t(nu=3) log-likelihood across observed channels
                log_w = -2.0 * torch.sum(torch.log1p(err_sq / (3.0 * (obs_scale ** 2))), dim=-1)
                log_w = log_w - torch.max(log_w)
                probs = torch.softmax(log_w, dim=0)
                idx_res = torch.multinomial(probs, n_particles, replacement=True, generator=gen)
                d_curr[b] = to_coi_coordinates(
                    d_curr[b, idx_res] + 0.004 * torch.randn((n_particles, n_g), generator=gen, device=y_pmu.device, dtype=y_pmu.dtype),
                    grid.M,
                )
                w_curr[b] = w_curr[b, idx_res] + (0.004 * inv_sqrt_w0) * torch.randn(
                    (n_particles, n_g), generator=gen, device=y_pmu.device, dtype=y_pmu.dtype
                )

        d_hist[:, :, k, :] = d_curr
        w_hist[:, :, k, :] = w_curr
    return d_hist, w_hist


def run_huber_mhe_dae(
    y_pmu: torch.Tensor,
    obs_mask: torch.Tensor,
    grid: PowerGridParameters,
    dt: float = 0.02,
    iters: int = 25,
    lr: float = 0.04,
    channel_scales: Optional[Sequence[float]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-window nonlinear Moving Horizon Estimation (Huber-MHE-DAE, arXiv:2611.10468 baseline)."""
    bsz, t_len, _, _ = y_pmu.shape
    n_g = grid.num_generators
    delta_eq = grid.delta_eq if grid.delta_eq is not None else torch.zeros(n_g, device=y_pmu.device, dtype=y_pmu.dtype)
    ch_scale_mhe = (
        torch.tensor(channel_scales, device=y_pmu.device, dtype=y_pmu.dtype).view(1, 1, 1, 4)
        if channel_scales is not None
        else None
    )
    denom_obs = torch.clamp(obs_mask.expand_as(y_pmu).sum(), min=1.0)

    d_param = nn.Parameter(delta_eq.view(1, 1, n_g).expand(bsz, t_len, n_g).clone())
    w_param = nn.Parameter(torch.zeros(bsz, t_len, n_g, device=y_pmu.device, dtype=y_pmu.dtype))
    opt = torch.optim.Adam([d_param, w_param], lr=lr)

    for _ in range(iters):
        opt.zero_grad()
        d_coi = to_coi_coordinates(d_param, grid.M)
        y_pred, p_e = compute_terminal_pmu_observables(d_coi, grid)
        # Huber loss normalized over observed PMU entries (avoid O(Nb) zero-mask dilution)
        diff = y_pred - y_pmu
        if ch_scale_mhe is not None:
            diff = diff / ch_scale_mhe
        err = diff * obs_mask
        l_obs = torch.sum(F.smooth_l1_loss(err, torch.zeros_like(err), beta=0.04, reduction="none") * obs_mask) / denom_obs
        # Swing dynamic residuals (Huberized to allow jumps, quadratic on angle kinematics)
        rhs = grid.P_m - p_e - grid.D * w_param
        res_w = grid.M * (w_param[:, 1:] - w_param[:, :-1]) - 0.5 * dt * (rhs[:, 1:] + rhs[:, :-1])
        res_d = (d_coi[:, 1:] - d_coi[:, :-1]) - 0.5 * dt * grid.omega_0 * (w_param[:, 1:] + w_param[:, :-1])
        l_dyn = 0.25 * torch.mean(F.smooth_l1_loss(res_w, torch.zeros_like(res_w), beta=0.05, reduction="none")) + 10.0 * torch.mean(res_d ** 2)
        loss = 20.0 * l_obs + l_dyn + 0.01 * torch.mean((d_coi - delta_eq) ** 2)
        loss.backward()
        opt.step()

    with torch.no_grad():
        d_out = to_coi_coordinates(d_param, grid.M).unsqueeze(1)  # deterministic point estimate [B, 1, T, Ng]
        w_out = w_param.detach().unsqueeze(1)
    return d_out, w_out


class ConditionalFlowMatchingDAE(nn.Module):
    """PoSE / Latent-Diffusion style Conditional ODE Flow Matching DAE baseline (no hidden labels)."""

    def __init__(self, hidden_dim: int = 48) -> None:
        super().__init__()
        self.cond_conv = nn.Conv1d(10, hidden_dim, kernel_size=3, padding=1)
        self.vel_net = nn.Sequential(
            nn.Linear(2 + 1 + hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )

    def _encode_pmu(self, y_pmu: torch.Tensor, obs_mask: torch.Tensor, grid: PowerGridParameters) -> torch.Tensor:
        bsz, t_len, n_b, _ = y_pmu.shape
        n_g = grid.num_generators
        # Extract generator-bus PMU features + global observed mean summary
        gen_y = y_pmu.index_select(2, grid.gen_buses)
        gen_m = obs_mask.index_select(2, grid.gen_buses)
        obs_mean = torch.sum(y_pmu * obs_mask, dim=2, keepdim=True) / torch.clamp(torch.sum(obs_mask, dim=2, keepdim=True), min=1.0)
        obs_mean_g = obs_mean.expand(-1, -1, n_g, -1)
        phys_g = torch.stack([torch.log1p(grid.M) * 0.25], dim=-1).view(1, 1, n_g, 1).expand(bsz, t_len, n_g, 1)
        feat = torch.cat([gen_y, gen_m, obs_mean_g, phys_g], dim=-1)  # [B, T, Ng, 10]
        h = F.silu(self.cond_conv(feat.permute(0, 2, 3, 1).reshape(bsz * n_g, 10, t_len)))
        return h.reshape(bsz, n_g, -1, t_len).permute(0, 3, 1, 2)  # [B, T, Ng, dh]

    def fit_prior(
        self,
        obs_buses: Sequence[int],
        grid: PowerGridParameters,
        num_prior_windows: int = 32,
        t_len: int = 13,
        steps: int = 25,
        batch_size: int = 12,
    ) -> None:
        """Train OT flow matching velocity field on paired synthetic physics-prior trajectories (zero test labels)."""
        sim_prior = simulate_sparse_pmu_windows(
            grid, num_windows=num_prior_windows, window_steps_K=t_len - 1, forecast_steps_Kf=2,
            observed_buses=obs_buses, packet_drop_prob=0.10, bad_data_prob=0.05, seed=777,
        )
        y_prior = sim_prior["y_pmu"]
        m_prior = sim_prior["obs_mask"]
        x1_pool = sim_prior["x_est_true"]  # Synthetic unlabeled physics prior trajectories
        bsz = y_prior.shape[0]
        opt = torch.optim.Adam(self.parameters(), lr=3e-3)
        for _ in range(steps):
            perm = torch.randint(0, bsz, (min(batch_size, bsz),), device=y_prior.device)
            x1 = x1_pool[perm]
            h = self._encode_pmu(y_prior[perm], m_prior[perm], grid)
            x0 = torch.randn_like(x1) * 0.12
            x0[..., 1] = x0[..., 1] / math.sqrt(max(float(grid.omega_0), 1.0))
            x0[..., 0] = to_coi_coordinates(x0[..., 0] + (grid.delta_eq if grid.delta_eq is not None else 0.0), grid.M)
            t = torch.rand(x1.shape[0], 1, 1, 1, device=x1.device, dtype=x1.dtype)
            xt = (1.0 - t) * x0 + t * x1
            v_pred = self.vel_net(torch.cat([xt, t.expand_as(xt[..., :1]), h], dim=-1))
            loss = torch.mean((v_pred - (x1 - x0)) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()

    def sample_posterior(
        self,
        y_pmu: torch.Tensor,
        obs_mask: torch.Tensor,
        grid: PowerGridParameters,
        num_samples: int = 12,
        ode_steps: int = 8,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """PoSE-style Euler ODE integration with DAE measurement likelihood guidance."""
        bsz, t_len, _, _ = y_pmu.shape
        n_g = grid.num_generators
        delta_eq = grid.delta_eq if grid.delta_eq is not None else torch.zeros(n_g, device=y_pmu.device, dtype=y_pmu.dtype)
        with torch.no_grad():
            h = self._encode_pmu(y_pmu, obs_mask, grid).unsqueeze(1).expand(bsz, num_samples, t_len, n_g, -1)
        x = torch.randn(bsz, num_samples, t_len, n_g, 2, device=y_pmu.device, dtype=y_pmu.dtype) * 0.12
        x[..., 1] = x[..., 1] / math.sqrt(max(float(grid.omega_0), 1.0))
        x[..., 0] = to_coi_coordinates(delta_eq.view(1, 1, 1, n_g) + x[..., 0], grid.M)

        dt_ode = 1.0 / ode_steps
        for step in range(ode_steps):
            t_val = torch.full((bsz, num_samples, t_len, n_g, 1), step * dt_ode, device=y_pmu.device, dtype=y_pmu.dtype)
            with torch.no_grad():
                v = self.vel_net(torch.cat([x, t_val, h], dim=-1))
            # DAE measurement score guidance on angles
            d_var = x[..., 0].detach().requires_grad_(True)
            y_pred, _ = compute_terminal_pmu_observables(d_var, grid)
            nll = torch.sum(((y_pred - y_pmu.unsqueeze(1)) * obs_mask.unsqueeze(1)) ** 2)
            grad_d = torch.autograd.grad(nll, d_var)[0].detach()
            x = x + dt_ode * v
            x[..., 0] = to_coi_coordinates(x[..., 0] - 0.08 * dt_ode * torch.clamp(grad_d, -1.5, 1.5), grid.M)
        return x[..., 0].detach(), x[..., 1].detach()


# ============================================================================
# Training & Evaluation Helpers for Levy-PIGNO + Ablations
# ============================================================================


def _measure_single_window_ms(fn) -> float:
    """Measure warmed single-window inference latency (1 warmup + 3 timed runs) without perturbing RNG."""
    with torch.random.fork_rng(devices=[]):
        fn()
        t0 = time.perf_counter()
        for _ in range(3):
            fn()
        return (time.perf_counter() - t0) * 1000.0 / 3.0


def train_pigno(
    model: LevyPIGNO,
    criterion: LabelFreeVariationalSwingLoss,
    y_train: torch.Tensor,
    mask_train: torch.Tensor,
    grid: PowerGridParameters,
    steps: int = 65,
    batch_size: int = 16,
    lr: float = 3e-3,
    num_samples_S: int = 6,
    obs_scale_target: float = 0.042,
    deterministic: bool = False,
    gaussian_base: bool = False,
) -> Tuple[float, float]:
    if gaussian_base:
        model.base_dist.pi = 0.0
    # Precompute weight-free parity gate + Cauchy-IRLS Laplace anchor once on static training tensors
    with torch.no_grad():
        cached_anc = model.encoder.precompute_anchor(y_train, mask_train, grid)

    if not deterministic and not gaussian_base and criterion.blind_levy:
        levy_params = list(model.levy_head.parameters())
        levy_ids = {id(p) for p in levy_params}
        base_params = [p for p in model.parameters() if id(p) not in levy_ids]
        opt = torch.optim.Adam(
            [{"params": base_params, "lr": lr}, {"params": levy_params, "lr": 1.8 * lr}]
        )
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-4)
    n_train = y_train.shape[0]
    warmup_steps = max(1, int(0.35 * steps))
    init_loss, final_loss = 0.0, 0.0

    for st in range(steps):
        perm = torch.randint(0, n_train, (min(batch_size, n_train),), device=y_train.device)
        yb, mb = y_train[perm], mask_train[perm]
        anc_b = tuple(t[perm] for t in cached_anc)
        frac = min(1.0, st / float(warmup_steps))
        obs_sc = 0.055 + (obs_scale_target - 0.055) * frac

        opt.zero_grad()
        if deterministic:
            h_seq, h_sum, _, (da, wa, dua, sa0, sim_m) = model.encoder.encode_with_anchor(
                yb, mb, grid, precomputed_anchor=anc_b, return_path_sigma=True
            )
            bsz, n_g, t_len, _ = h_seq.shape
            k_steps = t_len - 1
            z0 = torch.zeros(bsz, 1, 2 * n_g, device=yb.device, dtype=yb.dtype)
            zi = torch.zeros(bsz, 1, n_g, k_steps, device=yb.device, dtype=yb.dtype)
            h_init = 0.5 * (h_seq[:, :, 0, :] + h_sum)
            d_eq_corr = model.mismatch_head.predict_eq_shift(h_sum, grid.M)
            d0, w0, _ = model.forward_init(z0, h_init, grid, da[:, 0, :] + d_eq_corr, wa[:, 0, :], sa0)
            du, _ = model.forward_est_innovations(zi, h_seq, grid, dua, sigma_innov_mult=sim_m)
            d_est, w_est, r_est = model.symplectic_rollout(d0, w0, du, grid, model.dt_pmu, h_gen_summary=h_sum)
            y_pred, _ = compute_terminal_pmu_observables(d_est, grid)
            k_m_inv, k_d, dp_m = model.mismatch_head(h_sum)
            mismatch_reg = torch.mean((k_m_inv - 1.0) ** 2 + (k_d - 1.0) ** 2 + dp_m ** 2 + d_eq_corr ** 2)
            out = {
                "y_pmu_pred": y_pred,
                "delta_est": d_est,
                "omega_est": w_est,
                "r_corr_est": r_est,
                "mismatch_reg": mismatch_reg,
                "du_est": du,
                "log_det_est": torch.zeros(bsz, 1, device=yb.device, dtype=yb.dtype),
            }
        else:
            out = model(
                yb, mb, grid, num_samples_S=num_samples_S, dt=model.dt_pmu,
                precomputed_anchor=anc_b, compute_fut=(criterion.lambda_fut > 0.0),
            )

        losses = criterion(out, yb, mb, grid, dt=model.dt_pmu, obs_scale_override=obs_sc)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        val = float(losses["loss"].item())
        if st == 0:
            init_loss = val
        final_loss = val
    return init_loss, final_loss


def adapt_pigno_mismatch(
    model: LevyPIGNO,
    criterion: LabelFreeVariationalSwingLoss,
    y_train: torch.Tensor,
    mask_train: torch.Tensor,
    grid: PowerGridParameters,
    steps: int = 22,
    batch_size: int = 8,
    lr: float = 4e-3,
    num_samples_S: int = 4,
    obs_scale_target: float = 0.045,
) -> Tuple[float, float]:
    """Variance-preserving label-free adaptation of mismatch/translation heads (scales & GAT frozen)."""
    for p in model.parameters():
        p.requires_grad_(False)
    trainable_modules: List[nn.Module] = [
        model.mismatch_head,
        model.levy_head,
        model.correction_net,
        model.ctx_proj,
    ]
    trainable_params: List[nn.Parameter] = []
    for mod in trainable_modules:
        for p in mod.parameters():
            p.requires_grad_(True)
            trainable_params.append(p)

    with torch.no_grad():
        cached_anc = model.encoder.precompute_anchor(y_train, mask_train, grid)

    levy_params = list(model.levy_head.parameters())
    levy_ids = {id(p) for p in levy_params}
    other_params = [p for p in trainable_params if id(p) not in levy_ids]
    opt = torch.optim.Adam(
        [{"params": other_params, "lr": lr}, {"params": levy_params, "lr": 1.8 * lr}]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=min(5e-4, 0.2 * lr))
    n_train = y_train.shape[0]
    init_loss, final_loss = 0.0, 0.0
    for st in range(steps):
        perm = torch.randint(0, n_train, (min(batch_size, n_train),), device=y_train.device)
        yb, mb = y_train[perm], mask_train[perm]
        anc_b = tuple(t[perm] for t in cached_anc)
        opt.zero_grad()
        out = model(
            yb, mb, grid, num_samples_S=num_samples_S, dt=model.dt_pmu,
            precomputed_anchor=anc_b, compute_fut=False,
        )
        losses = criterion(out, yb, mb, grid, dt=model.dt_pmu, obs_scale_override=obs_scale_target)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 2.0)
        opt.step()
        sched.step()
        val = float(losses["loss"].item())
        if st == 0:
            init_loss = val
        final_loss = val

    for p in model.parameters():
        p.requires_grad_(True)
    return init_loss, final_loss


def evaluate_pigno(
    model: LevyPIGNO,
    sim_data: Dict[str, torch.Tensor],
    grid: PowerGridParameters,
    obs_buses: Sequence[int],
    hid_buses: Sequence[int],
    num_samples_S: int = 24,
    deterministic: bool = False,
    spread_scale: float = 1.0,
) -> Dict[str, float]:
    """Score posterior samples; ``spread_scale`` is the label-free masked-PMU conformal dilation (1.0 = off)."""
    model.eval()
    with torch.no_grad():
        anc_all = model.encoder.precompute_anchor(sim_data["y_pmu"], sim_data["obs_mask"], grid)
        n_g = grid.num_generators
        if deterministic:
            def _run_det_single() -> None:
                h_seq, h_sum, _, (da, wa, dua, sa0, sim_m) = model.encoder.encode_with_anchor(
                    sim_data["y_pmu"][:1], sim_data["obs_mask"][:1], grid, return_path_sigma=True
                )
                k_steps = h_seq.shape[2] - 1
                h_init = 0.5 * (h_seq[:, :, 0, :] + h_sum)
                d_eq_c = model.mismatch_head.predict_eq_shift(h_sum, grid.M)
                d0, w0, _ = model.forward_init(
                    torch.zeros(1, 1, 2 * n_g, device=sim_data["y_pmu"].device, dtype=sim_data["y_pmu"].dtype),
                    h_init, grid, da[:, 0, :] + d_eq_c, wa[:, 0, :], sa0,
                )
                du, _ = model.forward_est_innovations(
                    torch.zeros(1, 1, n_g, k_steps, device=sim_data["y_pmu"].device, dtype=sim_data["y_pmu"].dtype),
                    h_seq, grid, dua, sigma_innov_mult=sim_m,
                )
                model.symplectic_rollout(d0, w0, du, grid, model.dt_pmu, h_gen_summary=h_sum)

            lat_ms = _measure_single_window_ms(_run_det_single)

            h_seq_a, h_sum_a, _, (da_a, wa_a, dua_a, sa0_a, sim_ma) = model.encoder.encode_with_anchor(
                sim_data["y_pmu"], sim_data["obs_mask"], grid, precomputed_anchor=anc_all, return_path_sigma=True
            )
            bsz = sim_data["y_pmu"].shape[0]
            k_steps = h_seq_a.shape[2] - 1
            h_init_a = 0.5 * (h_seq_a[:, :, 0, :] + h_sum_a)
            d_eq_ca = model.mismatch_head.predict_eq_shift(h_sum_a, grid.M)
            d0, w0, _ = model.forward_init(torch.zeros(bsz, 1, 2 * n_g, device=sim_data["y_pmu"].device, dtype=sim_data["y_pmu"].dtype), h_init_a, grid, da_a[:, 0, :] + d_eq_ca, wa_a[:, 0, :], sa0_a)
            du, _ = model.forward_est_innovations(torch.zeros(bsz, 1, n_g, k_steps, device=sim_data["y_pmu"].device, dtype=sim_data["y_pmu"].dtype), h_seq_a, grid, dua_a, sigma_innov_mult=sim_ma)
            d_est, w_est, _ = model.symplectic_rollout(d0, w0, du, grid, model.dt_pmu, h_gen_summary=h_sum_a)
            a_hat, _, g_hat = model.levy_head(h_sum_a)
        else:
            lat_ms = _measure_single_window_ms(
                lambda: model(sim_data["y_pmu"][:1], sim_data["obs_mask"][:1], grid, num_samples_S=num_samples_S, compute_fut=False)
            )
            lat_s24_ms = (
                _measure_single_window_ms(
                    lambda: model(sim_data["y_pmu"][:1], sim_data["obs_mask"][:1], grid, num_samples_S=24, compute_fut=False)
                )
                if num_samples_S != 24
                else lat_ms
            )
            out = model(
                sim_data["y_pmu"], sim_data["obs_mask"], grid,
                num_samples_S=num_samples_S, precomputed_anchor=anc_all, compute_fut=False,
            )
            d_est, w_est = dilate_posterior_samples(out["delta_est"], out["omega_est"], spread_scale, grid.M)
            d_raw, w_raw = out["delta_est"], out["omega_est"]
            a_hat, g_hat = out["alpha_hat"], out["gamma_hat"]

    res = _evaluate_ens(
        d_est, w_est, sim_data["x_est_true"][..., 0], sim_data["x_est_true"][..., 1],
        obs_buses, hid_buses, lat_ms, float(a_hat.mean().item()), float(g_hat.mean().item()), coi_M=grid.M,
    )
    if not deterministic:
        res["single_window_latency_s24_ms"] = round(lat_s24_ms, 2)
        res["num_samples_S_eval"] = int(num_samples_S)
        res["masked_pmu_spread_scale"] = round(float(spread_scale), 4)
        if spread_scale != 1.0:
            res["uncalibrated"] = _evaluate_ens(
                d_raw, w_raw, sim_data["x_est_true"][..., 0], sim_data["x_est_true"][..., 1],
                obs_buses, hid_buses, lat_ms, coi_M=grid.M,
            )
    return res


# ============================================================================
# Strongest External Rare-Event Baselines (CEM-IS & Subset Simulation, N=128)
# ============================================================================


def run_defensive_cem_is_128(
    model: LevyPIGNO,
    grid: PowerGridParameters,
    x_last: torch.Tensor,
    h_sum: torch.Tensor,
    eval_helper: CUEPBigJumpMixtureIS,
    seed: int = 42,
) -> Tuple[float, float, float, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Defensive Top-6 Subspace Cross-Entropy IS (64 pilot + 64 stratified eval = 128 budget)."""
    device, dtype = h_sum.device, h_sum.dtype
    gen = torch.Generator(device=device).manual_seed(seed)
    fut_dim = grid.num_generators * model.k_fut
    tilted_nu = float(model.base_dist.nu)
    r_sub = min(6, fut_dim)
    n0_ce = 13
    eta_0_ce = n0_ce / 64.0

    with torch.no_grad():
        z_pilot = model.base_dist.sample((1, 64, fut_dim), device=device, dtype=dtype, generator=gen)
        d_p, w_p, _ = model.forward_fut(z_pilot, x_last, h_sum, grid)
        v_peak = torch.amax(compute_transient_energy(d_p.squeeze(0), w_p.squeeze(0), grid), dim=-1)
        elite_idx = torch.topk(v_peak, k=10).indices
        z_elite = z_pilot[0, elite_idx]  # [10, D]
        mu_raw = torch.mean(z_elite, dim=0)
        top_ce = torch.topk(torch.abs(mu_raw), k=r_sub).indices
        mu_sub = torch.clamp(mu_raw[top_ce], min=-8.0, max=8.0)
        sc_sub = torch.clamp(torch.std(z_elite[:, top_ce], dim=0), min=1.0, max=6.0)

        z_eval = model.base_dist.sample((1, 64, fut_dim), device=device, dtype=dtype, generator=gen)
        z_norm = torch.randn((64 - n0_ce, r_sub), generator=gen, device=device, dtype=dtype)
        with torch.random.fork_rng(devices=[] if device.type == "cpu" else [device]):
            torch.manual_seed(int(torch.randint(0, 2 ** 31 - 1, (), generator=gen, device=gen.device).item()))
            chi2 = torch.distributions.Chi2(torch.tensor(tilted_nu, device=device, dtype=dtype)).sample((64 - n0_ce, r_sub))
        t_sub = mu_sub.unsqueeze(0) + sc_sub.unsqueeze(0) * z_norm * torch.sqrt(tilted_nu / torch.clamp(chi2, min=1e-8))
        z_eval[0, n0_ce:, top_ce] = t_sub

        d_f, w_f, _ = model.forward_fut(z_eval, x_last, h_sum, grid)
        _, is_ev, tau_m = eval_helper._evaluate_boundary_crossing(d_f.squeeze(0), w_f.squeeze(0), grid)

        log_p_sub = torch.sum(model.base_dist.log_prob_elementwise(z_eval[0, :, top_ce]), dim=-1)
        log_q_sub = torch.sum(
            eval_helper.student_t_log_prob_elementwise(z_eval[0, :, top_ce], mu_sub.unsqueeze(0), sc_sub.unsqueeze(0), tilted_nu),
            dim=-1,
        )
        ratio_sub = torch.exp(torch.clamp(log_q_sub - log_p_sub, max=35.0))
        mix_ratio = eta_0_ce + (1.0 - eta_0_ce) * ratio_sub
        weights = 1.0 / torch.clamp(mix_ratio, min=eta_0_ce)
        p_est = float(torch.mean(is_ev * weights).item())
        ess = float(((torch.sum(weights) ** 2) / torch.clamp(torch.sum(weights ** 2), min=1e-12)).item())
        wmax = float(torch.max(weights).item())
    return p_est, ess, wmax, tau_m, is_ev, weights


def run_subset_simulation_128(
    model: LevyPIGNO,
    grid: PowerGridParameters,
    x_last: torch.Tensor,
    h_sum: torch.Tensor,
    eval_helper: CUEPBigJumpMixtureIS,
    seed: int = 42,
) -> Tuple[float, torch.Tensor, torch.Tensor]:
    """2-Level Subset Simulation (Au & Beck MCMC splitting: 64 level-0 + 64 level-1 = 128 budget)."""
    device, dtype = h_sum.device, h_sum.dtype
    gen = torch.Generator(device=device).manual_seed(seed)
    fut_dim = grid.num_generators * model.k_fut
    barriers = grid.pebs_barriers
    crit_angles = grid.pebs_crit_angles
    if barriers is None or crit_angles is None:
        barriers, crit_angles = compute_pebs_energy_barriers(grid)
    min_b = float(torch.min(barriers).item())
    n_g = grid.num_generators
    delta_eq = grid.delta_eq if grid.delta_eq is not None else torch.zeros(n_g, device=device, dtype=dtype)

    def _perf_score(d_t: torch.Tensor, w_t: torch.Tensor, ev_t: torch.Tensor) -> torch.Tensor:
        d_rel = torch.abs(d_t - delta_eq.view(1, 1, -1))
        ang_ratio = torch.amax(d_rel / crit_angles.view(1, 1, -1).clamp(min=1e-4), dim=(-2, -1))
        v_ratio = torch.amax(compute_transient_energy(d_t, w_t, grid), dim=-1) / max(min_b, 1e-4)
        perf_safe = torch.clamp(torch.maximum(0.95 * ang_ratio, 0.95 * torch.clamp(v_ratio, min=0.0, max=1.0)), min=0.0, max=0.9999)
        perf_fail = 1.0 + torch.clamp(torch.maximum(ang_ratio - 1.0, v_ratio - 1.0), min=0.0) + 1e-4
        return torch.where(ev_t > 0.5, perf_fail, perf_safe)

    with torch.no_grad():
        z0 = model.base_dist.sample((1, 64, fut_dim), device=device, dtype=dtype, generator=gen).squeeze(0)
        d0, w0, _ = model.forward_fut(z0.unsqueeze(0), x_last, h_sum, grid)
        _, ev0, tau0 = eval_helper._evaluate_boundary_crossing(d0.squeeze(0), w0.squeeze(0), grid)
        perf0 = _perf_score(d0.squeeze(0), w0.squeeze(0), ev0)

        n_seeds = 16
        seed_idx = torch.topk(perf0, k=n_seeds).indices
        v_thresh = float(torch.min(perf0[seed_idx]).item())
        if float(torch.sum(ev0).item()) >= n_seeds:
            # Already enough hits at level 0
            return float(torch.mean(ev0).item()), tau0, ev0

        # 4 MCMC steps per seed (total 64 level-1 proposals) using modified component-block MH
        z_curr = z0[seed_idx].repeat_interleave(1, dim=0)  # [16, D]
        p_curr = perf0[seed_idx]
        ev_curr = ev0[seed_idx]
        tau_curr = tau0[seed_idx]
        ev_lvl1, tau_lvl1 = [], []
        for _ in range(4):
            # Propose fresh heavy-tailed block perturbation on 25% of coordinates
            z_prop = z_curr.clone()
            upd_mask = torch.rand(z_curr.shape, generator=gen, device=device, dtype=dtype) < 0.25
            z_fresh = model.base_dist.sample((1, n_seeds, fut_dim), device=device, dtype=dtype, generator=gen).squeeze(0)
            z_prop = torch.where(upd_mask, z_fresh, z_curr)
            d_p, w_p, _ = model.forward_fut(z_prop.unsqueeze(0), x_last, h_sum, grid)
            _, ev_p, tau_p = eval_helper._evaluate_boundary_crossing(d_p.squeeze(0), w_p.squeeze(0), grid)
            perf_p = _perf_score(d_p.squeeze(0), w_p.squeeze(0), ev_p)

            acc = perf_p >= v_thresh
            z_curr = torch.where(acc.unsqueeze(-1), z_prop, z_curr)
            p_curr = torch.where(acc, perf_p, p_curr)
            ev_curr = torch.where(acc, ev_p, ev_curr)
            tau_curr = torch.where(acc, tau_p, tau_curr)
            ev_lvl1.append(ev_curr)
            tau_lvl1.append(tau_curr)

        ev1_all = torch.cat(ev_lvl1, dim=0)
        tau1_all = torch.cat(tau_lvl1, dim=0)
        p_subsim = (n_seeds / 64.0) * float(torch.mean(ev1_all).item())
    return p_subsim, tau1_all, ev1_all


def benchmark_rare_event_grid(
    model: LevyPIGNO,
    grid: PowerGridParameters,
    obs_buses: Sequence[int],
    label: str,
    log_innov_scale: Optional[float] = None,
    seed: int = 42,
    mc_batches: int = 60,
    mc_batch_size: int = 2000,
    n_trials: int = 20,
    sim_kwargs: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    """Compare 6 rare-event estimators at equal N=128 budget against seeded 120,000-sample GT MC.

    Following Algorithm 1, the forecast is conditioned on the reconstructed terminal state x_hat_K
    (posterior mean of the operator on the conditioning window), not on the equilibrium.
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

        summary: Dict[str, object] = {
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
            "methods": {},
        }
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
                            device=h_sum.device,
                            dtype=h_sum.dtype,
                            generator=mc_gen,
                        )
                        d_m, w_m, _ = model.forward_fut(z_m, x_last, h_sum, grid)
                        _, ev_m, tau_m = eval_helper._evaluate_boundary_crossing(d_m.squeeze(0), w_m.squeeze(0), grid)
                        p_m = float(torch.mean(ev_m).item())
                        p_untrunc, trunc_f = p_m, False
                        ess_v, wmax_v, ev_w = 128.0, 1.0, ev_m
                elif name == "defensive_cem_is_128":
                    p_m, ess_v, wmax_v, tau_m, ev_m, w_ce = run_defensive_cem_is_128(model, grid, x_last, h_sum, eval_helper, seed=100 + tr)
                    p_untrunc, trunc_f = p_m, False
                    ev_w = ev_m * w_ce
                elif name == "subset_simulation_128":
                    p_m, tau_m, ev_m = run_subset_simulation_128(model, grid, x_last, h_sum, eval_helper, seed=100 + tr)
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
            log_rel_err = abs(math.log10(max(mean_est, 1e-7)) - math.log10(max(p_true, 1e-7)))
            summary["methods"][name] = {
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
    return summary


def main() -> None:
    t_start = time.perf_counter()
    torch.manual_seed(42)

    # ========================================================================
    # Benchmark 1: Impulsive High-IBR Kundur 11-Bus (alpha=1.40, gamma=0.055)
    # ========================================================================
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

    # 1. Levy-PIGNO (Ours)
    print("[Benchmark] Stage 1/3: Kundur 11-bus DSE (7 methods)...", flush=True)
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
    res_v16 = evaluate_pigno(model_v16, sim_test4, grid4, obs_buses4, hid_buses4, num_samples_S=256)
    print(f"[Benchmark] Kundur Levy-PIGNO done ({time.perf_counter()-t_start:.1f}s): hid_rmse={res_v16['hidden_angle_rmse_rad']}, crps={res_v16['hidden_angle_crps']}, speed_rmse={res_v16['hidden_speed_rmse']}", flush=True)

    grid4_n1 = drop_transmission_line(grid4, 6, 7, fraction=0.5)
    sim_n1 = simulate_sparse_pmu_windows(
        grid4_n1, num_windows=6, window_steps_K=12, forecast_steps_Kf=8,
        alpha=1.40, brownian_sigma=0.025, levy_gamma=0.055, ibr_alpha=1.40, ibr_gamma=0.05,
        observed_buses=obs_buses4, packet_drop_prob=0.10, bad_data_prob=0.05, seed=202,
    )
    res_n1 = evaluate_pigno(model_v16, sim_n1, grid4_n1, obs_buses4, hid_buses4, num_samples_S=256)
    res_v16["zero_shot_n_minus_1_hidden_angle_rmse_rad"] = res_n1["hidden_angle_rmse_rad"]
    res_v16["zero_shot_n_minus_1_hidden_angle_rmse_deg"] = res_n1["hidden_angle_rmse_deg"]
    res_v16["zero_shot_n_minus_1_hidden_cov90"] = res_n1["hidden_angle_cov90"]

    # 2. Deterministic PI-GNO (arXiv:2611.10468): identical architecture, training budget and observation scale
    #    as Levy-PIGNO; only stochasticity (latent sampling, Levy-Khintchine and entropy terms) is switched off.
    torch.manual_seed(42)
    model_det = LevyPIGNO(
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
    crit_det = LabelFreeVariationalSwingLoss(
        obs_nu=3.0, obs_scale=0.026, lambda_obs=1.0, lambda_lk_batch=0.0,
        lambda_entropy=0.0, lambda_corr_reg=0.5, lambda_fut=0.0, blind_levy=False,
    )
    train_pigno(
        model_det, crit_det, sim_train4["y_pmu"], sim_train4["obs_mask"], grid4,
        steps=40, batch_size=10, lr=3.2e-3, num_samples_S=1, obs_scale_target=0.026, deterministic=True,
    )
    res_det = evaluate_pigno(model_det, sim_test4, grid4, obs_buses4, hid_buses4, num_samples_S=1, deterministic=True)

    # 3. Controlled Gaussian-Base PIGNO ablation (M8: strictly ONLY mixture_pi=0.0 changed)
    torch.manual_seed(42)
    model_gauss = LevyPIGNO(
        grid=grid4, window_steps_K=12, forecast_steps_Kf=8,
        encoder_hidden_dim=36, gat_heads=4, gat_layers=3,
        coupling_layers=4, coupling_hidden_dim=32, coupling_scale_bound=1.6,
        mixture_nu=1.5, mixture_pi=0.0, dt_pmu=0.02, use_anchor=True,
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
    crit_gauss = LabelFreeVariationalSwingLoss(
        obs_nu=3.0, obs_scale=0.026, num_freqs_U=24, max_freq=180.0,
        lambda_obs=1.0, lambda_lk_batch=50.0, lambda_entropy=1.0, lambda_corr_reg=0.5,
        lambda_fut=0.4, blind_levy=True,
    )
    train_pigno(
        model_gauss, crit_gauss, sim_train4["y_pmu"], sim_train4["obs_mask"], grid4,
        steps=40, batch_size=10, lr=3.2e-3, num_samples_S=4, obs_scale_target=0.026, gaussian_base=False,
    )
    res_gauss = evaluate_pigno(model_gauss, sim_test4, grid4, obs_buses4, hid_buses4, num_samples_S=256)

    # 4. Conditional Flow Matching DAE (PoSE arXiv:2610.40728 / Diffusion style)
    torch.manual_seed(42)
    fm4 = ConditionalFlowMatchingDAE(hidden_dim=40)
    fm4.fit_prior(obs_buses4, grid4, num_prior_windows=32, t_len=13, steps=25, batch_size=12)
    d_fm, w_fm = fm4.sample_posterior(sim_test4["y_pmu"], sim_test4["obs_mask"], grid4, num_samples=256, ode_steps=8)
    fm_lat = _measure_single_window_ms(
        lambda: fm4.sample_posterior(sim_test4["y_pmu"][:1], sim_test4["obs_mask"][:1], grid4, num_samples=256, ode_steps=8)
    )
    res_fm4 = _evaluate_ens(d_fm, w_fm, sim_test4["x_est_true"][..., 0], sim_test4["x_est_true"][..., 1], obs_buses4, hid_buses4, fm_lat, coi_M=grid4.M)

    # 5. Huber-MHE-DAE (Moving Horizon Estimation)
    d_mhe, w_mhe = run_huber_mhe_dae(sim_test4["y_pmu"], sim_test4["obs_mask"], grid4, dt=0.02, iters=200)
    mhe_lat = _measure_single_window_ms(
        lambda: run_huber_mhe_dae(sim_test4["y_pmu"][:1], sim_test4["obs_mask"][:1], grid4, dt=0.02, iters=200)
    )
    res_mhe4 = _evaluate_ens(d_mhe, w_mhe, sim_test4["x_est_true"][..., 0], sim_test4["x_est_true"][..., 1], obs_buses4, hid_buses4, mhe_lat, coi_M=grid4.M)

    # 6. MCC-EnKF-DAE (Maximum Correntropy EnKF)
    d_mcc, w_mcc = run_mcc_enkf_dae(sim_test4["y_pmu"], sim_test4["obs_mask"], grid4, dt=0.02, n_ens=256)
    mcc_lat = _measure_single_window_ms(
        lambda: run_mcc_enkf_dae(sim_test4["y_pmu"][:1], sim_test4["obs_mask"][:1], grid4, dt=0.02, n_ens=256)
    )
    res_mcc4 = _evaluate_ens(d_mcc, w_mcc, sim_test4["x_est_true"][..., 0], sim_test4["x_est_true"][..., 1], obs_buses4, hid_buses4, mcc_lat, coi_M=grid4.M)

    # 7. Bootstrap Levy Particle Filter (Levy-PF-DAE, 256 particles)
    d_pf, w_pf = run_levy_pf_dae(sim_test4["y_pmu"], sim_test4["obs_mask"], grid4, dt=0.02, n_particles=256)
    pf_lat = _measure_single_window_ms(
        lambda: run_levy_pf_dae(sim_test4["y_pmu"][:1], sim_test4["obs_mask"][:1], grid4, dt=0.02, n_particles=256)
    )
    res_pf4 = _evaluate_ens(d_pf, w_pf, sim_test4["x_est_true"][..., 0], sim_test4["x_est_true"][..., 1], obs_buses4, hid_buses4, pf_lat, coi_M=grid4.M)

    # ========================================================================
    # Benchmark 2: IEEE 39-Bus 10-Machine under +-12% M_i, D_i Mismatch
    # ========================================================================
    print(f"[Benchmark] Stage 2/3: IEEE 39-bus DSE ({time.perf_counter()-t_start:.1f}s)...", flush=True)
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
    m_pert = grid39.M * torch.tensor(
        [1.11, 0.89, 1.09, 0.90, 1.12, 0.88, 1.07, 0.91, 1.10, 0.92],
        device=grid39.M.device, dtype=grid39.M.dtype,
    )
    d_pert = grid39.D * torch.tensor(
        [0.90, 1.12, 0.89, 1.10, 0.88, 1.11, 0.91, 1.09, 0.92, 1.08],
        device=grid39.D.device, dtype=grid39.D.dtype,
    )
    d_eq_bias = torch.tensor(
        [0.34, 0.30, 0.26, -0.28, -0.32, -0.26, -0.24, 0.18, 0.22, 0.16],
        device=grid39.M.device, dtype=grid39.M.dtype,
    )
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

    model_v16_39 = copy.deepcopy(model_v16)
    pmu_gen_buses39 = tuple(int(grid39.gen_buses[i].item()) for i in obs_gen39)
    c39_zs = masked_pmu_spread_factor(model_v16_39, sim_train39["y_pmu"], sim_train39["obs_mask"], grid39_mis, pmu_gen_buses39)
    res_39_zs = evaluate_pigno(model_v16_39, sim_test39, grid39_mis, obs_gen39, hid_gen39, num_samples_S=256, spread_scale=c39_zs)

    # Zero-label 2-stage IBR-Deinjected Fast-Decoupled Total-Dirichlet Harmonic-Extension + Dynamic Kirchhoff calibration
    grid39_cal = calibrate_kirchhoff_grid_label_free(
        sim_train39["y_pmu"], sim_train39["obs_mask"], grid39_mis,
        reg_lambda=0.01, num_iters=10, laplacian_weight=0.022, reactive_q_weight=0.05,
        dynamic_refine=True, dynamic_blend=0.75, dt=0.02, deinject_ibr=True,
    )
    crit_39 = LabelFreeVariationalSwingLoss(
        obs_nu=3.0, obs_scale=0.030, num_freqs_U=20, max_freq=180.0,
        lambda_obs=1.0, lambda_lk_batch=35.0, lambda_entropy=1.0, lambda_corr_reg=2.0,
        lambda_fut=0.0, blind_levy=True,
    )
    adapt_pigno_mismatch(
        model_v16_39, crit_39, sim_train39["y_pmu"], sim_train39["obs_mask"], grid39_cal,
        steps=12, batch_size=8, lr=4e-4, num_samples_S=6, obs_scale_target=0.030,
    )
    c39_ft = masked_pmu_spread_factor(model_v16_39, sim_train39["y_pmu"], sim_train39["obs_mask"], grid39_cal, pmu_gen_buses39)
    res_39_ft = evaluate_pigno(model_v16_39, sim_test39, grid39_cal, obs_gen39, hid_gen39, num_samples_S=256, spread_scale=c39_ft)
    print(f"[Benchmark] IEEE-39 adapted done ({time.perf_counter()-t_start:.1f}s): zs_hid={res_39_zs['hidden_angle_rmse_rad']} -> ft_hid={res_39_ft['hidden_angle_rmse_rad']}, crps={res_39_ft['hidden_angle_crps']}, speed={res_39_ft['hidden_speed_rmse']}, cov90={res_39_ft['hidden_angle_cov90']}", flush=True)
    with torch.no_grad():
        _, h_sum_39, _ = model_v16_39.encoder(sim_test39["y_pmu"], sim_test39["obs_mask"], grid39_cal)
        km_inv, _, dpm_hat = model_v16_39.mismatch_head(h_sum_39)
        deq_corr_39 = model_v16_39.mismatch_head.predict_eq_shift(h_sum_39, grid39_cal.M)
        deq_true_coi = to_coi_coordinates(grid39.delta_eq, grid39_mis.M)
        eq_hid_before = float(torch.sqrt(torch.mean((deq_mis[list(hid_gen39)] - deq_true_coi[list(hid_gen39)]) ** 2)).item())
        eq_hid_after = float(torch.sqrt(torch.mean((grid39_cal.delta_eq[list(hid_gen39)] - deq_true_coi[list(hid_gen39)]) ** 2)).item())
        res_39_ft["calibrated_hidden_eq_rmse_before"] = round(eq_hid_before, 4)
        res_39_ft["calibrated_hidden_eq_rmse_after"] = round(eq_hid_after, 4)
        res_39_ft["kappa_m_inv_std"] = round(float(torch.std(km_inv).item()), 4)
        res_39_ft["dp_m_abs_mean"] = round(float(torch.mean(torch.abs(dpm_hat)).item()), 4)
        res_39_ft["d_eq_corr_abs_mean"] = round(float(torch.mean(torch.abs(deq_corr_39)).item()), 4)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        fm39 = ConditionalFlowMatchingDAE(hidden_dim=40)
        fm39.fit_prior(obs_buses39, grid39_mis, num_prior_windows=24, t_len=13, steps=20, batch_size=8)
        d_fm39, w_fm39 = fm39.sample_posterior(sim_test39["y_pmu"], sim_test39["obs_mask"], grid39_mis, num_samples=256, ode_steps=8)
    fm39_lat = _measure_single_window_ms(
        lambda: fm39.sample_posterior(sim_test39["y_pmu"][:1], sim_test39["obs_mask"][:1], grid39_mis, num_samples=256, ode_steps=8)
    )
    res_39_fm = _evaluate_ens(d_fm39, w_fm39, sim_test39["x_est_true"][..., 0], sim_test39["x_est_true"][..., 1], obs_gen39, hid_gen39, fm39_lat, coi_M=grid39_mis.M)

    d_mhe39, w_mhe39 = run_huber_mhe_dae(sim_test39["y_pmu"], sim_test39["obs_mask"], grid39_mis, dt=0.02, iters=200)
    mhe39_lat = _measure_single_window_ms(
        lambda: run_huber_mhe_dae(sim_test39["y_pmu"][:1], sim_test39["obs_mask"][:1], grid39_mis, dt=0.02, iters=200)
    )
    res_39_mhe = _evaluate_ens(d_mhe39, w_mhe39, sim_test39["x_est_true"][..., 0], sim_test39["x_est_true"][..., 1], obs_gen39, hid_gen39, mhe39_lat, coi_M=grid39_mis.M)

    d_mcc39, w_mcc39 = run_mcc_enkf_dae(sim_test39["y_pmu"], sim_test39["obs_mask"], grid39_mis, dt=0.02, n_ens=256)
    mcc39_lat = _measure_single_window_ms(
        lambda: run_mcc_enkf_dae(sim_test39["y_pmu"][:1], sim_test39["obs_mask"][:1], grid39_mis, dt=0.02, n_ens=256)
    )
    res_39_mcc = _evaluate_ens(d_mcc39, w_mcc39, sim_test39["x_est_true"][..., 0], sim_test39["x_est_true"][..., 1], obs_gen39, hid_gen39, mcc39_lat, coi_M=grid39_mis.M)

    d_pf39, w_pf39 = run_levy_pf_dae(sim_test39["y_pmu"], sim_test39["obs_mask"], grid39_mis, dt=0.02, n_particles=256)
    pf39_lat = _measure_single_window_ms(
        lambda: run_levy_pf_dae(sim_test39["y_pmu"][:1], sim_test39["obs_mask"][:1], grid39_mis, dt=0.02, n_particles=256)
    )
    res_39_pf = _evaluate_ens(d_pf39, w_pf39, sim_test39["x_est_true"][..., 0], sim_test39["x_est_true"][..., 1], obs_gen39, hid_gen39, pf39_lat, coi_M=grid39_mis.M)

    # Same baselines given the identical label-free calibrated grid used by the adapted operator (fair Panel B)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        fm39c = ConditionalFlowMatchingDAE(hidden_dim=40)
        fm39c.fit_prior(obs_buses39, grid39_cal, num_prior_windows=24, t_len=13, steps=20, batch_size=8)
        d_fm39c, w_fm39c = fm39c.sample_posterior(sim_test39["y_pmu"], sim_test39["obs_mask"], grid39_cal, num_samples=256, ode_steps=8)
    res_39c_fm = _evaluate_ens(d_fm39c, w_fm39c, sim_test39["x_est_true"][..., 0], sim_test39["x_est_true"][..., 1], obs_gen39, hid_gen39, fm39_lat, coi_M=grid39_cal.M)
    d_mhe39c, w_mhe39c = run_huber_mhe_dae(sim_test39["y_pmu"], sim_test39["obs_mask"], grid39_cal, dt=0.02, iters=200)
    res_39c_mhe = _evaluate_ens(d_mhe39c, w_mhe39c, sim_test39["x_est_true"][..., 0], sim_test39["x_est_true"][..., 1], obs_gen39, hid_gen39, mhe39_lat, coi_M=grid39_cal.M)
    d_mcc39c, w_mcc39c = run_mcc_enkf_dae(sim_test39["y_pmu"], sim_test39["obs_mask"], grid39_cal, dt=0.02, n_ens=256)
    res_39c_mcc = _evaluate_ens(d_mcc39c, w_mcc39c, sim_test39["x_est_true"][..., 0], sim_test39["x_est_true"][..., 1], obs_gen39, hid_gen39, mcc39_lat, coi_M=grid39_cal.M)
    d_pf39c, w_pf39c = run_levy_pf_dae(sim_test39["y_pmu"], sim_test39["obs_mask"], grid39_cal, dt=0.02, n_particles=256)
    res_39c_pf = _evaluate_ens(d_pf39c, w_pf39c, sim_test39["x_est_true"][..., 0], sim_test39["x_est_true"][..., 1], obs_gen39, hid_gen39, pf39_lat, coi_M=grid39_cal.M)

    # ========================================================================
    # Benchmark 3: Rare-Event Scaling (6 Estimators at N=128 vs 120k MC GT)
    # ========================================================================
    print(f"[Benchmark] Stage 3/3: Rare-event IS scaling ({time.perf_counter()-t_start:.1f}s)...", flush=True)
    grid68 = build_ieee68_16machine_grid()
    sim_k4 = dict(alpha=1.40, brownian_sigma=0.025, levy_gamma=0.055, ibr_alpha=1.40, ibr_gamma=0.05, packet_drop_prob=0.10)
    sim_39 = dict(alpha=1.45, brownian_sigma=0.030, levy_gamma=0.055, ibr_alpha=1.45, ibr_gamma=0.05, packet_drop_prob=0.12)
    sim_68 = dict(alpha=1.45, brownian_sigma=0.030, levy_gamma=0.055, ibr_alpha=1.45, ibr_gamma=0.05, packet_drop_prob=0.10, init_angle_std=0.02, init_omega_std=0.0004)
    is_k4 = benchmark_rare_event_grid(model_v16, grid4, obs_buses4, "kundur_4machine_11bus", log_innov_scale=None, seed=42, sim_kwargs=sim_k4)
    print(f"[Benchmark] Rare-event Kundur done ({time.perf_counter()-t_start:.1f}s)", flush=True)
    is_i39 = benchmark_rare_event_grid(model_v16, grid39, obs_buses39, "ieee39_10machine_39bus", log_innov_scale=None, seed=303, sim_kwargs=sim_39)
    print(f"[Benchmark] Rare-event IEEE-39 done ({time.perf_counter()-t_start:.1f}s)", flush=True)
    is_i68 = benchmark_rare_event_grid(model_v16, grid68, (52, 56, 60, 64, 67, 8, 26), "ieee68_16machine_68bus", log_innov_scale=None, seed=505, sim_kwargs=sim_68)
    print(f"[Benchmark] Rare-event IEEE-68 done ({time.perf_counter()-t_start:.1f}s)", flush=True)

    total_runtime_s = round(time.perf_counter() - t_start, 2)
    report = {
        "training_kundur_v16": {
            "initial_loss": round(init_l, 4),
            "final_loss": round(final_l, 4),
        },
        "kundur_11bus_dae_dse": {
            "levy_pigno_v16_ours": res_v16,
            "deterministic_pi_gno": res_det,
            "gaussian_base_pigno": res_gauss,
            "flow_matching_dae": res_fm4,
            "huber_mhe_dae": res_mhe4,
            "mcc_enkf_dae": res_mcc4,
            "levy_pf_dae": res_pf4,
        },
        "ieee39_dae_dse_mismatch": {
            "levy_pigno_v16_zero_shot": res_39_zs,
            "levy_pigno_v16_label_free_adapted": res_39_ft,
            "flow_matching_dae": res_39_fm,
            "huber_mhe_dae": res_39_mhe,
            "mcc_enkf_dae": res_39_mcc,
            "levy_pf_dae": res_39_pf,
            "calibrated_grid_baselines": {
                "flow_matching_dae": res_39c_fm,
                "huber_mhe_dae": res_39c_mhe,
                "mcc_enkf_dae": res_39c_mcc,
                "levy_pf_dae": res_39c_pf,
            },
        },
        "rare_event_is_scaling": {
            "kundur_4machine": is_k4,
            "ieee39_10machine": is_i39,
            "ieee68_16machine": is_i68,
        },
        "total_benchmark_runtime_s": total_runtime_s,
    }

    out_dir = Path(__file__).resolve().parents[1] / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "kundur_ieee39_ablation.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
