"""Normalized Bayes Path ELBO + Multi-Scale Blind Levy-Khintchine Loss (DAE PMU Version)."""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor

from .power_grid_levy_sde import PowerGridParameters, electrical_power


class TailMatchedStableLogPrior(nn.Module):
    """Exact normalized Student-t_alpha density matching alpha-stable tails -(1+alpha)*log|dU|."""

    def __init__(self, alpha: float = 1.6, brownian_sigma: float = 0.04, levy_gamma: float = 0.10) -> None:
        super().__init__()
        self.alpha = alpha
        self.brownian_sigma = brownian_sigma
        self.levy_gamma = levy_gamma

    def forward(
        self,
        d_u: Tensor,
        dt: float,
        alpha_hat: Optional[Tensor] = None,
        sigma_hat: Optional[Tensor] = None,
        gamma_hat: Optional[Tensor] = None,
    ) -> Tensor:
        """Evaluate normalized log-density [B, S, K, Ng] (supports blind tensor or scalar params)."""
        if alpha_hat is not None and sigma_hat is not None and gamma_hat is not None:
            # alpha_hat, sigma_hat, gamma_hat: [B, Ng] -> [B, 1, 1, Ng]
            a = alpha_hat.unsqueeze(1).unsqueeze(1)
            sig = sigma_hat.unsqueeze(1).unsqueeze(1)
            gam = gamma_hat.unsqueeze(1).unsqueeze(1)
            s_eff_sq = torch.clamp((sig ** 2) * dt + 2.0 * (gam ** 2) * (dt ** (2.0 / a)), min=1e-10)
            log_norm = (
                torch.lgamma(0.5 * (a + 1.0))
                - torch.lgamma(0.5 * a)
                - 0.5 * torch.log(math.pi * a * s_eff_sq)
            )
            return log_norm - 0.5 * (a + 1.0) * torch.log1p((d_u ** 2) / (a * s_eff_sq))

        a_f = self.alpha
        s_eff_sq = max((self.brownian_sigma ** 2) * dt + 2.0 * (self.levy_gamma ** 2) * (dt ** (2.0 / a_f)), 1e-10)
        log_norm = (
            math.lgamma(0.5 * (a_f + 1.0))
            - math.lgamma(0.5 * a_f)
            - 0.5 * math.log(math.pi * a_f * s_eff_sq)
        )
        return log_norm - 0.5 * (a_f + 1.0) * torch.log1p((d_u ** 2) / (a_f * s_eff_sq))


class StudentTObservationLoss(nn.Module):
    """Robust Student-t NLL on masked sparse terminal DAE bus PMU observables [V_re, V_im, P, Q] ONLY."""

    def __init__(self, nu: float = 3.0, scale: Union[float, Sequence[float], Tensor] = 0.042) -> None:
        super().__init__()
        self.nu = nu
        self.scale = scale

    def forward(
        self,
        y_pmu_pred: Tensor,
        y_pmu: Tensor,
        obs_mask: Tensor,
        sum_per_sample: bool = False,
        scale_override: Optional[Union[float, Sequence[float], Tensor]] = None,
    ) -> Tensor:
        # y_pmu_pred: [B, S, K+1, Nb, C]; y_pmu: [B, K+1, Nb, C]; obs_mask: [B, K+1, Nb, 1]
        eff_scale = self.scale if scale_override is None else scale_override
        if isinstance(eff_scale, (float, int)):
            scale_sq: Union[float, Tensor] = float(eff_scale) ** 2
        else:
            s_t = torch.as_tensor(eff_scale, device=y_pmu_pred.device, dtype=y_pmu_pred.dtype)
            scale_sq = (s_t.view(1, 1, 1, 1, -1)) ** 2
        y_exp = y_pmu.unsqueeze(1)
        mask_exp = obs_mask.unsqueeze(1)
        diff_sq = ((y_pmu_pred - y_exp) * mask_exp) ** 2  # [B, S, K+1, Nb, C]
        nll = 0.5 * (self.nu + 1.0) * torch.log1p(diff_sq / (self.nu * scale_sq))
        total_nll = torch.sum(nll * mask_exp)
        if sum_per_sample:
            bsz, n_s = y_pmu_pred.shape[0], y_pmu_pred.shape[1]
            return total_nll / max(1, bsz * n_s)
        n_channels = y_pmu_pred.shape[-1]
        denom = torch.clamp(torch.sum(obs_mask) * y_pmu_pred.shape[1] * n_channels, min=1.0)
        return total_nll / denom


class BatchMarginalLevyKhintchineLoss(nn.Module):
    """Multi-scale + Dyadic U-Statistic Brownian-Annihilating ECF discrepancy pooled over B x S x K."""

    def __init__(
        self,
        alpha: float = 1.6,
        brownian_sigma: float = 0.04,
        levy_gamma: float = 0.10,
        num_freqs_U: int = 32,
        max_freq: float = 180.0,
        multi_scale: bool = True,
        obs_mult_ref: float = 1.0,
        pivot_attenuation: float = 1.0,
        enable_pivot_loss: bool = True,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.brownian_sigma = brownian_sigma
        self.levy_gamma = levy_gamma
        self.multi_scale = multi_scale
        self.obs_mult_ref = obs_mult_ref
        self.pivot_attenuation = pivot_attenuation
        self.enable_pivot_loss = enable_pivot_loss
        freqs = torch.linspace(4.0, max_freq, num_freqs_U)
        self.register_buffer("freqs", freqs)
        weights = torch.exp(-0.5 * (freqs / (0.55 * max_freq)) ** 2)
        self.register_buffer("weights", weights / torch.sum(weights))
        self.register_buffer("u_piv", torch.linspace(0.22, 0.58, 16))

    def _scale_discrepancy(
        self,
        d_u_scale: Tensor,
        dt_scale: float,
        alpha_node: Tensor,
        sigma_node: Tensor,
        gamma_node: Tensor,
        obs_weights: Optional[Tensor] = None,
    ) -> Tensor:
        # d_u_scale: [B, S, K_m, Ng] -> pooled over (B, S, K_m) per node Ng
        flat = d_u_scale.reshape(-1, d_u_scale.shape[-1])  # [N_samp, Ng]
        u = self.freqs.to(d_u_scale.device, d_u_scale.dtype).view(-1, 1, 1)  # [U, 1, 1]
        phases = u * flat.unsqueeze(0)  # [U, N_samp, Ng]
        ecf_real = torch.mean(torch.cos(phases), dim=1)  # [U, Ng]
        ecf_imag = torch.mean(torch.sin(phases), dim=1)  # [U, Ng]

        u_2d = self.freqs.to(d_u_scale.device, d_u_scale.dtype).view(-1, 1)  # [U, 1]
        a = alpha_node.view(1, -1)
        sig = sigma_node.view(1, -1)
        gam = gamma_node.view(1, -1)
        char_exp = dt_scale * (0.5 * (sig ** 2) * (u_2d ** 2) + torch.abs(gam * u_2d).pow(a))
        target_real = torch.exp(-char_exp)
        sq_dist = (ecf_real - target_real) ** 2 + ecf_imag ** 2
        w = self.weights.to(d_u_scale.device, d_u_scale.dtype).view(-1, 1)
        per_node = torch.sum(w * sq_dist, dim=0)
        if obs_weights is not None:
            per_node = per_node * obs_weights
        return torch.mean(per_node)

    def _dyadic_ustat_discrepancy(
        self,
        d_u: Tensor,
        dt: float,
        alpha_node: Tensor,
        sigma_node: Tensor,
        gamma_node: Tensor,
        obs_weights: Tensor,
    ) -> Tensor:
        """Variational EM high-SNR scale-pivot U-statistic debiased dyadic operator A_k[Psi](u)."""
        d_det = d_u.detach()
        n_g = d_det.shape[-1]
        flat = d_det.reshape(-1, n_g)  # [N_samp, Ng]
        n_samp = flat.shape[0]
        if n_samp < 8:
            return d_u.new_zeros(())

        q_emp = torch.quantile(flat.abs(), 0.52, dim=0, keepdim=True).clamp(min=1e-4)  # [1, Ng]
        u_piv = self.u_piv.to(d_u.device, d_u.dtype)

        def _ustat_psi(mult: float) -> Tensor:
            ph = (mult * u_piv).view(-1, 1, 1) * (flat / q_emp).unsqueeze(0)
            re = torch.mean(torch.cos(ph), dim=1)
            im = torch.mean(torch.sin(ph), dim=1)
            mag_sq = torch.clamp(
                (n_samp * (re * re + im * im) - 1.0) / max(1.0, float(n_samp - 1)),
                min=0.02,
            )
            return -0.5 * torch.log(mag_sq)

        psi_1 = _ustat_psi(1.0)
        psi_15 = _ustat_psi(1.5)
        psi_2 = _ustat_psi(2.0)
        a2_15 = torch.clamp(2.25 * psi_1 - psi_15, min=1e-5)
        a2_20 = torch.clamp(4.0 * psi_1 - psi_2, min=1e-5)

        u_phys = u_piv.view(-1, 1) / q_emp  # [U_piv, Ng]
        a = alpha_node.view(1, -1)
        sig = sigma_node.view(1, -1)
        gam = gamma_node.view(1, -1)
        levy_term = (gam * u_phys).pow(a)
        a2_th15 = (2.25 - (1.5 ** a)) * dt * levy_term
        a2_th20 = (4.0 - (2.0 ** a)) * dt * levy_term
        psi1_th = dt * (0.5 * (sig ** 2) * (u_phys ** 2) + levy_term)
        emp_ratio = torch.clamp(
            torch.mean(a2_20, dim=0) / torch.clamp(torch.mean(a2_15, dim=0), min=1e-5),
            min=2.66,
            max=3.04,
        )
        th_ratio = ((4.0 - (2.0 ** a)) / torch.clamp(2.25 - (1.5 ** a), min=1e-5)).squeeze(0)
        q_th = (
            self.pivot_attenuation
            * _abs_quantile_gauss_stable(sig * math.sqrt(dt), gam * (dt ** (1.0 / a)), a, p=0.52)
        ).clamp(min=1e-6)
        l_piv = (torch.log(q_emp) - torch.log(q_th)).squeeze(0) ** 2

        piv_term = 0.042 * l_piv
        per_node = (
            0.05 * ((emp_ratio - th_ratio) ** 2)
            + 0.04 * torch.mean((a2_15 - a2_th15) ** 2 + (a2_20 - a2_th20) ** 2, dim=0)
            + 0.03 * torch.mean((psi_1 - psi1_th) ** 2, dim=0)
            + piv_term
        )
        return torch.mean(obs_weights * per_node)

    def forward(
        self,
        d_u: Tensor,
        dt: float,
        alpha_hat: Optional[Tensor] = None,
        sigma_hat: Optional[Tensor] = None,
        gamma_hat: Optional[Tensor] = None,
        sigma_anchor_0: Optional[Tensor] = None,
        du_anchor: Optional[Tensor] = None,
        sigma_innov_mult: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute Variational EM multi-scale ECF + deconvolved dyadic U-statistic discrepancy."""
        n_g = d_u.shape[-1]
        if sigma_anchor_0 is not None:
            inv_s = 1.0 / torch.clamp(sigma_anchor_0.detach().mean(dim=0), min=0.006)
            obs_weights = inv_s / torch.clamp(torch.mean(inv_s), min=1e-6)
            m_weights = (inv_s ** 2) / torch.clamp(torch.mean(inv_s ** 2), min=1e-6)
        else:
            obs_weights = d_u.new_ones((n_g,))
            m_weights = d_u.new_ones((n_g,))

        if alpha_hat is not None and sigma_hat is not None and gamma_hat is not None:
            alpha_node = torch.mean(alpha_hat, dim=0)
            sigma_node = torch.mean(sigma_hat, dim=0)
            gamma_node = torch.mean(gamma_hat, dim=0)
            a_d = alpha_node.detach()
            s_d = sigma_node.detach()
            g_d = torch.clamp(gamma_node.detach(), max=0.28)
        else:
            alpha_node = a_d = d_u.new_full((n_g,), self.alpha)
            sigma_node = s_d = d_u.new_full((n_g,), self.brownian_sigma)
            gamma_node = g_d = d_u.new_full((n_g,), self.levy_gamma)

        loss = self._scale_discrepancy(d_u, dt, a_d, s_d, g_d, obs_weights=obs_weights)
        if self.multi_scale and d_u.shape[2] >= 2:
            k_even = (d_u.shape[2] // 2) * 2
            d_u_2 = d_u[:, :, 0:k_even:2, :] + d_u[:, :, 1:k_even:2, :]
            loss_2 = self._scale_discrepancy(d_u_2, 2.0 * dt, a_d, s_d, g_d, obs_weights=obs_weights)
            loss = 0.5 * (loss + loss_2)

        # enable_pivot_loss=False ablates the whole ratio M-step (pivot, cross-ratio and annihilator terms),
        # leaving the pure ECF E-step.
        if self.enable_pivot_loss and alpha_hat is not None and alpha_node.requires_grad:
            if sigma_innov_mult is not None:
                m_epist = torch.clamp(
                    (sigma_innov_mult.detach() / self.obs_mult_ref).permute(0, 2, 1), min=1.0
                ).unsqueeze(1)
                if du_anchor is not None:
                    anc_det = du_anchor.detach().unsqueeze(1)
                    d_u_mstep = anc_det + (d_u.detach() - anc_det) / m_epist
                else:
                    d_u_mstep = d_u.detach() / m_epist
            else:
                d_u_mstep = d_u.detach()
            loss = loss + self._dyadic_ustat_discrepancy(
                d_u_mstep, dt, alpha_node, sigma_node, gamma_node, m_weights
            )
        return loss


_GP_U = None


def _abs_quantile_gauss_stable(
    sig_sd: Tensor, gam_sc: Tensor, alpha: Tensor, p: float = 0.52, newton_iters: int = 6
) -> Tensor:
    """Exact p-quantile of |sig_sd * N(0,1) + gam_sc * S_alpha| (char. fn exp(-u^2 sig^2/2 - |gam u|^alpha)).

    Uses the Gil-Pelaez inversion F(x) = (2/pi) int_0^inf sin(u x)/u phi(u) du on the scale-normalized
    variable, solved by differentiable Newton steps so gradients flow to (sigma, gamma, alpha).
    """
    global _GP_U
    dtype, device = gam_sc.dtype, gam_sc.device
    s_tot = torch.sqrt(sig_sd ** 2 + gam_sc ** 2).clamp(min=1e-12)
    rs = (sig_sd / s_tot).to(torch.float64)
    rg = (gam_sc / s_tot).to(torch.float64)
    a64 = alpha.to(torch.float64)
    if _GP_U is None or _GP_U.device != device:
        _GP_U = torch.linspace(1e-6, 60.0, 6001, dtype=torch.float64, device=device)
    u = _GP_U.view(-1, *([1] * rs.dim()))
    du = float(_GP_U[1] - _GP_U[0])
    phi = torch.exp(-0.5 * (rs * u) ** 2 - (rg * u).pow(a64))
    # Initial guess: Gaussian-equivalent scale
    x = torch.full_like(rs, 0.70)
    for _ in range(newton_iters):
        cdf = (2.0 / math.pi) * torch.trapezoid(torch.sin(u * x) / u * phi, dx=du, dim=0)
        pdf = (2.0 / math.pi) * torch.trapezoid(torch.cos(u * x) * phi, dx=du, dim=0)
        x = torch.clamp(x - (cdf - p) / pdf.clamp(min=1e-6), min=1e-3, max=50.0)
    return (x.to(dtype) * s_tot)


class LabelFreeVariationalSwingLoss(nn.Module):
    """Normalized Bayes Path ELBO + Multi-Scale Blind Levy-Khintchine physics loss (no hidden labels)."""

    def __init__(
        self,
        alpha: float = 1.6,
        brownian_sigma: float = 0.04,
        levy_gamma: float = 0.10,
        obs_nu: float = 3.0,
        obs_scale: Union[float, Sequence[float], Tensor] = 0.042,
        num_freqs_U: int = 32,
        max_freq: float = 180.0,
        lambda_obs: float = 1.0,
        lambda_angle: float = 5.0,
        lambda_lk_batch: float = 50.0,
        lambda_entropy: float = 1.0,
        lambda_corr_reg: float = 0.5,
        lambda_fut: float = 0.4,
        blind_levy: bool = True,
        init_angle_scale: float = 0.14,
        init_omega_scale: float = 0.05,
        obs_mult_ref: float = 1.0,
        pivot_attenuation: float = 1.0,
        enable_pivot_loss: bool = True,
    ) -> None:
        super().__init__()
        self.blind_levy = blind_levy
        self.init_angle_scale = init_angle_scale
        self.init_omega_scale = init_omega_scale
        self.obs_loss = StudentTObservationLoss(nu=obs_nu, scale=obs_scale)
        self.swing_prior = TailMatchedStableLogPrior(alpha, brownian_sigma, levy_gamma)
        self.lk_batch = BatchMarginalLevyKhintchineLoss(
            alpha,
            brownian_sigma,
            levy_gamma,
            num_freqs_U=num_freqs_U,
            max_freq=max_freq,
            multi_scale=True,
            obs_mult_ref=obs_mult_ref,
            pivot_attenuation=pivot_attenuation,
            enable_pivot_loss=enable_pivot_loss,
        )
        self.lambda_obs = lambda_obs
        self.lambda_angle = lambda_angle
        self.lambda_lk_batch = lambda_lk_batch
        self.lambda_entropy = lambda_entropy
        self.lambda_corr_reg = lambda_corr_reg
        self.lambda_fut = lambda_fut

    def compute_integrated_swing_innovations(
        self,
        delta_coi: Tensor,
        omega: Tensor,
        r_corr: Tensor,
        grid: PowerGridParameters,
        dt: float,
    ) -> Tuple[Tensor, Tensor]:
        """Compute trapezoidal integrated momentum residual dE [B,S,K,Ng] and angle residual dA."""
        p_e = electrical_power(delta_coi, grid.E, grid.G, grid.B)
        rhs_omega = grid.P_m - p_e - grid.D * omega + r_corr
        d_e = grid.M * (omega[:, :, 1:, :] - omega[:, :, :-1, :]) - 0.5 * dt * (
            rhs_omega[:, :, 1:, :] + rhs_omega[:, :, :-1, :]
        )
        d_a = (delta_coi[:, :, 1:, :] - delta_coi[:, :, :-1, :]) - 0.5 * dt * grid.omega_0 * (
            omega[:, :, 1:, :] + omega[:, :, :-1, :]
        )
        return d_e, d_a

    def _init_prior_nll(self, delta_0: Tensor, omega_0: Tensor, grid: PowerGridParameters) -> Tensor:
        delta_eq = grid.delta_eq if grid.delta_eq is not None else torch.zeros_like(grid.M)
        eff_w_scale = self.init_omega_scale / math.sqrt(max(float(grid.omega_0), 1e-6))
        d_err = (delta_0 - delta_eq.view(1, 1, -1)) / self.init_angle_scale
        w_err = omega_0 / eff_w_scale
        # Normalized Student-t(nu=4) prior summed over Ng generators, averaged over (B, S)
        nu = 4.0
        log_c = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi)
        nll_d = -log_c + 0.5 * (nu + 1.0) * torch.log1p((d_err ** 2) / nu) + math.log(self.init_angle_scale)
        nll_w = -log_c + 0.5 * (nu + 1.0) * torch.log1p((w_err ** 2) / nu) + math.log(eff_w_scale)
        return torch.mean(torch.sum(nll_d + nll_w, dim=-1))

    def forward(
        self,
        model_out: Dict[str, Tensor],
        y_pmu: Tensor,
        obs_mask: Tensor,
        grid: PowerGridParameters,
        dt: float,
        obs_scale_override: Optional[Union[float, Sequence[float], Tensor]] = None,
    ) -> Dict[str, Tensor]:
        delta_est = model_out["delta_est"]
        omega_est = model_out["omega_est"]
        r_corr = model_out["r_corr_est"]
        n_g = grid.num_generators
        k_est = delta_est.shape[2] - 1
        dof_est = max(1, (2 * n_g - 1) + n_g * k_est)

        alpha_hat = model_out.get("alpha_hat") if self.blind_levy else None
        sigma_hat = model_out.get("sigma_hat") if self.blind_levy else None
        gamma_hat = model_out.get("gamma_hat") if self.blind_levy else None

        # 1. Masked DAE PMU observation NLL (never reads hidden generator states!)
        if "y_pmu_pred" in model_out:
            l_obs_sum = self.obs_loss(
                model_out["y_pmu_pred"], y_pmu, obs_mask, sum_per_sample=True, scale_override=obs_scale_override
            )
            l_obs = l_obs_sum / dof_est
        else:
            l_obs = self.obs_loss(
                torch.stack([delta_est, omega_est], dim=-1), y_pmu, obs_mask, sum_per_sample=False, scale_override=obs_scale_override
            )

        # 2. Innovation prior: use exact causal dU when available, else trapezoidal dE
        if "du_est" in model_out:
            d_u = model_out["du_est"]
            d_a = delta_est.new_zeros(())
        else:
            d_u, d_a = self.compute_integrated_swing_innovations(delta_est, omega_est, r_corr, grid, dt)

        a_det = alpha_hat.detach() if alpha_hat is not None else None
        s_det = sigma_hat.detach() if sigma_hat is not None else None
        g_det = torch.clamp(gamma_hat.detach(), max=0.28) if gamma_hat is not None else None

        l_innov_sum = torch.mean(torch.sum(-self.swing_prior(d_u, dt, a_det, s_det, g_det), dim=(-1, -2)))
        l_init_sum = self._init_prior_nll(delta_est[:, :, 0, :], omega_est[:, :, 0, :], grid)
        l_prior = (l_innov_sum + l_init_sum) / dof_est
        l_angle = torch.mean(d_a ** 2)
        l_lk = self.lk_batch(
            d_u,
            dt,
            alpha_hat,
            sigma_hat,
            gamma_hat,
            sigma_anchor_0=model_out.get("sigma_anchor_0"),
            du_anchor=model_out.get("du_anchor"),
            sigma_innov_mult=model_out.get("sigma_innov_mult"),
        )
        # Normalize entropy by exact degrees of freedom so lambda_entropy=1.0 is true Bayes KL
        l_ent = -torch.mean(model_out["log_det_est"]) / dof_est
        l_reg = torch.mean(r_corr ** 2)
        if "mismatch_reg" in model_out:
            l_reg = l_reg + 0.15 * model_out["mismatch_reg"]

        total = (
            self.lambda_obs * l_obs
            + l_prior
            + self.lambda_angle * l_angle
            + self.lambda_lk_batch * l_lk
            + self.lambda_entropy * l_ent
            + self.lambda_corr_reg * l_reg
        )

        l_fut = delta_est.new_zeros(())
        if self.lambda_fut > 0.0 and "delta_fut" in model_out and "omega_fut" in model_out:
            k_fut = model_out["delta_fut"].shape[2]
            dof_fut = max(1, n_g * k_fut)
            if "du_fut" in model_out:
                d_u_fut = model_out["du_fut"]
                d_a_fut = delta_est.new_zeros(())
            else:
                d_join = torch.cat([delta_est[:, :, -1:, :], model_out["delta_fut"]], dim=2)
                w_join = torch.cat([omega_est[:, :, -1:, :], model_out["omega_fut"]], dim=2)
                r_fut = model_out.get("r_corr_fut", torch.zeros_like(model_out["delta_fut"]))
                r_join = torch.cat([r_corr[:, :, -1:, :], r_fut], dim=2)
                d_u_fut, d_a_fut = self.compute_integrated_swing_innovations(d_join, w_join, r_join, grid, dt)

            a_fut = alpha_hat.detach() if alpha_hat is not None else None
            s_fut = sigma_hat.detach() if sigma_hat is not None else None
            g_fut = torch.clamp(gamma_hat.detach(), max=0.28) if gamma_hat is not None else None
            l_fut_raw = (
                -torch.mean(self.swing_prior(d_u_fut, dt, a_fut, s_fut, g_fut))
                + self.lambda_angle * torch.mean(d_a_fut ** 2)
                + self.lambda_lk_batch * self.lk_batch(d_u_fut, dt, a_fut, s_fut, g_fut)
                + self.lambda_entropy * (-torch.mean(model_out["log_det_fut"]) / dof_fut)
            )
            l_fut = l_fut_raw.detach()
            total = total + self.lambda_fut * l_fut_raw

        return {
            "loss": total,
            "l_obs": l_obs.detach(),
            "l_prior": l_prior.detach(),
            "l_angle": l_angle.detach(),
            "l_lk_batch": l_lk.detach(),
            "l_entropy": l_ent.detach(),
            "l_fut": l_fut,
        }
