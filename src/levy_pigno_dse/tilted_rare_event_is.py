"""CUEP-Guided Big-Jump Mixture Importance Sampling & Time-to-Boundary Margin (Theorem 2)."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import scipy.special as _scipy_special
import torch
from torch import Tensor

from .graph_transport_operator import LevyPIGNO
from .power_grid_levy_sde import (
    PowerGridParameters,
    compute_directional_pebs_barriers,
    compute_pebs_energy_barriers,
    compute_terminal_pmu_observables,
    compute_transient_energy,
    to_coi_coordinates,
)


def _student_t_icdf(nu: float, u: Tensor) -> Tensor:
    """Evaluate exact inverse CDF of Student-t_nu on quantile tensor u in (0, 1)."""
    u_clamped = torch.clamp(u.detach().to(device="cpu", dtype=torch.float64), min=1e-6, max=1.0 - 1e-6)
    t_np = _scipy_special.stdtrit(nu, u_clamped.numpy())
    return torch.from_numpy(t_np).to(device=u.device, dtype=u.dtype)


class CUEPBigJumpMixtureIS:
    """Unbiased rare-event & time-to-boundary estimator via CUEP-Guided Big-Jump Mixture IS.

    Implements three sampling modes for controlled ablation:
      - 'bjp_mixture': Defensive Rank-1 Big-Jump Mixture guided by PEBS/CUEP energy deficits
        with universal weight bound w <= 1 / (1 - eta) and bounded relative error as P -> 0.
      - 'fixed_subspace': Legacy v1 linear-gradient top-r_c subspace Student-t tilting.
      - 'full_space': Naive full-space Student-t tilting (demonstrating exponential ESS collapse).
    """

    def __init__(
        self,
        tilted_nu: float = 1.35,
        scale_multiplier: float = 1.5,
        shift_step: float = 1.0,
        subspace_rank_rc: int = 4,
        critical_angle_rad: float = 0.5 * math.pi,
        dt_pmu: float = 0.02,
        defensive_eta: float = 0.70,
        mode: str = "bjp_mixture",
        full_space_tilt: Optional[bool] = None,
        boundary_mode: str = "pebs_or_angle",
        dimension_adaptive_scale: bool = True,
        stratum_lhs_background: bool = True,
        rank2_weight_fraction: float = 0.25,
        generator_scaled_rank2: bool = True,
        coherent_gen_boost: float = 0.50,
        chord_probe_z: float = 35.0,
        dimension_adaptive_rank2: bool = True,
        single_gen_chord_probe: bool = True,
        coherent_stride4_probe: bool = True,
        coherent_temporal_decay: float = 0.92,
        pebs_ray_blend: float = 0.15,
        latent_tail_hazard: bool = True,
        dimension_adaptive_shift: bool = True,
        shift_dim_exponent: float = 0.16,
        owen_zhou_cv: bool = True,
        analytical_union_cv: bool = True,
        union_cv_tau: float = 0.95,
        coherent_double_union_cv: bool = False,
        union_cv_tau_base: float = 0.910,
        union_cv_tau_span: float = 0.040,
        union_cv_tau_power: float = 0.5,
        coherent_double_cv_tau: float = 0.50,
        independent_cv_blocks: bool = True,
    ) -> None:
        self.tilted_nu = tilted_nu
        self.scale_multiplier = scale_multiplier
        self.shift_step = shift_step
        self.subspace_rank_rc = subspace_rank_rc
        self.critical_angle_rad = critical_angle_rad
        self.dt_pmu = dt_pmu
        self.defensive_eta = defensive_eta
        if full_space_tilt is not None:
            self.mode = "full_space" if full_space_tilt else "fixed_subspace"
        else:
            self.mode = mode
        self.boundary_mode = boundary_mode
        self.dimension_adaptive_scale = dimension_adaptive_scale
        self.stratum_lhs_background = stratum_lhs_background
        self.rank2_weight_fraction = rank2_weight_fraction
        self.generator_scaled_rank2 = generator_scaled_rank2
        self.coherent_gen_boost = coherent_gen_boost
        self.chord_probe_z = chord_probe_z
        self.dimension_adaptive_rank2 = dimension_adaptive_rank2
        self.single_gen_chord_probe = single_gen_chord_probe
        self.coherent_stride4_probe = coherent_stride4_probe
        self.coherent_temporal_decay = coherent_temporal_decay
        self.pebs_ray_blend = pebs_ray_blend
        self.latent_tail_hazard = latent_tail_hazard
        self.dimension_adaptive_shift = dimension_adaptive_shift
        self.shift_dim_exponent = shift_dim_exponent
        self.owen_zhou_cv = owen_zhou_cv
        self.analytical_union_cv = analytical_union_cv
        self.union_cv_tau = union_cv_tau
        self.coherent_double_union_cv = coherent_double_union_cv
        self.union_cv_tau_base = union_cv_tau_base
        self.union_cv_tau_span = union_cv_tau_span
        self.union_cv_tau_power = union_cv_tau_power
        self.coherent_double_cv_tau = coherent_double_cv_tau
        self.independent_cv_blocks = independent_cv_blocks

    @staticmethod
    def _base_tail_exceedance_prob(z_thresh_64: Tensor, nu_base: float, pi_base: float) -> Tensor:
        """Exact P_{p_base}(Z >= z_thresh) = F_{base}(-z_thresh) in float64 via SciPy ndtr/stdtr."""
        z_neg_np = (-z_thresh_64.detach().to(device="cpu", dtype=torch.float64)).numpy()
        if pi_base <= 0.0:
            p_np = _scipy_special.ndtr(z_neg_np)
        elif pi_base >= 1.0:
            p_np = _scipy_special.stdtr(nu_base, z_neg_np)
        else:
            p_np = (1.0 - pi_base) * _scipy_special.ndtr(z_neg_np) + pi_base * _scipy_special.stdtr(
                nu_base, z_neg_np
            )
        return torch.from_numpy(p_np).to(device=z_thresh_64.device, dtype=torch.float64)

    @classmethod
    def _coherent_rank12_union_expectation(
        cls,
        z_thr1_p64: Tensor,
        z_thr1_n64: Tensor,
        z_thr2_p64: Tensor,
        z_thr2_n64: Tensor,
        nu_base: float,
        pi_base: float,
    ) -> Tensor:
        """Exact closed-form P_{p_base}(Rank-1 single-jump OR Rank-2 same-generator double-jump) in float64."""
        p1p = cls._base_tail_exceedance_prob(z_thr1_p64, nu_base, pi_base)
        p1n = cls._base_tail_exceedance_prob(z_thr1_n64, nu_base, pi_base)
        if bool(torch.all(z_thr2_p64 >= z_thr1_p64)) and bool(torch.all(z_thr2_n64 >= z_thr1_n64)):
            return 1.0 - torch.prod(torch.clamp(1.0 - p1p - p1n, min=0.0, max=1.0))

        p2p = cls._base_tail_exceedance_prob(z_thr2_p64, nu_base, pi_base)
        p2n = cls._base_tail_exceedance_prob(z_thr2_n64, nu_base, pi_base)
        p2p_eff = torch.maximum(p1p, p2p)
        p2n_eff = torch.maximum(p1n, p2n)
        q_pos = torch.clamp(p2p_eff - p1p, min=0.0)
        q_neg = torch.clamp(p2n_eff - p1n, min=0.0)
        r_stay = torch.clamp(1.0 - p2p_eff - p2n_eff, min=1e-12)
        u_pos = q_pos / r_stay
        u_neg = q_neg / r_stay
        p_bar_g = torch.prod(r_stay, dim=-1) * (
            (1.0 + torch.sum(u_pos, dim=-1)) * (1.0 + torch.sum(u_neg, dim=-1))
            - torch.sum(u_pos * u_neg, dim=-1)
        )
        return 1.0 - torch.prod(torch.clamp(p_bar_g, min=0.0, max=1.0))

    @staticmethod
    def student_t_log_prob_elementwise(z: Tensor, loc: Tensor, scale: Tensor, nu: float) -> Tensor:
        log_c = (
            math.lgamma(0.5 * (nu + 1.0))
            - math.lgamma(0.5 * nu)
            - 0.5 * math.log(nu * math.pi)
        )
        scaled = (z - loc) / scale
        return log_c - torch.log(scale) - 0.5 * (nu + 1.0) * torch.log1p((scaled * scaled) / nu)

    @classmethod
    def symmetric_bimodal_t_log_prob(cls, z: Tensor, shift_mag: Tensor, scale: Tensor, nu: float) -> Tensor:
        """Closed-form log-density of 0.5*t(+shift, scale) + 0.5*t(-shift, scale)."""
        lp_pos = cls.student_t_log_prob_elementwise(z, shift_mag, scale, nu)
        lp_neg = cls.student_t_log_prob_elementwise(z, -shift_mag, scale, nu)
        return torch.logaddexp(lp_pos, lp_neg) - math.log(2.0)

    @classmethod
    def asymmetric_bimodal_t_log_prob(
        cls,
        z: Tensor,
        shift_pos: Tensor,
        shift_neg: Tensor,
        scale_pos: Tensor,
        scale_neg: Tensor,
        rho_pos: Tensor,
        nu: float,
    ) -> Tensor:
        """Closed-form log-density of rho*t(+z_pos, s_pos) + (1-rho)*t(-z_neg, s_neg)."""
        rho_c = torch.clamp(rho_pos, min=1e-6, max=1.0 - 1e-6)
        lp_pos = cls.student_t_log_prob_elementwise(z, shift_pos, scale_pos, nu)
        lp_neg = cls.student_t_log_prob_elementwise(z, -shift_neg, scale_neg, nu)
        return torch.logaddexp(torch.log(rho_c) + lp_pos, torch.log(1.0 - rho_c) + lp_neg)

    def _evaluate_boundary_crossing(
        self,
        delta_fut: Tensor,
        omega_fut: Tensor,
        grid: PowerGridParameters,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Return (exceed_mask [N, Kf], is_event [N], tau_bdry [N])."""
        n_samp, k_f, n_g = delta_fut.shape
        device, dtype = delta_fut.device, delta_fut.dtype
        delta_eq = grid.delta_eq if grid.delta_eq is not None else torch.zeros(n_g, device=device, dtype=dtype)
        excursion = torch.abs(delta_fut - delta_eq.view(1, 1, n_g))
        if grid.pebs_crit_angles is not None and self.boundary_mode == "pebs_or_angle":
            ang_thresh = torch.minimum(
                torch.full_like(grid.pebs_crit_angles, self.critical_angle_rad),
                grid.pebs_crit_angles,
            ).view(1, 1, n_g)
        else:
            ang_thresh = torch.full((1, 1, n_g), self.critical_angle_rad, device=device, dtype=dtype)

        exceed_ang = torch.any(excursion > ang_thresh, dim=-1)  # [N, Kf]
        if self.boundary_mode == "pebs_or_angle":
            barriers = grid.pebs_barriers
            if barriers is None:
                barriers, _ = compute_pebs_energy_barriers(grid)
            v_traj = compute_transient_energy(delta_fut, omega_fut, grid)  # [N, Kf]
            min_barrier = torch.min(barriers)
            omega_coi = to_coi_coordinates(omega_fut, grid.M)
            outward = torch.sum(grid.M.view(1, 1, n_g) * (delta_fut - delta_eq.view(1, 1, n_g)) * omega_coi, dim=-1) > 0.0
            exceed_mask = exceed_ang | ((v_traj > min_barrier) & outward)
        else:
            exceed_mask = exceed_ang

        is_event = torch.any(exceed_mask, dim=-1).to(dtype)
        first_idx = torch.argmax(exceed_mask.to(torch.int64), dim=-1) + 1
        tau_bdry = torch.where(
            is_event > 0.5,
            first_idx.to(dtype) * self.dt_pmu,
            torch.full((n_samp,), float(k_f) * self.dt_pmu, device=device, dtype=dtype),
        )
        return exceed_mask, is_event, tau_bdry

    def _compute_bjp_parameters(
        self,
        model: LevyPIGNO,
        grid: PowerGridParameters,
        x_last_nodes: Tensor,
        h_nodes: Tensor,
        alpha_hat: Optional[Tensor] = None,
        gamma_hat: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Compute directional washboard PEBS parameters (pi, z_pos, z_neg, s_pos, s_neg, rho_pos)."""
        device, dtype = h_nodes.device, h_nodes.dtype
        n_g = grid.num_generators
        k_f = model.k_fut

        v_pos, v_neg, r_pos, r_neg = compute_directional_pebs_barriers(grid)
        barriers = grid.pebs_barriers
        if barriers is None:
            barriers, _ = compute_pebs_energy_barriers(grid)
        min_b = torch.min(barriers)

        d_curr = x_last_nodes[0, :, 0]
        w_curr = to_coi_coordinates(x_last_nodes[0, :, 1].unsqueeze(0), grid.M).squeeze(0)
        v_curr = compute_transient_energy(d_curr.unsqueeze(0), w_curr.unsqueeze(0), grid).squeeze(0)
        delta_eq = grid.delta_eq if grid.delta_eq is not None else torch.zeros(n_g, device=device, dtype=dtype)

        rw = float(self.pebs_ray_blend)
        dv_pos = torch.clamp((1.0 - rw) * min_b + rw * v_pos - v_curr, min=0.05)  # [Ng]
        dv_neg = torch.clamp((1.0 - rw) * min_b + rw * v_neg - v_curr, min=0.05)  # [Ng]
        ang_pos = torch.minimum(torch.full_like(r_pos, self.critical_angle_rad), r_pos)
        ang_neg = torch.minimum(torch.full_like(r_neg, self.critical_angle_rad), r_neg)
        da_pos = torch.clamp(ang_pos - (d_curr - delta_eq), min=0.05)
        da_neg = torch.clamp(ang_neg + (d_curr - delta_eq), min=0.05)

        # Union PEBS + angle-crossing momentum threshold incorporating terminal & restoring-torque drift
        rem_steps = torch.arange(k_f, 0, -1, device=device, dtype=dtype).view(1, k_f)
        k_elapsed = torch.arange(k_f, device=device, dtype=dtype).view(1, k_f)
        omega_0 = max(float(grid.omega_0), 1e-6)
        inv_sqrt_w0 = 1.0 / math.sqrt(omega_0)
        min_u = 0.08 * inv_sqrt_w0
        den_kin = torch.clamp(omega_0 * rem_steps * self.dt_pmu, min=1e-4)
        _, p_e_curr = compute_terminal_pmu_observables(d_curr.unsqueeze(0), grid)
        tau_sync = grid.P_m - p_e_curr.squeeze(0) - grid.D * w_curr
        mw_eff = (grid.M * w_curr).unsqueeze(-1) + 0.35 * (k_elapsed * self.dt_pmu) * tau_sync.unsqueeze(-1)
        u_e_pos = torch.clamp(
            torch.sqrt(2.0 * grid.M.unsqueeze(-1) * dv_pos.unsqueeze(-1) / omega_0 + mw_eff * mw_eff) - mw_eff,
            min=min_u,
        )
        u_e_neg = torch.clamp(
            torch.sqrt(2.0 * grid.M.unsqueeze(-1) * dv_neg.unsqueeze(-1) / omega_0 + mw_eff * mw_eff) + mw_eff,
            min=min_u,
        )
        u_k_pos = torch.clamp((grid.M * da_pos).unsqueeze(-1) / den_kin - mw_eff, min=min_u)
        u_k_neg = torch.clamp((grid.M * da_neg).unsqueeze(-1) / den_kin + mw_eff, min=min_u)
        if self.boundary_mode == "pebs_or_angle":
            u_pos = torch.minimum(u_e_pos, u_k_pos)
            u_neg = torch.minimum(u_e_neg, u_k_neg)
        else:
            u_pos, u_neg = u_k_pos, u_k_neg

        # Probe bidirectional tail-chord innovation sensitivity via single batched forward pass
        zp = max(float(self.chord_probe_z), 1e-2)
        with torch.no_grad():
            g_idx = torch.arange(n_g, device=device)
            if self.single_gen_chord_probe and self.coherent_stride4_probe:
                # Pi_G-equivariant Stride-4 disjoint 3-step coherent kinetic-energy probe [1, 1 + 2*n_phases*Ng, Ng, Kf]
                n_phases = min(4, max(1, k_f))
                z_batch = torch.zeros(1, 1 + 2 * n_phases * n_g, n_g, k_f, device=device, dtype=dtype)
                for ph in range(n_phases):
                    z_batch[:, 1 + (2 * ph + 0) * n_g + g_idx, g_idx, ph::n_phases] = zp
                    z_batch[:, 1 + (2 * ph + 1) * n_g + g_idx, g_idx, ph::n_phases] = -zp
                du_batch, _ = model.forward_fut_innovations(z_batch, x_last_nodes, h_nodes, grid)
                du_0 = du_batch[0, 0]  # [Kf, Ng]
                du_0_nk = du_0.T  # [Ng, Kf]

                eff_scale_pos = torch.zeros(n_g, k_f, device=device, dtype=dtype)
                eff_scale_neg = torch.zeros(n_g, k_f, device=device, dtype=dtype)
                inv_m = (1.0 / grid.M).view(1, n_g)
                decay = float(self.coherent_temporal_decay)
                for ph in range(n_phases):
                    dp_ph = du_batch[0, 1 + (2 * ph + 0) * n_g : 1 + (2 * ph + 1) * n_g] - du_0.unsqueeze(0)
                    dn_ph = du_batch[0, 1 + (2 * ph + 1) * n_g : 1 + (2 * ph + 2) * n_g] - du_0.unsqueeze(0)
                    for k in range(ph, k_f, n_phases):
                        p_coh_p = dp_ph[:, k, :].clone()
                        p_coh_n = dn_ph[:, k, :].clone()
                        if k - 1 >= 0 and n_phases >= 3:
                            p_coh_p = p_coh_p + decay * dp_ph[:, k - 1, :]
                            p_coh_n = p_coh_n + decay * dn_ph[:, k - 1, :]
                        if k + 1 < k_f and n_phases >= 3:
                            p_coh_p = p_coh_p + decay * dp_ph[:, k + 1, :]
                            p_coh_n = p_coh_n + decay * dn_ph[:, k + 1, :]
                        eff_scale_pos[:, k] = torch.sqrt(grid.M * torch.sum((p_coh_p ** 2) * inv_m, dim=-1)) / zp
                        eff_scale_neg[:, k] = torch.sqrt(grid.M * torch.sum((p_coh_n ** 2) * inv_m, dim=-1)) / zp
                eff_scale_pos = torch.clamp(eff_scale_pos, min=1e-3)
                eff_scale_neg = torch.clamp(eff_scale_neg, min=1e-3)
            elif self.single_gen_chord_probe:
                # Pi_G-equivariant single-generator Rank-1 chord probe [1, 1 + 4*Ng, Ng, Kf]
                m_e = torch.zeros((n_g, k_f), device=device, dtype=dtype)
                m_e[:, 0::2] = 1.0
                z_batch = torch.zeros(1, 1 + 4 * n_g, n_g, k_f, device=device, dtype=dtype)
                z_batch[:, 1 + 0 * n_g + g_idx, g_idx, 0::2] = zp
                z_batch[:, 1 + 1 * n_g + g_idx, g_idx, 0::2] = -zp
                z_batch[:, 1 + 2 * n_g + g_idx, g_idx, 1::2] = zp
                z_batch[:, 1 + 3 * n_g + g_idx, g_idx, 1::2] = -zp
                du_batch, _ = model.forward_fut_innovations(z_batch, x_last_nodes, h_nodes, grid)
                du_0_nk = du_batch[0, 0].detach().T  # [Ng, Kf]
                du_ep = du_batch[0, 1 + 0 * n_g + g_idx, :, g_idx]  # [Ng, Kf]
                du_en = du_batch[0, 1 + 1 * n_g + g_idx, :, g_idx]
                du_op = du_batch[0, 1 + 2 * n_g + g_idx, :, g_idx]
                du_on = du_batch[0, 1 + 3 * n_g + g_idx, :, g_idx]
                gain_even = torch.abs(du_ep - du_en) / (2.0 * zp)
                gain_odd = torch.abs(du_op - du_on) / (2.0 * zp)
                eff_scale_pos = eff_scale_neg = torch.clamp(gain_even * m_e + gain_odd * (1.0 - m_e), min=1e-3)
            else:
                m_e = torch.zeros((n_g, k_f), device=device, dtype=dtype)
                m_e[:, 0::2] = 1.0
                z_batch = torch.zeros(1, 5, n_g, k_f, device=device, dtype=dtype)
                z_batch[:, 1, :, 0::2] = zp
                z_batch[:, 2, :, 0::2] = -zp
                z_batch[:, 3, :, 1::2] = zp
                z_batch[:, 4, :, 1::2] = -zp
                du_batch, _ = model.forward_fut_innovations(z_batch, x_last_nodes, h_nodes, grid)
                du_0_nk = du_batch[:, 0].detach().squeeze(0).T  # [Ng, Kf]
                gain_even = (torch.abs(du_batch[:, 1] - du_batch[:, 2]) / (2.0 * zp)).squeeze(0).T
                gain_odd = (torch.abs(du_batch[:, 3] - du_batch[:, 4]) / (2.0 * zp)).squeeze(0).T
                eff_scale_pos = eff_scale_neg = torch.clamp(gain_even * m_e + gain_odd * (1.0 - m_e), min=1e-3)

        z_crit_pos = torch.clamp((u_pos - du_0_nk) / eff_scale_pos, min=1.5, max=500.0)
        z_crit_neg = torch.clamp((u_neg + du_0_nk) / eff_scale_neg, min=1.5, max=500.0)

        if self.latent_tail_hazard:
            nu_base = float(model.base_dist.nu)
            lp_z = -nu_base * torch.log(z_crit_pos)
            ln_z = -nu_base * torch.log(z_crit_neg)
            rho_pos = torch.clamp(torch.exp(lp_z - torch.logaddexp(lp_z, ln_z)), min=0.12, max=0.88).reshape(-1)
            log_hazard = torch.logaddexp(lp_z, ln_z)
        else:
            if alpha_hat is None or gamma_hat is None:
                a_pred, _, g_pred = model.levy_head(h_nodes)
                a_node = a_pred[0].detach()
                g_node = g_pred[0].detach()
            else:
                a_node = alpha_hat.reshape(-1).to(device=device, dtype=dtype)
                g_node = gamma_hat.reshape(-1).to(device=device, dtype=dtype)

            a_exp = a_node.unsqueeze(-1)
            lp_z = -a_exp * torch.log(z_crit_pos)
            ln_z = -a_exp * torch.log(z_crit_neg)
            rho_pos = torch.clamp(torch.exp(lp_z - torch.logaddexp(lp_z, ln_z)), min=0.12, max=0.88).reshape(-1)
            # Big-jump asymptotic hazard summing + and - directional escape rays
            log_hazard = a_exp * torch.log(torch.clamp(g_node, min=1e-4)).unsqueeze(-1) + torch.logaddexp(
                -a_exp * torch.log(u_pos), -a_exp * torch.log(u_neg)
            )
        pi_nk = torch.softmax(log_hazard.reshape(-1), dim=0)  # [Ng * Kf]

        eff_shift = (
            self.shift_step * ((4.0 / max(4.0, float(n_g))) ** self.shift_dim_exponent)
            if self.dimension_adaptive_shift
            else self.shift_step
        )
        z_shift_pos = (eff_shift * z_crit_pos).reshape(-1)
        z_shift_neg = (eff_shift * z_crit_neg).reshape(-1)
        dim_factor = ((4.0 / max(4.0, float(n_g))) ** 0.20) if self.dimension_adaptive_scale else 1.0
        eff_mult = self.scale_multiplier * dim_factor
        z_scale_pos = torch.clamp(eff_mult * (0.5 * z_crit_pos), min=1.5).reshape(-1)
        z_scale_neg = torch.clamp(eff_mult * (0.5 * z_crit_neg), min=1.5).reshape(-1)
        return pi_nk, z_shift_pos, z_shift_neg, z_scale_pos, z_scale_neg, rho_pos

    def estimate_rare_event(
        self,
        model: LevyPIGNO,
        grid: PowerGridParameters,
        x_last_nodes: Tensor,
        h_nodes: Tensor,
        num_is_samples: int = 128,
        seed: int = 42,
        alpha_hat: Optional[Tensor] = None,
        gamma_hat: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """Compute unbiased rare-event instability probability & time-to-boundary distribution."""
        device, dtype = h_nodes.device, h_nodes.dtype
        gen = torch.Generator(device=device).manual_seed(seed)
        if self.tilted_nu > model.base_dist.nu:
            raise ValueError("Theorem 2 requires tilted_nu <= base_dist.nu for bounded IS weights.")

        n_g = grid.num_generators
        fut_dim = n_g * model.k_fut

        if self.mode == "bjp_mixture":
            pi_flat, z_s_pos, z_s_neg, sc_pos, sc_neg, rho_pos = self._compute_bjp_parameters(
                model, grid, x_last_nodes, h_nodes, alpha_hat=alpha_hat, gamma_hat=gamma_hat
            )
            with torch.no_grad():
                r2_scale = ((4.0 / max(4.0, float(n_g))) ** 0.25) if self.dimension_adaptive_rank2 else 1.0
                r2_frac_eff = self.rank2_weight_fraction * r2_scale
                use_two_blocks = (
                    self.independent_cv_blocks
                    and (self.analytical_union_cv or self.owen_zhou_cv)
                    and num_is_samples >= 16
                    and (num_is_samples % 2 == 0)
                )

                # Deterministic Rank-1 & Rank-2 ray/pair discrete distributions (shared across independent blocks)
                ray_probs = torch.cat([pi_flat * rho_pos, pi_flat * (1.0 - rho_pos)], dim=0)
                ray_probs = ray_probs / torch.clamp(torch.sum(ray_probs), min=1e-12)
                sort_idx = torch.argsort(ray_probs, descending=True)
                ray_cdf = torch.cumsum(ray_probs[sort_idx], dim=0)
                ray_cdf[-1] = 1.0

                z_s2_pos = 0.55 * z_s_pos
                z_s2_neg = 0.55 * z_s_neg
                sc2_pos = 0.75 * sc_pos
                sc2_neg = 0.75 * sc_neg

                d1_pairs = torch.empty((0,), device=device, dtype=torch.long)
                d2_pairs = torch.empty((0,), device=device, dtype=torch.long)
                varpi = torch.empty((0,), device=device, dtype=dtype)
                m_pairs = 0
                if fut_dim >= 2 and r2_frac_eff > 0.0:
                    k_top = min(max(8, 2 * n_g), fut_dim) if self.generator_scaled_rank2 else min(8, fut_dim)
                    top_haz = torch.topk(pi_flat, k=k_top).indices
                    p_i, p_j = torch.triu_indices(k_top, k_top, offset=1, device=device)
                    cand_d1 = top_haz[p_i]
                    cand_d2 = top_haz[p_j]
                    pair_scores = pi_flat[cand_d1] * pi_flat[cand_d2]
                    if self.coherent_gen_boost > 0.0 and model.k_fut > 1:
                        same_gen = ((cand_d1 // model.k_fut) == (cand_d2 // model.k_fut)).to(dtype)
                        pair_scores = pair_scores * (1.0 + self.coherent_gen_boost * same_gen)
                    m_cap = max(16, 2 * n_g) if self.generator_scaled_rank2 else 16
                    m_pairs = min(m_cap, pair_scores.numel())
                    top_p_idx = torch.topk(pair_scores, k=m_pairs).indices
                    d1_pairs = cand_d1[top_p_idx]
                    d2_pairs = cand_d2[top_p_idx]
                    varpi = torch.softmax(torch.log(torch.clamp(pair_scores[top_p_idx], min=1e-12)), dim=0)
                    rp1 = rho_pos[d1_pairs]
                    rp2 = rho_pos[d2_pairs]
                    quad_probs = (varpi.unsqueeze(-1) * torch.stack(
                        [rp1 * rp2, rp1 * (1.0 - rp2), (1.0 - rp1) * rp2, (1.0 - rp1) * (1.0 - rp2)],
                        dim=-1,
                    )).reshape(-1)
                    quad_probs = quad_probs / torch.clamp(torch.sum(quad_probs), min=1e-12)
                    q_sort = torch.argsort(quad_probs, descending=True)
                    quad_cdf = torch.cumsum(quad_probs[q_sort], dim=0)
                    quad_cdf[-1] = 1.0

                def _stratum_lhs_block(n_rows: int) -> Tensor:
                    if n_rows <= 0:
                        return torch.empty((0, fut_dim), device=device, dtype=dtype)
                    if n_rows < 4:
                        return model.base_dist.sample(
                            (n_rows, fut_dim), device=device, dtype=dtype, generator=gen
                        )
                    rk = torch.argsort(
                        torch.rand((n_rows, fut_dim), generator=gen, device=device, dtype=dtype), dim=0
                    )
                    xi = torch.rand((n_rows, fut_dim), generator=gen, device=device, dtype=dtype)
                    return model.base_dist.icdf((rk.to(dtype) + xi) / float(n_rows))

                def _sample_bjp_block(n_blk: int, n0_b: int, n1_b: int, n2_b: int) -> Tensor:
                    if self.stratum_lhs_background:
                        half0_b = n0_b // 2
                        if half0_b >= 2:
                            rk0 = torch.argsort(
                                torch.rand((half0_b, fut_dim), generator=gen, device=device, dtype=dtype), dim=0
                            )
                            xi0 = torch.rand((half0_b, fut_dim), generator=gen, device=device, dtype=dtype)
                            mag0 = model.base_dist.icdf(0.5 + 0.5 * (rk0.to(dtype) + xi0) / float(half0_b))
                            sgn0 = torch.where(
                                torch.rand((half0_b, fut_dim), generator=gen, device=device, dtype=dtype) < 0.5, -1.0, 1.0
                            ).to(dtype)
                            zh0 = mag0 * sgn0
                            rem0 = (
                                model.base_dist.sample((n0_b - 2 * half0_b, fut_dim), device=device, dtype=dtype, generator=gen)
                                if n0_b > 2 * half0_b
                                else torch.empty((0, fut_dim), device=device, dtype=dtype)
                            )
                            z0_blk = torch.cat([zh0, -zh0, rem0], dim=0)
                        else:
                            z0_blk = model.base_dist.sample((n0_b, fut_dim), device=device, dtype=dtype, generator=gen)
                            if half0_b > 0:
                                z0_blk[half0_b : 2 * half0_b] = -z0_blk[:half0_b]
                        z_blk = torch.cat(
                            [z0_blk, _stratum_lhs_block(n1_b), _stratum_lhs_block(n2_b)], dim=0
                        )
                    else:
                        z_blk = model.base_dist.sample(
                            (n_blk, fut_dim), device=device, dtype=dtype, generator=gen
                        )
                        half0_b = n0_b // 2
                        if half0_b > 0:
                            z_blk[half0_b : 2 * half0_b, :] = -z_blk[:half0_b, :]

                    if n1_b > 0:
                        u0_r1 = torch.rand((), generator=gen, device=device, dtype=dtype)
                        u_grid1 = (torch.arange(n1_b, device=device, dtype=dtype) + u0_r1) / float(n1_b)
                        ray_pos = torch.clamp(torch.searchsorted(ray_cdf, u_grid1, right=False), max=2 * fut_dim - 1)
                        ray_idx = sort_idx[ray_pos]
                        choose_pos = ray_idx < fut_dim
                        comp_idx = ray_idx % fut_dim

                        xi_r1 = float(torch.rand((), generator=gen, device=device, dtype=dtype).item())
                        phi_inv = (math.sqrt(5.0) - 1.0) / 2.0
                        u_rad1 = torch.remainder(
                            xi_r1 + torch.arange(n1_b, device=device, dtype=torch.float64) * phi_inv, 1.0
                        )
                        t_draw = _student_t_icdf(self.tilted_nu, u_rad1).to(dtype=dtype)
                        jump_vals = torch.where(
                            choose_pos,
                            z_s_pos[comp_idx] + sc_pos[comp_idx] * t_draw,
                            -z_s_neg[comp_idx] + sc_neg[comp_idx] * t_draw,
                        )
                        r1_rows = torch.arange(n0_b, n0_b + n1_b, device=device)
                        z_blk[r1_rows, comp_idx] = jump_vals

                    if n2_b > 0 and m_pairs > 0:
                        u0_r2 = torch.rand((), generator=gen, device=device, dtype=dtype)
                        u_grid2 = (torch.arange(n2_b, device=device, dtype=dtype) + u0_r2) / float(n2_b)
                        q_pos = torch.clamp(torch.searchsorted(quad_cdf, u_grid2, right=False), max=4 * m_pairs - 1)
                        quad_idx = q_sort[q_pos]
                        pair_sel = quad_idx // 4
                        rem_q = quad_idx % 4
                        sel_d1 = d1_pairs[pair_sel]
                        sel_d2 = d2_pairs[pair_sel]
                        c2_1 = (rem_q == 0) | (rem_q == 1)
                        c2_2 = (rem_q == 0) | (rem_q == 2)

                        xi_2a = float(torch.rand((), generator=gen, device=device, dtype=dtype).item())
                        xi_2b = float(torch.rand((), generator=gen, device=device, dtype=dtype).item())
                        idx2 = torch.arange(n2_b, device=device, dtype=torch.float64)
                        u_rad2a = torch.remainder(xi_2a + idx2 * (math.sqrt(2.0) - 1.0), 1.0)
                        u_rad2b = torch.remainder(xi_2b + idx2 * (math.sqrt(3.0) - 1.0), 1.0)
                        t_draw2_a = _student_t_icdf(self.tilted_nu, u_rad2a).to(dtype=dtype)
                        t_draw2_b = _student_t_icdf(self.tilted_nu, u_rad2b).to(dtype=dtype)
                        jump2_1 = torch.where(
                            c2_1, z_s2_pos[sel_d1] + sc2_pos[sel_d1] * t_draw2_a, -z_s2_neg[sel_d1] + sc2_neg[sel_d1] * t_draw2_a
                        )
                        jump2_2 = torch.where(
                            c2_2, z_s2_pos[sel_d2] + sc2_pos[sel_d2] * t_draw2_b, -z_s2_neg[sel_d2] + sc2_neg[sel_d2] * t_draw2_b
                        )
                        r2_rows = torch.arange(n0_b + n1_b, n_blk, device=device)
                        z_blk[r2_rows, sel_d1] = jump2_1
                        z_blk[r2_rows, sel_d2] = jump2_2
                    return z_blk

                if use_two_blocks:
                    n_blk = num_is_samples // 2
                    n0 = min(n_blk, max(1, math.ceil((1.0 - self.defensive_eta) * n_blk)))
                    n_rem_b = n_blk - n0
                    n2 = (
                        min(n_rem_b, max(0, int(round(r2_frac_eff * n_rem_b))))
                        if (fut_dim >= 2 and n_rem_b >= 4 and r2_frac_eff > 0.0)
                        else 0
                    )
                    n1 = n_rem_b - n2
                    eta_0_eff = n0 / float(n_blk)
                    eta_1_eff = n1 / float(n_blk)
                    eta_2_eff = n2 / float(n_blk)
                    z_blk_a = _sample_bjp_block(n_blk, n0, n1, n2)
                    z_blk_b = _sample_bjp_block(n_blk, n0, n1, n2)
                    z_samples = torch.cat([z_blk_a, z_blk_b], dim=0).unsqueeze(0)
                else:
                    n0 = min(num_is_samples, max(1, math.ceil((1.0 - self.defensive_eta) * num_is_samples)))
                    n_rem = num_is_samples - n0
                    n2 = (
                        min(n_rem, max(0, int(round(r2_frac_eff * n_rem))))
                        if (fut_dim >= 2 and n_rem >= 4 and r2_frac_eff > 0.0)
                        else 0
                    )
                    n1 = n_rem - n2
                    eta_0_eff = n0 / float(num_is_samples)
                    eta_1_eff = n1 / float(num_is_samples)
                    eta_2_eff = n2 / float(num_is_samples)
                    z_samples = _sample_bjp_block(num_is_samples, n0, n1, n2).unsqueeze(0)

                # Exact vectorized Stratified Rank-{0, 1, 2} mixture likelihood ratio
                z_mat = z_samples.squeeze(0)  # [N_IS, D]
                log_p_mat = model.base_dist.log_prob_elementwise(z_mat)  # [N_IS, D]
                mix_ratio = torch.full((num_is_samples,), eta_0_eff, device=device, dtype=dtype)
                if n1 > 0:
                    log_q1 = self.asymmetric_bimodal_t_log_prob(
                        z_mat,
                        z_s_pos.unsqueeze(0),
                        z_s_neg.unsqueeze(0),
                        sc_pos.unsqueeze(0),
                        sc_neg.unsqueeze(0),
                        rho_pos.unsqueeze(0),
                        self.tilted_nu,
                    )
                    r1_mat = torch.exp(torch.clamp(log_q1 - log_p_mat, max=40.0))
                    mix_ratio = mix_ratio + eta_1_eff * torch.sum(pi_flat.unsqueeze(0) * r1_mat, dim=-1)
                if n2 > 0:
                    log_q2 = self.asymmetric_bimodal_t_log_prob(
                        z_mat,
                        z_s2_pos.unsqueeze(0),
                        z_s2_neg.unsqueeze(0),
                        sc2_pos.unsqueeze(0),
                        sc2_neg.unsqueeze(0),
                        rho_pos.unsqueeze(0),
                        self.tilted_nu,
                    )
                    r2_mat = torch.exp(torch.clamp(log_q2 - log_p_mat, max=40.0))
                    pair_ratio = r2_mat[:, d1_pairs] * r2_mat[:, d2_pairs]
                    mix_ratio = mix_ratio + eta_2_eff * torch.sum(varpi.unsqueeze(0) * pair_ratio, dim=-1)

                mix_clamped = torch.clamp(mix_ratio, min=eta_0_eff)
                log_weights = -torch.log(mix_clamped)
                weights = 1.0 / mix_clamped

                delta_fut, omega_fut, _ = model.forward_fut(z_samples, x_last_nodes, h_nodes, grid)
                _, is_event, tau_bdry = self._evaluate_boundary_crossing(
                    delta_fut.squeeze(0), omega_fut.squeeze(0), grid
                )
        else:
            # Legacy fixed_subspace or full_space modes for controlled Theorem 2 comparison
            z_probe = torch.zeros(1, 1, fut_dim, device=device, dtype=dtype, requires_grad=True)
            delta_p, omega_p, _ = model.forward_fut(z_probe, x_last_nodes, h_nodes, grid)
            v_tef = torch.mean(compute_transient_energy(delta_p, omega_p, grid))
            grad_z = torch.autograd.grad(v_tef, z_probe)[0].detach().reshape(-1)

            r_c = fut_dim if self.mode == "full_space" else min(self.subspace_rank_rc, fut_dim)
            top_idx = torch.arange(fut_dim, device=device) if self.mode == "full_space" else torch.topk(torch.abs(grad_z), k=r_c).indices
            g_sub = grad_z[top_idx]
            g_norm = torch.clamp(torch.linalg.vector_norm(g_sub), min=1e-6)
            mu_sub = self.shift_step * (g_sub / g_norm)
            scale_sub = torch.full_like(mu_sub, self.scale_multiplier)

            with torch.no_grad():
                z_samples = model.base_dist.sample(
                    (1, num_is_samples, fut_dim), device=device, dtype=dtype, generator=gen
                )
                z_norm_sub = torch.randn((num_is_samples, r_c), generator=gen, device=device, dtype=dtype)
                with torch.random.fork_rng(devices=[] if device.type == "cpu" else [device]):
                    torch.manual_seed(int(torch.randint(0, 2 ** 31 - 1, (), generator=gen, device=gen.device).item()))
                    chi2_sub = torch.distributions.Chi2(torch.tensor(self.tilted_nu, device=device, dtype=dtype)).sample(
                        (num_is_samples, r_c)
                    )
                t_sub = z_norm_sub * torch.sqrt(self.tilted_nu / torch.clamp(chi2_sub, min=1e-8))
                z_sub_tilted = mu_sub.unsqueeze(0) + scale_sub.unsqueeze(0) * t_sub
                z_samples[0, :, top_idx] = z_sub_tilted

                delta_fut, omega_fut, _ = model.forward_fut(z_samples, x_last_nodes, h_nodes, grid)
                _, is_event, tau_bdry = self._evaluate_boundary_crossing(
                    delta_fut.squeeze(0), omega_fut.squeeze(0), grid
                )
                log_p_sub = torch.sum(model.base_dist.log_prob_elementwise(z_sub_tilted), dim=-1)
                log_q_sub = torch.sum(
                    self.student_t_log_prob_elementwise(
                        z_sub_tilted, mu_sub.unsqueeze(0), scale_sub.unsqueeze(0), self.tilted_nu
                    ),
                    dim=-1,
                )
                log_weights = log_p_sub - log_q_sub
                weights = torch.exp(log_weights)

        with torch.no_grad():
            prod_ew = is_event * weights
            p_instab_est_nocv = torch.mean(prod_ew)
            p_instab_est_untruncated = p_instab_est_nocv
            truncation_triggered = False
            if self.mode == "bjp_mixture" and (self.analytical_union_cv or self.owen_zhou_cv) and num_is_samples >= 8:
                if use_two_blocks:
                    n_blk = num_is_samples // 2
                    idx_a = torch.arange(0, n_blk, device=device, dtype=torch.long)
                    idx_b = torch.arange(n_blk, num_is_samples, device=device, dtype=torch.long)
                else:
                    # Legacy single-block antithetic-pair-locked 2-fold stratified partition
                    half0_cv = n0 // 2
                    r0_a = [x for j in range(0, half0_cv, 2) for x in (j, j + half0_cv)]
                    r0_b = [x for j in range(1, half0_cv, 2) for x in (j, j + half0_cv)]
                    if n0 > 2 * half0_cv:
                        (r0_b if len(r0_b) < len(r0_a) else r0_a).append(2 * half0_cv)
                    idx_a = torch.tensor(
                        r0_a + list(range(n0, num_is_samples, 2)), device=device, dtype=torch.long
                    )
                    idx_b = torch.tensor(
                        r0_b + list(range(n0 + 1, num_is_samples, 2)), device=device, dtype=torch.long
                    )
                ew64 = prod_ew.to(torch.float64)
                if len(idx_a) >= 2 and len(idx_b) >= 2:
                    if self.analytical_union_cv and float(self.shift_step) > 1e-6:
                        eff_shift = (
                            self.shift_step * ((4.0 / max(4.0, float(n_g))) ** self.shift_dim_exponent)
                            if self.dimension_adaptive_shift
                            else self.shift_step
                        )
                        z_crit_p64 = z_s_pos.to(torch.float64) / max(float(eff_shift), 1e-6)
                        z_crit_n64 = z_s_neg.to(torch.float64) / max(float(eff_shift), 1e-6)
                        z_mat64 = z_mat.to(torch.float64)
                        if self.coherent_double_union_cv:
                            tau1 = min(
                                0.99,
                                max(
                                    float(self.union_cv_tau_base)
                                    + float(self.union_cv_tau_span)
                                    * ((max(0.0, float(n_g) - 4.0) / 12.0) ** float(self.union_cv_tau_power)),
                                    0.1,
                                ),
                            )
                            tau2 = max(float(self.coherent_double_cv_tau), 0.1)
                            zcp_2d = z_crit_p64.view(n_g, model.k_fut)
                            zcn_2d = z_crit_n64.view(n_g, model.k_fut)
                            mu_union = self._coherent_rank12_union_expectation(
                                tau1 * zcp_2d,
                                tau1 * zcn_2d,
                                tau2 * zcp_2d,
                                tau2 * zcn_2d,
                                float(model.base_dist.nu),
                                float(model.base_dist.pi),
                            )
                            z_nk64 = z_mat64.view(num_is_samples, n_g, model.k_fut)
                            hit_r1 = (
                                (z_nk64 >= (tau1 * zcp_2d).unsqueeze(0))
                                | (z_nk64 <= -(tau1 * zcn_2d).unsqueeze(0))
                            ).any(dim=(-1, -2))
                            hit_r2p = (
                                (z_nk64 >= (tau2 * zcp_2d).unsqueeze(0)).sum(dim=-1) >= 2
                            ).any(dim=-1)
                            hit_r2n = (
                                (z_nk64 <= -(tau2 * zcn_2d).unsqueeze(0)).sum(dim=-1) >= 2
                            ).any(dim=-1)
                            hit_union = (hit_r1 | hit_r2p | hit_r2n).to(torch.float64)
                        else:
                            tau_cv = max(float(self.union_cv_tau), 0.1)
                            z_thr_p = tau_cv * z_crit_p64
                            z_thr_n = tau_cv * z_crit_n64
                            p_pos = self._base_tail_exceedance_prob(
                                z_thr_p, float(model.base_dist.nu), float(model.base_dist.pi)
                            )
                            p_neg = self._base_tail_exceedance_prob(
                                z_thr_n, float(model.base_dist.nu), float(model.base_dist.pi)
                            )
                            mu_union = 1.0 - torch.prod(torch.clamp(1.0 - p_pos - p_neg, min=0.0, max=1.0))
                            hit_union = (
                                (z_mat64 >= z_thr_p.unsqueeze(0)) | (z_mat64 <= -z_thr_n.unsqueeze(0))
                            ).any(dim=-1).to(torch.float64)
                        if self.owen_zhou_cv:
                            cv_mat = torch.stack(
                                [
                                    hit_union * weights.to(torch.float64) - mu_union,
                                    (weights - 1.0).to(torch.float64),
                                ],
                                dim=-1,
                            )

                            def _fit_beta_cv2(idx_fit: Tensor) -> Tensor:
                                c_sub = cv_mat[idx_fit]
                                c_c = c_sub - torch.mean(c_sub, dim=0, keepdim=True)
                                e_c = ew64[idx_fit] - torch.mean(ew64[idx_fit])
                                gram = c_c.T @ c_c
                                tr = torch.trace(gram)
                                reg = torch.clamp(0.15 * tr / float(max(1, len(idx_fit))), min=1e-3)
                                return torch.linalg.solve(
                                    gram + reg * torch.eye(2, device=device, dtype=torch.float64),
                                    c_c.T @ e_c,
                                )

                            beta_a = _fit_beta_cv2(idx_b)
                            beta_b = _fit_beta_cv2(idx_a)
                            adj = ew64.clone()
                            adj[idx_a] = ew64[idx_a] - cv_mat[idx_a] @ beta_a
                            adj[idx_b] = ew64[idx_b] - cv_mat[idx_b] @ beta_b
                        else:
                            cv_vec = hit_union * weights.to(torch.float64) - mu_union
                            ridge = 1e-3

                            def _fit_beta_cv(idx_fit: Tensor) -> Tensor:
                                c_c = cv_vec[idx_fit] - torch.mean(cv_vec[idx_fit])
                                e_c = ew64[idx_fit] - torch.mean(ew64[idx_fit])
                                return torch.sum(e_c * c_c) / (torch.sum(c_c * c_c) + ridge)

                            beta_a = _fit_beta_cv(idx_b)
                            beta_b = _fit_beta_cv(idx_a)
                            adj = ew64.clone()
                            adj[idx_a] = ew64[idx_a] - beta_a * cv_vec[idx_a]
                            adj[idx_b] = ew64[idx_b] - beta_b * cv_vec[idx_b]
                    else:
                        cv_vec = (weights - 1.0).to(torch.float64)
                        ridge = 1e-4

                        def _fit_beta_cv(idx_fit: Tensor) -> Tensor:
                            c_c = cv_vec[idx_fit] - torch.mean(cv_vec[idx_fit])
                            e_c = ew64[idx_fit] - torch.mean(ew64[idx_fit])
                            return torch.sum(e_c * c_c) / (torch.sum(c_c * c_c) + ridge)

                        beta_a = _fit_beta_cv(idx_b)
                        beta_b = _fit_beta_cv(idx_a)
                        adj = ew64.clone()
                        adj[idx_a] = ew64[idx_a] - beta_a * cv_vec[idx_a]
                        adj[idx_b] = ew64[idx_b] - beta_b * cv_vec[idx_b]
                    raw_mean = torch.mean(adj)
                    truncation_triggered = bool((raw_mean < 0.0).item())
                    p_instab_est_untruncated = raw_mean.to(dtype)
                    p_instab_est = torch.clamp(raw_mean, min=0.0).to(dtype)
                    std_err = (torch.std(adj, unbiased=False) / math.sqrt(max(1, num_is_samples))).to(dtype)
                else:
                    p_instab_est = torch.mean(prod_ew)
                    p_instab_est_untruncated = p_instab_est
                    std_err = torch.std(prod_ew, unbiased=False) / math.sqrt(max(1, num_is_samples))
            else:
                p_instab_est = torch.mean(prod_ew)
                p_instab_est_untruncated = p_instab_est
                std_err = torch.std(prod_ew, unbiased=False) / math.sqrt(max(1, num_is_samples))
            w_norm = torch.softmax(log_weights.to(torch.float64), dim=0)
            ess = (1.0 / torch.sum(w_norm ** 2)).to(weights.dtype)
            event_mass = torch.sum(prod_ew)
            expected_tau = (
                torch.sum(prod_ew * tau_bdry) / torch.clamp(event_mass, min=1e-12)
                if event_mass > 1e-12
                else torch.tensor(float(model.k_fut) * self.dt_pmu, device=device, dtype=dtype)
            )

        return {
            "p_instab_est": p_instab_est,
            "p_instab_est_nocv": p_instab_est_nocv,
            "p_instab_est_untruncated": p_instab_est_untruncated,
            "truncation_triggered": truncation_triggered,
            "std_err": std_err,
            "expected_time_to_boundary": expected_tau,
            "tau_bdry_samples": tau_bdry,
            "max_weight": torch.max(weights).detach(),
            "ess": ess,
            "weights": weights,
            "delta_fut_samples": delta_fut.squeeze(0),
            "omega_fut_samples": omega_fut.squeeze(0),
        }

    def estimate_marginal_rare_event(
        self,
        model: LevyPIGNO,
        grid: PowerGridParameters,
        x_last_samples: Tensor,
        h_nodes: Tensor,
        num_is_per_post: int = 32,
        seed: int = 42,
    ) -> Dict[str, Tensor]:
        """Law-of-Total-Probability marginalization over S_post posterior terminal states [1, S_post, Ng, 2]."""
        n_post = x_last_samples.shape[1]
        p_list, ess_list, wmax_list, tau_list = [], [], [], []
        for s_idx in range(n_post):
            res_s = self.estimate_rare_event(
                model,
                grid,
                x_last_samples[:, s_idx, :, :],
                h_nodes,
                num_is_samples=num_is_per_post,
                seed=seed + s_idx,
            )
            p_list.append(res_s["p_instab_est"])
            ess_list.append(res_s["ess"])
            wmax_list.append(res_s["max_weight"])
            tau_list.append(res_s["expected_time_to_boundary"])
        p_stack = torch.stack(p_list)
        tau_stack = torch.stack(tau_list)
        p_sum = torch.sum(p_stack)
        if float(p_sum.item()) > 1e-12:
            mean_tau = torch.sum(p_stack * tau_stack) / p_sum
        else:
            mean_tau = p_sum.new_tensor(float(model.k_fut) * self.dt_pmu)
        return {
            "p_instab_marginal": torch.mean(p_stack),
            "mean_ess_per_post": torch.mean(torch.stack(ess_list)),
            "max_weight": torch.max(torch.stack(wmax_list)),
            "mean_tau_bdry": mean_tau,
        }


# Backward-compatible export alias
TEFGuidedHeavyTailedIS = CUEPBigJumpMixtureIS
