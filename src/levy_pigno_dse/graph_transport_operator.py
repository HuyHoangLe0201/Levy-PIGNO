"""Topology-equivariant DAE Graph Neural Operator & Intrinsic-COI Symplectic Innovation Flow."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.special as _scipy_special
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .power_grid_levy_sde import (
    PowerGridParameters,
    _parity_clean_pmu_windows,
    compute_dae_swing_anchor,
    compute_irl_dae_laplace_anchor,
    compute_kirchhoff_effective_resistance,
    compute_terminal_pmu_observables,
    electrical_power,
    to_coi_coordinates,
)


_GEN_GRAPH_CACHE: List[
    Tuple[
        Tuple[int, str, str],
        Tuple[Tensor, Tensor],
        Tuple[Tensor, Tensor, Tensor, Tensor],
    ]
] = []

_BUS_GRAPH_CACHE: List[
    Tuple[
        Tuple[int, str, str],
        Tuple[Tensor, Tensor],
        Tuple[Tensor, Tensor, Tensor, Tensor, Tensor],
    ]
] = []


def _get_gen_kirchhoff_ops(grid: PowerGridParameters) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Value-verified cached generator Kirchhoff operator tensors (adm4, edge_mag2, edge_mag2_3d, w_den_g)."""
    g_mat = grid.G
    b_mat = grid.B
    if g_mat.requires_grad or b_mat.requires_grad:
        r_eff_gen = compute_kirchhoff_effective_resistance(g_mat, b_mat)
        adm4 = torch.stack([g_mat, b_mat, torch.log1p(r_eff_gen), 1.0 / (1.0 + r_eff_gen)], dim=-1)
        edge_mag2 = torch.sqrt(g_mat ** 2 + b_mat ** 2)
        return (
            adm4,
            edge_mag2,
            edge_mag2.unsqueeze(-1),
            torch.clamp(torch.sum(edge_mag2, dim=-1, keepdim=True), min=1e-4),
        )

    meta = (int(g_mat.shape[0]), str(g_mat.device), str(g_mat.dtype))
    for meta_ref, (g_ref, b_ref), out_ref in _GEN_GRAPH_CACHE:
        if (
            meta_ref == meta
            and g_ref.shape == g_mat.shape
            and b_ref.shape == b_mat.shape
            and g_ref.dtype == g_mat.dtype
            and b_ref.dtype == b_mat.dtype
            and g_ref.device == g_mat.device
            and b_ref.device == b_mat.device
            and torch.equal(g_ref, g_mat)
            and torch.equal(b_ref, b_mat)
        ):
            return tuple(x.clone() for x in out_ref)  # type: ignore[return-value]

    r_eff_gen = compute_kirchhoff_effective_resistance(g_mat, b_mat)
    adm4 = torch.stack([g_mat, b_mat, torch.log1p(r_eff_gen), 1.0 / (1.0 + r_eff_gen)], dim=-1)
    edge_mag2 = torch.sqrt(g_mat ** 2 + b_mat ** 2)
    out = (
        adm4,
        edge_mag2,
        edge_mag2.unsqueeze(-1),
        torch.clamp(torch.sum(edge_mag2, dim=-1, keepdim=True), min=1e-4),
    )
    _GEN_GRAPH_CACHE.insert(
        0,
        (
            meta,
            (g_mat.detach().clone(), b_mat.detach().clone()),
            tuple(x.detach().clone() for x in out),  # type: ignore[arg-type]
        ),
    )
    if len(_GEN_GRAPH_CACHE) > 16:
        _GEN_GRAPH_CACHE.pop()
    return tuple(x.clone() for x in out)  # type: ignore[return-value]


def _get_bus_kirchhoff_ops(grid: PowerGridParameters) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Value-verified cached bus Kirchhoff operator tensors (adm, adm4, w_mat, w_norm, w_den2)."""
    g_mat = grid.G_bus if grid.G_bus is not None else grid.G
    b_mat = grid.B_bus if grid.B_bus is not None else grid.B
    n_b = int(g_mat.shape[0])
    if g_mat.requires_grad or b_mat.requires_grad:
        y_mag = torch.sqrt(g_mat ** 2 + b_mat ** 2)
        r_eff_bus = compute_kirchhoff_effective_resistance(g_mat, b_mat)
        r_log = torch.log1p(r_eff_bus)
        r_prox = 1.0 / (1.0 + r_eff_bus)
        adm = torch.stack([g_mat, b_mat, torch.log1p(y_mag), r_log, r_prox], dim=-1)
        adm4 = torch.stack([g_mat, b_mat, r_log, r_prox], dim=-1)
        w_mat = y_mag.unsqueeze(0)
        w_norm = y_mag.view(n_b, n_b, 1)
        w_den2 = torch.clamp(torch.sum(w_mat, dim=-1, keepdim=True), min=1e-4)
        return adm, adm4, w_mat, w_norm, w_den2

    meta = (n_b, str(g_mat.device), str(g_mat.dtype))
    for meta_ref, (g_ref, b_ref), out_ref in _BUS_GRAPH_CACHE:
        if (
            meta_ref == meta
            and g_ref.shape == g_mat.shape
            and b_ref.shape == b_mat.shape
            and g_ref.dtype == g_mat.dtype
            and b_ref.dtype == b_mat.dtype
            and g_ref.device == g_mat.device
            and b_ref.device == b_mat.device
            and torch.equal(g_ref, g_mat)
            and torch.equal(b_ref, b_mat)
        ):
            return tuple(x.clone() for x in out_ref)  # type: ignore[return-value]

    y_mag = torch.sqrt(g_mat ** 2 + b_mat ** 2)
    r_eff_bus = compute_kirchhoff_effective_resistance(g_mat, b_mat)
    r_log = torch.log1p(r_eff_bus)
    r_prox = 1.0 / (1.0 + r_eff_bus)
    adm = torch.stack([g_mat, b_mat, torch.log1p(y_mag), r_log, r_prox], dim=-1)
    adm4 = torch.stack([g_mat, b_mat, r_log, r_prox], dim=-1)
    w_mat = y_mag.unsqueeze(0)
    w_norm = y_mag.view(n_b, n_b, 1)
    w_den2 = torch.clamp(torch.sum(w_mat, dim=-1, keepdim=True), min=1e-4)
    out = (adm, adm4, w_mat, w_norm, w_den2)
    _BUS_GRAPH_CACHE.insert(
        0,
        (
            meta,
            (g_mat.detach().clone(), b_mat.detach().clone()),
            tuple(x.detach().clone() for x in out),  # type: ignore[arg-type]
        ),
    )
    if len(_BUS_GRAPH_CACHE) > 16:
        _BUS_GRAPH_CACHE.pop()
    return tuple(x.clone() for x in out)  # type: ignore[return-value]


def coi_orthogonal_basis(M: Tensor) -> Tensor:
    """Build orthonormal basis Q_COI of shape [Ng, Ng - 1] satisfying M^T Q_COI = 0 and Q^T Q = I."""
    n_g = M.shape[0]
    m_unit = (M / torch.linalg.vector_norm(M)).unsqueeze(-1)
    eye = torch.eye(n_g, device=M.device, dtype=M.dtype)
    proj = eye - m_unit @ m_unit.T
    _, eigvecs = torch.linalg.eigh(proj)
    return eigvecs[:, 1:]


class AlphaStudentTMixtureBase(nn.Module):
    """Factorized continuous (1-pi)*N(0,1) + pi*Student-t_nu(0,1) heavy-tailed base distribution."""

    def __init__(self, nu: float = 1.6, pi: float = 0.85) -> None:
        super().__init__()
        self.nu = nu
        self.pi = pi
        self._icdf_cache: Dict[Tuple[float, float, str, str], Tuple[float, float, Tensor]] = {}
        self._asinh_cache: Dict[Tuple[float, float, str, str], Tensor] = {}
        self._get_icdf_table(torch.device("cpu"), torch.float64)

    def _get_icdf_table(
        self,
        device: torch.device,
        dtype: torch.dtype,
        nu_val: Optional[float] = None,
        pi_val: Optional[float] = None,
    ) -> Tuple[float, float, Tensor]:
        nu = float(self.nu if nu_val is None else nu_val)
        pi = float(self.pi if pi_val is None else pi_val)
        key = (round(nu, 6), round(pi, 6), str(device), str(dtype))
        cached = self._icdf_cache.get(key)
        if cached is not None:
            return cached

        n_pts = 4097
        g_max = 13.815510557964274  # logit(1 - 1e-6)
        g_grid = np.linspace(-g_max, g_max, n_pts, dtype=np.float64)
        u_np = _scipy_special.expit(g_grid)
        if pi <= 0.0:
            z = _scipy_special.ndtri(u_np)
        elif pi >= 1.0:
            z = _scipy_special.stdtrit(nu, u_np)
        else:
            z = pi * _scipy_special.stdtrit(nu, u_np) + (1.0 - pi) * _scipy_special.ndtri(u_np)
            log_c_t = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi)
            inv_s2p = 1.0 / math.sqrt(2.0 * math.pi)
            for _ in range(5):
                cdf = (1.0 - pi) * _scipy_special.ndtr(z) + pi * _scipy_special.stdtr(nu, z)
                pdf = (1.0 - pi) * inv_s2p * np.exp(-0.5 * z * z) + pi * np.exp(
                    log_c_t - 0.5 * (nu + 1.0) * np.log1p(z * z / nu)
                )
                z = z - (cdf - u_np) / np.maximum(pdf, 1e-15)
        z = 0.5 * (z - z[::-1])
        table = torch.from_numpy(z.copy()).to(device=device, dtype=dtype)
        entry = (g_max, (n_pts - 1) / (2.0 * g_max), table)
        self._icdf_cache[key] = entry
        self._asinh_cache[key] = torch.asinh(table)
        return entry

    def icdf(
        self,
        u: Tensor,
        nu_override: Optional[float] = None,
        pi_override: Optional[float] = None,
    ) -> Tensor:
        """Exact asinh-linearized antisymmetric logit-spline ICDF with analytic Pareto & exact Gaussian tails."""
        nu = float(self.nu if nu_override is None else nu_override)
        pi = float(self.pi if pi_override is None else pi_override)
        u_64 = torch.clamp(u.to(torch.float64), min=1e-9, max=1.0 - 1e-9)
        if pi <= 0.0:
            return torch.special.ndtri(u_64).to(u.dtype)
        g_max, inv_dg, z_tab = self._get_icdf_table(
            u.device, torch.float64, nu_val=nu, pi_val=pi
        )
        key = (round(nu, 6), round(pi, 6), str(u.device), str(torch.float64))
        y_tab = self._asinh_cache.get(key)
        if y_tab is None:
            y_tab = torch.asinh(z_tab)
            self._asinh_cache[key] = y_tab
        g = torch.log(u_64) - torch.log1p(-u_64)
        g_in = torch.clamp(g, min=-g_max, max=g_max)
        pos = torch.clamp((g_in + g_max) * inv_dg, min=0.0, max=float(y_tab.numel() - 1))
        idx0 = torch.clamp(pos.to(torch.long), min=0, max=y_tab.numel() - 2)
        frac = torch.clamp(pos - idx0.to(torch.float64), min=0.0, max=1.0)
        y_interp = y_tab[idx0] + frac * (y_tab[idx0 + 1] - y_tab[idx0])
        excess = torch.clamp(torch.abs(g) - g_max, min=0.0)
        y_interp = y_interp + torch.sign(g) * (excess / nu)
        return torch.sinh(y_interp).to(u.dtype)

    def sample(
        self,
        shape: Tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype,
        generator: Optional[torch.Generator] = None,
    ) -> Tensor:
        u_mix = torch.rand(shape, generator=generator, device=device, dtype=dtype)
        z_gauss = torch.randn(shape, generator=generator, device=device, dtype=dtype)
        with torch.random.fork_rng(devices=[] if device.type == "cpu" else [device], enabled=(generator is not None)):
            if generator is not None:
                torch.manual_seed(int(torch.randint(0, 2 ** 31 - 1, (), generator=generator, device=generator.device).item()))
            chi2 = torch.distributions.Chi2(torch.tensor(self.nu, device=device, dtype=dtype)).sample(shape)
        z_t = torch.randn(shape, generator=generator, device=device, dtype=dtype) * torch.sqrt(
            self.nu / torch.clamp(chi2, min=1e-8)
        )
        return torch.where(u_mix < self.pi, z_t, z_gauss)

    def sample_antithetic_lhs(
        self,
        shape: Tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype,
        generator: Optional[torch.Generator] = None,
        gaussian_only: bool = False,
    ) -> Tensor:
        """Cranley-Patterson randomized Latin-Hypercube + antithetic draws along dim=1."""
        n_s = shape[1]
        half_s = n_s // 2
        if half_s < 4:
            if gaussian_only or self.pi <= 0.0:
                z = torch.randn(shape, generator=generator, device=device, dtype=dtype)
            else:
                z = self.sample(shape, device=device, dtype=dtype, generator=generator)
            if half_s >= 1:
                z[:, half_s : 2 * half_s] = -z[:, :half_s]
            return z

        half_shape = (shape[0], half_s, *shape[2:])
        ranks = torch.argsort(torch.rand(half_shape, generator=generator, device=device, dtype=dtype), dim=1)
        # Full-stratum uniform jitter keeps the exact p_Z marginal (no tail truncation)
        xi = torch.rand(half_shape, generator=generator, device=device, dtype=dtype)
        u_pos = 0.5 + 0.5 * (ranks.to(dtype) + xi) / float(half_s)
        mag = self.icdf(u_pos, pi_override=0.0 if gaussian_only else None)
        signs = torch.where(
            torch.rand(half_shape, generator=generator, device=device, dtype=dtype) < 0.5, -1.0, 1.0
        ).to(dtype)
        z_half = mag * signs
        if 2 * half_s == n_s:
            return torch.cat([z_half, -z_half], dim=1)
        rem_shape = (shape[0], n_s - 2 * half_s, *shape[2:])
        z_rem = (
            torch.randn(rem_shape, generator=generator, device=device, dtype=dtype)
            if (gaussian_only or self.pi <= 0.0)
            else self.sample(rem_shape, device=device, dtype=dtype, generator=generator)
        )
        return torch.cat([z_half, -z_half, z_rem], dim=1)

    def log_prob_elementwise(self, z: Tensor) -> Tensor:
        """Per-coordinate mixture log-density without summing across coordinates."""
        log_g = -0.5 * (math.log(2.0 * math.pi) + z * z)
        nu = self.nu
        log_c_t = (
            math.lgamma(0.5 * (nu + 1.0))
            - math.lgamma(0.5 * nu)
            - 0.5 * math.log(nu * math.pi)
        )
        log_t = log_c_t - 0.5 * (nu + 1.0) * torch.log1p((z * z) / nu)
        if self.pi <= 0.0:
            return log_g
        if self.pi >= 1.0:
            return log_t
        return torch.logaddexp(math.log(1.0 - self.pi) + log_g, math.log(self.pi) + log_t)

    def log_prob(self, z: Tensor) -> Tensor:
        return torch.sum(self.log_prob_elementwise(z), dim=-1)


class KinematicKirchhoffParityGate(nn.Module):
    """Mask-aware boomerang spike gate + Full-Star Kirchhoff spatial parity filter for sparse PMUs.

    Distinguishes isolated sensor bad-data spikes (even adjacent to dropped packets) from
    persistent physical Levy step jumps without zero-pull or open-star KCL artifacts.
    """

    def __init__(
        self, cauchy_scale: float = 0.08, temporal_tau: float = 1.5, boundary_weight: float = 0.25
    ) -> None:
        super().__init__()
        self.cauchy_scale = cauchy_scale
        self.temporal_tau = temporal_tau
        self.boundary_weight = boundary_weight

    def forward(
        self, y_pmu: Tensor, obs_mask: Tensor, grid: PowerGridParameters
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Filter [B, K+1, Nb, C] PMUs -> (y_cleaned, y_imputed, gate_weights)."""
        dtype = y_pmu.dtype
        mask = obs_mask
        y_cleaned, gate, kernel = _parity_clean_pmu_windows(
            y_pmu,
            obs_mask,
            grid,
            cauchy_scale=self.cauchy_scale,
            temporal_tau=self.temporal_tau,
            boundary_weight=self.boundary_weight,
        )

        # Mask-aware smoothed imputation at unobserved steps (used as encoder context feature)
        w_full = kernel.clone()
        w_full.fill_diagonal_(1.0)
        m_obs_clean = mask.permute(0, 2, 3, 1)
        y_clean_flat = y_cleaned.permute(0, 2, 3, 1)
        imp_den = torch.matmul(m_obs_clean, w_full.T).clamp(min=1e-6)
        imp_num = torch.matmul(y_clean_flat, w_full.T)
        has_any = (torch.matmul(m_obs_clean, torch.ones_like(w_full.T)) > 0.5).to(dtype)
        y_imputed = torch.where(
            has_any.permute(0, 3, 1, 2) > 0.5,
            (imp_num / imp_den).permute(0, 3, 1, 2),
            torch.zeros_like(y_pmu),
        )
        y_imputed = torch.where(mask > 0.5, y_cleaned, y_imputed)
        return y_cleaned, y_imputed, gate


class BipartiteDAEGATEncoder(nn.Module):
    """Resolution-agile, graph-equivariant DAE encoder over all Nb physical grid buses."""

    def __init__(
        self,
        in_channels: int = 4,
        hidden_dim: int = 48,
        num_heads: int = 4,
        num_layers: int = 3,
        cauchy_scale: float = 0.08,
        dt_pmu: float = 0.02,
        irl_anchor: bool = True,
        laplace_sigma_u: float = 0.06,
        laplace_jump_scale: Optional[float] = 0.09,
        laplace_sigma_0: float = 0.54,
        laplace_sigma_high: float = 1.60,
        laplace_fisher_ref: float = 300.0,
        laplace_active_p_weight: float = 0.50,
        laplace_reactive_q_weight: float = 0.15,
        laplace_cov_p_weight: float = 0.045,
        parity_boundary_weight: float = 0.25,
        laplace_pass2_sigma_y: Optional[float] = 0.0135,
        laplace_mismatch_infl_weight: float = 1.0,
        laplace_residual_noise_floor: float = 0.0135,
        laplace_spectral_pass2: bool = True,
        laplace_pass2_cal_sigma_0: float = 0.35,
        laplace_pass2_cal_fisher_ref: float = 4.0,
        laplace_zs_harmonic_weight: float = 2.50,
        laplace_equipartition_prior: bool = True,
        laplace_homotopy_thresh: float = 0.35,
        laplace_self_cal_shift_deadzone: float = 0.22,
        laplace_self_cal_shift_scale: float = 0.035,
        laplace_self_cal_dirichlet_weight: float = 0.025,
        laplace_self_cal_reg_weight: float = 0.005,
        laplace_self_cal_iters: int = 8,
        laplace_bdry_inertia_cap: Optional[float] = 13.5,
        laplace_cov_use_pass2_infl: bool = True,
        laplace_cal_harmonic_floor: float = 0.60,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.dt_pmu = dt_pmu
        self.irl_anchor = irl_anchor
        self.laplace_sigma_u = laplace_sigma_u
        self.laplace_jump_scale = laplace_jump_scale
        self.laplace_sigma_0 = laplace_sigma_0
        self.laplace_sigma_high = laplace_sigma_high
        self.laplace_fisher_ref = laplace_fisher_ref
        self.laplace_active_p_weight = laplace_active_p_weight
        self.laplace_reactive_q_weight = laplace_reactive_q_weight
        self.laplace_cov_p_weight = laplace_cov_p_weight
        self.laplace_pass2_sigma_y = laplace_pass2_sigma_y
        self.laplace_mismatch_infl_weight = laplace_mismatch_infl_weight
        self.laplace_residual_noise_floor = laplace_residual_noise_floor
        self.laplace_spectral_pass2 = laplace_spectral_pass2
        self.laplace_pass2_cal_sigma_0 = laplace_pass2_cal_sigma_0
        self.laplace_pass2_cal_fisher_ref = laplace_pass2_cal_fisher_ref
        self.laplace_zs_harmonic_weight = laplace_zs_harmonic_weight
        self.laplace_equipartition_prior = laplace_equipartition_prior
        self.laplace_homotopy_thresh = laplace_homotopy_thresh
        self.laplace_self_cal_shift_deadzone = laplace_self_cal_shift_deadzone
        self.laplace_self_cal_shift_scale = laplace_self_cal_shift_scale
        self.laplace_self_cal_dirichlet_weight = laplace_self_cal_dirichlet_weight
        self.laplace_self_cal_reg_weight = laplace_self_cal_reg_weight
        self.laplace_self_cal_iters = laplace_self_cal_iters
        self.laplace_bdry_inertia_cap = laplace_bdry_inertia_cap
        self.laplace_cov_use_pass2_infl = laplace_cov_use_pass2_infl
        self.laplace_cal_harmonic_floor = laplace_cal_harmonic_floor
        self.parity_gate = KinematicKirchhoffParityGate(
            cauchy_scale=cauchy_scale, boundary_weight=parity_boundary_weight
        )

        # Node temporal conv input: [y_cleaned(C), y_dev*10(C), y_imp_dev*10(C), obs_mask(1), static_phys(6), dae_anchor(3)]
        conv_in = 3 * in_channels + 1 + 6 + 3
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(conv_in, hidden_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=2, dilation=2),
            nn.SiLU(),
        )
        self.edge_proj = nn.Linear(5, num_heads)
        self.attn_layers = nn.ModuleList(
            [nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True) for _ in range(num_layers)]
        )
        self.edge_msgs = nn.ModuleList([nn.Linear(hidden_dim + 4, hidden_dim) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.ffns = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim, 2 * hidden_dim),
                    nn.SiLU(),
                    nn.Linear(2 * hidden_dim, hidden_dim),
                )
                for _ in range(num_layers)
            ]
        )

    def _build_static_bus_features(self, grid: PowerGridParameters, bsz: int, t_len: int) -> Tensor:
        """Build O(1)-scaled permutation-equivariant static bus features [B, T, Nb, 6]."""
        n_b = grid.num_buses
        device, dtype = grid.M.device, grid.M.dtype
        feat = torch.zeros(n_b, 6, device=device, dtype=dtype)
        gen_idx = grid.gen_buses if grid.gen_buses is not None else torch.arange(grid.num_generators, device=device)
        gen_count = torch.zeros(n_b, device=device, dtype=dtype)
        gen_count.index_add_(0, gen_idx, torch.ones(gen_idx.shape[0], device=device, dtype=dtype))
        feat[:, 0] = (gen_count > 0.0).to(dtype)
        if grid.ibr_buses is not None and grid.ibr_buses.numel() > 0:
            feat[grid.ibr_buses, 1] = 1.0
        gen_vals = torch.zeros(grid.num_generators, 4, device=device, dtype=dtype)
        gen_vals[:, 0] = torch.log1p(grid.M) * 0.25
        gen_vals[:, 1] = grid.D / torch.clamp(grid.M, min=1.0)
        gen_vals[:, 2] = grid.P_m / torch.clamp(grid.M, min=1.0)
        if grid.x_d_prime is not None:
            gen_vals[:, 3] = 0.2 / torch.clamp(grid.x_d_prime, min=0.05)
        feat[:, 2:].index_add_(0, gen_idx, gen_vals)
        feat[:, 2:] = feat[:, 2:] / torch.clamp(gen_count.unsqueeze(-1), min=1.0)
        return feat.view(1, 1, n_b, 6).expand(bsz, t_len, n_b, 6)

    def precompute_anchor(
        self, y_pmu: Tensor, obs_mask: Tensor, grid: PowerGridParameters
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Precompute parameter-free parity gate + full-path Cauchy-IRLS DAE Laplace anchor."""
        y_clean, y_imp, gate = self.parity_gate(y_pmu, obs_mask, grid)
        if self.irl_anchor:
            delta_anc, omega_anc, du_anc, sigma_anc_0, sigma_innov_mult = compute_irl_dae_laplace_anchor(
                y_clean,
                obs_mask,
                gate,
                grid,
                dt=self.dt_pmu,
                sigma_u=self.laplace_sigma_u,
                sigma_0=self.laplace_sigma_0,
                return_path_sigma=True,
                sigma_high=self.laplace_sigma_high,
                fisher_ref=self.laplace_fisher_ref,
                jump_scale=self.laplace_jump_scale,
                active_p_weight=self.laplace_active_p_weight,
                reactive_q_weight=self.laplace_reactive_q_weight,
                cov_p_weight=self.laplace_cov_p_weight,
                pass2_sigma_y=self.laplace_pass2_sigma_y,
                mismatch_infl_weight=self.laplace_mismatch_infl_weight,
                residual_noise_floor=self.laplace_residual_noise_floor,
                spectral_pass2=self.laplace_spectral_pass2,
                pass2_cal_sigma_0=self.laplace_pass2_cal_sigma_0,
                pass2_cal_fisher_ref=self.laplace_pass2_cal_fisher_ref,
                zs_harmonic_weight=self.laplace_zs_harmonic_weight,
                equipartition_prior=self.laplace_equipartition_prior,
                homotopy_thresh=self.laplace_homotopy_thresh,
                self_cal_shift_deadzone=self.laplace_self_cal_shift_deadzone,
                self_cal_shift_scale=self.laplace_self_cal_shift_scale,
                self_cal_dirichlet_weight=self.laplace_self_cal_dirichlet_weight,
                self_cal_reg_weight=self.laplace_self_cal_reg_weight,
                self_cal_iters=self.laplace_self_cal_iters,
                bdry_inertia_cap=self.laplace_bdry_inertia_cap,
                cov_use_pass2_infl=getattr(self, "laplace_cov_use_pass2_infl", True),
                cal_harmonic_floor=getattr(self, "laplace_cal_harmonic_floor", 0.60),
                gn_refine_iters=getattr(self, "laplace_gn_refine_iters", 8),
            )
        else:
            delta_anc, omega_anc, du_anc = compute_dae_swing_anchor(
                y_clean, obs_mask, gate, grid, dt=self.dt_pmu
            )
            sigma_anc_0 = y_clean.new_full((y_clean.shape[0], grid.num_generators), 0.025)
            sigma_innov_mult = y_clean.new_ones((y_clean.shape[0], grid.num_generators, max(1, y_clean.shape[1] - 1)))
        return y_clean, y_imp, delta_anc, omega_anc, du_anc, sigma_anc_0, sigma_innov_mult

    def encode_with_anchor(
        self,
        y_pmu: Tensor,
        obs_mask: Tensor,
        grid: PowerGridParameters,
        precomputed_anchor: Optional[Tuple[Tensor, ...]] = None,
        return_path_sigma: bool = False,
    ) -> Tuple[Tensor, Tensor, Tensor, Tuple[Tensor, ...]]:
        """Encode [B, T, Nb, C] -> (h_gen_seq, h_gen_summary, y_cleaned, anchor_tuple)."""
        bsz, t_len, n_b, _ = y_pmu.shape
        if precomputed_anchor is None:
            y_clean, y_imp, delta_anc, omega_anc, du_anc, sigma_anc_0, sigma_innov_mult = self.precompute_anchor(
                y_pmu, obs_mask, grid
            )
        elif len(precomputed_anchor) == 7:
            y_clean, y_imp, delta_anc, omega_anc, du_anc, sigma_anc_0, sigma_innov_mult = precomputed_anchor
        else:
            y_clean, y_imp, delta_anc, omega_anc, du_anc, sigma_anc_0 = precomputed_anchor
            sigma_innov_mult = y_clean.new_ones((bsz, grid.num_generators, max(1, t_len - 1)))
        phys = self._build_static_bus_features(grid, bsz, t_len)

        if grid.delta_eq is not None and grid.Z_aug_re is not None:
            y_eq, _ = compute_terminal_pmu_observables(grid.delta_eq.unsqueeze(0), grid)
            y_eq_b = y_eq.view(1, 1, n_b, -1)
            y_dev = torch.arcsinh(10.0 * (y_clean - y_eq_b) * obs_mask)
            y_imp_dev = torch.arcsinh(10.0 * (y_imp - y_eq_b))
        else:
            y_dev = torch.arcsinh(10.0 * y_clean * obs_mask)
            y_imp_dev = torch.arcsinh(10.0 * y_imp)

        gen_idx = grid.gen_buses if grid.gen_buses is not None else torch.arange(grid.num_generators, device=y_pmu.device)
        delta_eq = grid.delta_eq if grid.delta_eq is not None else torch.zeros(grid.num_generators, device=y_pmu.device, dtype=y_pmu.dtype)
        sig_exp = torch.arcsinh(10.0 * sigma_anc_0.unsqueeze(1).expand(bsz, t_len, -1))
        anc_gen = torch.stack([delta_anc - delta_eq.view(1, 1, -1), omega_anc, sig_exp], dim=-1)  # [B, T, Ng, 3]
        anc_bus = y_pmu.new_zeros(bsz, t_len, n_b, 3)
        anc_bus.scatter_add_(2, gen_idx.view(1, 1, -1, 1).expand(bsz, t_len, -1, 3), anc_gen)
        gen_count = y_pmu.new_zeros(n_b)
        gen_count.index_add_(0, gen_idx, y_pmu.new_ones(gen_idx.shape[0]))
        anc_bus = anc_bus / torch.clamp(gen_count, min=1.0).view(1, 1, n_b, 1)

        node_seq = torch.cat([y_clean, y_dev, y_imp_dev, obs_mask, phys, anc_bus], dim=-1)  # [B, T, Nb, F]
        # Independent 1D conv over time T per bus (invariant to Nb and T!)
        x_conv = node_seq.permute(0, 2, 3, 1).reshape(bsz * n_b, -1, t_len)
        h_seq = self.temporal_conv(x_conv)  # [B*Nb, dh, T]
        h_seq = h_seq.reshape(bsz, n_b, self.hidden_dim, t_len).permute(0, 3, 1, 2)  # [B, T, Nb, dh]

        adm, adm4, w_mat, w_norm, w_den2 = _get_bus_kirchhoff_ops(grid)
        attn_bias = self.edge_proj(adm).permute(2, 0, 1)  # [H, Nb, Nb]

        # Run spatial graph-attention + admittance-weighted message passing across B*T snapshots
        h_bt = h_seq.reshape(bsz * t_len, n_b, self.hidden_dim)
        bt = bsz * t_len
        attn_bias_4d = attn_bias.unsqueeze(0)  # [1, H, Nb, Nb]

        hd = self.hidden_dim
        head_dim = hd // self.num_heads

        for attn, edge_msg, norm, ffn in zip(self.attn_layers, self.edge_msgs, self.norms, self.ffns):
            qkv = F.linear(h_bt, attn.in_proj_weight, attn.in_proj_bias)
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.view(bt, n_b, self.num_heads, head_dim).transpose(1, 2)
            k = k.view(bt, n_b, self.num_heads, head_dim).transpose(1, 2)
            v = v.view(bt, n_b, self.num_heads, head_dim).transpose(1, 2)
            h_attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias_4d)
            h_attn = F.linear(
                h_attn.transpose(1, 2).reshape(bt, n_b, hd), attn.out_proj.weight, attn.out_proj.bias
            )
            msg_node = F.linear(h_bt, edge_msg.weight[:, :hd])  # [bt, Nb, hd]
            msg_edge = F.linear(adm4, edge_msg.weight[:, hd:], edge_msg.bias)  # [Nb, Nb, hd]
            agg_edge = torch.sum(msg_edge * w_norm, dim=1).unsqueeze(0)  # [1, Nb, hd]
            h_mp = (torch.matmul(w_mat, msg_node) + agg_edge) / w_den2
            h_bt = norm(h_bt + h_attn + 0.25 * h_mp)
            h_bt = norm(h_bt + ffn(h_bt))

        h_bus_seq = h_bt.reshape(bsz, t_len, n_b, self.hidden_dim).permute(0, 2, 1, 3)  # [B, Nb, T, dh]
        gen_idx = grid.gen_buses if grid.gen_buses is not None else torch.arange(grid.num_generators, device=y_pmu.device)
        h_gen_seq = h_bus_seq.index_select(1, gen_idx)  # [B, Ng, T, dh]
        h_gen_summary = torch.mean(h_gen_seq, dim=2)      # [B, Ng, dh]
        if return_path_sigma:
            return h_gen_seq, h_gen_summary, y_clean, (delta_anc, omega_anc, du_anc, sigma_anc_0, sigma_innov_mult)
        return h_gen_seq, h_gen_summary, y_clean, (delta_anc, omega_anc, du_anc, sigma_anc_0)

    def forward(
        self, y_pmu: Tensor, obs_mask: Tensor, grid: PowerGridParameters
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Encode [B, T, Nb, C] -> (h_gen_seq [B, Ng, T, dh], h_gen_summary [B, Ng, dh], y_cleaned)."""
        h_gen_seq, h_gen_summary, y_clean, _ = self.encode_with_anchor(y_pmu, obs_mask, grid)
        return h_gen_seq, h_gen_summary, y_clean


# Backward-compatible alias name
JumpRobustMaskedGATEncoder = BipartiteDAEGATEncoder


class StereographicGraphCouplingLayer(nn.Module):
    """Generic vector affine coupling layer stabilized via stereographic compression."""

    def __init__(
        self,
        dim: int,
        cond_dim: int,
        hidden_dim: int = 64,
        scale_bound: float = 2.0,
        flip: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.scale_bound = scale_bound
        self.flip = flip
        self.split_a = dim // 2
        self.split_b = dim - self.split_a
        in_a = self.split_b if flip else self.split_a
        out_b = self.split_a if flip else self.split_b

        self.net = nn.Sequential(
            nn.Linear(in_a + cond_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * out_b),
        )

    @staticmethod
    def stereographic_compress(z: Tensor) -> Tensor:
        return z / torch.sqrt(1.0 + z * z)

    def _split(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        if self.flip:
            return x[..., self.split_a :], x[..., : self.split_a]
        return x[..., : self.split_a], x[..., self.split_a :]

    def _merge(self, xa: Tensor, xb: Tensor) -> Tensor:
        if self.flip:
            return torch.cat([xb, xa], dim=-1)
        return torch.cat([xa, xb], dim=-1)

    def forward(self, x: Tensor, cond: Tensor) -> Tuple[Tensor, Tensor]:
        xa, xb = self._split(x)
        xa_comp = self.stereographic_compress(xa)
        st = self.net(torch.cat([xa_comp, cond], dim=-1))
        raw_s, t = st.chunk(2, dim=-1)
        s = self.scale_bound * torch.tanh(raw_s)
        yb = xb * torch.exp(s) + t
        log_det = torch.sum(s, dim=-1)
        return self._merge(xa, yb), log_det

    def inverse(self, y: Tensor, cond: Tensor) -> Tuple[Tensor, Tensor]:
        ya, yb = self._split(y)
        ya_comp = self.stereographic_compress(ya)
        st = self.net(torch.cat([ya_comp, cond], dim=-1))
        raw_s, t = st.chunk(2, dim=-1)
        s = self.scale_bound * torch.tanh(raw_s)
        xb = (yb - t) * torch.exp(-s)
        log_det = -torch.sum(s, dim=-1)
        return self._merge(ya, xb), log_det


class NodeChannelEquivariantCouplingLayer(nn.Module):
    """Topology-equivariant node-channel stereographic coupling layer on the COI quotient manifold.

    Computes the exact Schur-complement determinant on the (Ng - 1)-dimensional COI hyperplane H_COI:
        log|det J_COI| = sum_k [ sum_i s_{i,k} + log(sum_i w_{m,i} exp(-s_{i,k})) ].
    """

    def __init__(
        self,
        num_steps_K: int,
        cond_dim: int,
        hidden_dim: int = 48,
        scale_bound: float = 2.0,
        flip: bool = False,
        parity_tail_isometry: bool = True,
        tail_isometry_radius: float = 3.0,
        odd_translation_only: bool = False,
    ) -> None:
        super().__init__()
        self.num_steps = num_steps_K
        self.scale_bound = scale_bound
        self.flip = flip
        self.parity_tail_isometry = parity_tail_isometry
        self.tail_isometry_radius = tail_isometry_radius
        self.odd_translation_only = odd_translation_only

        self.node_proj = nn.Linear(num_steps_K + cond_dim, hidden_dim)
        self.edge_msg = nn.Linear(hidden_dim + 4, hidden_dim)
        self.out_head = nn.Sequential(
            nn.SiLU(),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * num_steps_K),
        )

    @staticmethod
    def stereographic_compress(z: Tensor) -> Tensor:
        return z / torch.sqrt(1.0 + z * z)

    def _compute_st(self, xa: Tensor, h_nodes: Tensor, grid: PowerGridParameters) -> Tuple[Tensor, Tensor]:
        bsz, n_s, n_g, _ = xa.shape
        if h_nodes.ndim == 3:
            h_single = h_nodes.unsqueeze(1).expand(bsz, n_s, n_g, -1)
        elif h_nodes.ndim == 4:
            h_single = h_nodes.expand(bsz, n_s, n_g, -1)
        else:
            raise ValueError(f"Expected h_nodes ndim 3 or 4, got {h_nodes.ndim}")

        if self.parity_tail_isometry:
            xa_in = torch.cat([xa, -xa], dim=1)
            h_exp = torch.cat([h_single, h_single], dim=1)
        else:
            xa_in = xa
            h_exp = h_single

        xa_comp = self.stereographic_compress(xa_in)
        u = self.node_proj(torch.cat([xa_comp, h_exp], dim=-1))

        adm4, edge_mag2, edge_mag2_3d, w_den_g = _get_gen_kirchhoff_ops(grid)
        hd = u.shape[-1]
        msg_u = F.linear(u, self.edge_msg.weight[:, :hd])  # [B, S_eff, Ng, hd]
        msg_e = F.linear(adm4, self.edge_msg.weight[:, hd:], self.edge_msg.bias)  # [Ng, Ng, hd]
        agg_e = torch.sum(msg_e * edge_mag2_3d, dim=1)  # [Ng, hd]
        agg = (torch.matmul(edge_mag2, msg_u) + agg_e) / w_den_g  # [B, S_eff, Ng, hd]

        st = self.out_head(torch.cat([u, agg], dim=-1))
        raw_s, t = st.chunk(2, dim=-1)
        if self.parity_tail_isometry:
            s_even = 0.5 * self.scale_bound * (torch.tanh(raw_s[:, :n_s]) + torch.tanh(raw_s[:, n_s:]))
            s = s_even / (1.0 + (xa / self.tail_isometry_radius) ** 4)
            t_odd = 0.5 * (t[:, :n_s] - t[:, n_s:]) / (1.0 + (xa / self.tail_isometry_radius) ** 2)
            if self.odd_translation_only:
                return s, t_odd
            t_even = 0.5 * (t[:, :n_s] + t[:, n_s:]) / (1.0 + (xa / self.tail_isometry_radius) ** 4)
            return s, t_even + t_odd
        s = self.scale_bound * torch.tanh(raw_s)
        return s, t

    def forward(self, x: Tensor, h_nodes: Tensor, grid: PowerGridParameters) -> Tuple[Tensor, Tensor]:
        ch_a, ch_b = (1, 0) if self.flip else (0, 1)
        xa = x[..., ch_a]
        xb = x[..., ch_b]
        s, t = self._compute_st(xa, h_nodes, grid)

        if ch_b == 0:
            w_m = (grid.M / torch.sum(grid.M)).view(1, 1, -1, 1)
            yb_raw = xb * torch.exp(s) + t
            yb = yb_raw - torch.sum(yb_raw * w_m, dim=-2, keepdim=True)
            log_det_k = torch.sum(s, dim=-2) + torch.log(
                torch.clamp(torch.sum(w_m * torch.exp(-s), dim=-2), min=1e-12)
            )
            log_det = torch.sum(log_det_k, dim=-1)
        else:
            yb = xb * torch.exp(s) + t
            log_det = torch.sum(s, dim=(-1, -2))

        out = x.clone()
        out[..., ch_b] = yb
        return out, log_det

    def inverse(self, y: Tensor, h_nodes: Tensor, grid: PowerGridParameters) -> Tuple[Tensor, Tensor]:
        ch_a, ch_b = (1, 0) if self.flip else (0, 1)
        ya = y[..., ch_a]
        yb = y[..., ch_b]
        s, t = self._compute_st(ya, h_nodes, grid)

        if ch_b == 0:
            w_m = (grid.M / torch.sum(grid.M)).view(1, 1, -1, 1)
            inv_exp = torch.exp(-s)
            u_vec = (yb - t) * inv_exp
            num = torch.sum(w_m * u_vec, dim=-2, keepdim=True)
            den = torch.clamp(torch.sum(w_m * inv_exp, dim=-2, keepdim=True), min=1e-12)
            xb = u_vec - (num / den) * inv_exp
            log_det_k = torch.sum(s, dim=-2) + torch.log(den.squeeze(-2))
            log_det = -torch.sum(log_det_k, dim=-1)
        else:
            xb = (yb - t) * torch.exp(-s)
            log_det = -torch.sum(s, dim=(-1, -2))

        out = y.clone()
        out[..., ch_b] = xb
        return out, log_det


class TimeEquivariantInnovationCouplingLayer(nn.Module):
    """Checkerboard-in-time + Graph-equivariant stereographic coupling on momentum innovations [B, S, Ng, K].

    Uses Conv1d across time + Kron admittance message passing across Ng, so parameter count is
    completely independent of BOTH grid size Ng and sequence length K!
    """

    def __init__(
        self,
        cond_dim: int,
        hidden_dim: int = 48,
        scale_bound: float = 1.8,
        flip: bool = False,
        parity_tail_isometry: bool = False,
        tail_isometry_radius: float = 3.0,
        odd_translation_only: bool = True,
    ) -> None:
        super().__init__()
        self.scale_bound = scale_bound
        self.flip = flip
        self.hidden_dim = hidden_dim
        self.parity_tail_isometry = parity_tail_isometry
        self.tail_isometry_radius = tail_isometry_radius
        self.odd_translation_only = odd_translation_only

        self.in_conv = nn.Conv1d(1 + cond_dim, hidden_dim, kernel_size=3, padding=1)
        self.edge_msg = nn.Linear(hidden_dim + 4, hidden_dim)
        self.out_conv = nn.Sequential(
            nn.SiLU(),
            nn.Conv1d(2 * hidden_dim + cond_dim, hidden_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, 2, kernel_size=1),
        )

    @staticmethod
    def stereographic_compress(z: Tensor) -> Tensor:
        return z / torch.sqrt(1.0 + z * z)

    def _split(self, x: Tensor, h_seq: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        if self.flip:
            return x[..., 1::2], x[..., 0::2], h_seq[..., 1::2, :], h_seq[..., 0::2, :]
        return x[..., 0::2], x[..., 1::2], h_seq[..., 0::2, :], h_seq[..., 1::2, :]

    def _merge(self, xa: Tensor, xb: Tensor, k_tot: int) -> Tensor:
        out = xa.new_zeros(*xa.shape[:-1], k_tot)
        if self.flip:
            out[..., 1::2] = xa
            out[..., 0::2] = xb
        else:
            out[..., 0::2] = xa
            out[..., 1::2] = xb
        return out

    def _compute_st(
        self, xa: Tensor, h_a: Tensor, h_b: Tensor, k_b: int, grid: PowerGridParameters
    ) -> Tuple[Tensor, Tensor]:
        # xa: [B, S, Ng, K_a]; h_a: [B, S or 1, Ng, K_a, dh]; h_b: [B, S or 1, Ng, K_b, dh]
        bsz, n_s, n_g, k_a = xa.shape
        n_s_eff = 2 * n_s if self.parity_tail_isometry else n_s
        xa_in = torch.cat([xa, -xa], dim=1) if self.parity_tail_isometry else xa
        shared_cond = (h_a.shape[1] == 1) and (h_b.shape[1] == 1)
        hd = self.hidden_dim

        xa_comp = self.stereographic_compress(xa_in)
        if shared_cond:
            ux = F.conv1d(
                xa_comp.reshape(bsz * n_s_eff * n_g, 1, k_a),
                self.in_conv.weight[:, :1, :],
                None,
                padding=self.in_conv.padding,
            ).view(bsz, n_s_eff, n_g, hd, k_a)
            ha_1 = h_a[:, 0].permute(0, 1, 3, 2).reshape(bsz * n_g, -1, k_a)
            uh = F.conv1d(
                ha_1, self.in_conv.weight[:, 1:, :], self.in_conv.bias, padding=self.in_conv.padding
            ).view(bsz, 1, n_g, hd, k_a)
            u = F.silu(ux + uh).reshape(bsz * n_s_eff * n_g, hd, k_a)
        else:
            h_a_single = h_a.expand(bsz, n_s, n_g, k_a, -1)
            h_b_single = h_b.expand(bsz, n_s, n_g, k_b, -1)
            if self.parity_tail_isometry:
                h_a_exp = torch.cat([h_a_single, h_a_single], dim=1).permute(0, 1, 2, 4, 3)
                h_b_exp = torch.cat([h_b_single, h_b_single], dim=1).permute(0, 1, 2, 4, 3)
            else:
                h_a_exp = h_a_single.permute(0, 1, 2, 4, 3)
                h_b_exp = h_b_single.permute(0, 1, 2, 4, 3)
            inp_a = torch.cat([xa_comp.unsqueeze(3), h_a_exp], dim=3).reshape(bsz * n_s_eff * n_g, -1, k_a)
            u = F.silu(self.in_conv(inp_a))  # [B*S_eff*Ng, hd, K_a]

        if k_b > k_a:
            u = F.pad(u, (0, k_b - k_a), mode="replicate")
        elif k_b < k_a:
            u = u[..., :k_b]
        u = u.reshape(bsz, n_s_eff, n_g, hd, k_b).permute(0, 1, 4, 2, 3)  # [B, S_eff, K_b, Ng, hd]

        adm4, edge_mag2, edge_mag2_3d, w_den_g = _get_gen_kirchhoff_ops(grid)
        msg_u = F.linear(u, self.edge_msg.weight[:, :hd])  # [B, S_eff, K_b, Ng, hd]
        msg_e = F.linear(adm4, self.edge_msg.weight[:, hd:], self.edge_msg.bias)  # [Ng, Ng, hd]
        agg_e = torch.sum(msg_e * edge_mag2_3d, dim=1)  # [Ng, hd]
        agg = (torch.matmul(edge_mag2, msg_u) + agg_e) / w_den_g  # [B, S_eff, K_b, Ng, hd]

        u_cat = torch.cat([u, agg], dim=-1).permute(0, 1, 3, 4, 2)  # [B, S_eff, Ng, 2*hd, K_b]
        if shared_cond:
            c1 = self.out_conv[1]
            c2 = self.out_conv[3]
            uc_silu = F.silu(u_cat).reshape(bsz * n_s_eff * n_g, 2 * hd, k_b)
            hb_silu = F.silu(h_b[:, 0].permute(0, 1, 3, 2)).reshape(bsz * n_g, -1, k_b)
            ox = F.conv1d(uc_silu, c1.weight[:, : 2 * hd, :], None, padding=c1.padding).view(bsz, n_s_eff, n_g, hd, k_b)
            oh = F.conv1d(hb_silu, c1.weight[:, 2 * hd :, :], c1.bias, padding=c1.padding).view(bsz, 1, n_g, hd, k_b)
            st = c2(F.silu(ox + oh).reshape(bsz * n_s_eff * n_g, hd, k_b)).reshape(bsz, n_s_eff, n_g, 2, k_b)
        else:
            out_in = torch.cat([u_cat, h_b_exp], dim=3).reshape(bsz * n_s_eff * n_g, -1, k_b)
            st = self.out_conv(out_in).reshape(bsz, n_s_eff, n_g, 2, k_b)
        raw_s = st[..., 0, :]
        t = st[..., 1, :]
        if self.parity_tail_isometry:
            s_even = 0.5 * self.scale_bound * (torch.tanh(raw_s[:, :n_s]) + torch.tanh(raw_s[:, n_s:]))
            if k_b > k_a:
                xa_b = torch.cat([xa, xa[..., -1:].expand(*xa.shape[:-1], k_b - k_a)], dim=-1)
            else:
                xa_b = xa[..., :k_b]
            s = s_even / (1.0 + (xa_b / self.tail_isometry_radius) ** 4)
            t_odd = 0.5 * (t[:, :n_s] - t[:, n_s:]) / (1.0 + (xa_b / self.tail_isometry_radius) ** 2)
            if self.odd_translation_only:
                return s, t_odd
            t_even = 0.5 * (t[:, :n_s] + t[:, n_s:]) / (1.0 + (xa_b / self.tail_isometry_radius) ** 4)
            return s, t_even + t_odd
        s = self.scale_bound * torch.tanh(raw_s)
        return s, t

    def forward(self, x: Tensor, h_seq: Tensor, grid: PowerGridParameters) -> Tuple[Tensor, Tensor]:
        k_tot = x.shape[-1]
        if k_tot < 2:
            return x, x.new_zeros(x.shape[0], x.shape[1])
        xa, xb, ha, hb = self._split(x, h_seq)
        s, t = self._compute_st(xa, ha, hb, xb.shape[-1], grid)
        yb = xb * torch.exp(s) + t
        log_det = torch.sum(s, dim=(-1, -2))
        return self._merge(xa, yb, k_tot), log_det

    def inverse(self, y: Tensor, h_seq: Tensor, grid: PowerGridParameters) -> Tuple[Tensor, Tensor]:
        k_tot = y.shape[-1]
        if k_tot < 2:
            return y, y.new_zeros(y.shape[0], y.shape[1])
        ya, yb, ha, hb = self._split(y, h_seq)
        s, t = self._compute_st(ya, ha, hb, yb.shape[-1], grid)
        xb = (yb - t) * torch.exp(-s)
        log_det = -torch.sum(s, dim=(-1, -2))
        return self._merge(ya, xb, k_tot), log_det


_SPEC_CACHE: List[Tuple[Tensor, Tensor, Tensor, Tensor, Tuple[Tensor, Tensor, Tensor]]] = []


class SpectralKirchhoffSpatialCouplingLayer(nn.Module):
    """Anisotropic 2-hop Chebyshev-Kirchhoff Sandwiched Spectral Resolvent D_k^(1/2) (I + b1*A + b2*T2(A)) D_k^(1/2).

    Exact Pi_G-equivariant spatial jump resolvent capturing multi-hop common-mode IBR impulses
    and per-node electrical susceptibility with closed-form spectral inverse and O(K*Ng) log-det.
    """

    def __init__(
        self, cond_dim: int, hidden_dim: int = 32, beta_bound: float = 0.65, scale_bound: float = 0.25
    ) -> None:
        super().__init__()
        if not (0.0 <= beta_bound < 1.0):
            raise ValueError(f"beta_bound must lie in [0, 1), got {beta_bound}")
        self.beta_bound = beta_bound
        self.scale_bound = scale_bound
        self.beta_net = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )
        self.node_scale_net = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.beta_net[-1].weight)
        nn.init.zeros_(self.beta_net[-1].bias)
        nn.init.zeros_(self.node_scale_net[-1].weight)
        nn.init.zeros_(self.node_scale_net[-1].bias)

    @staticmethod
    def _normalized_kirchhoff_spectrum_uncached(grid: PowerGridParameters) -> Tuple[Tensor, Tensor, Tensor]:
        n_g = grid.num_generators
        eye_g = torch.eye(n_g, device=grid.G.device, dtype=grid.G.dtype)
        em_factor = grid.E / torch.sqrt(torch.clamp(grid.M, min=1e-4))
        w_off = (em_factor.unsqueeze(-1) * em_factor.unsqueeze(-2)) * torch.sqrt(grid.G ** 2 + grid.B ** 2) * (
            1.0 - eye_g
        )
        deg_inv_sqrt = torch.rsqrt(torch.clamp(torch.sum(w_off, dim=-1), min=1e-4))
        a_sym = deg_inv_sqrt.unsqueeze(-1) * w_off * deg_inv_sqrt.unsqueeze(-2)
        a_sym = 0.5 * (a_sym + a_sym.T)
        eigvals, eigvecs = torch.linalg.eigh(a_sym.to(torch.float64))
        eigvals = torch.clamp(eigvals, min=-1.0, max=1.0).to(grid.G.dtype)
        return a_sym, eigvals, eigvecs.to(grid.G.dtype)

    @staticmethod
    def _normalized_kirchhoff_spectrum(grid: PowerGridParameters) -> Tuple[Tensor, Tensor, Tensor]:
        if grid.G.requires_grad or grid.B.requires_grad or grid.E.requires_grad or grid.M.requires_grad:
            return SpectralKirchhoffSpatialCouplingLayer._normalized_kirchhoff_spectrum_uncached(grid)
        for g_ref, b_ref, e_ref, m_ref, out_ref in _SPEC_CACHE:
            if (
                g_ref.shape == grid.G.shape
                and g_ref.dtype == grid.G.dtype
                and g_ref.device == grid.G.device
                and b_ref.shape == grid.B.shape
                and b_ref.dtype == grid.B.dtype
                and b_ref.device == grid.B.device
                and e_ref.shape == grid.E.shape
                and e_ref.dtype == grid.E.dtype
                and e_ref.device == grid.E.device
                and m_ref.shape == grid.M.shape
                and m_ref.dtype == grid.M.dtype
                and m_ref.device == grid.M.device
                and torch.equal(g_ref, grid.G)
                and torch.equal(b_ref, grid.B)
                and torch.equal(e_ref, grid.E)
                and torch.equal(m_ref, grid.M)
            ):
                return out_ref[0].clone(), out_ref[1].clone(), out_ref[2].clone()
        a_sym, eigvals, eigvecs = SpectralKirchhoffSpatialCouplingLayer._normalized_kirchhoff_spectrum_uncached(grid)
        cached_tup = (a_sym.detach().clone(), eigvals.detach().clone(), eigvecs.detach().clone())
        _SPEC_CACHE.insert(
            0,
            (
                grid.G.detach().clone(),
                grid.B.detach().clone(),
                grid.E.detach().clone(),
                grid.M.detach().clone(),
                cached_tup,
            ),
        )
        if len(_SPEC_CACHE) > 16:
            _SPEC_CACHE.pop()
        return a_sym, eigvals, eigvecs

    def _compute_coeffs(
        self, h_seq: Tensor, bsz: int, n_s: int, n_g: int, k_steps: int
    ) -> Tuple[Tensor, Tensor, Tensor]:
        # h_seq: [B, S_or_1, Ng, K, dh] (keep S_cond == 1 unexpanded across n_s during no_grad inference)
        s_cond = h_seq.shape[1]
        h_mean = torch.mean(h_seq, dim=2)  # [B, S_cond, K, dh]
        raw_b = self.beta_net(h_mean)  # [B, S_cond, K, 2]
        s_raw = self.scale_bound * torch.tanh(self.node_scale_net(h_seq).squeeze(-1))
        if s_cond == 1 and not torch.is_grad_enabled():
            beta_1 = (0.70 * self.beta_bound) * torch.tanh(raw_b[..., 0])
            beta_2 = (0.30 * self.beta_bound) * torch.tanh(raw_b[..., 1])
            s_sp = s_raw - torch.mean(s_raw, dim=2, keepdim=True)
            return beta_1, beta_2, s_sp
        beta_1 = (0.70 * self.beta_bound) * torch.tanh(raw_b[..., 0]).expand(bsz, n_s, k_steps)
        beta_2 = (0.30 * self.beta_bound) * torch.tanh(raw_b[..., 1]).expand(bsz, n_s, k_steps)
        s_sp = (s_raw - torch.mean(s_raw, dim=2, keepdim=True)).expand(bsz, n_s, n_g, k_steps)
        return beta_1, beta_2, s_sp

    def forward(self, x: Tensor, h_seq: Tensor, grid: PowerGridParameters) -> Tuple[Tensor, Tensor]:
        bsz, n_s, n_g, k_steps = x.shape
        a_sym, eigvals, _ = self._normalized_kirchhoff_spectrum(grid)
        beta_1, beta_2, s_sp = self._compute_coeffs(h_seq, bsz, n_s, n_g, k_steps)
        half_exp = torch.exp(0.5 * s_sp)
        x_d = x * half_exp
        ax1 = torch.matmul(a_sym, x_d)
        ax2 = 2.0 * torch.matmul(a_sym, ax1) - x_d
        y_mid = x_d + beta_1.unsqueeze(2) * ax1 + beta_2.unsqueeze(2) * ax2
        y = y_mid * half_exp

        t2_eig = 2.0 * (eigvals ** 2) - 1.0
        spec_mult = (
            1.0
            + beta_1.unsqueeze(-1) * eigvals.view(1, 1, 1, -1)
            + beta_2.unsqueeze(-1) * t2_eig.view(1, 1, 1, -1)
        )
        log_det = torch.sum(s_sp, dim=(-1, -2)) + torch.sum(torch.log(spec_mult), dim=(-1, -2))
        if log_det.shape != (bsz, n_s):
            log_det = log_det.expand(bsz, n_s)
        return y, log_det

    def inverse(self, y: Tensor, h_seq: Tensor, grid: PowerGridParameters) -> Tuple[Tensor, Tensor]:
        bsz, n_s, n_g, k_steps = y.shape
        _, eigvals, eigvecs = self._normalized_kirchhoff_spectrum(grid)
        beta_1, beta_2, s_sp = self._compute_coeffs(h_seq, bsz, n_s, n_g, k_steps)
        inv_half_exp = torch.exp(-0.5 * s_sp)
        y_d = y * inv_half_exp
        y_spec = torch.einsum("ji,bsjk->bsik", eigvecs, y_d)
        t2_eig = 2.0 * (eigvals ** 2) - 1.0
        denom = (
            1.0
            + beta_1.unsqueeze(2) * eigvals.view(1, 1, -1, 1)
            + beta_2.unsqueeze(2) * t2_eig.view(1, 1, -1, 1)
        )
        x_d = torch.einsum("ij,bsjk->bsik", eigvecs, y_spec / denom)
        x = x_d * inv_half_exp

        spec_mult = (
            1.0
            + beta_1.unsqueeze(-1) * eigvals.view(1, 1, 1, -1)
            + beta_2.unsqueeze(-1) * t2_eig.view(1, 1, 1, -1)
        )
        log_det = -(torch.sum(s_sp, dim=(-1, -2)) + torch.sum(torch.log(spec_mult), dim=(-1, -2)))
        if log_det.shape != (bsz, n_s):
            log_det = log_det.expand(bsz, n_s)
        return x, log_det


class BlindFractionalLevyHead(nn.Module):
    """Node-equivariant predictor of heterogeneous per-generator (alpha_i, gamma_i, sigma_i)."""

    def __init__(self, hidden_dim: int = 48) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),
        )
        # Initialize to neutral midpoints (alpha~1.54, sigma~0.050, gamma~0.116) — zero oracle bias
        nn.init.zeros_(self.net[-1].weight)
        with torch.no_grad():
            self.net[-1].bias.copy_(torch.tensor([0.0, -3.0, -0.90]))

    def forward(self, h_gen_summary: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        raw = self.net(h_gen_summary)  # [B, Ng, 3]
        alpha = 1.10 + 0.88 * torch.sigmoid(raw[..., 0])
        sigma = torch.exp(torch.clamp(raw[..., 1], min=-5.5, max=0.0))
        gamma = 0.015 + 0.35 * torch.sigmoid(raw[..., 2])
        return alpha, sigma, gamma


class BlindMismatchHead(nn.Module):
    """Node-equivariant predictor of per-generator inertia/damping/power/eq mismatch (kappa_M_inv, kappa_D, dP_m, d_eq)."""

    def __init__(self, hidden_dim: int = 48) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.eq_head = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.eq_head.weight)
        nn.init.zeros_(self.eq_head.bias)

    def predict_eq_shift(self, h_gen_summary: Tensor, M: Tensor) -> Tensor:
        raw_eq = 0.12 * torch.tanh(self.eq_head(h_gen_summary).squeeze(-1))
        return to_coi_coordinates(raw_eq, M)

    def forward(self, h_gen_summary: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        raw = self.net(h_gen_summary)  # [B, Ng, 3]
        kappa_m_inv = torch.exp(0.25 * torch.tanh(raw[..., 0]))
        kappa_d = torch.exp(0.25 * torch.tanh(raw[..., 1]))
        dp_m = 0.25 * torch.tanh(raw[..., 2])
        return kappa_m_inv, kappa_d, dp_m


class LevyPIGNO(nn.Module):
    """Kirchhoff-DAE Bipartite Graph Neural Operator with Intrinsic-COI Symplectic Innovation Flow."""

    def __init__(
        self,
        grid: PowerGridParameters,
        window_steps_K: int,
        forecast_steps_Kf: int,
        encoder_hidden_dim: int = 48,
        gat_heads: int = 4,
        gat_layers: int = 3,
        cauchy_scale: float = 0.08,
        coupling_layers: int = 4,
        coupling_hidden_dim: int = 48,
        coupling_scale_bound: float = 1.6,
        mixture_nu: float = 1.6,
        mixture_pi: float = 0.85,
        model_correction_bound: float = 0.4,
        dt_pmu: float = 0.02,
        use_anchor: bool = True,
        irl_anchor: bool = True,
        spatial_coupling_layers: int = 2,
        spatial_beta_bound: float = 0.65,
        spatial_scale_bound: float = 0.25,
        antithetic_sampling: bool = True,
        parity_tail_isometry: bool = True,
        tail_isometry_radius: float = 3.0,
        est_odd_translation_only: bool = True,
        laplace_sigma_u: float = 0.06,
        laplace_jump_scale: Optional[float] = 0.09,
        laplace_sigma_0: float = 0.54,
        laplace_sigma_high: float = 1.60,
        laplace_fisher_ref: float = 300.0,
        init_odd_translation_only: bool = True,
        laplace_active_p_weight: float = 0.50,
        laplace_reactive_q_weight: float = 0.15,
        laplace_cov_p_weight: float = 0.045,
        parity_boundary_weight: float = 0.25,
        init_sigma_scale: float = 1.00,
        laplace_pass2_sigma_y: Optional[float] = 0.0135,
        laplace_mismatch_infl_weight: float = 1.0,
        laplace_residual_noise_floor: float = 0.0135,
        laplace_spectral_pass2: bool = True,
        laplace_pass2_cal_sigma_0: float = 0.35,
        laplace_pass2_cal_fisher_ref: float = 4.0,
        laplace_zs_harmonic_weight: float = 2.50,
        laplace_equipartition_prior: bool = True,
        laplace_homotopy_thresh: float = 0.35,
        laplace_self_cal_shift_deadzone: float = 0.22,
        laplace_self_cal_shift_scale: float = 0.035,
        laplace_self_cal_dirichlet_weight: float = 0.025,
        laplace_self_cal_reg_weight: float = 0.005,
        laplace_self_cal_iters: int = 8,
        laplace_bdry_inertia_cap: Optional[float] = 13.5,
        init_excess_slope: float = 22.0,
        init_scale_bound: float = 1.6,
        laplace_cov_use_pass2_infl: bool = True,
        laplace_cal_harmonic_floor: float = 0.60,
    ) -> None:
        super().__init__()
        self.n_g = grid.num_generators
        self.k_est = window_steps_K + 1
        self.k_fut = forecast_steps_Kf
        self.dt_pmu = dt_pmu
        self.use_anchor = use_anchor
        self.irl_anchor = irl_anchor
        self.model_correction_bound = model_correction_bound
        self.antithetic_sampling = antithetic_sampling
        self.parity_tail_isometry = parity_tail_isometry
        self.tail_isometry_radius = tail_isometry_radius
        self.est_odd_translation_only = est_odd_translation_only
        self.init_odd_translation_only = init_odd_translation_only
        self.init_sigma_scale = init_sigma_scale
        self.init_excess_slope = init_excess_slope

        self.base_dist = AlphaStudentTMixtureBase(nu=mixture_nu, pi=mixture_pi)
        self.encoder = BipartiteDAEGATEncoder(
            in_channels=4,
            hidden_dim=encoder_hidden_dim,
            num_heads=gat_heads,
            num_layers=gat_layers,
            cauchy_scale=cauchy_scale,
            dt_pmu=dt_pmu,
            irl_anchor=irl_anchor,
            laplace_sigma_u=laplace_sigma_u,
            laplace_jump_scale=laplace_jump_scale,
            laplace_sigma_0=laplace_sigma_0,
            laplace_sigma_high=laplace_sigma_high,
            laplace_fisher_ref=laplace_fisher_ref,
            laplace_active_p_weight=laplace_active_p_weight,
            laplace_reactive_q_weight=laplace_reactive_q_weight,
            laplace_cov_p_weight=laplace_cov_p_weight,
            parity_boundary_weight=parity_boundary_weight,
            laplace_pass2_sigma_y=laplace_pass2_sigma_y,
            laplace_mismatch_infl_weight=laplace_mismatch_infl_weight,
            laplace_residual_noise_floor=laplace_residual_noise_floor,
            laplace_spectral_pass2=laplace_spectral_pass2,
            laplace_pass2_cal_sigma_0=laplace_pass2_cal_sigma_0,
            laplace_pass2_cal_fisher_ref=laplace_pass2_cal_fisher_ref,
            laplace_zs_harmonic_weight=laplace_zs_harmonic_weight,
            laplace_equipartition_prior=laplace_equipartition_prior,
            laplace_homotopy_thresh=laplace_homotopy_thresh,
            laplace_self_cal_shift_deadzone=laplace_self_cal_shift_deadzone,
            laplace_self_cal_shift_scale=laplace_self_cal_shift_scale,
            laplace_self_cal_dirichlet_weight=laplace_self_cal_dirichlet_weight,
            laplace_self_cal_reg_weight=laplace_self_cal_reg_weight,
            laplace_self_cal_iters=laplace_self_cal_iters,
            laplace_bdry_inertia_cap=laplace_bdry_inertia_cap,
            laplace_cov_use_pass2_infl=laplace_cov_use_pass2_infl,
            laplace_cal_harmonic_floor=laplace_cal_harmonic_floor,
        )
        self.levy_head = BlindFractionalLevyHead(hidden_dim=encoder_hidden_dim)
        self.mismatch_head = BlindMismatchHead(hidden_dim=encoder_hidden_dim)
        self.ctx_proj = nn.Linear(encoder_hidden_dim, 8)

        # Initial COI state diffeomorphism at t=0: z_init [B, S, Ng, 1, 2] -> (delta_0, omega_0)
        self.init_coi_flows = nn.ModuleList(
            [
                NodeChannelEquivariantCouplingLayer(
                    num_steps_K=1,
                    cond_dim=encoder_hidden_dim,
                    hidden_dim=coupling_hidden_dim,
                    scale_bound=init_scale_bound,
                    flip=(i % 2 == 1),
                    parity_tail_isometry=parity_tail_isometry,
                    tail_isometry_radius=tail_isometry_radius,
                    odd_translation_only=init_odd_translation_only,
                )
                for i in range(4)
            ]
        )
        # Estimation & Forecast causal innovation flows (time-equivariant + Ng-equivariant)
        self.est_flows = nn.ModuleList(
            [
                TimeEquivariantInnovationCouplingLayer(
                    cond_dim=encoder_hidden_dim,
                    hidden_dim=coupling_hidden_dim,
                    scale_bound=coupling_scale_bound,
                    flip=(i % 2 == 1),
                    parity_tail_isometry=parity_tail_isometry,
                    tail_isometry_radius=tail_isometry_radius,
                    odd_translation_only=est_odd_translation_only,
                )
                for i in range(coupling_layers)
            ]
        )
        self.fut_flows = nn.ModuleList(
            [
                TimeEquivariantInnovationCouplingLayer(
                    cond_dim=encoder_hidden_dim + 2,
                    hidden_dim=coupling_hidden_dim,
                    scale_bound=coupling_scale_bound,
                    flip=(i % 2 == 1),
                    parity_tail_isometry=False,
                    tail_isometry_radius=tail_isometry_radius,
                )
                for i in range(coupling_layers)
            ]
        )
        self.est_spatial_flows = nn.ModuleList(
            [
                SpectralKirchhoffSpatialCouplingLayer(
                    encoder_hidden_dim,
                    hidden_dim=coupling_hidden_dim,
                    beta_bound=spatial_beta_bound,
                    scale_bound=spatial_scale_bound,
                )
                for _ in range(spatial_coupling_layers)
            ]
        )
        self.fut_spatial_flows = nn.ModuleList(
            [
                SpectralKirchhoffSpatialCouplingLayer(
                    encoder_hidden_dim + 2,
                    hidden_dim=coupling_hidden_dim,
                    beta_bound=spatial_beta_bound,
                    scale_bound=spatial_scale_bound,
                )
                for _ in range(spatial_coupling_layers)
            ]
        )
        self.correction_net = nn.Sequential(
            nn.Linear(11, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.correction_net[-1].weight)
        nn.init.zeros_(self.correction_net[-1].bias)
        # Match initial physical dispersion across Gaussian (pi=0) and Student-t mixture (pi>0)
        base_q90_ratio = 1.0 + 0.45 * float(mixture_pi)
        init_log_scale = -4.2 - 0.5 * math.log(max(float(grid.omega_0), 1.0)) - math.log(base_q90_ratio)
        self.log_innov_scale = nn.Parameter(torch.tensor(init_log_scale))

    @staticmethod
    def stereographic_compress_vec(v: Tensor) -> Tensor:
        return v / torch.sqrt(1.0 + v * v)

    def model_correction(
        self,
        delta_coi: Tensor,
        omega: Tensor,
        nom_accel: Optional[Tensor] = None,
        h_ctx: Optional[Tensor] = None,
    ) -> Tensor:
        if nom_accel is None:
            nom_accel = torch.zeros_like(delta_coi)
        if h_ctx is None:
            h_ctx = delta_coi.new_zeros(*delta_coi.shape, 8)
        inp = torch.cat([torch.stack([delta_coi, omega, nom_accel], dim=-1), h_ctx], dim=-1)
        return self.model_correction_bound * torch.tanh(self.correction_net(inp)).squeeze(-1)

    def _unpack_and_project_coi_init(self, z_init: Tensor, n_g: int, M: Tensor) -> Tensor:
        bsz, n_s, _ = z_init.shape
        x = z_init.reshape(bsz, n_s, n_g, 1, 2).clone()
        w_m = (M / torch.sum(M)).view(1, 1, -1, 1)
        x_ang = x[..., 0]
        x[..., 0] = x_ang - torch.sum(x_ang * w_m, dim=-2, keepdim=True)
        return x

    def forward_init(
        self,
        z_init: Tensor,
        h_gen_0: Tensor,
        grid: PowerGridParameters,
        delta_anchor_0: Optional[Tensor] = None,
        omega_anchor_0: Optional[Tensor] = None,
        sigma_anchor_0: Optional[Tensor] = None,
        antithetic_half: bool = False,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Map [B, S, 2*Ng] -> initial (delta_0 [B,S,Ng], omega_0 [B,S,Ng], log_det_0 [B,S])."""
        n_g = h_gen_0.shape[1]
        n_s = z_init.shape[1]
        x = self._unpack_and_project_coi_init(z_init, n_g, grid.M)
        log_det_tot = z_init.new_zeros(z_init.shape[0], n_s)
        if sigma_anchor_0 is not None:
            # Exact topology-aware heteroscedastic COI & kinetic-equipartition pre-scaling with Schur-complement log-det
            w_m = (grid.M / torch.sum(grid.M)).view(1, 1, -1, 1)
            eff_sig_d = sigma_anchor_0 * (
                1.0 + self.init_excess_slope * torch.clamp(sigma_anchor_0 - 0.035, min=0.0)
            )
            s_pre_d = torch.log(
                torch.clamp(self.init_sigma_scale * eff_sig_d, min=0.0035, max=1.20)
            ).unsqueeze(1).unsqueeze(-1)
            inv_sqrt_m = torch.sqrt(13.0 / torch.clamp(grid.M, min=1.0)).unsqueeze(0)
            inv_sqrt_w0 = 1.0 / math.sqrt(max(float(grid.omega_0), 1e-6))
            s_pre_w = torch.log(
                torch.clamp(
                    (1.55 * self.init_sigma_scale) * sigma_anchor_0 * inv_sqrt_m * inv_sqrt_w0,
                    min=0.008 * inv_sqrt_w0,
                    max=0.088 * inv_sqrt_w0,
                )
            ).unsqueeze(1).unsqueeze(-1)
            x_d_raw = x[..., 0] * torch.exp(s_pre_d)
            x_d_coi = x_d_raw - torch.sum(x_d_raw * w_m, dim=-2, keepdim=True)
            x_w_pre = x[..., 1] * torch.exp(s_pre_w)
            x = torch.stack([x_d_coi, x_w_pre], dim=-1)
            ld_pre_d = torch.sum(s_pre_d, dim=-2) + torch.log(
                torch.clamp(torch.sum(w_m * torch.exp(-s_pre_d), dim=-2), min=1e-12)
            )
            ld_pre_w = torch.sum(s_pre_w, dim=-2)
            log_det_tot = log_det_tot + (ld_pre_d + ld_pre_w).squeeze(-1).expand(-1, n_s)
        fold_half = bool(
            antithetic_half
            and self.parity_tail_isometry
            and self.init_odd_translation_only
            and n_s >= 2
            and n_s % 2 == 0
        )
        if fold_half:
            half_s = n_s // 2
            x_half = x[:, :half_s]
            ld_half = x_half.new_zeros(x_half.shape[0], half_s)
            for layer in self.init_coi_flows:
                x_half, ld = layer(x_half, h_gen_0, grid)
                ld_half = ld_half + ld
            x = torch.cat([x_half, -x_half], dim=1)
            log_det_tot = log_det_tot + torch.cat([ld_half, ld_half], dim=1)
        else:
            for layer in self.init_coi_flows:
                x, ld = layer(x, h_gen_0, grid)
                log_det_tot = log_det_tot + ld
        if delta_anchor_0 is not None and omega_anchor_0 is not None:
            delta_0 = to_coi_coordinates(delta_anchor_0.unsqueeze(1) + x[..., 0].squeeze(-1), grid.M)
            omega_0 = omega_anchor_0.unsqueeze(1) + x[..., 1].squeeze(-1)
        else:
            delta_eq = grid.delta_eq if grid.delta_eq is not None else z_init.new_zeros(n_g)
            delta_0 = to_coi_coordinates(delta_eq.view(1, 1, n_g) + x[..., 0].squeeze(-1), grid.M)
            omega_0 = x[..., 1].squeeze(-1)
        return delta_0, omega_0, log_det_tot

    def forward_est_innovations(
        self,
        z_innov: Tensor,
        h_gen_seq: Tensor,
        grid: PowerGridParameters,
        du_anchor: Optional[Tensor] = None,
        sigma_innov_mult: Optional[Tensor] = None,
        antithetic_half: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        """Map [B, S, Ng, K] -> (dU_est [B, S, K, Ng], log_det_innov [B, S])."""
        bsz, n_g, t_len, d_h = h_gen_seq.shape
        n_s = z_innov.shape[1]
        k_steps = z_innov.shape[-1]
        # Condition on temporal slices 1..k_steps (causal transition intervals)
        h_cond = h_gen_seq[:, :, 1 : 1 + k_steps, :].unsqueeze(1)  # [B, 1, Ng, K, dh]
        fold_half = bool(
            antithetic_half
            and self.parity_tail_isometry
            and self.est_odd_translation_only
            and n_s >= 2
            and n_s % 2 == 0
        )
        if fold_half:
            half_s = n_s // 2
            x = z_innov[:, :half_s]
            ld_half = z_innov.new_zeros(bsz, half_s)
            sp_idx = 0
            for idx_l, layer in enumerate(self.est_flows):
                x, ld = layer(x, h_cond, grid)
                ld_half = ld_half + ld
                if sp_idx < len(self.est_spatial_flows) and (idx_l == 1 or idx_l == len(self.est_flows) - 1):
                    x, ld_sp = self.est_spatial_flows[sp_idx](x, h_cond, grid)
                    ld_half = ld_half + ld_sp
                    sp_idx += 1
            while sp_idx < len(self.est_spatial_flows):
                x, ld_sp = self.est_spatial_flows[sp_idx](x, h_cond, grid)
                ld_half = ld_half + ld_sp
                sp_idx += 1
            x = torch.cat([x, -x], dim=1)
            ld_tot = torch.cat([ld_half, ld_half], dim=1)
        else:
            x = z_innov
            ld_tot = z_innov.new_zeros(bsz, n_s)
            sp_idx = 0
            for idx_l, layer in enumerate(self.est_flows):
                x, ld = layer(x, h_cond, grid)
                ld_tot = ld_tot + ld
                if sp_idx < len(self.est_spatial_flows) and (idx_l == 1 or idx_l == len(self.est_flows) - 1):
                    x, ld_sp = self.est_spatial_flows[sp_idx](x, h_cond, grid)
                    ld_tot = ld_tot + ld_sp
                    sp_idx += 1
            while sp_idx < len(self.est_spatial_flows):
                x, ld_sp = self.est_spatial_flows[sp_idx](x, h_cond, grid)
                ld_tot = ld_tot + ld_sp
                sp_idx += 1

        base_scale = torch.exp(self.log_innov_scale)
        ld_tot = ld_tot + (n_g * k_steps) * self.log_innov_scale
        if sigma_innov_mult is not None:
            mult = sigma_innov_mult.unsqueeze(1)  # [B, 1, Ng, K]
            du_scaled = x * (base_scale * mult)
            ld_tot = ld_tot + torch.sum(torch.log(torch.clamp(sigma_innov_mult, min=1e-6)), dim=(-1, -2)).unsqueeze(1)
        else:
            du_scaled = x * base_scale
        du_out = du_scaled.permute(0, 1, 3, 2)
        if du_anchor is not None:
            du_out = du_anchor.unsqueeze(1) + du_out
        return du_out, ld_tot  # [B, S, K, Ng], [B, S]

    def forward_fut_innovations(
        self,
        z_fut: Tensor,
        x_last_nodes: Tensor,
        h_gen_summary: Tensor,
        grid: PowerGridParameters,
    ) -> Tuple[Tensor, Tensor]:
        """Map [B, S, Ng * Kf] or [B, S, Ng, Kf] -> (dU_fut [B, S, Kf, Ng], log_det_fut [B, S])."""
        bsz, n_g, d_h = h_gen_summary.shape
        n_s = z_fut.shape[1]
        if z_fut.ndim == 3:
            k_f = z_fut.shape[-1] // n_g
            x = z_fut.reshape(bsz, n_s, n_g, k_f)
        else:
            k_f = z_fut.shape[-1]
            x = z_fut

        if x_last_nodes.ndim == 4:
            h_exp = h_gen_summary.unsqueeze(1).expand(bsz, n_s, n_g, d_h)
            cond_base = torch.cat([h_exp, self.stereographic_compress_vec(x_last_nodes)], dim=-1)
            h_cond = cond_base.unsqueeze(3).expand(bsz, n_s, n_g, k_f, d_h + 2)
        else:
            cond_base = torch.cat([h_gen_summary, self.stereographic_compress_vec(x_last_nodes)], dim=-1).unsqueeze(1)
            h_cond = cond_base.unsqueeze(3).expand(bsz, 1, n_g, k_f, d_h + 2)
        ld_tot = z_fut.new_zeros(bsz, n_s)
        sp_idx = 0
        for idx_l, layer in enumerate(self.fut_flows):
            x, ld = layer(x, h_cond, grid)
            ld_tot = ld_tot + ld
            if sp_idx < len(self.fut_spatial_flows) and (idx_l == 1 or idx_l == len(self.fut_flows) - 1):
                x, ld_sp = self.fut_spatial_flows[sp_idx](x, h_cond, grid)
                ld_tot = ld_tot + ld_sp
                sp_idx += 1
        while sp_idx < len(self.fut_spatial_flows):
            x, ld_sp = self.fut_spatial_flows[sp_idx](x, h_cond, grid)
            ld_tot = ld_tot + ld_sp
            sp_idx += 1
        scale = torch.exp(self.log_innov_scale)
        ld_tot = ld_tot + (n_g * k_f) * self.log_innov_scale
        return (x * scale).permute(0, 1, 3, 2), ld_tot

    def symplectic_rollout(
        self,
        delta_0: Tensor,
        omega_0: Tensor,
        du_steps: Tensor,
        grid: PowerGridParameters,
        dt: float,
        h_gen_summary: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Causal Stormer-Verlet COI rollout with context-conditioned mismatch operator."""
        bsz, n_s, k_steps, n_g = du_steps.shape
        deltas = [delta_0]
        omegas = [omega_0]
        r_corrs = []
        d_curr = delta_0
        w_curr = omega_0
        half_dt = 0.5 * grid.omega_0 * dt

        if h_gen_summary is not None:
            k_m_inv, k_d, dp_m = self.mismatch_head(h_gen_summary)
            d_eq_corr = self.mismatch_head.predict_eq_shift(h_gen_summary, grid.M)
            deq_raw = grid.delta_eq if grid.delta_eq is not None else delta_0.new_zeros(n_g)
            deq_base = to_coi_coordinates(deq_raw, grid.M)
            deq_shifted = to_coi_coordinates(deq_base.unsqueeze(0) + d_eq_corr, grid.M)
            pe_base = electrical_power(deq_base, grid.E, grid.G, grid.B).unsqueeze(0)
            pe_shifted = electrical_power(deq_shifted, grid.E, grid.G, grid.B)
            p_m_eff = (grid.P_m.unsqueeze(0) + (pe_shifted - pe_base) + dp_m).unsqueeze(1)
            k_m_inv = k_m_inv.unsqueeze(1)
            k_d = k_d.unsqueeze(1)
            h_ctx = F.silu(self.ctx_proj(h_gen_summary)).unsqueeze(1).expand(bsz, n_s, n_g, 8)
        else:
            p_m_eff = grid.P_m.view(1, 1, n_g)
            k_m_inv = delta_0.new_ones(bsz, 1, n_g)
            k_d = delta_0.new_ones(bsz, 1, n_g)
            h_ctx = delta_0.new_zeros(bsz, n_s, n_g, 8)

        nom_accel = None
        for k in range(k_steps):
            d_half = to_coi_coordinates(d_curr + half_dt * w_curr, grid.M)
            p_e = electrical_power(d_half, grid.E, grid.G, grid.B)
            tau_nom = p_m_eff - p_e - k_d * grid.D * w_curr
            nom_accel = k_m_inv * (tau_nom / grid.M)
            r_k = self.model_correction(d_half, w_curr, nom_accel, h_ctx)
            r_corrs.append(r_k)
            accel = nom_accel + r_k / grid.M
            w_next = w_curr + dt * accel + du_steps[:, :, k, :] / grid.M
            d_next = to_coi_coordinates(d_half + half_dt * w_next, grid.M)
            deltas.append(d_next)
            omegas.append(w_next)
            d_curr, w_curr = d_next, w_next

        r_corrs.append(self.model_correction(d_curr, w_curr, nom_accel if k_steps > 0 else None, h_ctx))
        return torch.stack(deltas, dim=2), torch.stack(omegas, dim=2), torch.stack(r_corrs, dim=2)

    def forward_est(
        self,
        z_est: Tensor,
        h_gen_seq: Tensor,
        grid: PowerGridParameters,
        dt: Optional[float] = None,
        antithetic_half: bool = False,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Compatibility helper: map [B, S, 2*Ng + Ng*K] -> (delta_est, omega_est, log_det_est)."""
        bsz, n_s, _ = z_est.shape
        n_g = h_gen_seq.shape[1]
        k_steps = h_gen_seq.shape[2] - 1
        dt_val = self.dt_pmu if dt is None else dt
        z_init = z_est[..., : 2 * n_g]
        z_innov = z_est[..., 2 * n_g :].reshape(bsz, n_s, n_g, k_steps)
        h_init = 0.5 * (h_gen_seq[:, :, 0, :] + torch.mean(h_gen_seq, dim=2))
        d0, w0, ld0 = self.forward_init(z_init, h_init, grid, antithetic_half=antithetic_half)
        du_est, ld_inn = self.forward_est_innovations(
            z_innov, h_gen_seq, grid, antithetic_half=antithetic_half
        )
        d_est, w_est, _ = self.symplectic_rollout(d0, w0, du_est, grid, dt_val)
        ld_tot = ld0 + ld_inn - k_steps * torch.sum(torch.log(grid.M))
        return d_est, w_est, ld_tot

    def forward_fut(
        self,
        z_fut: Tensor,
        x_last_nodes: Tensor,
        h_gen_summary: Tensor,
        grid: PowerGridParameters,
        dt: Optional[float] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Map [B, S, Ng * Kf] -> future trajectory (delta_fut, omega_fut, log_det_fut)."""
        dt_val = self.dt_pmu if dt is None else dt
        du_fut, ld_fut = self.forward_fut_innovations(z_fut, x_last_nodes, h_gen_summary, grid)
        d0 = x_last_nodes[..., 0].expand(-1, z_fut.shape[1], -1) if x_last_nodes.ndim == 4 else x_last_nodes[..., 0].unsqueeze(1).expand(-1, z_fut.shape[1], -1)
        w0 = x_last_nodes[..., 1].expand(-1, z_fut.shape[1], -1) if x_last_nodes.ndim == 4 else x_last_nodes[..., 1].unsqueeze(1).expand(-1, z_fut.shape[1], -1)
        d_all, w_all, _ = self.symplectic_rollout(d0, w0, du_fut, grid, dt_val, h_gen_summary=h_gen_summary)
        k_f = du_fut.shape[2]
        ld_tot = ld_fut - k_f * torch.sum(torch.log(grid.M))
        return d_all[:, :, 1:, :], w_all[:, :, 1:, :], ld_tot

    def forward(
        self,
        y_pmu: Tensor,
        obs_mask: Tensor,
        grid: PowerGridParameters,
        num_samples_S: int = 16,
        dt: Optional[float] = None,
        precomputed_anchor: Optional[Tuple[Tensor, ...]] = None,
        compute_fut: bool = True,
    ) -> Dict[str, Tensor]:
        dt_val = self.dt_pmu if dt is None else dt
        h_gen_seq, h_gen_summary, y_cleaned, (
            delta_anc,
            omega_anc,
            du_anc,
            sigma_anc_0,
            sigma_innov_mult,
        ) = self.encoder.encode_with_anchor(
            y_pmu, obs_mask, grid, precomputed_anchor=precomputed_anchor, return_path_sigma=True
        )
        bsz, n_g, t_len, _ = h_gen_seq.shape
        k_steps = t_len - 1
        device, dtype = y_pmu.device, y_pmu.dtype

        alpha_hat, sigma_hat, gamma_hat = self.levy_head(h_gen_summary)
        k_m_inv, k_d, dp_m = self.mismatch_head(h_gen_summary)
        d_eq_corr = self.mismatch_head.predict_eq_shift(h_gen_summary, grid.M)
        mismatch_reg = torch.mean((k_m_inv - 1.0) ** 2 + (k_d - 1.0) ** 2 + dp_m ** 2 + d_eq_corr ** 2)

        # Sample z_init via Gaussian antithetic pairing & heavy-tailed innovations via LHS-antithetic stratification
        init_scale = 1.0 if self.use_anchor else 0.04
        z_init = init_scale * torch.randn((bsz, num_samples_S, 2 * n_g), device=device, dtype=dtype)
        if self.antithetic_sampling and num_samples_S >= 2:
            half_s = num_samples_S // 2
            z_init[:, half_s : 2 * half_s, :] = -z_init[:, :half_s, :]
            z_innov_est = self.base_dist.sample_antithetic_lhs(
                (bsz, num_samples_S, n_g, k_steps), device=device, dtype=dtype
            )
        else:
            z_innov_est = self.base_dist.sample((bsz, num_samples_S, n_g, k_steps), device=device, dtype=dtype)

        h_init = 0.5 * (h_gen_seq[:, :, 0, :] + h_gen_summary)
        use_half = bool(self.antithetic_sampling and num_samples_S >= 2 and num_samples_S % 2 == 0)
        if self.use_anchor:
            d0, w0, ld0 = self.forward_init(
                z_init,
                h_init,
                grid,
                delta_anchor_0=delta_anc[:, 0, :] + d_eq_corr,
                omega_anchor_0=omega_anc[:, 0, :],
                sigma_anchor_0=sigma_anc_0,
                antithetic_half=use_half,
            )
            du_est, ld_inn_est = self.forward_est_innovations(
                z_innov_est,
                h_gen_seq,
                grid,
                du_anchor=du_anc,
                sigma_innov_mult=sigma_innov_mult,
                antithetic_half=use_half,
            )
        else:
            d0, w0, ld0 = self.forward_init(z_init, h_init, grid, antithetic_half=use_half)
            du_est, ld_inn_est = self.forward_est_innovations(
                z_innov_est, h_gen_seq, grid, antithetic_half=use_half
            )
        delta_est, omega_est, r_corr_est = self.symplectic_rollout(
            d0, w0, du_est, grid, dt_val, h_gen_summary=h_gen_summary
        )
        log_det_est = ld0 + ld_inn_est - k_steps * torch.sum(torch.log(grid.M))

        # Vectorized DAE terminal PMU forward observation model over [B, S, K+1, Nb, 4]
        y_pmu_pred, _ = compute_terminal_pmu_observables(delta_est, grid)

        x_last_samples = torch.stack([delta_est[:, :, -1, :], omega_est[:, :, -1, :]], dim=-1)
        out: Dict[str, Tensor] = {
            "h_nodes": h_gen_summary,
            "h_gen_seq": h_gen_seq,
            "y_pmu_cleaned": y_cleaned,
            "y_pmu_pred": y_pmu_pred,
            "alpha_hat": alpha_hat,
            "sigma_hat": sigma_hat,
            "gamma_hat": gamma_hat,
            "kappa_m_inv": k_m_inv,
            "kappa_d": k_d,
            "dp_m": dp_m,
            "d_eq_corr": d_eq_corr,
            "mismatch_reg": mismatch_reg,
            "sigma_anchor_0": sigma_anc_0,
            "sigma_innov_mult": sigma_innov_mult,
            "du_anchor": du_anc,
            "z_init": z_init,
            "z_innov_est": z_innov_est,
            "z_est": torch.cat([z_init, z_innov_est.reshape(bsz, num_samples_S, -1)], dim=-1),
            "du_est": du_est,
            "delta_est": delta_est,
            "omega_est": omega_est,
            "log_det_est": log_det_est,
            "r_corr_est": r_corr_est,
            "x_last_nodes": x_last_samples[:, 0, :, :],
            "x_last_samples": x_last_samples,
        }
        if compute_fut:
            # Propagate ALL S posterior terminal states into forecast horizon via causal innovations
            if self.antithetic_sampling and num_samples_S >= 2:
                z_fut = self.base_dist.sample_antithetic_lhs(
                    (bsz, num_samples_S, n_g * self.k_fut), device=device, dtype=dtype
                )
            else:
                z_fut = self.base_dist.sample((bsz, num_samples_S, n_g * self.k_fut), device=device, dtype=dtype)
            du_fut, ld_inn_fut = self.forward_fut_innovations(z_fut, x_last_samples, h_gen_summary, grid)
            d_fut_all, w_fut_all, r_fut_all = self.symplectic_rollout(
                x_last_samples[..., 0], x_last_samples[..., 1], du_fut, grid, dt_val, h_gen_summary=h_gen_summary
            )
            out["z_fut"] = z_fut
            out["du_fut"] = du_fut
            out["delta_fut"] = d_fut_all[:, :, 1:, :]
            out["omega_fut"] = w_fut_all[:, :, 1:, :]
            out["log_det_fut"] = ld_inn_fut - self.k_fut * torch.sum(torch.log(grid.M))
            out["r_corr_fut"] = r_fut_all[:, :, 1:, :]
        return out
