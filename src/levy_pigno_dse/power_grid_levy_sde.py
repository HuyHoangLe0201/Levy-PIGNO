"""Full Kirchhoff-DAE multi-machine power grid Swing-Levy SDE simulator with IBR bus shocks & PEBS."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor


OMEGA_0_60HZ: float = 2.0 * math.pi * 60.0


@dataclass
class PowerGridParameters:
    """Parameters of a synchronous generator + physical transmission bus network (DAE + Kron view)."""

    M: Tensor                        # [Ng] inertia constants (s, M_i = 2 H_i)
    D: Tensor                        # [Ng] damping coefficients (p.u.)
    P_m: Tensor                      # [Ng] mechanical power input (p.u.)
    E: Tensor                        # [Ng] internal transient EMF magnitude E'_i (p.u.)
    G: Tensor                        # [Ng, Ng] exact Kron-reduced conductance (for TEF / compatibility)
    B: Tensor                        # [Ng, Ng] exact Kron-reduced susceptance
    omega_0: float = OMEGA_0_60HZ    # synchronous base angular frequency (rad/s, 2*pi*60 on 60 Hz grid)
    delta_eq: Optional[Tensor] = None
    # Full physical DAE fields
    x_d_prime: Optional[Tensor] = None      # [Ng] transient reactance
    gen_buses: Optional[Tensor] = None      # [Ng] generator bus indices in 0..Nb-1
    ibr_buses: Optional[Tensor] = None      # [N_ibr] IBR bus indices in 0..Nb-1
    G_bus: Optional[Tensor] = None          # [Nb, Nb] full bus admittance Re(Y_bus)
    B_bus: Optional[Tensor] = None          # [Nb, Nb] full bus admittance Im(Y_bus)
    G_line: Optional[Tensor] = None         # [Nb, Nb] transmission line Laplacian Re(Y_line)
    B_line: Optional[Tensor] = None         # [Nb, Nb] transmission line Laplacian Im(Y_line)
    y_shunt_re: Optional[Tensor] = None     # [Nb] shunt + constant-admittance load G_shunt
    y_shunt_im: Optional[Tensor] = None     # [Nb] shunt + constant-admittance load B_shunt
    Z_aug_re: Optional[Tensor] = None       # [Nb, Nb] Re((Y_bus + C_g y'_d C_g^T)^{-1})
    Z_aug_im: Optional[Tensor] = None       # [Nb, Nb] Im((Y_bus + C_g y'_d C_g^T)^{-1})
    pebs_barriers: Optional[Tensor] = None  # [Ng] directional PEBS energy barrier > 0
    pebs_crit_angles: Optional[Tensor] = None  # [Ng] critical PEBS ridge excursion |d - d_eq|

    @property
    def num_generators(self) -> int:
        return int(self.M.shape[0])

    @property
    def num_buses(self) -> int:
        if self.G_bus is not None:
            return int(self.G_bus.shape[0])
        return int(self.M.shape[0])


def _sample_cms_symmetric_stable(
    shape: Sequence[int],
    alpha: Tensor | float,
    generator: Optional[torch.Generator] = None,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Chambers-Mallows-Stuck sampler for symmetric alpha-stable increments (supports tensor alpha)."""
    alpha_t = torch.as_tensor(alpha, device=device, dtype=dtype)
    if torch.allclose(alpha_t, torch.full_like(alpha_t, 2.0)):
        return math.sqrt(2.0) * torch.randn(shape, generator=generator, device=device, dtype=dtype)
    u = (torch.rand(shape, generator=generator, device=device, dtype=dtype) - 0.5) * math.pi
    u = torch.clamp(u, min=-0.5 * math.pi + 1e-6, max=0.5 * math.pi - 1e-6)
    e_raw = torch.rand(shape, generator=generator, device=device, dtype=dtype)
    w = -torch.log(torch.clamp(e_raw, min=1e-12))
    num = torch.sin(alpha_t * u)
    den = torch.cos(u).pow(1.0 / alpha_t)
    tail = (torch.cos((1.0 - alpha_t) * u) / w).pow((1.0 - alpha_t) / alpha_t)
    raw = (num / den) * tail
    gauss = math.sqrt(2.0) * torch.randn(shape, generator=generator, device=device, dtype=dtype)
    return torch.where(alpha_t >= 1.999, gauss, raw)


def to_coi_coordinates(delta: Tensor, M: Tensor) -> Tensor:
    """Project rotor angles [..., Ng] onto zero-inertia-sum Center-of-Inertia (COI) frame."""
    m_sum = torch.sum(M)
    delta_coi = torch.sum(delta * M, dim=-1, keepdim=True) / m_sum
    return delta - delta_coi


_REFF_CACHE: List[Tuple[Tensor, Tensor, Tensor]] = []


def _compute_kirchhoff_effective_resistance_uncached(g_mat: Tensor, b_mat: Tensor) -> Tensor:
    """Compute exact island-safe Klein-Randic Kirchhoff effective resistance matrix R_eff [N, N]."""
    n_nodes = g_mat.shape[0]
    eye = torch.eye(n_nodes, device=g_mat.device, dtype=torch.float64)
    w = torch.sqrt(g_mat.to(torch.float64) ** 2 + b_mat.to(torch.float64) ** 2) * (1.0 - eye)
    lap = torch.diag(torch.sum(w, dim=-1)) - w
    j_mat = torch.ones((n_nodes, n_nodes), device=g_mat.device, dtype=torch.float64) / float(n_nodes)
    g_pinv = torch.linalg.inv(lap + j_mat + 1e-4 * eye) - j_mat
    diag_g = torch.diagonal(g_pinv)
    r_eff = torch.clamp(diag_g.unsqueeze(1) + diag_g.unsqueeze(0) - 2.0 * g_pinv, min=0.0)
    return r_eff.to(g_mat.dtype)


def compute_kirchhoff_effective_resistance(g_mat: Tensor, b_mat: Tensor) -> Tensor:
    """Value-verified cached Klein-Randic Kirchhoff effective resistance matrix R_eff [N, N]."""
    if g_mat.requires_grad or b_mat.requires_grad:
        return _compute_kirchhoff_effective_resistance_uncached(g_mat, b_mat)
    for g_ref, b_ref, out_ref in _REFF_CACHE:
        if (
            g_ref.shape == g_mat.shape
            and g_ref.dtype == g_mat.dtype
            and g_ref.device == g_mat.device
            and b_ref.shape == b_mat.shape
            and b_ref.dtype == b_mat.dtype
            and b_ref.device == b_mat.device
            and torch.equal(g_ref, g_mat)
            and torch.equal(b_ref, b_mat)
        ):
            return out_ref.clone()
    out = _compute_kirchhoff_effective_resistance_uncached(g_mat, b_mat)
    _REFF_CACHE.insert(0, (g_mat.detach().clone(), b_mat.detach().clone(), out.detach().clone()))
    if len(_REFF_CACHE) > 16:
        _REFF_CACHE.pop()
    return out


def _build_admittance_and_kron(
    n_b: int,
    edges: Sequence[Tuple[int, int, float, float]],
    gen_buses: Tensor,
    x_d_prime: Tensor,
    y_shunt_re: Tensor,
    y_shunt_im: Tensor,
    device: Optional[torch.device],
    dtype: torch.dtype,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Assemble Kirchhoff-exact Y_line, Y_bus, Z_aug, and Schur-complement Kron (G, B)."""
    g_line = torch.zeros(n_b, n_b, device=device, dtype=dtype)
    b_line = torch.zeros(n_b, n_b, device=device, dtype=dtype)
    for u, v, g_uv, b_uv in edges:
        # Line admittance y_uv = g_uv + j * b_uv (b_uv < 0 for inductive lines)
        g_line[u, v] = g_line[u, v] - g_uv
        g_line[v, u] = g_line[v, u] - g_uv
        g_line[u, u] = g_line[u, u] + g_uv
        g_line[v, v] = g_line[v, v] + g_uv

        b_line[u, v] = b_line[u, v] - b_uv
        b_line[v, u] = b_line[v, u] - b_uv
        b_line[u, u] = b_line[u, u] + b_uv
        b_line[v, v] = b_line[v, v] + b_uv

    return _finalize_network_matrices(g_line, b_line, y_shunt_re, y_shunt_im, gen_buses, x_d_prime)


def _finalize_network_matrices(
    g_line: Tensor,
    b_line: Tensor,
    y_shunt_re: Tensor,
    y_shunt_im: Tensor,
    gen_buses: Tensor,
    x_d_prime: Tensor,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute Y_bus = Y_line + diag(y_shunt), Z_aug = Y_aug^{-1}, and exact Kron (G_red, B_red)."""
    n_b = g_line.shape[0]
    n_g = gen_buses.shape[0]
    g_bus = g_line + torch.diag(y_shunt_re)
    b_bus = b_line + torch.diag(y_shunt_im)

    # Stator Norton admittance y'_d = 1 / (j * x'_d) = -j / x'_d
    y_gen_im = -1.0 / x_d_prime
    g_aug = g_bus.clone()
    b_aug = b_bus.clone()
    torch.diagonal(b_aug).scatter_add_(0, gen_buses, y_gen_im)

    # Complex inversion using double precision for exact Kirchhoff accuracy
    y_aug_c = torch.complex(g_aug.to(torch.float64), b_aug.to(torch.float64))
    z_aug_c = torch.linalg.inv(y_aug_c)
    z_aug_re = z_aug_c.real.to(g_line.dtype)
    z_aug_im = z_aug_c.imag.to(g_line.dtype)

    # Exact Schur-complement Kron reduction: Y_red = diag(y'_d) - diag(y'_d) Z_aug[gg] diag(y'_d)
    y_d_c = torch.complex(torch.zeros_like(y_gen_im, dtype=torch.float64), y_gen_im.to(torch.float64))
    y_d_mat = torch.diag(y_d_c)
    z_gg = z_aug_c.index_select(0, gen_buses).index_select(1, gen_buses)
    y_red_c = y_d_mat - y_d_mat @ z_gg @ y_d_mat

    g_red = y_red_c.real.to(g_line.dtype)
    b_red = y_red_c.imag.to(g_line.dtype)
    return g_line, b_line, g_bus, b_bus, z_aug_re, z_aug_im, g_red, b_red


def solve_dae_bus_voltages(
    delta_coi: Tensor,
    grid: PowerGridParameters,
    i_ibr_re: Optional[Tensor] = None,
    i_ibr_im: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    """Solve Kirchhoff DAE Y_aug V_bus = C_g y'_d E_int(delta) + I_IBR for [..., Nb] bus phasors."""
    if grid.Z_aug_re is None or grid.gen_buses is None or grid.x_d_prime is None:
        raise ValueError("Grid does not contain full DAE network matrices.")

    n_b = grid.num_buses
    lead_shape = delta_coi.shape[:-1]
    y_gen = -1.0 / grid.x_d_prime  # Im(y'_d) = -1/x'_d

    # E_int = E * (cos(delta) + j sin(delta)); y'_d * E_int = (j * -1/x'_d) * E_int = (E/x'_d)*(sin - j cos)
    i_gen_re = (grid.E / grid.x_d_prime) * torch.sin(delta_coi)
    i_gen_im = -(grid.E / grid.x_d_prime) * torch.cos(delta_coi)

    inj_re = torch.zeros(*lead_shape, n_b, device=delta_coi.device, dtype=delta_coi.dtype)
    inj_im = torch.zeros(*lead_shape, n_b, device=delta_coi.device, dtype=delta_coi.dtype)
    idx = grid.gen_buses.view(*([1] * len(lead_shape)), -1).expand(*lead_shape, -1)
    inj_re.scatter_add_(-1, idx, i_gen_re)
    inj_im.scatter_add_(-1, idx, i_gen_im)

    if i_ibr_re is not None and i_ibr_im is not None and grid.ibr_buses is not None and grid.ibr_buses.numel() > 0:
        ibr_idx = grid.ibr_buses.view(*([1] * len(lead_shape)), -1).expand(*lead_shape, -1)
        inj_re.scatter_add_(-1, ibr_idx, i_ibr_re)
        inj_im.scatter_add_(-1, ibr_idx, i_ibr_im)

    v_re = torch.matmul(inj_re, grid.Z_aug_re.T) - torch.matmul(inj_im, grid.Z_aug_im.T)
    v_im = torch.matmul(inj_re, grid.Z_aug_im.T) + torch.matmul(inj_im, grid.Z_aug_re.T)
    return v_re, v_im


def compute_terminal_pmu_observables(
    delta_coi: Tensor,
    grid: PowerGridParameters,
    i_ibr_re: Optional[Tensor] = None,
    i_ibr_im: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    """Compute DAE terminal bus PMU observables [..., Nb, 4] = [V_re, V_im, P_bus, Q_bus] & stator P_e [..., Ng]."""
    v_re, v_im = solve_dae_bus_voltages(delta_coi, grid, i_ibr_re=i_ibr_re, i_ibr_im=i_ibr_im)

    # Net current injected into passive network: I_net = Y_bus * V_bus
    i_net_re = torch.matmul(v_re, grid.G_bus.T) - torch.matmul(v_im, grid.B_bus.T)
    i_net_im = torch.matmul(v_re, grid.B_bus.T) + torch.matmul(v_im, grid.G_bus.T)
    p_bus = v_re * i_net_re + v_im * i_net_im
    q_bus = v_im * i_net_re - v_re * i_net_im
    y_pmu_clean = torch.stack([v_re, v_im, p_bus, q_bus], dim=-1)

    # Stator electrical power P_{e,i} = (E'_i / x'_{d,i}) * (V_{re, b_i} sin d_i - V_{im, b_i} cos d_i)
    v_g_re = v_re.index_select(-1, grid.gen_buses)
    v_g_im = v_im.index_select(-1, grid.gen_buses)
    p_e = (grid.E / grid.x_d_prime) * (v_g_re * torch.sin(delta_coi) - v_g_im * torch.cos(delta_coi))
    return y_pmu_clean, p_e


def _compute_terminal_pmu_observables_f64(delta_coi_64: Tensor, grid: PowerGridParameters) -> Tensor:
    """Evaluate 4-channel Kirchhoff DAE bus observables [V_re, V_im, P_bus, Q_bus] in float64."""
    if grid.Z_aug_re is None or grid.Z_aug_im is None or grid.gen_buses is None or grid.x_d_prime is None:
        raise ValueError("Grid does not contain full DAE network matrices.")
    if grid.G_bus is None or grid.B_bus is None:
        raise ValueError("Grid does not contain full bus admittance matrices.")

    n_b = grid.num_buses
    lead_shape = delta_coi_64.shape[:-1]
    e64 = grid.E.to(torch.float64)
    xd64 = grid.x_d_prime.to(torch.float64)
    i_gen_re = (e64 / xd64) * torch.sin(delta_coi_64)
    i_gen_im = -(e64 / xd64) * torch.cos(delta_coi_64)

    inj_re = torch.zeros(*lead_shape, n_b, device=delta_coi_64.device, dtype=torch.float64)
    inj_im = torch.zeros(*lead_shape, n_b, device=delta_coi_64.device, dtype=torch.float64)
    idx = grid.gen_buses.view(*([1] * len(lead_shape)), -1).expand(*lead_shape, -1)
    inj_re = inj_re.scatter_add(-1, idx, i_gen_re)
    inj_im = inj_im.scatter_add(-1, idx, i_gen_im)

    z_re = grid.Z_aug_re.to(torch.float64)
    z_im = grid.Z_aug_im.to(torch.float64)
    v_re = torch.matmul(inj_re, z_re.T) - torch.matmul(inj_im, z_im.T)
    v_im = torch.matmul(inj_re, z_im.T) + torch.matmul(inj_im, z_re.T)

    g_bus = grid.G_bus.to(torch.float64)
    b_bus = grid.B_bus.to(torch.float64)
    i_net_re = torch.matmul(v_re, g_bus.T) - torch.matmul(v_im, b_bus.T)
    i_net_im = torch.matmul(v_re, b_bus.T) + torch.matmul(v_im, g_bus.T)
    p_bus = v_re * i_net_re + v_im * i_net_im
    q_bus = v_im * i_net_re - v_re * i_net_im
    return torch.stack([v_re, v_im, p_bus, q_bus], dim=-1)


def _compute_terminal_pmu_jacobian_f64(delta_coi_64: Tensor, grid: PowerGridParameters) -> Tensor:
    """Exact analytic Jacobian d[V_re, V_im, P_bus, Q_bus]/d(delta_COI) in float64: [..., Ng] -> [..., Ng, 4*Nb]."""
    if grid.Z_aug_re is None or grid.Z_aug_im is None or grid.gen_buses is None or grid.x_d_prime is None:
        raise ValueError("Grid does not contain full DAE network matrices.")
    if grid.G_bus is None or grid.B_bus is None:
        raise ValueError("Grid does not contain full bus admittance matrices.")

    lead_shape = delta_coi_64.shape[:-1]
    n_g = grid.num_generators
    n_b = grid.num_buses
    e64 = grid.E.to(torch.float64)
    xd64 = grid.x_d_prime.to(torch.float64)
    scale = (e64 / xd64).view(*([1] * len(lead_shape)), n_g)

    sin_d = torch.sin(delta_coi_64)
    cos_d = torch.cos(delta_coi_64)
    i_re_g = scale * sin_d
    i_im_g = -scale * cos_d
    di_re_g = scale * cos_d
    di_im_g = scale * sin_d

    z_re = grid.Z_aug_re.to(torch.float64)
    z_im = grid.Z_aug_im.to(torch.float64)
    g_bus = grid.G_bus.to(torch.float64)
    b_bus = grid.B_bus.to(torch.float64)
    gb = grid.gen_buses

    zg_re = z_re[:, gb]  # [Nb, Ng]
    zg_im = z_im[:, gb]
    v_re = torch.matmul(i_re_g, zg_re.T) - torch.matmul(i_im_g, zg_im.T)
    v_im = torch.matmul(i_re_g, zg_im.T) + torch.matmul(i_im_g, zg_re.T)

    ib_re = torch.matmul(v_re, g_bus.T) - torch.matmul(v_im, b_bus.T)
    ib_im = torch.matmul(v_re, b_bus.T) + torch.matmul(v_im, g_bus.T)

    yz_re = torch.matmul(g_bus, zg_re) - torch.matmul(b_bus, zg_im)  # [Nb, Ng]
    yz_im = torch.matmul(g_bus, zg_im) + torch.matmul(b_bus, zg_re)

    dv_re = di_re_g.unsqueeze(-1) * zg_re.T - di_im_g.unsqueeze(-1) * zg_im.T
    dv_im = di_re_g.unsqueeze(-1) * zg_im.T + di_im_g.unsqueeze(-1) * zg_re.T
    dib_re = di_re_g.unsqueeze(-1) * yz_re.T - di_im_g.unsqueeze(-1) * yz_im.T
    dib_im = di_re_g.unsqueeze(-1) * yz_im.T + di_im_g.unsqueeze(-1) * yz_re.T

    v_re_u = v_re.unsqueeze(-2)
    v_im_u = v_im.unsqueeze(-2)
    ib_re_u = ib_re.unsqueeze(-2)
    ib_im_u = ib_im.unsqueeze(-2)
    dp = dv_re * ib_re_u + v_re_u * dib_re + dv_im * ib_im_u + v_im_u * dib_im
    dq = dv_im * ib_re_u + v_im_u * dib_re - dv_re * ib_im_u - v_re_u * dib_im
    return torch.stack([dv_re, dv_im, dp, dq], dim=-1).reshape(*lead_shape, n_g, 4 * n_b)


# Boundary-velocity row weight of the swing difference prior (first/last interval)
_BDRY_VEL_WEIGHT: float = 0.05
# Legacy behaviour shrank gated PMU values toward a lagged one-sided kernel mean, which biases fast-moving
# but valid measurements next to dropped packets; one-sided samples are now kept and only down-weighted.
_PARITY_SHRINK: bool = False
_GN_NL_WCAL: bool = True
_GN_DAMPING: float = 1.0
_GN_STEP_CLAMP: float = 1.0
_GN_CONV_TOL: float = 1e-4

_LAPLACE_CACHE: List[Tuple[Tuple[int, int, int, float, float, float, str, str], Tuple[Optional[Tensor], ...], Tuple[Tensor, ...]]] = []


def _compute_laplace_static_operators_uncached(
    grid: PowerGridParameters,
    delta_eq: Tensor,
    t_len: int,
    dt: float,
    grad_enabled: bool,
    bdry_inertia_cap: Optional[float] = None,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute linearized DAE observation Jacobian, Swing difference operator, and COI projectors."""
    n_g = grid.num_generators
    n_b = grid.num_buses
    device, dtype = delta_eq.device, delta_eq.dtype
    with torch.set_grad_enabled(grad_enabled):
        y_eq, _ = compute_terminal_pmu_observables(delta_eq.unsqueeze(0), grid)  # [1, Nb, 4]
        eps = 1e-3
        eye_g = torch.eye(n_g, device=device, dtype=dtype)
        d_pert = torch.cat([delta_eq.unsqueeze(0) + eps * eye_g, delta_eq.unsqueeze(0) - eps * eye_g], dim=0)
        if y_eq.shape[-1] == 4 and grid.G_bus is not None and grid.B_bus is not None and grid.Z_aug_re is not None:
            j_y_t = _compute_terminal_pmu_jacobian_f64(delta_eq.to(torch.float64), grid)
            p_pert = electrical_power(d_pert, grid.E, grid.G, grid.B)
        else:
            y_pert, p_pert = compute_terminal_pmu_observables(d_pert, grid)
            j_y = ((y_pert[:n_g] - y_pert[n_g:]) / (2.0 * eps)).reshape(n_g, 4 * n_b).T  # [4*Nb, Ng]
            j_y_t = j_y.T.to(torch.float64)
        k_e64 = ((p_pert[:n_g] - p_pert[n_g:]) / (2.0 * eps)).T.to(torch.float64)  # [Ng, Ng]

        # Build Swing difference operator L_swing in float64 for exact permutation-equivariant conditioning
        m_inv_dt = (grid.M / (grid.omega_0 * dt)).to(torch.float64)
        m_bdry = (
            torch.clamp(grid.M, max=float(bdry_inertia_cap))
            if (bdry_inertia_cap is not None and float(bdry_inertia_cap) > 0.0)
            else grid.M
        )
        m_bdry_inv_dt = (m_bdry / (grid.omega_0 * dt)).to(torch.float64)
        d_half = (grid.D / (2.0 * grid.omega_0)).to(torch.float64)
        diag_m = torch.diag(m_inv_dt)
        diag_m_bdry = torch.diag(m_bdry_inv_dt)
        diag_d = torch.diag(d_half)

        n_int = max(0, t_len - 2)
        n_rows = (n_int + 2) * n_g
        l_swing = torch.zeros(n_rows, t_len * n_g, device=device, dtype=torch.float64)
        if grad_enabled:
            row_chunks = []
            for k in range(1, t_len - 1):
                blk = torch.zeros(n_g, t_len * n_g, device=device, dtype=torch.float64)
                blk[:, (k - 1) * n_g : k * n_g] = diag_m - diag_d
                blk[:, k * n_g : (k + 1) * n_g] = -2.0 * diag_m + dt * k_e64
                blk[:, (k + 1) * n_g : (k + 2) * n_g] = diag_m + diag_d
                row_chunks.append(blk)
            b0 = torch.zeros(n_g, t_len * n_g, device=device, dtype=torch.float64)
            b0[:, 0:n_g] = -_BDRY_VEL_WEIGHT * diag_m_bdry
            b0[:, n_g : 2 * n_g] = _BDRY_VEL_WEIGHT * diag_m_bdry
            b1 = torch.zeros(n_g, t_len * n_g, device=device, dtype=torch.float64)
            b1[:, (t_len - 2) * n_g : (t_len - 1) * n_g] = -_BDRY_VEL_WEIGHT * diag_m_bdry
            b1[:, (t_len - 1) * n_g : t_len * n_g] = _BDRY_VEL_WEIGHT * diag_m_bdry
            row_chunks.extend([b0, b1])
            l_swing = torch.cat(row_chunks, dim=0)
        else:
            for k in range(1, t_len - 1):
                r0, r1 = (k - 1) * n_g, k * n_g
                l_swing[r0:r1, (k - 1) * n_g : k * n_g] = diag_m - diag_d
                l_swing[r0:r1, k * n_g : (k + 1) * n_g] = -2.0 * diag_m + dt * k_e64
                l_swing[r0:r1, (k + 1) * n_g : (k + 2) * n_g] = diag_m + diag_d
            r_b0 = n_int * n_g
            l_swing[r_b0 : r_b0 + n_g, 0:n_g] = -_BDRY_VEL_WEIGHT * diag_m_bdry
            l_swing[r_b0 : r_b0 + n_g, n_g : 2 * n_g] = _BDRY_VEL_WEIGHT * diag_m_bdry
            r_b1 = (n_int + 1) * n_g
            l_swing[r_b1 : r_b1 + n_g, (t_len - 2) * n_g : (t_len - 1) * n_g] = -_BDRY_VEL_WEIGHT * diag_m_bdry
            l_swing[r_b1 : r_b1 + n_g, (t_len - 1) * n_g : t_len * n_g] = _BDRY_VEL_WEIGHT * diag_m_bdry

        l_swing_gram = l_swing.T @ l_swing
        w_m64 = (grid.M / torch.sum(grid.M)).to(torch.float64)
        coi_pen = 500.0 * (w_m64.unsqueeze(-1) @ w_m64.unsqueeze(-2))
        eye_g64 = torch.eye(n_g, device=device, dtype=torch.float64)
        p_coi = eye_g64 - torch.ones((n_g, 1), device=device, dtype=torch.float64) @ w_m64.unsqueeze(0)
    return y_eq, j_y_t, l_swing, l_swing_gram, w_m64, coi_pen, p_coi


def _get_laplace_static_operators(
    grid: PowerGridParameters,
    delta_eq: Tensor,
    t_len: int,
    dt: float,
    bdry_inertia_cap: Optional[float] = None,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Value-verified cached static linearized DAE-Swing operators for Laplace smoothing."""
    key_tensors: Tuple[Optional[Tensor], ...] = (
        delta_eq,
        grid.M,
        grid.D,
        grid.E,
        grid.x_d_prime,
        grid.gen_buses,
        grid.G,
        grid.B,
        grid.G_bus,
        grid.B_bus,
        grid.Z_aug_re,
        grid.Z_aug_im,
    )
    if any(t is not None and t.requires_grad for t in key_tensors):
        return _compute_laplace_static_operators_uncached(
            grid, delta_eq, t_len, dt, grad_enabled=True, bdry_inertia_cap=bdry_inertia_cap
        )

    bdry_cap_key = -1.0 if bdry_inertia_cap is None else float(bdry_inertia_cap)
    meta = (
        grid.num_generators,
        grid.num_buses,
        int(t_len),
        float(dt),
        float(grid.omega_0),
        bdry_cap_key,
        str(delta_eq.device),
        str(delta_eq.dtype),
    )
    for meta_ref, refs, out_ref in _LAPLACE_CACHE:
        if meta_ref != meta:
            continue
        match = True
        for t_ref, t_in in zip(refs, key_tensors):
            if (t_ref is None) != (t_in is None):
                match = False
                break
            if t_ref is not None and t_in is not None:
                if (
                    t_ref.shape != t_in.shape
                    or t_ref.dtype != t_in.dtype
                    or t_ref.device != t_in.device
                    or not torch.equal(t_ref, t_in)
                ):
                    match = False
                    break
        if match:
            return tuple(x.clone() for x in out_ref)  # type: ignore[return-value]

    out = _compute_laplace_static_operators_uncached(
        grid, delta_eq, t_len, dt, grad_enabled=False, bdry_inertia_cap=bdry_inertia_cap
    )
    refs_cloned = tuple(t.detach().clone() if t is not None else None for t in key_tensors)
    out_cloned = tuple(x.detach().clone() for x in out)
    _LAPLACE_CACHE.insert(0, (meta, refs_cloned, out_cloned))
    if len(_LAPLACE_CACHE) > 16:
        _LAPLACE_CACHE.pop()
    return out


def _kron_sync_laplacian_f64(delta_ref_64: Tensor, grid: PowerGridParameters) -> Tensor:
    """Compute eigh-free symmetric PSD Kron susceptibility Laplacian L_sync(delta) in float64."""
    n_g = delta_ref_64.shape[-1]
    diff = delta_ref_64.unsqueeze(-1) - delta_ref_64.unsqueeze(-2)
    e64 = grid.E.to(torch.float64)
    b64 = torch.abs(grid.B.to(torch.float64))
    off = (1.0 - torch.eye(n_g, device=delta_ref_64.device, dtype=torch.float64)).unsqueeze(0)
    w_ij = (
        off
        * (e64.unsqueeze(-1) * e64.unsqueeze(-2)).unsqueeze(0)
        * b64.unsqueeze(0)
        * torch.clamp(torch.cos(diff), min=0.10)
    )
    return torch.diag_embed(torch.sum(w_ij, dim=-1)) - w_ij


_DIR_PEBS_CACHE: List[
    Tuple[
        Tuple[int, int, float, str, str],
        Tuple[Optional[Tensor], ...],
        Tuple[Tensor, Tensor, Tensor, Tensor],
    ]
] = []


def _spd_solve_f64(mat: Tensor, rhs: Tensor) -> Tensor:
    """Solve SPD linear system mat @ x = rhs in float64 via Cholesky with LU fallback."""
    chol, info = torch.linalg.cholesky_ex(mat)
    if not bool(torch.any(info != 0)):
        return torch.cholesky_solve(rhs, chol)
    return torch.linalg.solve(mat, rhs)


def _spd_inv_f64(mat: Tensor) -> Tensor:
    """Invert SPD matrix in float64 via Cholesky with LU fallback."""
    chol, info = torch.linalg.cholesky_ex(mat)
    if not bool(torch.any(info != 0)):
        return torch.cholesky_inverse(chol)
    return torch.linalg.inv(mat)


def compute_irl_dae_laplace_anchor(
    y_clean: Tensor,
    obs_mask: Tensor,
    gate: Tensor,
    grid: PowerGridParameters,
    dt: float = 0.02,
    sigma_y: float = 0.014,
    sigma_u: float = 0.06,
    sigma_0: float = 0.54,
    return_path_sigma: bool = False,
    sigma_high: float = 1.60,
    fisher_ref: float = 300.0,
    jump_scale: Optional[float] = 0.09,
    active_p_weight: float = 0.50,
    reactive_q_weight: float = 0.0,
    cov_p_weight: float = 0.045,
    pass2_sigma_y: Optional[float] = 0.0135,
    mismatch_infl_weight: float = 1.0,
    residual_noise_floor: float = 0.0135,
    spectral_pass2: bool = False,
    pass2_cal_sigma_0: float = 0.35,
    pass2_cal_fisher_ref: float = 4.0,
    zs_harmonic_weight: float = 2.50,
    equipartition_prior: bool = True,
    homotopy_thresh: float = 0.35,
    self_cal_shift_deadzone: float = 0.0,
    self_cal_shift_scale: float = 0.035,
    self_cal_dirichlet_weight: float = 0.025,
    self_cal_reg_weight: float = 0.005,
    self_cal_iters: int = 8,
    bdry_inertia_cap: Optional[float] = None,
    cov_use_pass2_infl: bool = False,
    cal_harmonic_floor: float = 0.0,
    gn_refine_iters: int = 0,
) -> Tuple[Tensor, ...]:
    """2-pass Fast-Decoupled Resolvent Spectral-Fisher Local-GN Cauchy-IRLS Kirchhoff Laplace Smoother (zero hidden labels).

    Pass 1 performs channel-min vetoed algebraic non-generator IBR current de-injection (via KCL and Z_aug on
    float64) and solves the linearized DAE-Swing system around delta_eq with inertia-equipartition Fisher-adaptive
    prior precision. Pass 2 applies Taylor-discrepancy-adaptive observation variance, a C^1-gated mismatch-homotopy
    float64 window-mean local Gauss-Newton Jacobian, a C^infinity rational resolvent spectral-Fisher prior with
    zero-shot Kron harmonic coupling, nonlinear swing-torque residual compensation, and Cauchy-IRLS jump release.
    """
    bsz, t_len, n_b, n_ch = y_clean.shape
    n_g = grid.num_generators
    device, dtype = y_clean.device, y_clean.dtype
    delta_eq = grid.delta_eq if grid.delta_eq is not None else torch.zeros(n_g, device=device, dtype=dtype)

    if grid.Z_aug_re is None or t_len < 2:
        d_out = to_coi_coordinates(delta_eq.view(1, 1, n_g).expand(bsz, t_len, n_g), grid.M)
        w_out = torch.zeros(bsz, t_len, n_g, device=device, dtype=dtype)
        du_out = torch.zeros(bsz, max(1, t_len - 1), n_g, device=device, dtype=dtype)
        sig_out = torch.full((bsz, n_g), 0.04, device=device, dtype=dtype)
        sig_mult_out = torch.ones(bsz, n_g, max(1, t_len - 1), device=device, dtype=dtype)
        if return_path_sigma:
            return d_out, w_out, du_out, sig_out, sig_mult_out
        return d_out, w_out, du_out, sig_out

    yc_use = y_clean
    if spectral_pass2 and n_ch == 4 and grid.gen_buses is not None and grid.Z_aug_im is not None:
        non_gen = torch.ones(n_b, dtype=torch.bool, device=device)
        non_gen[grid.gen_buses] = False
        if bool(non_gen.any()):
            g_w = (torch.amin(gate, dim=-1) if gate.ndim == 4 else gate).to(torch.float64)
            w_ib = (torch.amin(obs_mask, dim=-1).to(torch.float64) * (g_w ** 2)) * non_gen.view(1, 1, n_b).to(torch.float64)
            vr64, vi64 = y_clean[..., 0].to(torch.float64), y_clean[..., 1].to(torch.float64)
            pb64, qb64 = y_clean[..., 2].to(torch.float64), y_clean[..., 3].to(torch.float64)
            vm2 = torch.clamp(vr64 ** 2 + vi64 ** 2, min=0.25)
            ihr = w_ib * (pb64 * vr64 + qb64 * vi64) / vm2
            ihi = w_ib * (pb64 * vi64 - qb64 * vr64) / vm2
            z_re64, z_im64 = grid.Z_aug_re.to(torch.float64), grid.Z_aug_im.to(torch.float64)
            vr_c = (vr64 - (torch.matmul(ihr, z_re64.T) - torch.matmul(ihi, z_im64.T))).to(dtype)
            vi_c = (vi64 - (torch.matmul(ihr, z_im64.T) + torch.matmul(ihi, z_re64.T))).to(dtype)
            ng_mask = non_gen.view(1, 1, n_b)
            pb_c = torch.where(ng_mask, torch.zeros_like(y_clean[..., 2]), y_clean[..., 2])
            qb_c = torch.where(ng_mask, torch.zeros_like(y_clean[..., 3]), y_clean[..., 3])
            yc_use = torch.stack([vr_c, vi_c, pb_c, qb_c], dim=-1)

    eff_bdry_cap = bdry_inertia_cap if spectral_pass2 else None
    y_eq, j_y_t, l_swing, l_swing_gram, w_m64, coi_pen, p_coi = _get_laplace_static_operators(
        grid, delta_eq, t_len, dt, bdry_inertia_cap=eff_bdry_cap
    )
    n_int = max(0, t_len - 2)
    n_rows = (n_int + 2) * n_g
    t_idx = torch.arange(t_len, device=device)
    m64 = grid.M.to(torch.float64)
    deq64 = delta_eq.to(torch.float64)

    gate_obs = (obs_mask * (gate ** 2)).to(torch.float64)
    if n_ch == 4:
        ch_mean = torch.tensor(
            [1.0, 1.0, active_p_weight, reactive_q_weight], device=device, dtype=torch.float64
        ).view(1, 1, 1, 4)
        ch_cov = torch.tensor(
            [1.0, 1.0, cov_p_weight, 0.0], device=device, dtype=torch.float64
        ).view(1, 1, 1, 4)
        w_obs = (gate_obs * ch_mean).reshape(bsz, t_len, 4 * n_b)
        w_cov = (gate_obs * ch_cov).reshape(bsz, t_len, 4 * n_b)
        same_cov_w = (abs(active_p_weight - cov_p_weight) < 1e-12) and (abs(reactive_q_weight) < 1e-12)
    else:
        w_obs = gate_obs.reshape(bsz, t_len, n_ch * n_b)
        w_cov = w_obs
        same_cov_w = True

    obs_raw = torch.einsum("gn,btn,hn->btgh", j_y_t, w_obs, j_y_t)
    obs_blocks = obs_raw / (sigma_y ** 2)
    cov_obs_blocks = obs_blocks if same_cov_w else (torch.einsum("gn,btn,hn->btgh", j_y_t, w_cov, j_y_t) / (sigma_y ** 2))
    f_diag = torch.diagonal(torch.mean(cov_obs_blocks, dim=1), dim1=-2, dim2=-1)  # [B, Ng]
    tau_min = 1.0 / (sigma_high ** 2)
    tau_max = 1.0 / (sigma_0 ** 2)
    tau_fisher = tau_min + (tau_max - tau_min) / (1.0 + (f_diag / fisher_ref) ** 2)  # [B, Ng]
    if spectral_pass2 and equipartition_prior:
        m_ratio = torch.clamp(m64 / torch.clamp(torch.mean(m64), min=1e-6), min=0.5, max=2.0)
        tau_fisher_prior = tau_fisher * m_ratio.unsqueeze(0)
    else:
        tau_fisher_prior = tau_fisher

    b_idx = torch.arange(bsz, device=device).view(-1, 1)
    t_idx_2d = t_idx.view(1, -1)
    base_reg_4d = torch.zeros(bsz, t_len, n_g, t_len, n_g, device=device, dtype=torch.float64)
    base_reg_4d[b_idx, t_idx_2d, :, t_idx_2d, :] = (
        coi_pen.view(1, 1, n_g, n_g) + torch.diag_embed(tau_fisher_prior).unsqueeze(1)
    )
    base_reg_mat_p1 = base_reg_4d.reshape(bsz, t_len * n_g, t_len * n_g)

    if spectral_pass2 and equipartition_prior:
        cov_reg_4d = torch.zeros(bsz, t_len, n_g, t_len, n_g, device=device, dtype=torch.float64)
        cov_reg_4d[b_idx, t_idx_2d, :, t_idx_2d, :] = (
            coi_pen.view(1, 1, n_g, n_g) + torch.diag_embed(tau_fisher).unsqueeze(1)
        )
        cov_reg_mat = cov_reg_4d.reshape(bsz, t_len * n_g, t_len * n_g)
    else:
        cov_reg_mat = base_reg_mat_p1

    prior_mat_1 = l_swing_gram.unsqueeze(0) / (sigma_u ** 2) + base_reg_mat_p1
    y_dev_1 = (yc_use - y_eq.view(1, 1, n_b, n_ch)).reshape(bsz, t_len, n_ch * n_b).to(torch.float64)
    rhs_1 = torch.einsum("gn,btn,btn->btg", j_y_t, w_obs, y_dev_1).reshape(bsz, t_len * n_g) / (sigma_y ** 2)

    lambda_1 = prior_mat_1.clone()
    lambda_1_view = lambda_1.view(bsz, t_len, n_g, t_len, n_g)
    lambda_1_view[b_idx, t_idx_2d, :, t_idx_2d, :] = lambda_1_view[b_idx, t_idx_2d, :, t_idx_2d, :] + obs_blocks

    # Pass 1 solution
    d_delta_1 = _spd_solve_f64(lambda_1, rhs_1.unsqueeze(-1)).squeeze(-1).reshape(bsz, t_len, n_g)
    delta_1_64 = to_coi_coordinates(deq64.view(1, 1, n_g) + d_delta_1, m64)
    sy2_base = float(sigma_y) if pass2_sigma_y is None else float(pass2_sigma_y)
    eff_jump_scale = (1.5 * sigma_u) if jump_scale is None else max(float(jump_scale), 1e-5)

    # Batch-isolated Fisher-shift-gated single-window Total-Dirichlet self-calibration
    g_mis = torch.zeros(bsz, device=device, dtype=torch.float64)
    deq_self_b: Optional[Tensor] = None
    all_self_cal = False
    if (
        spectral_pass2
        and n_ch == 4
        and grid.G_bus is not None
        and grid.B_bus is not None
        and self_cal_shift_deadzone > 0.0
        and self_cal_iters > 0
    ):
        obs_fw = f_diag / (f_diag + max(float(fisher_ref), 1e-4))  # [B, Ng]
        bar_dd1 = torch.mean(delta_1_64 - deq64.view(1, 1, n_g), dim=1)  # [B, Ng]
        s_eq_sq = torch.sum(obs_fw * (bar_dd1 ** 2), dim=-1) / torch.clamp(torch.sum(obs_fw, dim=-1), min=1e-6)
        exc_eq = torch.clamp(s_eq_sq - (float(self_cal_shift_deadzone) ** 2), min=0.0)
        sc4 = max(float(self_cal_shift_scale), 1e-4) ** 4
        g_mis = (exc_eq ** 2) / ((exc_eq ** 2) + sc4)
        if bool(torch.any(g_mis > 0.0)):
            g_obs4 = gate_obs.expand(bsz, t_len, n_b, 4)
            w_sum_b = torch.sum(g_obs4, dim=1)  # [B, Nb, 4]
            y_bar_b = torch.sum(y_clean.to(torch.float64) * g_obs4, dim=1) / torch.clamp(w_sum_b, min=1e-6)
            m_bar_b = torch.clamp(w_sum_b / float(t_len), min=0.0, max=1.0)
            w_cal_vec = (
                m_bar_b
                * torch.tensor([1.0, 1.0, 1.0, 0.05], device=device, dtype=torch.float64).view(1, 1, 4)
            ).reshape(bsz, 4 * n_b)
            d_est_b = deq64.unsqueeze(0).expand(bsz, n_g).clone()
            eye_g64_b = torch.eye(n_g, device=device, dtype=torch.float64).unsqueeze(0)
            for _ in range(int(self_cal_iters)):
                y_eq_b = _compute_terminal_pmu_observables_f64(d_est_b, grid)
                j_b = _compute_terminal_pmu_jacobian_f64(d_est_b, grid)
                l_sync_b = _kron_sync_laplacian_f64(d_est_b, grid)
                res_b = (y_bar_b - y_eq_b).reshape(bsz, 4 * n_b)
                rhs_b = torch.einsum("bgn,bn,bn->bg", j_b, w_cal_vec, res_b) - float(
                    self_cal_dirichlet_weight
                ) * torch.einsum("bgh,bh->bg", l_sync_b, d_est_b)
                hess_b = (
                    torch.einsum("bgn,bn,bhn->bgh", j_b, w_cal_vec, j_b)
                    + float(self_cal_dirichlet_weight) * l_sync_b
                    + float(self_cal_reg_weight) * eye_g64_b
                    + coi_pen.unsqueeze(0)
                )
                step_b = torch.clamp(
                    _spd_solve_f64(hess_b, rhs_b.unsqueeze(-1)).squeeze(-1), min=-0.25, max=0.25
                )
                d_est_b = to_coi_coordinates(d_est_b + step_b, m64)
            deq_self_b = to_coi_coordinates(
                (1.0 - g_mis.unsqueeze(-1)) * deq64.unsqueeze(0) + g_mis.unsqueeze(-1) * d_est_b, m64
            )
            all_self_cal = bool(torch.all(g_mis > 0.0))

    # Pass 2: Taylor-discrepancy-adaptive Gauss-Newton linearization + Resolvent Spectral-Fisher + Cauchy-IRLS
    if not all_self_cal:
        if spectral_pass2 and n_ch == 4 and grid.G_bus is not None and grid.B_bus is not None:
            cal_floor = 0.95 * max(float(residual_noise_floor), 1e-4)
            eye_g64 = torch.eye(n_g, device=device, dtype=torch.float64)
            eye_b64 = eye_g64.unsqueeze(0).expand(bsz, n_g, n_g)
            tau_p2_lo = 1.0 / (max(float(pass2_cal_sigma_0), 1e-3) ** 2)
            m_inv_dt = (grid.M / (grid.omega_0 * dt)).to(torch.float64)
            d_half64 = (grid.D / (2.0 * grid.omega_0)).to(torch.float64)
            pm64 = grid.P_m.to(torch.float64)

            curr_d64 = delta_1_64
            swing_gram_w = l_swing_gram.unsqueeze(0) / (sigma_u ** 2)
            w_cal_init: Optional[Tensor] = None
            prev_swing_gram_w: Optional[Tensor] = None
            for p_idx in range(2):
                prev_d64 = curr_d64
                d_coi = curr_d64 - deq64.view(1, 1, n_g)
                y_1, pe_1 = compute_terminal_pmu_observables(curr_d64.to(dtype), grid)
                res_obs_1 = (yc_use - y_1).reshape(bsz, t_len, n_ch * n_b).to(torch.float64)
                r1_sq = torch.sum(w_obs * (res_obs_1 ** 2), dim=(1, 2)) / torch.clamp(torch.sum(w_obs, dim=(1, 2)), min=1.0)
                sy2_sq = (sy2_base ** 2) + float(mismatch_infl_weight) * torch.clamp(
                    r1_sq - (float(residual_noise_floor) ** 2), min=0.0
                )
                w_cal = 1.0 / (1.0 + (r1_sq / (cal_floor ** 2)) ** 6)  # [B]
                if p_idx == 0:
                    w_cal_init = w_cal
                else:
                    assert w_cal_init is not None
                    gamma_hom = torch.clamp(1.0 - w_cal_init / max(float(homotopy_thresh), 1e-4), min=0.0, max=1.0) ** 2

                bar_d1_64 = to_coi_coordinates(torch.mean(curr_d64, dim=1), m64)  # [B, Ng]
                j_loc = _compute_terminal_pmu_jacobian_f64(bar_d1_64, grid)
                w_j = w_cal if p_idx == 0 else torch.clamp(w_cal + 0.65, max=1.0)
                j_eff = (1.0 - w_j.view(bsz, 1, 1)) * j_y_t.unsqueeze(0) + w_j.view(bsz, 1, 1) * j_loc

                obs_raw2 = torch.einsum("bgn,btn,bhn->btgh", j_eff, w_obs, j_eff)
                y_dev_2 = res_obs_1 + torch.einsum("bgn,btg->btn", j_eff, d_coi)
                rhs_2 = torch.einsum("bgn,btn,btn->btg", j_eff, w_obs, y_dev_2).reshape(bsz, t_len * n_g) / sy2_sq.unsqueeze(-1)

                # C^infinity Rational Matrix Resolvent: tau_min*I + (tau_cal - tau_min)*(I + f_ref^-2 F^2)^(-1)
                f_bar2 = torch.mean(obs_raw2 / sy2_sq.view(bsz, 1, 1, 1), dim=1)
                f_bar2 = 0.5 * (f_bar2 + f_bar2.transpose(-1, -2))
                f_scaled = f_bar2 / max(float(pass2_cal_fisher_ref), 1e-4)
                resolvent = _spd_solve_f64(eye_b64 + torch.matmul(f_scaled, f_scaled), eye_b64)
                reg_spec2 = tau_min * eye_b64 + (tau_p2_lo - tau_min) * resolvent
                reg_b2 = (1.0 - w_cal.view(bsz, 1, 1)) * torch.diag_embed(tau_fisher_prior) + w_cal.view(bsz, 1, 1) * reg_spec2
                reg2_4d = torch.zeros(bsz, t_len, n_g, t_len, n_g, device=device, dtype=torch.float64)
                reg2_4d[b_idx, t_idx_2d, :, t_idx_2d, :] = coi_pen.view(1, 1, n_g, n_g) + reg_b2.unsqueeze(1)
                if zs_harmonic_weight > 0.0:
                    l_harm = _kron_sync_laplacian_f64(bar_d1_64, grid)
                    hw = (torch.clamp(1.0 - w_cal, min=float(cal_harmonic_floor)) * float(zs_harmonic_weight)).view(bsz, 1, 1, 1, 1)
                    reg2_4d = reg2_4d + (hw / float(t_len)) * l_harm.view(bsz, 1, n_g, 1, n_g)
                base_reg_mat_2 = reg2_4d.reshape(bsz, t_len * n_g, t_len * n_g)

                if n_int > 0:
                    lin_u_1 = (l_swing[: n_int * n_g] @ d_coi.reshape(bsz, -1).T).T
                    true_u_1 = (
                        m_inv_dt * (d_coi[:, 2:] - 2.0 * d_coi[:, 1:-1] + d_coi[:, :-2])
                        + d_half64 * (d_coi[:, 2:] - d_coi[:, :-2])
                        + dt * (pe_1[:, 1:-1].to(torch.float64) - pm64)
                    ).reshape(bsz, n_int * n_g)
                    nl_corr = w_cal.unsqueeze(-1) * (true_u_1 - lin_u_1)
                    res_u_1 = lin_u_1 + nl_corr
                    w_jump = torch.clamp(1.0 / (1.0 + (res_u_1 / eff_jump_scale) ** 2), min=0.12)
                    w_rows = torch.cat(
                        [w_jump, torch.ones(bsz, 2 * n_g, device=device, dtype=torch.float64)], dim=-1
                    )
                else:
                    nl_corr = None
                    w_jump = None
                    w_rows = torch.ones(bsz, n_rows, device=device, dtype=torch.float64)

                l_swing_w = l_swing.unsqueeze(0) * torch.sqrt(w_rows).unsqueeze(-1)
                swing_gram_w = torch.einsum("brp,brq->bpq", l_swing_w, l_swing_w) / (sigma_u ** 2)
                prior_mat_2 = swing_gram_w + base_reg_mat_2
                if nl_corr is not None and w_jump is not None:
                    rhs_2 = rhs_2 - torch.einsum("rn,br->bn", l_swing[: n_int * n_g], w_jump * nl_corr) / (sigma_u ** 2)
                lambda_2 = prior_mat_2.clone()
                lambda_2_view = lambda_2.view(bsz, t_len, n_g, t_len, n_g)
                lambda_2_view[b_idx, t_idx_2d, :, t_idx_2d, :] = (
                    lambda_2_view[b_idx, t_idx_2d, :, t_idx_2d, :] + obs_raw2 / sy2_sq.view(bsz, 1, 1, 1)
                )
                d_delta_2 = _spd_solve_f64(lambda_2, rhs_2.unsqueeze(-1)).squeeze(-1).reshape(bsz, t_len, n_g)
                next_d64 = to_coi_coordinates(deq64.view(1, 1, n_g) + d_delta_2, m64)
                if p_idx == 0:
                    curr_d64 = next_d64
                    prev_swing_gram_w = swing_gram_w
                    if homotopy_thresh <= 0.0 or bool(torch.all(w_cal >= homotopy_thresh)):
                        break
                else:
                    assert prev_swing_gram_w is not None
                    curr_d64 = to_coi_coordinates(
                        prev_d64 + gamma_hom.view(bsz, 1, 1) * (next_d64 - prev_d64), m64
                    )
                    swing_gram_w = prev_swing_gram_w + gamma_hom.view(bsz, 1, 1) * (swing_gram_w - prev_swing_gram_w)

            # Pass 3: time-varying Gauss-Newton relinearization of the terminal PMU map at every step.
            # Pass 2 linearizes at the window mean, so windows with large intra-window angle drift incur
            # Taylor error that peaks at the window edges; per-step Jacobians remove this edge bias.
            assert w_cal_init is not None
            w_j3 = torch.ones_like(w_cal).view(bsz, 1, 1, 1)
            prior_mat_3 = swing_gram_w + base_reg_mat_2
            d_pass2_64 = curr_d64
            last_step = torch.full((bsz,), float("inf"), device=device, dtype=torch.float64)
            for _ in range(int(gn_refine_iters)):
                d_coi3 = curr_d64 - deq64.view(1, 1, n_g)
                y_3 = _compute_terminal_pmu_observables_f64(curr_d64.reshape(bsz * t_len, n_g), grid).reshape(bsz, t_len, n_b, n_ch)
                pe_3 = electrical_power(curr_d64, grid.E.to(torch.float64), grid.G.to(torch.float64), grid.B.to(torch.float64))
                res_3 = yc_use.to(torch.float64).reshape(bsz, t_len, n_ch * n_b) - y_3.reshape(bsz, t_len, n_ch * n_b)
                j_t = _compute_terminal_pmu_jacobian_f64(curr_d64.reshape(bsz * t_len, n_g), grid).reshape(
                    bsz, t_len, n_g, n_ch * n_b
                )
                j_t = (1.0 - w_j3) * j_y_t.view(1, 1, n_g, n_ch * n_b) + w_j3 * j_t
                obs_3 = torch.einsum("btgn,btn,bthn->btgh", j_t, w_obs, j_t) / sy2_sq.view(bsz, 1, 1, 1)
                y_dev_3 = res_3 + torch.einsum("btgn,btg->btn", j_t, d_coi3)
                rhs_3 = torch.einsum("btgn,btn,btn->btg", j_t, w_obs, y_dev_3).reshape(bsz, t_len * n_g) / sy2_sq.unsqueeze(-1)
                if n_int > 0 and w_jump is not None:
                    lin_u_3 = (l_swing[: n_int * n_g] @ d_coi3.reshape(bsz, -1).T).T
                    true_u_3 = (
                        m_inv_dt * (d_coi3[:, 2:] - 2.0 * d_coi3[:, 1:-1] + d_coi3[:, :-2])
                        + d_half64 * (d_coi3[:, 2:] - d_coi3[:, :-2])
                        + dt * (pe_3[:, 1:-1].to(torch.float64) - pm64)
                    ).reshape(bsz, n_int * n_g)
                    nl_corr_3 = (w_cal.unsqueeze(-1) if _GN_NL_WCAL else 1.0) * (true_u_3 - lin_u_3)
                    rhs_3 = rhs_3 - torch.einsum("rn,br->bn", l_swing[: n_int * n_g], w_jump * nl_corr_3) / (sigma_u ** 2)
                lambda_3 = prior_mat_3.clone()
                lambda_3_view = lambda_3.view(bsz, t_len, n_g, t_len, n_g)
                lambda_3_view[b_idx, t_idx_2d, :, t_idx_2d, :] = lambda_3_view[b_idx, t_idx_2d, :, t_idx_2d, :] + obs_3
                d_delta_3 = _spd_solve_f64(lambda_3, rhs_3.unsqueeze(-1)).squeeze(-1).reshape(bsz, t_len, n_g)
                # Damped, trust-region-clamped GN step keeps weakly observable large grids from oscillating
                step_3 = torch.clamp(_GN_DAMPING * (d_delta_3 - d_coi3), min=-_GN_STEP_CLAMP, max=_GN_STEP_CLAMP)
                prev_3 = curr_d64
                curr_d64 = to_coi_coordinates(deq64.view(1, 1, n_g) + d_coi3 + step_3, m64)
                last_step = torch.amax(torch.abs(curr_d64 - prev_3), dim=(1, 2))  # COI-invariant step size
            if int(gn_refine_iters) > 0:
                # Keep the refinement only for windows whose GN iteration has contracted; others fall back to pass 2
                conv_3 = (last_step < _GN_CONV_TOL).view(bsz, 1, 1)
                curr_d64 = torch.where(conv_3, curr_d64, d_pass2_64)

            delta_anchor = curr_d64.to(dtype)
        else:
            delta_1 = delta_1_64.to(dtype)
            d_delta_1_coi = delta_1_64 - deq64.view(1, 1, n_g)
            y_1, _ = compute_terminal_pmu_observables(delta_1, grid)
            res_obs_1 = (yc_use - y_1).reshape(bsz, t_len, n_ch * n_b).to(torch.float64)
            r1_sq = torch.sum(w_obs * (res_obs_1 ** 2), dim=(1, 2)) / torch.clamp(torch.sum(w_obs, dim=(1, 2)), min=1.0)
            sy2_sq = (sy2_base ** 2) + float(mismatch_infl_weight) * torch.clamp(
                r1_sq - (float(residual_noise_floor) ** 2), min=0.0
            )
            obs_raw2 = obs_raw
            y_dev_2 = res_obs_1 + torch.einsum("gn,btg->btn", j_y_t, d_delta_1_coi)
            rhs_2 = torch.einsum("gn,btn,btn->btg", j_y_t, w_obs, y_dev_2).reshape(bsz, t_len * n_g) / sy2_sq.unsqueeze(-1)
            base_reg_mat_2 = base_reg_mat_p1

            if n_int > 0:
                res_u_1 = (l_swing[: n_int * n_g] @ d_delta_1_coi.reshape(bsz, -1).T).T  # [B, n_int*Ng]
                w_jump = torch.clamp(1.0 / (1.0 + (res_u_1 / eff_jump_scale) ** 2), min=0.12)
                w_rows = torch.cat(
                    [w_jump, torch.ones(bsz, 2 * n_g, device=device, dtype=torch.float64)], dim=-1
                )  # [B, n_rows]
            else:
                w_rows = torch.ones(bsz, n_rows, device=device, dtype=torch.float64)

            l_swing_w = l_swing.unsqueeze(0) * torch.sqrt(w_rows).unsqueeze(-1)  # [B, n_rows, T*Ng]
            swing_gram_w = torch.einsum("brp,brq->bpq", l_swing_w, l_swing_w) / (sigma_u ** 2)
            prior_mat_2 = swing_gram_w + base_reg_mat_2
            lambda_2 = prior_mat_2.clone()
            lambda_2_view = lambda_2.view(bsz, t_len, n_g, t_len, n_g)
            lambda_2_view[b_idx, t_idx_2d, :, t_idx_2d, :] = (
                lambda_2_view[b_idx, t_idx_2d, :, t_idx_2d, :] + obs_raw2 / sy2_sq.view(bsz, 1, 1, 1)
            )

            d_delta_2 = _spd_solve_f64(lambda_2, rhs_2.unsqueeze(-1)).squeeze(-1).reshape(bsz, t_len, n_g)
            delta_anchor = to_coi_coordinates(deq64.view(1, 1, n_g) + d_delta_2, m64).to(dtype)

        # Extract COI-projected topology-aware marginal posterior std calibrated on cov_reg_mat + cov_obs_blocks
        if same_cov_w and not spectral_pass2:
            lambda_cov = lambda_2
        else:
            cov_obs_eff = cov_obs_blocks
            if cov_use_pass2_infl and spectral_pass2:
                infl_ratio = (sigma_y ** 2) / torch.clamp(sy2_sq, min=sigma_y ** 2).view(bsz, 1, 1, 1)
                cov_obs_eff = cov_obs_blocks * infl_ratio
            lambda_cov = (swing_gram_w + cov_reg_mat).clone()
            lambda_cov_view = lambda_cov.view(bsz, t_len, n_g, t_len, n_g)
            lambda_cov_view[b_idx, t_idx_2d, :, t_idx_2d, :] = (
                lambda_cov_view[b_idx, t_idx_2d, :, t_idx_2d, :] + cov_obs_eff
            )
        cov_2 = _spd_inv_f64(lambda_cov)
        cov_4d = cov_2.view(bsz, t_len, n_g, t_len, n_g)
        cov_blocks = cov_4d[:, t_idx, :, t_idx, :].permute(1, 0, 2, 3)  # [B, T, Ng, Ng]
        cov_coi = torch.einsum("ij,btjk,lk->btil", p_coi, cov_blocks, p_coi)
        diag_all = torch.diagonal(cov_coi, dim1=-2, dim2=-1) * (float(n_g) / max(1.0, float(n_g - 1)))  # [B, T, Ng]
        diag_0 = diag_all[:, 0, :]
        sigma_anchor_0 = torch.clamp(torch.sqrt(torch.clamp(diag_0, min=1e-8)), min=0.005, max=0.30).to(dtype)
        sig_t = torch.sqrt(torch.clamp(diag_all, min=1e-8)).to(dtype)
        sig_pair = 0.5 * (sig_t[:, :-1, :] + sig_t[:, 1:, :])  # [B, K, Ng]
        sigma_innov_mult = torch.clamp(sig_pair / 0.015, min=0.65, max=3.20).permute(0, 2, 1)  # [B, Ng, K]

        omega_mid = (delta_anchor[:, 1:, :] - delta_anchor[:, :-1, :]) / (grid.omega_0 * dt)
        omega_anchor = torch.zeros_like(delta_anchor)
        pe_0 = electrical_power(delta_anchor[:, 0, :], grid.E, grid.G, grid.B)
        pe_end = electrical_power(delta_anchor[:, -1, :], grid.E, grid.G, grid.B)
        acc_0 = (grid.P_m - pe_0 - grid.D * omega_mid[:, 0, :]) / grid.M
        acc_end = (grid.P_m - pe_end - grid.D * omega_mid[:, -1, :]) / grid.M
        omega_anchor[:, 0, :] = omega_mid[:, 0, :] - 0.5 * dt * acc_0
        omega_anchor[:, -1, :] = omega_mid[:, -1, :] + 0.5 * dt * acc_end
        if t_len > 2:
            omega_anchor[:, 1:-1, :] = 0.5 * (omega_mid[:, :-1, :] + omega_mid[:, 1:, :])

    if deq_self_b is not None and bool(torch.any(g_mis > 0.0)):
        da_list: List[Tensor] = []
        wa_list: List[Tensor] = []
        sa0_list: List[Tensor] = []
        sm_list: List[Tensor] = []
        for b_i in range(bsz):
            if float(g_mis[b_i].detach().item()) > 0.0:
                deq_b = deq_self_b[b_i].to(dtype)
                pm_b = electrical_power(deq_b, grid.E, grid.G, grid.B)
                grid_b = replace(grid, delta_eq=deq_b, P_m=pm_b)
                da_b, wa_b, _, sa0_b, sm_b = compute_irl_dae_laplace_anchor(
                    y_clean[b_i : b_i + 1],
                    obs_mask[b_i : b_i + 1],
                    gate[b_i : b_i + 1],
                    grid_b,
                    dt=dt,
                    sigma_y=sigma_y,
                    sigma_u=sigma_u,
                    sigma_0=sigma_0,
                    return_path_sigma=True,
                    sigma_high=sigma_high,
                    fisher_ref=fisher_ref,
                    jump_scale=jump_scale,
                    active_p_weight=active_p_weight,
                    reactive_q_weight=reactive_q_weight,
                    cov_p_weight=cov_p_weight,
                    pass2_sigma_y=pass2_sigma_y,
                    mismatch_infl_weight=mismatch_infl_weight,
                    residual_noise_floor=residual_noise_floor,
                    spectral_pass2=True,
                    pass2_cal_sigma_0=pass2_cal_sigma_0,
                    pass2_cal_fisher_ref=pass2_cal_fisher_ref,
                    zs_harmonic_weight=zs_harmonic_weight,
                    equipartition_prior=equipartition_prior,
                    homotopy_thresh=homotopy_thresh,
                    self_cal_shift_deadzone=0.0,
                    bdry_inertia_cap=bdry_inertia_cap,
                    cov_use_pass2_infl=cov_use_pass2_infl,
                    cal_harmonic_floor=cal_harmonic_floor,
                    gn_refine_iters=gn_refine_iters,
                )
                da_list.append(da_b)
                wa_list.append(wa_b)
                sa0_list.append(sa0_b)
                sm_list.append(sm_b)
            else:
                da_list.append(delta_anchor[b_i : b_i + 1])
                wa_list.append(omega_anchor[b_i : b_i + 1])
                sa0_list.append(sigma_anchor_0[b_i : b_i + 1])
                sm_list.append(sigma_innov_mult[b_i : b_i + 1])
        delta_anchor = torch.cat(da_list, dim=0)
        omega_anchor = torch.cat(wa_list, dim=0)
        sigma_anchor_0 = torch.cat(sa0_list, dim=0)
        sigma_innov_mult = torch.cat(sm_list, dim=0)

    d_half = to_coi_coordinates(delta_anchor[:, :-1, :] + 0.5 * grid.omega_0 * dt * omega_anchor[:, :-1, :], grid.M)
    p_e_half = electrical_power(d_half, grid.E, grid.G, grid.B)
    du_anchor = grid.M * (omega_anchor[:, 1:, :] - omega_anchor[:, :-1, :]) - dt * (
        grid.P_m - p_e_half - grid.D * omega_anchor[:, :-1, :]
    )
    if return_path_sigma:
        return delta_anchor, omega_anchor, du_anchor, sigma_anchor_0, sigma_innov_mult
    return delta_anchor, omega_anchor, du_anchor, sigma_anchor_0


def compute_dae_swing_anchor(
    y_clean: Tensor,
    obs_mask: Tensor,
    gate: Tensor,
    grid: PowerGridParameters,
    dt: float = 0.02,
    sigma_y: float = 0.014,
    sigma_u: float = 0.06,
    sigma_0: float = 0.54,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Backward-compatible wrapper returning (delta_anchor, omega_anchor, du_anchor)."""
    d_anc, w_anc, du_anc, _ = compute_irl_dae_laplace_anchor(
        y_clean, obs_mask, gate, grid, dt=dt, sigma_y=sigma_y, sigma_u=sigma_u, sigma_0=sigma_0
    )
    return d_anc, w_anc, du_anc


def electrical_power(delta: Tensor, E: Tensor, G: Tensor, B: Tensor) -> Tensor:
    """Compute electrical power P_e(delta) via Kron-reduced (G, B) for batch [..., Ng] -> [..., Ng]."""
    diff = delta.unsqueeze(-1) - delta.unsqueeze(-2)
    e_prod = E.unsqueeze(-1) * E.unsqueeze(-2)
    return torch.sum(e_prod * (G * torch.cos(diff) + B * torch.sin(diff)), dim=-1)


def compute_transient_energy(
    delta_coi: Tensor, omega: Tensor, grid: PowerGridParameters
) -> Tensor:
    """Compute COI-invariant multi-machine Lyapunov Transient Energy Function V_TEF(delta_coi, omega_coi)."""
    delta_eq = grid.delta_eq if grid.delta_eq is not None else torch.zeros_like(grid.M)
    omega_coi = to_coi_coordinates(omega, grid.M)
    ke = 0.5 * grid.omega_0 * torch.sum(grid.M * (omega_coi ** 2), dim=-1)

    diff = delta_coi.unsqueeze(-1) - delta_coi.unsqueeze(-2)
    diff_eq = delta_eq.unsqueeze(-1) - delta_eq.unsqueeze(-2)
    e_prod = grid.E.unsqueeze(-1) * grid.E.unsqueeze(-2)
    # Lossless-consistent injections P_i^B := sum_j E_i E_j B_ij sin(delta_eq,i - delta_eq,j): with transfer
    # conductances neglected, these balance the synchronizing terms exactly, so V(delta_eq) = 0 and
    # grad V(delta_eq) = 0 (stationary Lyapunov candidate) on every grid.
    p_sync_eq = torch.sum(e_prod * grid.B * torch.sin(diff_eq), dim=-1)
    pe_mech = -torch.sum(p_sync_eq * (delta_coi - delta_eq), dim=-1)
    triu = torch.triu(torch.ones_like(grid.B), diagonal=1)
    pe_mag = -torch.sum(
        triu * e_prod * grid.B * (torch.cos(diff) - torch.cos(diff_eq)), dim=(-1, -2)
    )
    return ke + pe_mech + pe_mag


def _ray_pebs_ridge(radii: Tensor, v_pot: Tensor) -> Tuple[Tensor, Tensor]:
    """Find first local potential ridge along a COI ray."""
    dv = v_pot[1:] - v_pot[:-1]
    peak_idx_mask = (dv[:-1] >= 0) & (dv[1:] < 0)
    if torch.any(peak_idx_mask):
        first_peak = int(torch.argmax(peak_idx_mask.to(torch.int64)).item()) + 1
        return v_pot[first_peak], radii[first_peak]
    peak_idx = int(torch.argmax(v_pot).item())
    return v_pot[peak_idx], radii[peak_idx]


def _compute_directional_pebs_raw_uncached(
    grid: PowerGridParameters, num_rays: int = 96, max_excursion: float = 2.8
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Vectorized unclamped directional PEBS ridges (v_pos, v_neg, r_pos, r_neg) along +-COI rays."""
    n_g = grid.num_generators
    device, dtype = grid.M.device, grid.M.dtype
    delta_eq = grid.delta_eq if grid.delta_eq is not None else torch.zeros(n_g, device=device, dtype=dtype)
    radii = torch.linspace(0.05, max_excursion, num_rays, device=device, dtype=dtype)

    dirs = to_coi_coordinates(torch.eye(n_g, device=device, dtype=dtype), grid.M)  # [Ng, Ng]
    dirs = dirs / torch.clamp(torch.abs(torch.diagonal(dirs)).unsqueeze(-1), min=1e-6)
    cand_p = delta_eq.view(1, 1, n_g) + radii.view(1, num_rays, 1) * dirs.unsqueeze(1)  # [Ng, R, Ng]
    cand_n = delta_eq.view(1, 1, n_g) - radii.view(1, num_rays, 1) * dirs.unsqueeze(1)  # [Ng, R, Ng]
    cand_both = torch.cat([cand_p, cand_n], dim=0)  # [2*Ng, R, Ng]
    v_both = compute_transient_energy(cand_both, torch.zeros_like(cand_both), grid)  # [2*Ng, R]
    dv = v_both[:, 1:] - v_both[:, :-1]
    peaks = (dv[:, :-1] >= 0) & (dv[:, 1:] < 0)
    has_peak = torch.any(peaks, dim=-1)
    first_peak = torch.argmax(peaks.to(torch.int64), dim=-1) + 1
    max_peak = torch.argmax(v_both, dim=-1)
    sel_idx = torch.where(has_peak, first_peak, max_peak)
    row_idx = torch.arange(2 * n_g, device=device)
    v_sel = v_both[row_idx, sel_idx]
    r_sel = radii[sel_idx]
    return v_sel[:n_g], v_sel[n_g:], r_sel[:n_g], r_sel[n_g:]


def _compute_directional_pebs_raw(
    grid: PowerGridParameters, num_rays: int = 96, max_excursion: float = 2.8
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Compute value-verified cached directional PEBS ridges (v_pos, v_neg, r_pos, r_neg)."""
    key_tensors: Tuple[Optional[Tensor], ...] = (
        grid.M,
        grid.P_m,
        grid.E,
        grid.B,
        grid.delta_eq,
    )
    if any(t is not None and t.requires_grad for t in key_tensors):
        return _compute_directional_pebs_raw_uncached(grid, num_rays=num_rays, max_excursion=max_excursion)

    meta = (
        grid.num_generators,
        int(num_rays),
        float(max_excursion),
        str(grid.M.device),
        str(grid.M.dtype),
    )
    for meta_ref, refs, out_ref in _DIR_PEBS_CACHE:
        if meta_ref != meta:
            continue
        match = True
        for t_ref, t_in in zip(refs, key_tensors):
            if (t_ref is None) != (t_in is None):
                match = False
                break
            if t_ref is not None and t_in is not None:
                if (
                    t_ref.shape != t_in.shape
                    or t_ref.dtype != t_in.dtype
                    or t_ref.device != t_in.device
                    or not torch.equal(t_ref, t_in)
                ):
                    match = False
                    break
        if match:
            return tuple(x.clone() for x in out_ref)  # type: ignore[return-value]

    out = _compute_directional_pebs_raw_uncached(grid, num_rays=num_rays, max_excursion=max_excursion)
    refs_cloned = tuple(t.detach().clone() if t is not None else None for t in key_tensors)
    out_cloned = tuple(x.detach().clone() for x in out)
    _DIR_PEBS_CACHE.insert(0, (meta, refs_cloned, out_cloned))
    if len(_DIR_PEBS_CACHE) > 16:
        _DIR_PEBS_CACHE.pop()
    return tuple(x.clone() for x in out)  # type: ignore[return-value]


def compute_directional_pebs_barriers(
    grid: PowerGridParameters, num_rays: int = 96, max_excursion: float = 2.8
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Estimate directional washboard PEBS barriers (V_pos, V_neg, r_pos, r_neg) along +-COI rays."""
    v_pos, v_neg, r_pos, r_neg = _compute_directional_pebs_raw(grid, num_rays=num_rays, max_excursion=max_excursion)
    return (
        torch.clamp(v_pos, min=0.05),
        torch.clamp(v_neg, min=0.05),
        torch.clamp(r_pos, min=0.6, max=math.pi),
        torch.clamp(r_neg, min=0.6, max=math.pi),
    )


def compute_pebs_energy_barriers(
    grid: PowerGridParameters, num_rays: int = 96, max_excursion: float = 2.8
) -> Tuple[Tensor, Tensor]:
    """Estimate directional PEBS ridge potential barriers V_PEBS[i] > 0 & critical excursion per generator."""
    v_pos, v_neg, r_pos, r_neg = _compute_directional_pebs_raw(grid, num_rays=num_rays, max_excursion=max_excursion)
    pos_ok = v_pos > 0.05
    neg_ok = v_neg > 0.05
    pick_pos = pos_ok & (~neg_ok | (v_pos <= v_neg))
    pick_neg = neg_ok & (~pos_ok | (v_neg < v_pos))
    barriers = torch.where(pick_pos, v_pos, torch.where(pick_neg, v_neg, torch.full_like(v_pos, 0.25)))
    crit_angles = torch.where(pick_pos, r_pos, torch.where(pick_neg, r_neg, torch.full_like(r_pos, 1.5)))
    return torch.clamp(barriers, min=0.05), torch.clamp(crit_angles, min=0.6, max=math.pi)


def _parity_clean_pmu_windows(
    y_pmu: Tensor,
    obs_mask: Tensor,
    grid: PowerGridParameters,
    cauchy_scale: float = 0.08,
    temporal_tau: float = 1.5,
    boundary_weight: float = 0.25,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Filter sparse PMU windows via boomerang + full-star KCL parity gate (returns y_cleaned, gate, kernel)."""
    bsz, t_len, n_b, n_c = y_pmu.shape
    device, dtype = y_pmu.device, y_pmu.dtype
    mask = obs_mask

    idx = torch.arange(t_len, device=device, dtype=dtype)
    kernel = torch.exp(-torch.abs(idx.unsqueeze(0) - idx.unsqueeze(1)) / temporal_tau)

    lt_mask = (idx.unsqueeze(0) > idx.unsqueeze(1)).to(dtype)
    gt_mask = (idx.unsqueeze(0) < idx.unsqueeze(1)).to(dtype)
    w_left = kernel * lt_mask
    w_right = kernel * gt_mask

    m_flat = mask.permute(0, 2, 3, 1)
    y_flat = (y_pmu * mask).permute(0, 2, 3, 1)

    y_left = (torch.matmul(y_flat, w_left.T) / torch.matmul(m_flat, w_left.T).clamp(min=1e-6)).permute(0, 3, 1, 2)
    has_left = (torch.matmul(m_flat, lt_mask.T) > 0.5).to(dtype).permute(0, 3, 1, 2)

    y_right = (torch.matmul(y_flat, w_right.T) / torch.matmul(m_flat, w_right.T).clamp(min=1e-6)).permute(0, 3, 1, 2)
    has_right = (torch.matmul(m_flat, gt_mask.T) > 0.5).to(dtype).permute(0, 3, 1, 2)

    both_sides = has_left * has_right
    has_any_lr = has_left + has_right > 0.5
    ref_mid = (y_left * has_left + y_right * has_right) / torch.clamp(has_left + has_right, min=1.0)
    ref_mid = torch.where(has_any_lr, ref_mid, y_pmu)

    boomerang = torch.clamp((y_pmu - y_left) * (y_pmu - y_right), min=0.0) * both_sides

    spatial_penalty = torch.zeros_like(y_pmu)
    if grid.G_bus is not None and grid.B_bus is not None and n_c >= 4:
        mask_bus = torch.amin(mask, dim=-1)
        adj = ((grid.G_bus.abs() + grid.B_bus.abs()) > 1e-6).to(dtype)
        bus_avail = torch.amin((mask > 0.5) | has_any_lr, dim=-1).to(dtype)
        deg = adj.sum(dim=-1).clamp(min=1.0)
        full_star = (torch.matmul(bus_avail, adj.T) >= deg - 0.5).to(dtype)

        mask_v = mask[..., :2] if mask.shape[-1] >= 2 else mask
        v_est = torch.where(mask_v > 0.5, y_pmu[..., :2], ref_mid[..., :2])
        v_re, v_im = v_est[..., 0], v_est[..., 1]
        i_re = torch.matmul(v_re, grid.G_bus.T) - torch.matmul(v_im, grid.B_bus.T)
        i_im = torch.matmul(v_re, grid.B_bus.T) + torch.matmul(v_im, grid.G_bus.T)
        p_kcl = v_re * i_re + v_im * i_im
        q_kcl = v_im * i_re - v_re * i_im
        act = full_star * mask_bus
        spatial_penalty[..., 2] = 0.25 * ((y_pmu[..., 2] - p_kcl) ** 2) * act
        spatial_penalty[..., 3] = 0.25 * ((y_pmu[..., 3] - q_kcl) ** 2) * act

    one_side = torch.clamp(has_left + has_right - 2.0 * both_sides, min=0.0)
    boundary_diff = one_side * ((y_pmu - ref_mid) ** 2) * boundary_weight

    score = (boomerang + spatial_penalty + boundary_diff) / (cauchy_scale ** 2)
    gate = 1.0 / (1.0 + score)
    if _PARITY_SHRINK:
        y_cleaned = torch.where(mask > 0.5, ref_mid + gate * (y_pmu - ref_mid), torch.zeros_like(y_pmu))
    else:
        # Shrink only two-sided boomerang outliers; one-sided references lag fast valid motion.
        y_shr = torch.where(both_sides > 0.5, ref_mid + gate * (y_pmu - ref_mid), y_pmu)
        y_cleaned = torch.where(mask > 0.5, y_shr, torch.zeros_like(y_pmu))
    return y_cleaned, gate, kernel


def calibrate_kirchhoff_grid_label_free(
    y_pmu: Tensor,
    obs_mask: Tensor,
    grid: PowerGridParameters,
    reg_lambda: float = 0.02,
    num_iters: int = 8,
    cauchy_scale: float = 0.08,
    laplacian_weight: float = 0.02,
    reactive_q_weight: float = 0.05,
    dynamic_refine: bool = True,
    dynamic_blend: float = 0.75,
    dt: float = 0.02,
    deinject_ibr: bool = False,
    active_p_weight: float = 1.0,
    stage2_active_p_weight: float = 0.50,
) -> PowerGridParameters:
    """Calibrate equilibrium angles & P_m via 2-stage Fast-Decoupled Total-Dirichlet + Dynamic-Trajectory Refinement (zero hidden labels)."""
    if grid.Z_aug_re is None:
        return grid
    device, dtype = y_pmu.device, y_pmu.dtype
    n_g = grid.num_generators
    bsz, t_len, n_b, n_ch = y_pmu.shape

    with torch.no_grad():
        if (
            deinject_ibr
            and n_ch == 4
            and grid.gen_buses is not None
            and grid.Z_aug_re is not None
            and grid.Z_aug_im is not None
        ):
            yc_s1, gt_s1, _ = _parity_clean_pmu_windows(
                y_pmu, obs_mask, grid, cauchy_scale=cauchy_scale
            )
            non_gen = torch.ones(n_b, dtype=torch.bool, device=device)
            non_gen[grid.gen_buses] = False
            if bool(non_gen.any()):
                g_w = (torch.amin(gt_s1, dim=-1) if gt_s1.ndim == 4 else gt_s1).to(torch.float64)
                w_ib = (
                    torch.amin(obs_mask, dim=-1).to(torch.float64) * (g_w ** 2)
                ) * non_gen.view(1, 1, n_b).to(torch.float64)
                vr64, vi64 = yc_s1[..., 0].to(torch.float64), yc_s1[..., 1].to(torch.float64)
                pb64, qb64 = yc_s1[..., 2].to(torch.float64), yc_s1[..., 3].to(torch.float64)
                vm2 = torch.clamp(vr64 ** 2 + vi64 ** 2, min=0.25)
                ihr = w_ib * (pb64 * vr64 + qb64 * vi64) / vm2
                ihi = w_ib * (pb64 * vi64 - qb64 * vr64) / vm2
                z_re64, z_im64 = grid.Z_aug_re.to(torch.float64), grid.Z_aug_im.to(torch.float64)
                vr_c = (vr64 - (torch.matmul(ihr, z_re64.T) - torch.matmul(ihi, z_im64.T))).to(dtype)
                vi_c = (vi64 - (torch.matmul(ihr, z_im64.T) + torch.matmul(ihi, z_re64.T))).to(dtype)
                ng_mask = non_gen.view(1, 1, n_b)
                pb_c = torch.where(ng_mask, torch.zeros_like(yc_s1[..., 2]), yc_s1[..., 2])
                qb_c = torch.where(ng_mask, torch.zeros_like(yc_s1[..., 3]), yc_s1[..., 3])
                y_pmu = torch.stack([vr_c, vi_c, pb_c, qb_c], dim=-1) * obs_mask

        # Label-free Cauchy weights isolating two-sided bad data & packet drops
        w = obs_mask.clone()
        if t_len >= 3:
            y_mid = 0.5 * (y_pmu[:, :-2] + y_pmu[:, 2:])
            m_both = obs_mask[:, :-2] * obs_mask[:, 1:-1] * obs_mask[:, 2:]
            res_2 = torch.sqrt(torch.mean((y_pmu[:, 1:-1] - y_mid) ** 2, dim=-1, keepdim=True) + 1e-8)
            w[:, 1:-1] = obs_mask[:, 1:-1] * torch.where(
                m_both > 0.5, 1.0 / (1.0 + (res_2 / cauchy_scale) ** 2), torch.ones_like(res_2)
            )
        w_sum = torch.sum(w, dim=(0, 1))
        y_bar = torch.sum(y_pmu * w, dim=(0, 1)) / torch.clamp(w_sum, min=1e-6)  # [Nb, 4]
        m_bar = torch.clamp(w_sum / max(1.0, float(bsz * t_len)), min=0.0, max=1.0)
        if not torch.any(m_bar > 0.0):
            return grid

        m_unit = (grid.M / torch.linalg.vector_norm(grid.M)).unsqueeze(-1)
        proj = torch.eye(n_g, device=device, dtype=dtype) - m_unit @ m_unit.T
        _, eigvecs = torch.linalg.eigh(proj)
        q_coi = eigvecs[:, 1:].to(torch.float64)  # [Ng, Ng-1]

        d_est = (
            grid.delta_eq.clone()
            if grid.delta_eq is not None
            else torch.zeros(n_g, device=device, dtype=dtype)
        )
        d_est = to_coi_coordinates(d_est, grid.M)
        eps = 1e-3
        eye_g = torch.eye(n_g, device=device, dtype=dtype)
        if n_ch == 4:
            ch_w = torch.tensor(
                [1.0, 1.0, active_p_weight, reactive_q_weight], device=device, dtype=dtype
            ).view(1, 4)
            sqrt_m = torch.sqrt(m_bar * ch_w).reshape(-1, 1).to(torch.float64)
        else:
            sqrt_m = torch.sqrt(m_bar).expand(n_b, n_ch).reshape(-1, 1).to(torch.float64)
        eye_q = torch.eye(max(1, n_g - 1), device=device, dtype=torch.float64)

        for _ in range(num_iters):
            y_eq, _ = compute_terminal_pmu_observables(d_est.unsqueeze(0), grid)
            d_pert = torch.cat([d_est.unsqueeze(0) + eps * eye_g, d_est.unsqueeze(0) - eps * eye_g], dim=0)
            if n_ch == 4 and grid.G_bus is not None and grid.B_bus is not None:
                j_y = _compute_terminal_pmu_jacobian_f64(d_est.to(torch.float64), grid).T
                p_pert = electrical_power(d_pert, grid.E, grid.G, grid.B)
            else:
                y_pert, p_pert = compute_terminal_pmu_observables(d_pert, grid)
                j_y = ((y_pert[:n_g] - y_pert[n_g:]) / (2.0 * eps)).reshape(n_g, n_b * n_ch).T.to(torch.float64)
            k_e = ((p_pert[:n_g] - p_pert[n_g:]) / (2.0 * eps)).T.to(torch.float64)
            ev, evec = torch.linalg.eigh(0.5 * (k_e + k_e.T))
            k_psd = evec @ torch.diag(torch.clamp(ev, min=0.0)) @ evec.T
            l_q = q_coi.T @ k_psd @ q_coi

            j_q = sqrt_m * (j_y @ q_coi)
            res = (y_bar - y_eq.squeeze(0)).reshape(-1, 1).to(torch.float64)
            r_w = sqrt_m * res
            # Exact Total-Dirichlet Gauss-Newton restoring gradient on H_COI
            q_curr = q_coi.T @ d_est.to(torch.float64)
            rhs = (j_q.T @ r_w).squeeze(-1) - laplacian_weight * (l_q @ q_curr)
            hess = j_q.T @ j_q + laplacian_weight * l_q + reg_lambda * eye_q
            hess = 0.5 * (hess + hess.T)
            step = torch.linalg.solve(hess, rhs)
            step = torch.clamp(step, min=-0.20, max=0.20)
            d_est = to_coi_coordinates(d_est + (q_coi @ step).to(dtype), grid.M)

        p_m_cal = electrical_power(d_est, grid.E, grid.G, grid.B)
        out_grid = PowerGridParameters(
            M=grid.M,
            D=grid.D,
            P_m=p_m_cal,
            E=grid.E,
            G=grid.G,
            B=grid.B,
            omega_0=grid.omega_0,
            delta_eq=d_est,
            x_d_prime=grid.x_d_prime,
            gen_buses=grid.gen_buses,
            ibr_buses=grid.ibr_buses,
            G_bus=grid.G_bus,
            B_bus=grid.B_bus,
            G_line=grid.G_line,
            B_line=grid.B_line,
            y_shunt_re=grid.y_shunt_re,
            y_shunt_im=grid.y_shunt_im,
            Z_aug_re=grid.Z_aug_re,
            Z_aug_im=grid.Z_aug_im,
        )
        if dynamic_refine and t_len >= 3 and dynamic_blend > 0.0:
            y_clean_cal, gate_cal, _ = _parity_clean_pmu_windows(
                y_pmu, obs_mask, out_grid, cauchy_scale=cauchy_scale
            )
            d_anc_cal, _, _, _ = compute_irl_dae_laplace_anchor(
                y_clean_cal,
                obs_mask,
                gate_cal,
                out_grid,
                dt=dt,
                active_p_weight=stage2_active_p_weight,
                reactive_q_weight=0.0,
                spectral_pass2=False,
            )
            d_dyn = to_coi_coordinates(
                (1.0 - dynamic_blend) * d_est + dynamic_blend * torch.mean(d_anc_cal, dim=(0, 1)),
                grid.M,
            )
            out_grid.delta_eq = d_dyn
            out_grid.P_m = electrical_power(d_dyn, grid.E, grid.G, grid.B)
        barriers, crit = compute_pebs_energy_barriers(out_grid)
        out_grid.pebs_barriers = barriers
        out_grid.pebs_crit_angles = crit
        return out_grid


def _solve_coi_equilibrium(
    delta_init: Optional[Tensor],
    p_m: Tensor,
    E: Tensor,
    G: Tensor,
    B: Tensor,
    M: Tensor,
    iters: int = 30,
    tol: float = 1e-12,
) -> Tensor:
    """Newton solve of the COI-frame stable equilibrium P_m - P_e(delta) - (M / M_T) 1^T (P_m - P_e) = 0.

    The common COI acceleration is removed, so the solution exists for lossy reduced networks with fixed P_m.
    """
    dtype = M.dtype
    m64, e64, g64, b64, pm64 = (t.to(torch.float64) for t in (M, E, G, B, p_m))
    n_g = m64.shape[0]
    d = (delta_init if delta_init is not None else torch.zeros_like(M)).to(torch.float64)
    d = to_coi_coordinates(d.unsqueeze(0), m64).squeeze(0)
    q = coi_null_basis_f64(m64)
    w = m64 / torch.sum(m64)

    def _resid(dd: Tensor) -> Tensor:
        f = pm64 - electrical_power(dd, e64, g64, b64)
        return q.T @ (f - w * torch.sum(f))

    for _ in range(iters):
        r = _resid(d)
        if float(torch.max(torch.abs(r))) < tol:
            break
        jac = torch.autograd.functional.jacobian(lambda s: _resid(d + q @ s), torch.zeros(n_g - 1, dtype=torch.float64))
        try:
            step = torch.linalg.solve(jac, -r)
        except RuntimeError:
            step = torch.linalg.pinv(jac) @ (-r)
            step = torch.clamp(step, min=-0.5, max=0.5)
        if not bool(torch.isfinite(step).all().item()):
            break
        d = to_coi_coordinates((d + q @ step).unsqueeze(0), m64).squeeze(0)
    return d.to(dtype)


def coi_null_basis_f64(M: Tensor) -> Tensor:
    """Orthonormal basis [Ng, Ng-1] of {x : M^T x = 0} in float64."""
    m64 = M.to(torch.float64)
    m_unit = (m64 / torch.linalg.vector_norm(m64)).unsqueeze(-1)
    proj = torch.eye(m64.shape[0], dtype=torch.float64) - m_unit @ m_unit.T
    _, vecs = torch.linalg.eigh(proj)
    return vecs[:, 1:]


def drop_transmission_line(
    grid: PowerGridParameters, bus_u: int, bus_v: int, fraction: float = 1.0
) -> PowerGridParameters:
    """Apply an exact Kirchhoff-conserving N-1 line outage (or partial trip) on Y_line & recompute DAE/Kron."""
    if grid.G_line is None or grid.B_line is None or grid.y_shunt_re is None or grid.y_shunt_im is None:
        raise ValueError("drop_transmission_line requires full DAE grid matrices.")
    g_line = grid.G_line.clone()
    b_line = grid.B_line.clone()
    # Line admittance y_uv = -Y_line[u, v]
    g_uv = -g_line[bus_u, bus_v] * fraction
    b_uv = -b_line[bus_u, bus_v] * fraction

    g_line[bus_u, bus_v] = g_line[bus_u, bus_v] + g_uv
    g_line[bus_v, bus_u] = g_line[bus_v, bus_u] + g_uv
    g_line[bus_u, bus_u] = g_line[bus_u, bus_u] - g_uv
    g_line[bus_v, bus_v] = g_line[bus_v, bus_v] - g_uv

    b_line[bus_u, bus_v] = b_line[bus_u, bus_v] + b_uv
    b_line[bus_v, bus_u] = b_line[bus_v, bus_u] + b_uv
    b_line[bus_u, bus_u] = b_line[bus_u, bus_u] - b_uv
    b_line[bus_v, bus_v] = b_line[bus_v, bus_v] - b_uv

    g_l, b_l, g_bus, b_bus, z_re, z_im, g_red, b_red = _finalize_network_matrices(
        g_line, b_line, grid.y_shunt_re, grid.y_shunt_im, grid.gen_buses, grid.x_d_prime
    )
    delta_post = _solve_coi_equilibrium(grid.delta_eq, grid.P_m, grid.E, g_red, b_red, grid.M)
    out_grid = PowerGridParameters(
        M=grid.M,
        D=grid.D,
        P_m=grid.P_m,
        E=grid.E,
        G=g_red,
        B=b_red,
        omega_0=grid.omega_0,
        delta_eq=delta_post,
        x_d_prime=grid.x_d_prime,
        gen_buses=grid.gen_buses,
        ibr_buses=grid.ibr_buses,
        G_bus=g_bus,
        B_bus=b_bus,
        G_line=g_l,
        B_line=b_l,
        y_shunt_re=grid.y_shunt_re,
        y_shunt_im=grid.y_shunt_im,
        Z_aug_re=z_re,
        Z_aug_im=z_im,
    )
    barriers, crit = compute_pebs_energy_barriers(out_grid)
    out_grid.pebs_barriers = barriers
    out_grid.pebs_crit_angles = crit
    return out_grid


def _build_grid_from_spec(
    M: Tensor,
    D: Tensor,
    E: Tensor,
    x_d_prime: Tensor,
    n_b: int,
    gen_buses: Tensor,
    ibr_buses: Tensor,
    edges: Sequence[Tuple[int, int, float, float]],
    y_shunt_re: Tensor,
    y_shunt_im: Tensor,
    delta_raw: Tensor,
    omega_0: float = OMEGA_0_60HZ,
) -> PowerGridParameters:
    device, dtype = M.device, M.dtype
    g_l, b_l, g_bus, b_bus, z_re, z_im, g_red, b_red = _build_admittance_and_kron(
        n_b, edges, gen_buses, x_d_prime, y_shunt_re, y_shunt_im, device, dtype
    )
    delta_eq = to_coi_coordinates(delta_raw.unsqueeze(0), M).squeeze(0)
    tmp_grid = PowerGridParameters(
        M=M,
        D=D,
        P_m=torch.zeros_like(M),
        E=E,
        G=g_red,
        B=b_red,
        omega_0=omega_0,
        delta_eq=delta_eq,
        x_d_prime=x_d_prime,
        gen_buses=gen_buses,
        ibr_buses=ibr_buses,
        G_bus=g_bus,
        B_bus=b_bus,
        G_line=g_l,
        B_line=b_l,
        y_shunt_re=y_shunt_re,
        y_shunt_im=y_shunt_im,
        Z_aug_re=z_re,
        Z_aug_im=z_im,
    )
    _, p_eq = compute_terminal_pmu_observables(delta_eq.unsqueeze(0), tmp_grid)
    tmp_grid.P_m = p_eq.squeeze(0)
    barriers, crit = compute_pebs_energy_barriers(tmp_grid)
    tmp_grid.pebs_barriers = barriers
    tmp_grid.pebs_crit_angles = crit
    return tmp_grid


def build_kundur_4machine_grid(
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    omega_0: float = OMEGA_0_60HZ,
) -> PowerGridParameters:
    """Build Kundur Two-Area 4-Machine 11-Bus physical DAE transmission grid with IBR buses."""
    M = torch.tensor([13.0, 13.0, 12.35, 12.35], device=device, dtype=dtype)
    D = torch.tensor([2.5, 2.5, 2.5, 2.5], device=device, dtype=dtype)
    E = torch.tensor([1.05, 1.05, 1.03, 1.03], device=device, dtype=dtype)
    x_d_prime = torch.tensor([0.25, 0.25, 0.28, 0.28], device=device, dtype=dtype)
    gen_buses = torch.tensor([0, 1, 2, 3], device=device, dtype=torch.long)
    # Buses 0-3: Gen terminal buses; 4-5: Area1; 6-7-8: Double tie corridor; 9-10: Area2 (IBRs on 6, 8)
    ibr_buses = torch.tensor([6, 8], device=device, dtype=torch.long)
    n_b = 11
    edges = [
        (0, 4, 0.4, -6.5), (1, 5, 0.4, -6.5), (4, 5, 0.5, -8.0), (5, 6, 0.4, -6.0),
        (6, 7, 0.25, -2.4), (6, 7, 0.25, -2.4),  # Parallel corridor 1
        (7, 8, 0.25, -2.4), (7, 8, 0.25, -2.4),  # Parallel corridor 2
        (8, 9, 0.4, -6.0), (9, 10, 0.5, -8.0), (9, 2, 0.4, -6.5), (10, 3, 0.4, -6.5),
    ]
    y_shunt_re = torch.full((n_b,), 0.08, device=device, dtype=dtype)
    y_shunt_re[6] = 0.28
    y_shunt_re[8] = 0.28
    y_shunt_im = torch.full((n_b,), -0.05, device=device, dtype=dtype)
    delta_raw = torch.tensor([0.18, 0.12, -0.15, -0.15], device=device, dtype=dtype)
    return _build_grid_from_spec(
        M, D, E, x_d_prime, n_b, gen_buses, ibr_buses, edges, y_shunt_re, y_shunt_im, delta_raw, omega_0=omega_0
    )


def build_ieee39_10machine_grid(
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    omega_0: float = OMEGA_0_60HZ,
) -> PowerGridParameters:
    """Build IEEE 39-Bus 10-Machine New England physical DAE transmission grid with IBR buses."""
    M = torch.tensor([42.0, 30.3, 35.8, 28.6, 26.0, 34.8, 26.4, 24.3, 34.5, 100.0], device=device, dtype=dtype)
    D = torch.tensor([5.0, 4.0, 4.5, 4.0, 3.8, 4.5, 4.0, 3.8, 4.5, 10.0], device=device, dtype=dtype)
    E = torch.tensor([1.04, 1.05, 1.03, 1.04, 1.06, 1.05, 1.04, 1.03, 1.05, 1.02], device=device, dtype=dtype)
    x_d_prime = torch.tensor([0.22, 0.26, 0.24, 0.25, 0.27, 0.24, 0.26, 0.28, 0.23, 0.14], device=device, dtype=dtype)
    n_b = 39
    # Generators on buses 29..38 (classic IEEE 39 numbering shifted 0-based)
    gen_buses = torch.tensor([29, 30, 31, 32, 33, 34, 35, 36, 37, 38], device=device, dtype=torch.long)
    ibr_buses = torch.tensor([3, 7, 15, 20, 25], device=device, dtype=torch.long)

    # Connected 39-bus topology (ring + chords + generator step-up transformers)
    line_pairs = [
        (0, 1), (0, 38), (1, 2), (1, 24), (2, 3), (2, 17), (3, 4), (3, 13), (4, 5), (4, 7),
        (5, 6), (5, 10), (6, 7), (7, 8), (8, 38), (9, 10), (9, 12), (10, 11), (11, 12), (12, 13),
        (13, 14), (14, 15), (15, 16), (15, 18), (15, 20), (15, 23), (16, 17), (16, 26), (18, 19),
        (20, 21), (21, 22), (22, 23), (24, 25), (25, 26), (25, 27), (25, 28), (27, 28),
        (29, 1), (30, 5), (31, 9), (32, 18), (33, 19), (34, 21), (35, 22), (36, 24), (37, 28),
    ]
    edges = []
    for idx, (u, v) in enumerate(line_pairs):
        b_mag = 6.5 if u >= 29 or v >= 29 else (4.2 + 0.3 * (idx % 5))
        edges.append((u, v, 0.08 * b_mag, -b_mag))

    y_shunt_re = torch.full((n_b,), 0.06, device=device, dtype=dtype)
    y_shunt_re[ibr_buses] = 0.16
    y_shunt_im = torch.full((n_b,), -0.03, device=device, dtype=dtype)
    delta_raw = torch.tensor([0.22, 0.18, 0.14, -0.08, -0.14, -0.10, -0.12, 0.06, 0.02, -0.18], device=device, dtype=dtype)
    return _build_grid_from_spec(
        M, D, E, x_d_prime, n_b, gen_buses, ibr_buses, edges, y_shunt_re, y_shunt_im, delta_raw, omega_0=omega_0
    )


def build_ieee68_16machine_grid(
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    omega_0: float = OMEGA_0_60HZ,
) -> PowerGridParameters:
    """Build IEEE 68-Bus 16-Machine NETS-NYPS physical DAE transmission grid with IBR buses."""
    M = torch.tensor(
        [42.0, 30.2, 35.8, 28.6, 26.0, 34.8, 26.4, 24.3, 34.5, 31.0, 28.2, 92.3, 120.0, 95.0, 110.0, 130.0],
        device=device,
        dtype=dtype,
    )
    D = torch.clamp(0.14 * M, min=3.5)
    E = torch.ones(16, device=device, dtype=dtype) * 1.04
    x_d_prime = torch.full((16,), 0.24, device=device, dtype=dtype)
    x_d_prime[12:] = 0.16

    n_b = 68
    gen_buses = torch.arange(52, 68, device=device, dtype=torch.long)
    ibr_buses = torch.tensor([8, 17, 26, 35, 44, 50], device=device, dtype=torch.long)

    edges = []
    for b in range(51):
        edges.append((b, b + 1, 0.35, -4.5 - 0.2 * (b % 4)))
    chords = [
        (0, 12), (4, 18), (9, 25), (14, 30), (19, 36), (22, 40), (27, 45), (32, 51), (10, 48), (3, 33),
    ]
    for u, v in chords:
        edges.append((u, v, 0.22, -2.8))
    for g_idx in range(16):
        t_bus = (g_idx * 3 + 1) % 52
        edges.append((52 + g_idx, t_bus, 0.45, -6.5))

    y_shunt_re = torch.full((n_b,), 0.05, device=device, dtype=dtype)
    y_shunt_re[ibr_buses] = 0.15
    y_shunt_im = torch.full((n_b,), -0.02, device=device, dtype=dtype)
    delta_raw = torch.linspace(0.20, -0.20, 16, device=device, dtype=dtype)
    return _build_grid_from_spec(
        M, D, E, x_d_prime, n_b, gen_buses, ibr_buses, edges, y_shunt_re, y_shunt_im, delta_raw, omega_0=omega_0
    )


def _build_grid_from_andes_case(
    case_path: str,
    num_ibr_buses: int = 8,
    include_genrou: bool = False,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    omega_0: float = OMEGA_0_60HZ,
) -> PowerGridParameters:
    """Build full Kirchhoff DAE + Kron-reduced grid directly from an ANDES solved power-flow/TDS case."""
    import andes
    import kvxopt
    import numpy as np

    andes.config_logger(stream_level=40)
    ss = andes.load(andes.get_case(case_path), setup=True, no_output=True)
    if not ss.PFlow.run():
        raise RuntimeError(f"ANDES power flow failed to converge for {case_path}.")
    ss.TDS.init()

    n_b = int(ss.Bus.n)
    bus_map = {int(b): i for i, b in enumerate(ss.Bus.idx.v)}
    if hasattr(ss.Line, "build_ybus"):
        y_lines_only = np.array(kvxopt.matrix(ss.Line.build_ybus()), dtype=np.complex128)
    else:
        # ANDES 1.9.x compatibility (Python 3.10): assemble line Y_bus directly from Line branch model.
        ln = ss.Line
        ysh = ln.u.v * (ln.g.v + 1j * ln.b.v) / 2.0
        y1 = ln.u.v * (ln.g1.v + 1j * ln.b1.v)
        y2 = ln.u.v * (ln.g2.v + 1j * ln.b2.v)
        y12 = ln.u.v / (ln.r.v + 1j * ln.x.v)
        m = ln.tap.v * np.exp(1j * ln.phi.v)
        m2 = ln.tap.v ** 2
        mconj = np.conj(m)
        y_lines_only = np.zeros((n_b, n_b), dtype=np.complex128)
        np.add.at(y_lines_only, (ln.a1.a, ln.a1.a), (y12 + y1 + ysh) / m2)
        np.add.at(y_lines_only, (ln.a1.a, ln.a2.a), -y12 / mconj)
        np.add.at(y_lines_only, (ln.a2.a, ln.a1.a), -y12 / m)
        np.add.at(y_lines_only, (ln.a2.a, ln.a2.a), y12 + y2 + ysh)

    shunt_y = np.zeros(n_b, dtype=np.complex128)
    if ss.Shunt.n > 0:
        for b, u, g, b_s in zip(ss.Shunt.bus.v, ss.Shunt.u.v, ss.Shunt.g.v, ss.Shunt.b.v):
            if float(u) > 0.0:
                shunt_y[bus_map[int(b)]] += float(g) + 1j * float(b_s)

    v_bus = ss.Bus.v.v * np.exp(1j * ss.Bus.a.v)
    pq_load_p = np.zeros(n_b, dtype=np.float64)
    if ss.PQ.n > 0:
        for b, u, p0, q0 in zip(ss.PQ.bus.v, ss.PQ.u.v, ss.PQ.Ppf.v, ss.PQ.Qpf.v):
            if float(u) > 0.0:
                bi = bus_map[int(b)]
                v2 = max(1e-6, float(np.abs(v_bus[bi]) ** 2))
                shunt_y[bi] += (float(p0) - 1j * float(q0)) / v2
                pq_load_p[bi] += abs(float(p0))

    y_tot = y_lines_only + np.diag(shunt_y)
    # Decompose Y_bus = Y_line + diag(y_shunt) with exact zero row sums on Y_line
    y_line_mat = y_tot.copy()
    np.fill_diagonal(y_line_mat, 0.0)
    np.fill_diagonal(y_line_mat, -np.sum(y_line_mat, axis=1))
    y_shunt_vec = np.diag(y_tot) - np.diag(y_line_mat)

    gen_rows: List[Tuple[int, float, float, float, float, float]] = []
    if ss.GENCLS.n > 0:
        for i, b in enumerate(ss.GENCLS.bus.v):
            if float(ss.GENCLS.u.v[i]) > 0.0:
                gen_rows.append(
                    (
                        bus_map[int(b)],
                        float(ss.GENCLS.M.v[i]),
                        max(float(ss.GENCLS.D.v[i]), 1e-3),
                        float(ss.GENCLS.vf.v[i]),
                        float(ss.GENCLS.xd1.v[i]),
                        float(ss.GENCLS.delta.v[i]),
                    )
                )
    if include_genrou and ss.GENROU.n > 0:
        # Map 4th/6th-order GENROU units to equivalent classical (E', delta_0, x'_d, M, D) preserving AC PFlow
        for i, b in enumerate(ss.GENROU.bus.v):
            if float(ss.GENROU.u.v[i]) > 0.0:
                bi = bus_map[int(b)]
                s_g = float(ss.GENROU.Pe.v[i]) + 1j * float(ss.GENROU.Qe.v[i])
                i_g = np.conj(s_g / v_bus[bi])
                xd = float(ss.GENROU.xd1.v[i])
                e_c = v_bus[bi] + 1j * xd * i_g
                m_val = float(ss.GENROU.M.v[i])
                d_raw = float(ss.GENROU.D.v[i]) if hasattr(ss.GENROU, "D") else 0.0
                d_val = d_raw if d_raw > 1e-6 else max(2.0, 0.05 * m_val)
                gen_rows.append((bi, m_val, d_val, float(np.abs(e_c)), xd, float(np.angle(e_c))))

    gen_rows.sort(key=lambda row: row[0])
    gen_bus_set = {row[0] for row in gen_rows}
    non_gen_buses = [bi for bi in range(n_b) if bi not in gen_bus_set]
    non_gen_buses.sort(key=lambda bi: (-pq_load_p[bi], bi))
    ibr_list = sorted(non_gen_buses[: min(num_ibr_buses, len(non_gen_buses))])

    M = torch.tensor([row[1] for row in gen_rows], device=device, dtype=dtype)
    D = torch.tensor([row[2] for row in gen_rows], device=device, dtype=dtype)
    E = torch.tensor([row[3] for row in gen_rows], device=device, dtype=dtype)
    x_d_prime = torch.tensor([row[4] for row in gen_rows], device=device, dtype=dtype)
    delta_raw = torch.tensor([row[5] for row in gen_rows], device=device, dtype=dtype)
    gen_buses = torch.tensor([row[0] for row in gen_rows], device=device, dtype=torch.long)
    ibr_buses = torch.tensor(ibr_list, device=device, dtype=torch.long)

    g_line_64 = torch.tensor(y_line_mat.real, device=device, dtype=torch.float64)
    b_line_64 = torch.tensor(y_line_mat.imag, device=device, dtype=torch.float64)
    y_shunt_re_64 = torch.tensor(y_shunt_vec.real, device=device, dtype=torch.float64)
    y_shunt_im_64 = torch.tensor(y_shunt_vec.imag, device=device, dtype=torch.float64)

    g_l64, b_l64, g_bus64, b_bus64, z_re64, z_im64, g_red64, b_red64 = _finalize_network_matrices(
        g_line_64, b_line_64, y_shunt_re_64, y_shunt_im_64, gen_buses, x_d_prime.to(torch.float64)
    )
    g_l, b_l, g_bus, b_bus, z_re, z_im, g_red, b_red, y_shunt_re, y_shunt_im = (
        t.to(dtype)
        for t in (g_l64, b_l64, g_bus64, b_bus64, z_re64, z_im64, g_red64, b_red64, y_shunt_re_64, y_shunt_im_64)
    )
    delta_eq = to_coi_coordinates(delta_raw.unsqueeze(0), M).squeeze(0)
    tmp_grid = PowerGridParameters(
        M=M,
        D=D,
        P_m=torch.zeros_like(M),
        E=E,
        G=g_red,
        B=b_red,
        omega_0=omega_0,
        delta_eq=delta_eq,
        x_d_prime=x_d_prime,
        gen_buses=gen_buses,
        ibr_buses=ibr_buses,
        G_bus=g_bus,
        B_bus=b_bus,
        G_line=g_l,
        B_line=b_l,
        y_shunt_re=y_shunt_re,
        y_shunt_im=y_shunt_im,
        Z_aug_re=z_re,
        Z_aug_im=z_im,
    )
    _, p_eq = compute_terminal_pmu_observables(delta_eq.unsqueeze(0), tmp_grid)
    tmp_grid.P_m = p_eq.squeeze(0)
    barriers, crit = compute_pebs_energy_barriers(tmp_grid)
    tmp_grid.pebs_barriers = barriers
    tmp_grid.pebs_crit_angles = crit
    return tmp_grid


def build_wecc179_29machine_grid(
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    omega_0: float = OMEGA_0_60HZ,
) -> PowerGridParameters:
    """Build WECC 179-Bus 29-Machine Western Interconnection reduced equivalent DAE grid from ANDES."""
    return _build_grid_from_andes_case(
        "wecc/wecc_gencls.xlsx", num_ibr_buses=10, include_genrou=False, device=device, dtype=dtype, omega_0=omega_0
    )


def build_npcc140_48machine_grid(
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    omega_0: float = OMEGA_0_60HZ,
) -> PowerGridParameters:
    """Build NPCC 140-Bus 48-Machine Northeast equivalent DAE grid from ANDES (21 GENCLS + 27 GENROU-equiv)."""
    return _build_grid_from_andes_case(
        "npcc/npcc.xlsx", num_ibr_buses=8, include_genrou=True, device=device, dtype=dtype, omega_0=omega_0
    )


def simulate_sparse_pmu_windows(
    grid: PowerGridParameters,
    num_windows: int = 16,
    window_steps_K: int = 16,
    forecast_steps_Kf: int = 12,
    dt_pmu: float = 0.02,
    substeps: int = 4,
    alpha: Tensor | float = 1.6,
    brownian_sigma: Tensor | float = 0.04,
    levy_gamma: Tensor | float = 0.10,
    ibr_alpha: float = 1.5,
    ibr_gamma: float = 0.06,
    observed_buses: Sequence[int] = (0, 2),
    packet_drop_prob: float = 0.10,
    bad_data_prob: float = 0.05,
    bad_data_scale: float = 8.0,
    meas_noise_std: float = 0.008,
    init_angle_std: float = 0.12,
    init_omega_std: float = 0.0025,
    seed: int = 42,
) -> Dict[str, Tensor]:
    """Simulate full DAE Swing-Levy trajectories & generate sparse 4-channel bus terminal PMUs."""
    device, dtype = grid.M.device, grid.M.dtype
    gen = torch.Generator(device=device).manual_seed(seed)
    n_g = grid.num_generators
    n_b = grid.num_buses
    total_pmu_steps = window_steps_K + forecast_steps_Kf + 1
    dt_sub = dt_pmu / substeps

    alpha_t = torch.as_tensor(alpha, device=device, dtype=dtype)
    sigma_t = torch.as_tensor(brownian_sigma, device=device, dtype=dtype)
    gamma_t = torch.as_tensor(levy_gamma, device=device, dtype=dtype)
    if alpha_t.ndim == 0:
        alpha_t = alpha_t.expand(n_g)
    if sigma_t.ndim == 0:
        sigma_t = sigma_t.expand(n_g)
    if gamma_t.ndim == 0:
        gamma_t = gamma_t.expand(n_g)

    delta_hist = torch.zeros(num_windows, total_pmu_steps, n_g, device=device, dtype=dtype)
    omega_hist = torch.zeros(num_windows, total_pmu_steps, n_g, device=device, dtype=dtype)
    y_clean_hist = torch.zeros(num_windows, total_pmu_steps, n_b, 4, device=device, dtype=dtype)

    delta_eq = grid.delta_eq if grid.delta_eq is not None else torch.zeros(n_g, device=device, dtype=dtype)
    delta = delta_eq.unsqueeze(0) + init_angle_std * torch.randn(num_windows, n_g, generator=gen, device=device, dtype=dtype)
    delta = to_coi_coordinates(delta, grid.M)
    # Rotor speeds are expressed relative to the COI frame (consistent with the COI-projected angles)
    omega = to_coi_coordinates(
        init_omega_std * torch.randn(num_windows, n_g, generator=gen, device=device, dtype=dtype), grid.M
    )

    delta_hist[:, 0, :] = delta
    omega_hist[:, 0, :] = omega
    y0_clean, _ = compute_terminal_pmu_observables(delta, grid)
    y_clean_hist[:, 0, :, :] = y0_clean

    sqrt_dt = math.sqrt(dt_sub)
    dt_alpha = dt_sub ** (1.0 / alpha_t)
    # Converter bursts are held over each PMU interval (zero-order hold) with an amplitude that depends only on
    # the physical reporting interval, so the injected disturbance is invariant to the integration substep.
    dt_ibr_alpha = dt_pmu ** (1.0 / ibr_alpha)
    n_ibr = grid.ibr_buses.numel() if grid.ibr_buses is not None else 0

    for step in range(total_pmu_steps - 1):
        if n_ibr > 0:
            i_ibr_re = ibr_gamma * _sample_cms_symmetric_stable(
                (num_windows, n_ibr), ibr_alpha, generator=gen, device=device, dtype=dtype
            ) * dt_ibr_alpha
            i_ibr_im = 0.5 * ibr_gamma * _sample_cms_symmetric_stable(
                (num_windows, n_ibr), ibr_alpha, generator=gen, device=device, dtype=dtype
            ) * dt_ibr_alpha
        else:
            i_ibr_re, i_ibr_im = None, None
        i_ibr_re_last, i_ibr_im_last = i_ibr_re, i_ibr_im
        for _ in range(substeps):
            _, p_e = compute_terminal_pmu_observables(delta, grid, i_ibr_re=i_ibr_re, i_ibr_im=i_ibr_im)
            d_w = torch.randn(num_windows, n_g, generator=gen, device=device, dtype=dtype) * sqrt_dt
            d_l = _sample_cms_symmetric_stable(
                (num_windows, n_g), alpha_t.unsqueeze(0), generator=gen, device=device, dtype=dtype
            ) * dt_alpha.unsqueeze(0)

            drift_omega = (grid.P_m - p_e - grid.D * omega) / grid.M
            omega = to_coi_coordinates(
                omega + drift_omega * dt_sub + (sigma_t / grid.M) * d_w + (gamma_t / grid.M) * d_l, grid.M
            )
            delta = to_coi_coordinates(delta + grid.omega_0 * omega * dt_sub, grid.M)

        delta_hist[:, step + 1, :] = delta
        omega_hist[:, step + 1, :] = omega
        y_step, _ = compute_terminal_pmu_observables(delta, grid, i_ibr_re=i_ibr_re_last, i_ibr_im=i_ibr_im_last)
        y_clean_hist[:, step + 1, :, :] = y_step

    x_est_true = torch.stack([delta_hist[:, : window_steps_K + 1, :], omega_hist[:, : window_steps_K + 1, :]], dim=-1)
    x_fut_true = torch.stack([delta_hist[:, window_steps_K + 1 :, :], omega_hist[:, window_steps_K + 1 :, :]], dim=-1)
    y_est_clean = y_clean_hist[:, : window_steps_K + 1, :, :]

    # Sparse PMU observation mask on physical buses 0..Nb-1 (4-channel terminal [V_re, V_im, P_bus, Q_bus])
    obs_mask = torch.zeros(num_windows, window_steps_K + 1, n_b, 1, device=device, dtype=dtype)
    for b in observed_buses:
        keep = (torch.rand(num_windows, window_steps_K + 1, 1, generator=gen, device=device) >= packet_drop_prob).to(dtype)
        obs_mask[:, :, b, :] = keep

    meas_noise = meas_noise_std * torch.randn(y_est_clean.shape, generator=gen, device=device, dtype=dtype)
    is_bad = (torch.rand(y_est_clean.shape, generator=gen, device=device) < bad_data_prob).to(dtype)
    bad_spikes = bad_data_scale * meas_noise_std * torch.randn(y_est_clean.shape, generator=gen, device=device, dtype=dtype) * is_bad
    y_pmu = (y_est_clean + meas_noise + bad_spikes) * obs_mask

    return {
        "y_pmu": y_pmu,
        "obs_mask": obs_mask,
        "y_pmu_clean": y_est_clean,
        "x_est_true": x_est_true,
        "x_fut_true": x_fut_true,
    }
