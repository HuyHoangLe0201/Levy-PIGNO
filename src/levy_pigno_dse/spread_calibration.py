"""Label-free leave-one-PMU-out conformal spread calibration for cross-grid deployment.

Each metered generator terminal bus is masked in turn on unlabeled calibration windows; the operator
predicts the masked terminal-voltage angle from the remaining PMUs, and the measured angle (never a
hidden-state label) yields a normalized nonconformity score. The finite-sample conformal quantile of
these scores gives a single dilation factor applied to posterior samples around their median.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import Tensor

from .power_grid_levy_sde import PowerGridParameters, to_coi_coordinates


def _terminal_angle(y: Tensor) -> Tensor:
    """Terminal voltage angle from the [V_re, V_im, P, Q] PMU channel layout."""
    return torch.atan2(y[..., 1], y[..., 0])


@torch.no_grad()
def masked_pmu_spread_factor(
    model: torch.nn.Module,
    y_pmu: Tensor,
    obs_mask: Tensor,
    grid: PowerGridParameters,
    pmu_buses: Sequence[int],
    num_samples_S: int = 64,
    meas_noise_std: float = 0.008,
    level: float = 0.90,
    outlier_mult: float = 6.0,
    seed: int = 0,
) -> float:
    """Return the conformal dilation factor c >= 1 from leave-one-PMU-out terminal-angle scores.

    Args:
        model: trained ``LevyPIGNO`` operator (evaluated in ``no_grad`` mode).
        y_pmu, obs_mask: unlabeled calibration windows ``[B, K+1, Nb, 4]`` and ``[B, K+1, Nb, 1]``.
        grid: grid parameters used by the operator at deployment.
        pmu_buses: metered generator terminal buses that are masked one at a time.
        num_samples_S: posterior samples per window.
        meas_noise_std: PMU noise specification added to predicted angles (sensor datasheet value).
        level: nominal central coverage targeted by the dilation.
        outlier_mult: scores above ``outlier_mult`` times the median score are screened as bad data.
        seed: RNG seed for reproducible posterior sampling (RNG state is restored afterwards).
    """
    scores = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for b in pmu_buses:
            keep = obs_mask[:, :, b, 0] > 0.5
            if not bool(keep.any()):
                continue
            y_m = y_pmu.clone()
            m_m = obs_mask.clone()
            y_m[:, :, b, :] = 0.0
            m_m[:, :, b, :] = 0.0
            out = model(y_m, m_m, grid, num_samples_S=num_samples_S, compute_fut=False)
            th = _terminal_angle(out["y_pmu_pred"][..., b, :])  # [B, S, K+1]
            th = th + meas_noise_std * torch.randn_like(th)
            th_meas = _terminal_angle(y_pmu[:, :, b, :])  # [B, K+1]
            med = th.median(dim=1).values
            a_q = 0.5 * (1.0 - level)
            half_w = 0.5 * (torch.quantile(th, 1.0 - a_q, dim=1) - torch.quantile(th, a_q, dim=1))
            sc = torch.abs(th_meas - med) / torch.clamp(half_w, min=1e-6)
            scores.append(sc[keep])
    if not scores:
        return 1.0
    sc_all = torch.cat(scores)
    sc_all = sc_all[sc_all < outlier_mult * sc_all.median()]
    n = int(sc_all.numel())
    if n < 2:
        return 1.0
    k = min(n - 1, int(math.ceil((n + 1) * level)) - 1)
    return max(1.0, float(torch.sort(sc_all).values[k].item()))


def dilate_posterior_samples(delta: Tensor, omega: Tensor, c: float, M: Tensor) -> tuple[Tensor, Tensor]:
    """Dilate posterior samples ``[B, S, T, Ng]`` by ``c`` about their per-coordinate median (COI-preserving)."""
    if c == 1.0:
        return delta, omega
    d_med = delta.median(dim=1, keepdim=True).values
    w_med = omega.median(dim=1, keepdim=True).values
    d_new = to_coi_coordinates(d_med + c * (delta - d_med), M)
    w_new = w_med + c * (omega - w_med)
    return d_new, w_new
