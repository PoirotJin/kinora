"""Sobolev Bridge (GMRF Conditional Gaussian Prior + Cholesky-Whitened Flow).

Implements Module 1 of Sobolev-Barrier Flow Matching (SBFM):
1. Bending-energy precision matrix on a T-frame trajectory:
       A = lam1 * D1^T D1 + lam2 * D2^T D2 + lam3 * D3^T D3 + eps_uncond * I
   - When locked frames L != empty: eps_uncond = 0 -> A_FF is strictly SPD and exact
     E(3) translation equivariant (D_k 1 = 0 => mu_b(X_L + c) = mu_b(X_L) + c).
   - When L == empty (unconditional from scratch): eps_uncond > 0 guarantees strict SPD.
2. Unified single-operator boundary conditioning via Schur complement:
       A_FF = L_F L_F^T,   mu_{b,F} = -A_FF^{-1} A_FL X_L,   mu_{b,L} = X_L
   - `bidirectional_evidence`: conditions on all locked frames simultaneously (exact C^2
     tension minimum-jerk spline for two-sided editing / sparse keyframes).
   - `streaming_causal`: for each contiguous free segment [a, end), conditions STRICTLY on
     locked frames < a (zero future leakage!).
3. Exact unbiased whitened flow matching (tau=0 marginal == p_0):
       sigma = (tr(A_FF^{-1}) / |F|)^{-1/2}
       L_hat = L_F / sigma
       y_0   = L_hat^T (X_{0,F} - mu_{b,F})
       y_tau = (1 - tau) y_0 + tau z,     z ~ N(0, I)
       X_{tau,F} = mu_{b,F} + L_hat^{-T} y_tau
   Guarantees X_{tau=0} == X_0 byte-exact with smooth high-order boundary variance decay
   and O(1) noise amplitude across arbitrary free segment lengths |F|.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import Tensor

from g2h.kora2_runtime.geometry.human_kinematics import _fp32_autocast_disabled
from g2h.kora2_runtime.models.hybrid_dit import AttentionMode


@dataclass(frozen=True)
class SobolevStiffness:
    """Bending-energy weights for a group of trajectory channels."""

    lam1: float = 0.5
    lam2: float = 1.0
    lam3: float = 1.0
    eps_uncond: float = 1e-3
    lam0: float = 0.0  # L2 proximity weight applied even when locked frames exist (for perturbation metrics)


# Default per-channel stiffness presets:
# - Legacy whitened-space presets (v1.2):
#   * Continuous kinematics (positions, velocities, 6D rotations): full H^3 Sobolev energy
#   * Discrete contact probabilities (Macro channels 15:25): gentle H^1 only to preserve crisp touchdowns
KINEMATIC_STIFFNESS = SobolevStiffness(lam1=0.5, lam2=1.0, lam3=1.0, eps_uncond=1e-3)
BODY_STIFFNESS = SobolevStiffness(lam1=0.25, lam2=0.25, lam3=0.10, eps_uncond=1e-3)
CONTACT_STIFFNESS = SobolevStiffness(lam1=0.5, lam2=0.0, lam3=0.0, eps_uncond=1e-2)

# Macro 25D channel partition for legacy whitened mode: [0:15] root kinematics, [15:25] contacts
MACRO_CHANNEL_GROUPS: tuple[tuple[slice, SobolevStiffness], ...] = (
    (slice(0, 15), KINEMATIC_STIFFNESS),
    (slice(15, 25), CONTACT_STIFFNESS),
)

# SBFM v2 Unbiased Marginal-Sobolev Bridge presets:
# - Positions / 6D rotations / Body: exact H^3 bending energy (0.5, 1.0, 1.0) -> tight boundary std (w0=0.062 causal, 0.110 bidir)
# - Linear / angular velocities: mild H^1+H^2 (1.0, 0.25, 0.0) -> avoids differentiating noisy velocities
# - Discrete contact probabilities: gentle H^1 (1.0, 0.0, 0.0) -> crisp touchdowns
KINEMATIC_H2_STIFFNESS = SobolevStiffness(lam1=0.5, lam2=1.0, lam3=1.0, eps_uncond=1e-3)
VELOCITY_H1_STIFFNESS = SobolevStiffness(lam1=1.0, lam2=0.25, lam3=0.0, eps_uncond=1e-3)
CONTACT_H1_STIFFNESS = SobolevStiffness(lam1=1.0, lam2=0.0, lam3=0.0, eps_uncond=1e-2)
BODY_PHYS_STIFFNESS = KINEMATIC_H2_STIFFNESS

# Macro 25D channel partition for SBFM v2 Marginal-Sobolev bridge:
# [0:3] transl, [3:6] root_lin_vel, [6:12] root_rot6d, [12:15] root_ang_vel, [15:25] contact_probs
MACRO_PHYS_CHANNEL_GROUPS: tuple[tuple[slice, SobolevStiffness], ...] = (
    (slice(0, 3), KINEMATIC_H2_STIFFNESS),
    (slice(3, 6), VELOCITY_H1_STIFFNESS),
    (slice(6, 12), KINEMATIC_H2_STIFFNESS),
    (slice(12, 15), VELOCITY_H1_STIFFNESS),
    (slice(15, 25), CONTACT_H1_STIFFNESS),
)

# G-SBFM (Generalized Sobolev-Barrier Flow Matching) stiffness presets:
# - Pure H^2/H^3 bending-dominated kinematics (no H^1 kink at boundary -> 6x tighter seam clamp!)
# - Pure H^1 linear interpolation on velocities & contacts (zero Runge boundary overshoot!)
GSBFM_KINEMATIC_STIFFNESS = SobolevStiffness(lam1=0.02, lam2=1.0, lam3=0.5, eps_uncond=1e-3)
GSBFM_ROT_H1_STIFFNESS = SobolevStiffness(lam1=0.35, lam2=0.65, lam3=0.15, eps_uncond=1e-3)
GSBFM_VELOCITY_STIFFNESS = SobolevStiffness(lam1=1.0, lam2=0.0, lam3=0.0, eps_uncond=1e-3)
GSBFM_CONTACT_STIFFNESS = SobolevStiffness(lam1=1.0, lam2=0.0, lam3=0.0, eps_uncond=1e-2)
GSBFM_WHITE_STIFFNESS = SobolevStiffness(lam1=0.0, lam2=0.0, lam3=0.0, eps_uncond=1.0, lam0=1.0)
GSBFM_BODY_STIFFNESS = GSBFM_KINEMATIC_STIFFNESS

# Single-Stage Joint 145D channel partition:
#   [0:3]     transl       -> H^2/H^3 bending-dominated (smooth trajectories, tight seam clamp)
#   [3:9]     root_rot6d   -> H^2/H^3 bending-dominated (eliminates boundary kink & high-freq slip)
#   [9:135]   body21_rot6d -> H^2/H^3 bending-dominated (proven 12.4x lower self-col & 2x lower slip)
#   [135:145] contacts     -> H^0 pure white noise (preserves crisp binary touchdowns!)
JOINT_GSBFM_CHANNEL_GROUPS: tuple[tuple[slice, SobolevStiffness], ...] = (
    (slice(0, 3), GSBFM_KINEMATIC_STIFFNESS),
    (slice(3, 9), GSBFM_KINEMATIC_STIFFNESS),
    (slice(9, 135), GSBFM_KINEMATIC_STIFFNESS),
    (slice(135, 145), GSBFM_WHITE_STIFFNESS),
)

MACRO_GSBFM_CHANNEL_GROUPS: tuple[tuple[slice, SobolevStiffness], ...] = (
    (slice(0, 3), GSBFM_KINEMATIC_STIFFNESS),
    (slice(3, 6), GSBFM_VELOCITY_STIFFNESS),
    (slice(6, 12), GSBFM_KINEMATIC_STIFFNESS),
    (slice(12, 15), GSBFM_VELOCITY_STIFFNESS),
    (slice(15, 25), GSBFM_CONTACT_STIFFNESS),
)


def precision_to_rho(hard_lock: Tensor, obs_precision: Tensor | None = None) -> Tensor:
    """Map generalized precision (hard_lock => inf, obs_precision => [0, inf)) to unified rho in [0, 1]."""
    lk = hard_lock.bool()
    if obs_precision is None:
        return lk.float()
    lam = obs_precision.float().clamp_min(0.0)
    rho = lam / (1.0 + lam)
    return torch.where(lk, torch.ones_like(rho), rho)


def build_precision_matrix(
    t_len: int,
    stiffness: SobolevStiffness,
    *,
    has_lock: bool,
    device: torch.device,
) -> Tensor:
    """Construct symmetric precision matrix A [T, T] in FP32."""
    a_mat = torch.zeros((t_len, t_len), device=device, dtype=torch.float32)

    if stiffness.lam1 > 0.0 and t_len >= 2:
        d1 = torch.zeros((t_len - 1, t_len), device=device, dtype=torch.float32)
        idx = torch.arange(t_len - 1, device=device)
        d1[idx, idx] = -1.0
        d1[idx, idx + 1] = 1.0
        a_mat = a_mat + float(stiffness.lam1) * (d1.T @ d1)

    if stiffness.lam2 > 0.0 and t_len >= 3:
        d2 = torch.zeros((t_len - 2, t_len), device=device, dtype=torch.float32)
        idx = torch.arange(t_len - 2, device=device)
        d2[idx, idx] = 1.0
        d2[idx, idx + 1] = -2.0
        d2[idx, idx + 2] = 1.0
        a_mat = a_mat + float(stiffness.lam2) * (d2.T @ d2)

    if stiffness.lam3 > 0.0 and t_len >= 4:
        d3 = torch.zeros((t_len - 3, t_len), device=device, dtype=torch.float32)
        idx = torch.arange(t_len - 3, device=device)
        d3[idx, idx] = -1.0
        d3[idx, idx + 1] = 3.0
        d3[idx, idx + 2] = -3.0
        d3[idx, idx + 3] = 1.0
        a_mat = a_mat + float(stiffness.lam3) * (d3.T @ d3)

    if stiffness.lam0 > 0.0:
        a_mat = a_mat + float(stiffness.lam0) * torch.eye(t_len, device=device, dtype=torch.float32)

    if not has_lock:
        eps = max(float(stiffness.eps_uncond), 1e-6)
        a_mat = a_mat + eps * torch.eye(t_len, device=device, dtype=torch.float32)
    else:
        # Tiny numerical jitter only if stiffness is completely zero (degenerate config)
        if stiffness.lam0 <= 0.0 and stiffness.lam1 <= 0.0 and stiffness.lam2 <= 0.0 and stiffness.lam3 <= 0.0:
            a_mat = a_mat + torch.eye(t_len, device=device, dtype=torch.float32)

    return a_mat


@dataclass(frozen=True)
class _SegmentFactor:
    """Cached exact Schur-complement, Cholesky, and causal/symmetric noise operator for one free segment."""

    free_idx: Tensor      # long [|F|]
    lock_idx: Tensor      # long [|L|]
    free_np: np.ndarray   # int64 [|F|] on CPU (avoids per-step GPU->CPU syncs)
    free_bytes: bytes     # cached key bytes for free_idx
    lock_bytes: bytes     # cached key bytes for lock_idx
    sub_len: int          # active support length
    is_full_free: bool    # True iff free_idx == 0..t_len-1 and lock_idx is empty
    l_f: Tensor           # FP32 [|F|, |F|] lower-triangular Cholesky of A_FF
    l_hat_t: Tensor       # FP32 [|F|, |F|] = (1/sigma) L_F^T  (legacy whiten operator)
    l_hat_inv_t: Tensor   # FP32 [|F|, |F|] = sigma L_F^{-T}   (legacy unwhiten operator)
    noise_op: Tensor      # FP32 [|F|, |F|] strictly lower-triangular (causal) or symmetric A_FF^{-1/2} (bidir)
    marginal_std: Tensor  # FP32 [|F|] = sqrt(diag(sigma^2 A_FF^{-1})), strictly > 0 on free frames
    mu_proj: Tensor       # FP32 [|F|, |L|] = -A_FF^{-1} A_FL  (conditional mean map)
    sigma: float          # scalar scale factor s.t. tr(sigma^2 A_FF^{-1}) / |F| == 1


@dataclass(frozen=True)
class SobolevMaskPlan:
    """Precomputed list of independent segment factors for a single [T] hard_lock mask."""

    t_len: int
    segments: tuple[_SegmentFactor, ...]


_FACTOR_CACHE: OrderedDict[tuple, SobolevMaskPlan] = OrderedDict()
_MAX_CACHE_ENTRIES = 2048
_GEN_OP_CACHE: OrderedDict[tuple, tuple[Tensor, Tensor, Tensor, Tensor]] = OrderedDict()
_MAX_GEN_CACHE_ENTRIES = 1024


def _build_segment_factor(
    t_len: int,
    free_np: np.ndarray,
    lock_np: np.ndarray,
    stiffness: SobolevStiffness,
    device: torch.device,
    *,
    causal: bool = False,
) -> _SegmentFactor:
    """Compute exact Schur-complement conditional mean map & normalized noise/Cholesky operators."""
    n_f = int(free_np.shape[0])
    n_l = int(lock_np.shape[0])
    free_idx = torch.as_tensor(free_np, device=device, dtype=torch.long)
    lock_idx = torch.as_tensor(lock_np, device=device, dtype=torch.long)

    # Build precision matrix over the active support (free U lock) in FP64 for exact
    # conditioning of 6th-order D3^T D3 (runs once per unique lock mask and is cached!).
    sub_len = int(max(int(free_np.max()), int(lock_np.max()) if n_l > 0 else 0) + 1)
    a_full = build_precision_matrix(sub_len, stiffness, has_lock=(n_l > 0), device=device).double()

    a_ff = a_full[free_idx][:, free_idx]
    a_ff = 0.5 * (a_ff + a_ff.T)
    jitter = 1e-10 * torch.eye(n_f, device=device, dtype=torch.float64)
    l_f64, info = torch.linalg.cholesky_ex(a_ff)
    if int(info.item()) != 0:
        l_f64 = torch.linalg.cholesky(a_ff + jitter)

    eye_f = torch.eye(n_f, device=device, dtype=torch.float64)
    # Solve L_F X = I => X = L_F^{-1}; then L_F^{-T} = X^T and A_FF^{-1} = X^T X
    l_inv64 = torch.linalg.solve_triangular(l_f64, eye_f, upper=False)
    mean_var = float((l_inv64 * l_inv64).sum().item()) / float(max(1, n_f))
    sigma = float((max(mean_var, 1e-12)) ** -0.5)

    l_f = l_f64.float()
    l_hat_t = ((1.0 / sigma) * l_f64.T).float()
    l_hat_inv_t = (sigma * l_inv64.T).float()

    # Exact physical-space noise shaping operator M such that M M^T = sigma^2 A_FF^{-1}:
    # - `causal=True` (streaming_causal): Reverse Cholesky P A_FF P = L_r L_r^T
    #     => U = P L_r P (upper triangular, U U^T = A_FF), M = sigma * P L_r^{-T} P (STRICTLY LOWER-TRIANGULAR!).
    #     Guarantees BIT-EXACT zero future leakage even under per-chunk Diffusion Forcing tau!
    # - `causal=False` (bidirectional_evidence): Exact symmetric inverse square root A_FF^{-1/2}
    #     Guarantees BIT-EXACT left-right symmetry across both locked seams!
    if causal:
        a_rev = a_ff.flip(0, 1)
        lr64, info_r = torch.linalg.cholesky_ex(a_rev)
        if int(info_r.item()) != 0:
            lr64 = torch.linalg.cholesky(a_rev + jitter)
        lr_inv64 = torch.linalg.solve_triangular(lr64, eye_f, upper=False)
        u_inv_t64 = lr_inv64.T.flip(0, 1)
        # Zero any floating-point dust above diagonal for strict bit-exact causality
        u_inv_t64 = torch.tril(u_inv_t64)
        noise_op = (sigma * u_inv_t64).float()
    else:
        eigvals, eigvecs = torch.linalg.eigh(a_ff)
        eigvals = eigvals.clamp_min(1e-10)
        inv_sqrt64 = (eigvecs * eigvals.rsqrt().unsqueeze(0)) @ eigvecs.T
        inv_sqrt64 = 0.5 * (inv_sqrt64 + inv_sqrt64.T)
        noise_op = (sigma * inv_sqrt64).float()

    if n_l > 0:
        a_fl = a_full[free_idx][:, lock_idx]  # [|F|, |L|]
        mu_proj = (-torch.cholesky_solve(a_fl, l_f64, upper=False)).float()
    else:
        mu_proj = torch.zeros((n_f, 0), device=device, dtype=torch.float32)

    marginal_std = (noise_op * noise_op).sum(dim=-1).clamp_min(1e-8).sqrt()

    return _SegmentFactor(
        free_idx=free_idx,
        lock_idx=lock_idx,
        free_np=free_np.copy(),
        free_bytes=free_np.tobytes(),
        lock_bytes=lock_np.tobytes(),
        sub_len=sub_len,
        is_full_free=(n_l == 0 and n_f == t_len and int(free_np[0]) == 0 and int(free_np[-1]) == t_len - 1),
        l_f=l_f,
        l_hat_t=l_hat_t,
        l_hat_inv_t=l_hat_inv_t,
        noise_op=noise_op,
        marginal_std=marginal_std,
        mu_proj=mu_proj,
        sigma=sigma,
    )


def get_sobolev_plan(
    lock_1d_np: np.ndarray,
    attention_mode: AttentionMode,
    stiffness: SobolevStiffness,
    device: torch.device,
) -> SobolevMaskPlan:
    """Fetch or build cached SobolevMaskPlan for a 1D bool hard_lock mask [T]."""
    t_len = int(lock_1d_np.shape[0])
    lock_bytes = np.packbits(lock_1d_np.astype(np.uint8)).tobytes()
    key = (
        t_len,
        lock_bytes,
        attention_mode,
        round(float(stiffness.lam1), 6),
        round(float(stiffness.lam2), 6),
        round(float(stiffness.lam3), 6),
        round(float(stiffness.eps_uncond), 8),
        str(device),
    )
    cached = _FACTOR_CACHE.get(key)
    if cached is not None:
        _FACTOR_CACHE.move_to_end(key)
        return cached

    is_causal = attention_mode == "streaming_causal"
    segments: list[_SegmentFactor] = []
    if not bool(lock_1d_np.any()):
        free_np = np.arange(t_len, dtype=np.int64)
        lock_np = np.zeros((0,), dtype=np.int64)
        segments.append(_build_segment_factor(t_len, free_np, lock_np, stiffness, device, causal=is_causal))
    elif bool(lock_1d_np.all()):
        # All frames locked -> no free segments
        pass
    elif attention_mode == "bidirectional_evidence":
        # Single unified Schur complement over all free frames conditioned on all locked frames
        free_np = np.flatnonzero(~lock_1d_np).astype(np.int64)
        lock_np = np.flatnonzero(lock_1d_np).astype(np.int64)
        segments.append(_build_segment_factor(t_len, free_np, lock_np, stiffness, device, causal=False))
    else:
        # `streaming_causal`: strictly partition into contiguous free chunks [a, end),
        # conditioning each chunk ONLY on locked frames strictly to the left (< a).
        idx = 0
        while idx < t_len:
            if lock_1d_np[idx]:
                idx += 1
                continue
            a = idx
            while idx < t_len and not lock_1d_np[idx]:
                idx += 1
            end = idx
            free_np = np.arange(a, end, dtype=np.int64)
            left_locks = np.flatnonzero(lock_1d_np[:a]).astype(np.int64)
            # Keep up to the 6 nearest left-locked frames (bandwidth of D3^T D3 is 3, so 6 is exact!)
            if left_locks.shape[0] > 6:
                left_locks = left_locks[-6:]
            segments.append(_build_segment_factor(t_len, free_np, left_locks, stiffness, device, causal=True))

    plan = SobolevMaskPlan(t_len=t_len, segments=tuple(segments))
    _FACTOR_CACHE[key] = plan
    if len(_FACTOR_CACHE) > _MAX_CACHE_ENTRIES:
        _FACTOR_CACHE.popitem(last=False)
    return plan


def _build_generalized_segment_ops(
    seg: _SegmentFactor,
    obs_prec_free: Tensor,
    stiffness: SobolevStiffness,
    device: torch.device,
    *,
    causal: bool = False,
    obs_prec_free_np: np.ndarray | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Build exact conjugate GMRF posterior operators for H_FF = A_tilde_FF + diag(lambda_F).

    Normalizes prior A_FF to unit average marginal variance (A_tilde_FF = sigma^{-2} A_FF),
    then adds dimensionless observation precision diag(lambda_F) >= 0:
      - lambda_F = 0:  exact identity with hard-lock Sobolev Bridge (Cov = sigma^2 A_FF^{-1})
      - lambda_F -> inf: smoothly converges to hard lock (Cov -> 0, mu_b -> Y_obs)
      - 0 < lambda_F < inf: exact Bayesian GMRF posterior for noisy/occluded observations

    Returns:
        (mu_lock_proj [|F|, |L|], mu_obs_proj [|F|, |F|], noise_op [|F|, |F|], exact_std [|F|])
    """
    n_f = int(seg.free_idx.numel())
    n_l = int(seg.lock_idx.numel())
    sub_len = seg.sub_len
    if obs_prec_free_np is not None:
        prec_q = np.round(np.maximum(obs_prec_free_np, 0.0), 3).tobytes()
    else:
        prec_q = np.round(obs_prec_free.detach().cpu().float().clamp_min(0.0).numpy(), 3).tobytes()
    g_key = (
        sub_len,
        seg.free_bytes,
        seg.lock_bytes,
        prec_q,
        round(float(stiffness.lam1), 6),
        round(float(stiffness.lam2), 6),
        round(float(stiffness.lam3), 6),
        round(float(stiffness.eps_uncond), 8),
        bool(causal),
        str(device),
    )
    cached_g = _GEN_OP_CACHE.get(g_key)
    if cached_g is not None:
        _GEN_OP_CACHE.move_to_end(g_key)
        return cached_g

    a_full = build_precision_matrix(sub_len, stiffness, has_lock=(n_l > 0), device=device).double()
    a_ff = a_full[seg.free_idx][:, seg.free_idx]
    a_ff = 0.5 * (a_ff + a_ff.T)
    lam_f = obs_prec_free.double().clamp_min(0.0)
    # Unified physical-unit precision operator H_FF = A_FF + diag(lambda_F)
    # Identical to SBFProjector.solve_precision; scaled by prior sigma_A for unit-variance sampling!
    h_ff = a_ff + torch.diag(lam_f)
    h_ff = 0.5 * (h_ff + h_ff.T)

    jitter = 1e-10 * torch.eye(n_f, device=device, dtype=torch.float64)
    l_h64, info = torch.linalg.cholesky_ex(h_ff)
    if int(info.item()) != 0:
        l_h64 = torch.linalg.cholesky(h_ff + jitter)

    eye_f = torch.eye(n_f, device=device, dtype=torch.float64)
    h_inv = torch.cholesky_solve(eye_f, l_h64, upper=False)
    mu_obs_proj = (h_inv * lam_f.unsqueeze(0)).float()

    if n_l > 0:
        a_fl = a_full[seg.free_idx][:, seg.lock_idx]
        mu_lock_proj = (-torch.cholesky_solve(a_fl, l_h64, upper=False)).float()
    else:
        mu_lock_proj = torch.zeros((n_f, 0), device=device, dtype=torch.float32)

    if causal:
        h_rev = h_ff.flip(0, 1)
        lr64, info_r = torch.linalg.cholesky_ex(h_rev)
        if int(info_r.item()) != 0:
            lr64 = torch.linalg.cholesky(h_rev + jitter)
        lr_inv64 = torch.linalg.solve_triangular(lr64, eye_f, upper=False)
        u_inv_t64 = torch.tril(lr_inv64.T.flip(0, 1))
        noise_op = (float(seg.sigma) * u_inv_t64).float()
    else:
        eigvals, eigvecs = torch.linalg.eigh(h_ff)
        eigvals = eigvals.clamp_min(1e-10)
        inv_sqrt64 = (eigvecs * eigvals.rsqrt().unsqueeze(0)) @ eigvecs.T
        inv_sqrt64 = 0.5 * (inv_sqrt64 + inv_sqrt64.T)
        noise_op = (float(seg.sigma) * inv_sqrt64).float()

    exact_std = (noise_op * noise_op).sum(dim=-1).clamp_min(1e-8).sqrt()
    res_ops = (mu_lock_proj, mu_obs_proj, noise_op, exact_std)
    _GEN_OP_CACHE[g_key] = res_ops
    if len(_GEN_OP_CACHE) > _MAX_GEN_CACHE_ENTRIES:
        _GEN_OP_CACHE.popitem(last=False)
    return res_ops


def _coalesce_channel_groups(
    groups: tuple[tuple[slice, SobolevStiffness], ...],
) -> tuple[tuple[slice, SobolevStiffness], ...]:
    """Merge contiguous slices sharing identical SobolevStiffness (e.g. [0:3]+[3:9]+[9:135] -> [0:135])."""
    if len(groups) <= 1:
        return groups
    merged: list[tuple[slice, SobolevStiffness]] = [groups[0]]
    for sl, stiff in groups[1:]:
        prev_sl, prev_stiff = merged[-1]
        if (
            stiff == prev_stiff
            and prev_sl.step in (None, 1)
            and sl.step in (None, 1)
            and prev_sl.stop is not None
            and sl.start == prev_sl.stop
        ):
            merged[-1] = (slice(prev_sl.start, sl.stop), prev_stiff)
        else:
            merged.append((sl, stiff))
    return tuple(merged)


def _is_colored_stiffness(stiff: SobolevStiffness) -> bool:
    return (stiff.lam1 > 0.0) or (stiff.lam2 > 0.0) or (stiff.lam3 > 0.0)


class SobolevBridge:
    """Generalized GMRF Conditional Gaussian Prior & Metric Operator (H_FF = A_FF + Lambda_obs).

    Unifies hard boundary locks (lambda = inf), soft Gaussian observations (0 < lambda < inf),
    and free generation (lambda = 0) under one path-space precision operator.
    """

    def __init__(
        self,
        stiffness: SobolevStiffness = KINEMATIC_STIFFNESS,
        channel_groups: tuple[tuple[slice, SobolevStiffness], ...] | None = None,
    ) -> None:
        self.stiffness = stiffness
        self.channel_groups = channel_groups
        self._coalesced_groups = (
            _coalesce_channel_groups(channel_groups) if channel_groups is not None else None
        )

    def _groups_for_dim(self, dim: int) -> tuple[tuple[slice, SobolevStiffness], ...]:
        if self._coalesced_groups is not None:
            return self._coalesced_groups
        return ((slice(0, dim), self.stiffness),)

    @staticmethod
    def _has_active_precision(obs_precision: Tensor | None, hard_lock: Tensor) -> bool:
        if obs_precision is None:
            return False
        free_prec = obs_precision.float().clamp_min(0.0) * (~hard_lock.bool()).float()
        return bool((free_prec > 1e-8).any().item())

    @staticmethod
    def _partition_batch_masks(
        hard_lock: Tensor,
        obs_precision: Tensor | None,
    ) -> tuple[
        np.ndarray,
        Tensor | None,
        np.ndarray | None,
        list[tuple[np.ndarray, list[int]]],
        list[int],
    ]:
        """Single-sync CPU partition of [B, N, T] masks into batched non-soft mask groups & soft items."""
        b, n_e, t_len = hard_lock.shape
        bn = b * n_e
        lock_flat_cpu = hard_lock.bool().reshape(bn, t_len).detach().cpu().numpy()
        prec_flat: Tensor | None = None
        prec_flat_cpu: np.ndarray | None = None
        if obs_precision is not None:
            prec_flat = obs_precision.float().clamp_min(0.0).reshape(bn, t_len)
            prec_flat_cpu = prec_flat.detach().cpu().numpy()
            item_has_soft_cpu = ((prec_flat_cpu * (~lock_flat_cpu)) > 1e-8).any(axis=1)
        else:
            item_has_soft_cpu = None

        mask_buckets: dict[bytes, tuple[np.ndarray, list[int]]] = {}
        soft_indices: list[int] = []
        for flat_i in range(bn):
            lk = lock_flat_cpu[flat_i]
            if lk.all():
                continue
            if item_has_soft_cpu is not None and bool(item_has_soft_cpu[flat_i]):
                soft_indices.append(flat_i)
                continue
            key = np.packbits(lk.astype(np.uint8)).tobytes()
            bucket = mask_buckets.get(key)
            if bucket is None:
                mask_buckets[key] = (lk, [flat_i])
            else:
                bucket[1].append(flat_i)
        return lock_flat_cpu, prec_flat, prec_flat_cpu, list(mask_buckets.values()), soft_indices

    def conditional_mean(
        self,
        clean_ref: Tensor,
        hard_lock: Tensor,
        attention_mode: AttentionMode,
        *,
        obs_precision: Tensor | None = None,
    ) -> Tensor:
        """Compute generalized posterior mean mu_b [B, N, T, D] from hard locks & optional soft precision."""
        b, n_e, t_len, d = clean_ref.shape
        bn = b * n_e
        device, dtype = clean_ref.device, clean_ref.dtype
        is_causal = attention_mode == "streaming_causal"
        with _fp32_autocast_disabled(device):
            lock_flat_cpu, prec_flat, prec_flat_cpu, mask_groups, soft_indices = self._partition_batch_masks(
                hard_lock, obs_precision
            )
            has_any_lock = bool(lock_flat_cpu.any())
            if not has_any_lock and not soft_indices:
                return torch.zeros((b, n_e, t_len, d), device=device, dtype=dtype)

            ref_flat = clean_ref.float().reshape(bn, t_len, d)
            lock_flat_t = hard_lock.bool().reshape(bn, t_len)
            out_flat = torch.where(lock_flat_t.unsqueeze(-1), ref_flat, torch.zeros_like(ref_flat))
            groups = self._groups_for_dim(d)

            # Fast batched path: group identical hard_lock masks and use batched cuBLAS GEMM
            for lk, flat_ids in mask_groups:
                if not lk.any():
                    continue
                all_items = len(flat_ids) == bn
                idx_t = None if all_items else torch.as_tensor(flat_ids, device=device, dtype=torch.long)
                for sl, stiff in groups:
                    if not _is_colored_stiffness(stiff):
                        # Pure H^0 white stiffness has A_FL = 0 -> mu_proj = 0 identically on free frames
                        continue
                    plan = get_sobolev_plan(lk, attention_mode, stiff, device)
                    for seg in plan.segments:
                        if seg.lock_idx.numel() == 0:
                            continue
                        if all_items:
                            x_l = ref_flat[:, seg.lock_idx, sl]
                            out_flat[:, seg.free_idx, sl] = torch.matmul(seg.mu_proj, x_l)
                        else:
                            assert idx_t is not None
                            x_l = ref_flat[idx_t.unsqueeze(1), seg.lock_idx.unsqueeze(0), sl]
                            out_flat[idx_t.unsqueeze(1), seg.free_idx.unsqueeze(0), sl] = torch.matmul(
                                seg.mu_proj, x_l
                            )

            # Soft-observation items (sparse subset of batch)
            if soft_indices and prec_flat is not None and prec_flat_cpu is not None:
                for flat_i in soft_indices:
                    lk = lock_flat_cpu[flat_i]
                    for sl, stiff in groups:
                        plan = get_sobolev_plan(lk, attention_mode, stiff, device)
                        for seg in plan.segments:
                            p_free_np = prec_flat_cpu[flat_i, seg.free_np]
                            if bool((p_free_np > 1e-8).any()):
                                p_free = prec_flat[flat_i, seg.free_idx]
                                mu_lp, mu_op, _, _ = _build_generalized_segment_ops(
                                    seg, p_free, stiff, device, causal=is_causal, obs_prec_free_np=p_free_np
                                )
                                val = mu_op @ ref_flat[flat_i, seg.free_idx, sl]
                                if seg.lock_idx.numel() > 0:
                                    val = val + mu_lp @ ref_flat[flat_i, seg.lock_idx, sl]
                                out_flat[flat_i, seg.free_idx, sl] = val
                            elif seg.lock_idx.numel() > 0:
                                x_l = ref_flat[flat_i, seg.lock_idx, sl]
                                out_flat[flat_i, seg.free_idx, sl] = seg.mu_proj @ x_l

            return out_flat.reshape(b, n_e, t_len, d).to(dtype)

    def whiten(
        self,
        x_phys: Tensor,
        mu_partial: Tensor,
        hard_lock: Tensor,
        attention_mode: AttentionMode,
    ) -> Tensor:
        """Map physical state X -> whitened coordinates y = L_hat^T (X_F - mu_{b,F}) (0 on locked)."""
        b, n_e, t_len, d = x_phys.shape
        device, dtype = x_phys.device, x_phys.dtype
        with _fp32_autocast_disabled(device):
            res = (x_phys - mu_partial).float()
            y_out = torch.zeros_like(res)
            lock_cpu = hard_lock.detach().cpu().numpy()
            groups = self._groups_for_dim(d)

            for bi in range(b):
                for ni in range(n_e):
                    lk = lock_cpu[bi, ni]
                    if lk.all():
                        continue
                    for sl, stiff in groups:
                        plan = get_sobolev_plan(lk, attention_mode, stiff, device)
                        for seg in plan.segments:
                            r_f = res[bi, ni, seg.free_idx, sl]  # [|F|, D_g]
                            y_out[bi, ni, seg.free_idx, sl] = seg.l_hat_t @ r_f
            return y_out.to(dtype)

    def unwhiten(
        self,
        y_white: Tensor,
        mu_partial: Tensor,
        hard_lock: Tensor,
        attention_mode: AttentionMode,
        *,
        clean_ref: Tensor | None = None,
    ) -> Tensor:
        """Map whitened coordinates y -> physical state X = mu_b + L_hat^{-T} y (exact lock)."""
        b, n_e, t_len, d = y_white.shape
        device, dtype = y_white.device, y_white.dtype
        with _fp32_autocast_disabled(device):
            y_f = y_white.float()
            x_out = mu_partial.float().clone()
            lock_cpu = hard_lock.detach().cpu().numpy()
            groups = self._groups_for_dim(d)

            for bi in range(b):
                for ni in range(n_e):
                    lk = lock_cpu[bi, ni]
                    if lk.all():
                        continue
                    for sl, stiff in groups:
                        plan = get_sobolev_plan(lk, attention_mode, stiff, device)
                        for seg in plan.segments:
                            yf_seg = y_f[bi, ni, seg.free_idx, sl]
                            x_out[bi, ni, seg.free_idx, sl] = (
                                x_out[bi, ni, seg.free_idx, sl] + seg.l_hat_inv_t @ yf_seg
                            )
            x_out = x_out.to(dtype)
            if clean_ref is not None:
                x_out = torch.where(hard_lock.unsqueeze(-1), clean_ref, x_out)
            return x_out

    def solve_precision(
        self,
        grad_phys: Tensor,
        hard_lock: Tensor,
        attention_mode: AttentionMode = "bidirectional_evidence",
        *,
        obs_precision: Tensor | None = None,
    ) -> Tensor:
        """Compute exact generalized Sobolev natural gradient g_tilde = H_FF^{-1} g_F (exact 0 on locked).

        When `obs_precision` is provided, solves (A_FF + diag(lambda_F))^{-1} g_F so high-confidence
        observations stay stiffer while uncertain/free frames absorb physical corrections smoothly.
        """
        b, n_e, t_len, d = grad_phys.shape
        device = grad_phys.device
        has_soft = self._has_active_precision(obs_precision, hard_lock)
        with _fp32_autocast_disabled(device):
            g_f = grad_phys.float()
            out = torch.zeros_like(g_f)
            lock_cpu = hard_lock.detach().cpu().numpy()
            prec_f = obs_precision.float().clamp_min(0.0) if has_soft and obs_precision is not None else None
            groups = self._groups_for_dim(d)

            for bi in range(b):
                for ni in range(n_e):
                    lk = lock_cpu[bi, ni]
                    if lk.all():
                        continue
                    lk_t = hard_lock[bi, ni]
                    item_has_soft = prec_f is not None and bool((prec_f[bi, ni][~lk_t] > 1e-8).any().item())
                    for sl, stiff in groups:
                        plan = get_sobolev_plan(lk, attention_mode, stiff, device)
                        for seg in plan.segments:
                            gf_seg = g_f[bi, ni, seg.free_idx, sl]  # [|F|, D_g]
                            if item_has_soft and prec_f is not None:
                                p_free = prec_f[bi, ni, seg.free_idx]
                                if bool((p_free > 1e-8).any().item()):
                                    a_ff = seg.l_f.double() @ seg.l_f.double().T
                                    h_ff = 0.5 * (a_ff + a_ff.T) + torch.diag(p_free.double())
                                    l_h, info = torch.linalg.cholesky_ex(h_ff)
                                    if int(info.item()) != 0:
                                        l_h = torch.linalg.cholesky(
                                            h_ff + 1e-10 * torch.eye(h_ff.shape[0], device=device, dtype=torch.float64)
                                        )
                                    out[bi, ni, seg.free_idx, sl] = torch.cholesky_solve(
                                        gf_seg.double(), l_h, upper=False
                                    ).float()
                                    continue
                            out[bi, ni, seg.free_idx, sl] = torch.cholesky_solve(
                                gf_seg, seg.l_f, upper=False
                            )
            return out

    def exact_marginal_std(
        self,
        clean_ref: Tensor,
        hard_lock: Tensor,
        attention_mode: AttentionMode,
        *,
        obs_precision: Tensor | None = None,
    ) -> Tensor:
        """Compute true unfloored posterior marginal std w_exact = sqrt(diag(H_FF^{-1})) (0 on lock)."""
        b, n_e, t_len, d = clean_ref.shape
        bn = b * n_e
        device, dtype = clean_ref.device, clean_ref.dtype
        is_causal = attention_mode == "streaming_causal"
        with _fp32_autocast_disabled(device):
            lock_flat_cpu, prec_flat, prec_flat_cpu, mask_groups, soft_indices = self._partition_batch_masks(
                hard_lock, obs_precision
            )
            w_flat = torch.zeros((bn, t_len, d), device=device, dtype=torch.float32)
            free_mask_f = (~hard_lock.bool().reshape(bn, t_len)).float().unsqueeze(-1)
            groups = self._groups_for_dim(d)

            # Fast batched path for non-soft items
            for lk, flat_ids in mask_groups:
                all_items = len(flat_ids) == bn
                idx_t = None if all_items else torch.as_tensor(flat_ids, device=device, dtype=torch.long)
                for sl, stiff in groups:
                    if not _is_colored_stiffness(stiff):
                        if all_items:
                            w_flat[:, :, sl] = free_mask_f
                        else:
                            assert idx_t is not None
                            w_flat[idx_t, :, sl] = free_mask_f[idx_t]
                        continue
                    plan = get_sobolev_plan(lk, attention_mode, stiff, device)
                    for seg in plan.segments:
                        if seg.is_full_free:
                            if all_items:
                                w_flat[:, :, sl] = seg.marginal_std.view(1, -1, 1)
                            else:
                                assert idx_t is not None
                                w_flat[idx_t, :, sl] = seg.marginal_std.view(1, -1, 1)
                        else:
                            if all_items:
                                w_flat[:, seg.free_idx, sl] = seg.marginal_std.view(1, -1, 1)
                            else:
                                assert idx_t is not None
                                w_flat[idx_t.unsqueeze(1), seg.free_idx.unsqueeze(0), sl] = seg.marginal_std.view(
                                    1, -1, 1
                                )

            # Soft-observation items
            if soft_indices and prec_flat is not None and prec_flat_cpu is not None:
                for flat_i in soft_indices:
                    lk = lock_flat_cpu[flat_i]
                    for sl, stiff in groups:
                        plan = get_sobolev_plan(lk, attention_mode, stiff, device)
                        for seg in plan.segments:
                            p_free_np = prec_flat_cpu[flat_i, seg.free_np]
                            if bool((p_free_np > 1e-8).any()):
                                p_free = prec_flat[flat_i, seg.free_idx]
                                _, _, _, estd = _build_generalized_segment_ops(
                                    seg, p_free, stiff, device, causal=is_causal, obs_prec_free_np=p_free_np
                                )
                                w_flat[flat_i, seg.free_idx, sl] = estd.unsqueeze(-1)
                            else:
                                w_flat[flat_i, seg.free_idx, sl] = seg.marginal_std.unsqueeze(-1)

            return w_flat.reshape(b, n_e, t_len, d).to(dtype)

    def boundary_gate(
        self,
        clean_ref: Tensor,
        hard_lock: Tensor,
        attention_mode: AttentionMode,
        *,
        obs_precision: Tensor | None = None,
        kappa: float = 2.5,
    ) -> Tensor:
        """Parameter-free Sobolev boundary velocity gate g_seam = min(1, kappa * w_exact).

        Vanishes smoothly at hard-locked seams (exact 0 on lock, ~0.10 at d=1 under H^2+H^3)
        and naturally attenuates residual scale on high-precision soft observations without any 1/w division.
        """
        w_ex = self.exact_marginal_std(clean_ref, hard_lock, attention_mode, obs_precision=obs_precision)
        gate = torch.clamp(w_ex * float(kappa), min=0.0, max=1.0)
        return torch.where(hard_lock.bool().unsqueeze(-1), torch.zeros_like(gate), gate)

    def marginal_std(
        self,
        clean_ref: Tensor,
        hard_lock: Tensor,
        attention_mode: AttentionMode,
    ) -> Tensor:
        """Compute legacy floored Sobolev marginal std profile (kept for v1.3-v1.5 checkpoints)."""
        b, n_e, t_len, d = clean_ref.shape
        device, dtype = clean_ref.device, clean_ref.dtype
        with _fp32_autocast_disabled(device):
            w_out = torch.zeros((b, n_e, t_len, d), device=device, dtype=torch.float32)
            lock_cpu = hard_lock.detach().cpu().numpy()
            groups = self._groups_for_dim(d)
            for bi in range(b):
                for ni in range(n_e):
                    lk = lock_cpu[bi, ni]
                    if lk.all():
                        continue
                    for sl, stiff in groups:
                        plan = get_sobolev_plan(lk, attention_mode, stiff, device)
                        for seg in plan.segments:
                            # Convex variance floor (beta=0.06 -> min boundary std >= 0.245 while preserving exact unit mean variance!)
                            var_soft = 0.94 * (seg.marginal_std ** 2) + 0.06
                            w_out[bi, ni, seg.free_idx, sl] = torch.sqrt(var_soft).unsqueeze(-1)
            return w_out.to(dtype)

    def shape_noise(
        self,
        z_white: Tensor,
        hard_lock: Tensor,
        attention_mode: AttentionMode,
        *,
        obs_precision: Tensor | None = None,
        noise_scale: float = 1.0,
        white_mix: float = 0.0,
        z_white_hf: Tensor | None = None,
    ) -> Tensor:
        """Shape i.i.d. N(0, I) noise z into exact GMRF posterior perturbation eps = scale * M z.

        - Under `streaming_causal`: M is STRICTLY LOWER-TRIANGULAR (zero future leakage!).
        - Under `bidirectional_evidence`: M = H_FF^{-1/2} is EXACTLY SYMMETRIC across seams.
        - Exact 0.0 on all `hard_lock` frames; Cov(eps_F) = noise_scale^2 * H_FF^{-1}.
        - When `white_mix` (gamma in (0, 1)) > 0: blends sqrt(1-gamma)*M*z + sqrt(gamma)*diag(w_exact)*z_hf
          on colored Sobolev groups to prevent high-frequency SNR inversion while preserving exact
          per-frame marginal variance w_exact^2, exact causality, and exact 0.0 on locked frames.
        """
        b, n_e, t_len, d = z_white.shape
        bn = b * n_e
        device, dtype = z_white.device, z_white.dtype
        scale = float(noise_scale)
        gamma = max(0.0, min(1.0, float(white_mix)))
        c_sob = math.sqrt(max(0.0, 1.0 - gamma))
        c_wht = math.sqrt(gamma)
        is_causal = attention_mode == "streaming_causal"
        with _fp32_autocast_disabled(device):
            lock_flat_cpu, prec_flat, prec_flat_cpu, mask_groups, soft_indices = self._partition_batch_masks(
                hard_lock, obs_precision
            )
            z_flat = z_white.float().reshape(bn, t_len, d)
            z_hf_flat = (
                z_white_hf.float().reshape(bn, t_len, d) if (gamma > 0.0 and z_white_hf is not None) else None
            )
            eps_flat = torch.zeros_like(z_flat)
            free_mask_f = (~hard_lock.bool().reshape(bn, t_len)).float().unsqueeze(-1)
            groups = self._groups_for_dim(d)

            # Fast batched path: identical hard_lock masks share one cuBLAS GEMM
            for lk, flat_ids in mask_groups:
                all_items = len(flat_ids) == bn
                idx_t = None if all_items else torch.as_tensor(flat_ids, device=device, dtype=torch.long)
                for sl, stiff in groups:
                    is_colored = _is_colored_stiffness(stiff)
                    if not is_colored:
                        # Pure H^0 white group: noise_op = I on free frames, 0 on locked frames
                        if all_items:
                            eps_flat[:, :, sl] = (scale * z_flat[:, :, sl]) * free_mask_f
                        else:
                            assert idx_t is not None
                            eps_flat[idx_t, :, sl] = (scale * z_flat[idx_t, :, sl]) * free_mask_f[idx_t]
                        continue

                    use_mix = (gamma > 0.0) and (z_hf_flat is not None)
                    plan = get_sobolev_plan(lk, attention_mode, stiff, device)
                    for seg in plan.segments:
                        if seg.is_full_free:
                            zf_seg = z_flat[:, :, sl] if all_items else z_flat[idx_t, :, sl]  # type: ignore[index]
                            if use_mix:
                                zh_seg = (
                                    z_hf_flat[:, :, sl] if all_items else z_hf_flat[idx_t, :, sl]  # type: ignore[index]
                                )
                                val = scale * (
                                    c_sob * torch.matmul(seg.noise_op, zf_seg)
                                    + c_wht * (seg.marginal_std.view(1, -1, 1) * zh_seg)
                                )
                            else:
                                val = torch.matmul(scale * seg.noise_op, zf_seg)
                            if all_items:
                                eps_flat[:, :, sl] = val
                            else:
                                assert idx_t is not None
                                eps_flat[idx_t, :, sl] = val
                        else:
                            if all_items:
                                zf_seg = z_flat[:, seg.free_idx, sl]
                            else:
                                assert idx_t is not None
                                zf_seg = z_flat[idx_t.unsqueeze(1), seg.free_idx.unsqueeze(0), sl]
                            if use_mix:
                                if all_items:
                                    zh_seg = z_hf_flat[:, seg.free_idx, sl]  # type: ignore[index]
                                else:
                                    assert idx_t is not None
                                    zh_seg = z_hf_flat[idx_t.unsqueeze(1), seg.free_idx.unsqueeze(0), sl]  # type: ignore[index]
                                val = scale * (
                                    c_sob * torch.matmul(seg.noise_op, zf_seg)
                                    + c_wht * (seg.marginal_std.view(1, -1, 1) * zh_seg)
                                )
                            else:
                                val = torch.matmul(scale * seg.noise_op, zf_seg)
                            if all_items:
                                eps_flat[:, seg.free_idx, sl] = val
                            else:
                                assert idx_t is not None
                                eps_flat[idx_t.unsqueeze(1), seg.free_idx.unsqueeze(0), sl] = val

            # Soft-observation items (sparse subset of batch)
            if soft_indices and prec_flat is not None and prec_flat_cpu is not None:
                for flat_i in soft_indices:
                    lk = lock_flat_cpu[flat_i]
                    for sl, stiff in groups:
                        is_colored = _is_colored_stiffness(stiff)
                        use_mix = (gamma > 0.0) and is_colored and (z_hf_flat is not None)
                        plan = get_sobolev_plan(lk, attention_mode, stiff, device)
                        for seg in plan.segments:
                            zf_seg = z_flat[flat_i, seg.free_idx, sl]
                            p_free_np = prec_flat_cpu[flat_i, seg.free_np]
                            if bool((p_free_np > 1e-8).any()):
                                p_free = prec_flat[flat_i, seg.free_idx]
                                _, _, nop, estd = _build_generalized_segment_ops(
                                    seg, p_free, stiff, device, causal=is_causal, obs_prec_free_np=p_free_np
                                )
                                if use_mix:
                                    zh_seg = z_hf_flat[flat_i, seg.free_idx, sl]  # type: ignore[index]
                                    eps_flat[flat_i, seg.free_idx, sl] = scale * (
                                        c_sob * (nop @ zf_seg) + c_wht * (estd.unsqueeze(-1) * zh_seg)
                                    )
                                else:
                                    eps_flat[flat_i, seg.free_idx, sl] = (scale * nop) @ zf_seg
                                continue
                            if use_mix:
                                zh_seg = z_hf_flat[flat_i, seg.free_idx, sl]  # type: ignore[index]
                                eps_flat[flat_i, seg.free_idx, sl] = scale * (
                                    c_sob * (seg.noise_op @ zf_seg)
                                    + c_wht * (seg.marginal_std.unsqueeze(-1) * zh_seg)
                                )
                            else:
                                eps_flat[flat_i, seg.free_idx, sl] = (scale * seg.noise_op) @ zf_seg

            return eps_flat.reshape(b, n_e, t_len, d).to(dtype)

    def sample_prior_noise(
        self,
        clean_ref: Tensor,
        hard_lock: Tensor,
        attention_mode: AttentionMode,
        *,
        obs_precision: Tensor | None = None,
        noise_scale: float = 1.0,
        white_mix: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Draw exact GMRF posterior perturbation eps ~ N(0, scale^2 * H_FF^{-1}) with optional HF white floor."""
        z = torch.randn(
            clean_ref.shape,
            device=clean_ref.device,
            dtype=torch.float32,
            generator=generator,
        )
        z_hf = (
            torch.randn(
                clean_ref.shape,
                device=clean_ref.device,
                dtype=torch.float32,
                generator=generator,
            )
            if float(white_mix) > 0.0
            else None
        )
        return self.shape_noise(
            z,
            hard_lock,
            attention_mode,
            obs_precision=obs_precision,
            noise_scale=noise_scale,
            white_mix=white_mix,
            z_white_hf=z_hf,
        ).to(clean_ref.dtype)
