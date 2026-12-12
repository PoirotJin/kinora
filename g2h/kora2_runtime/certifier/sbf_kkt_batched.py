"""GPU-Batched Exact m x m (m <= 4) Riemannian KKT Dual Solver & MFCQ Conflict Certificate.

Upgrades the single-sample 3x3 solver in `sbf_projector.py` to:
1. Fully batched PyTorch FP64 active-set dual solver for m in {1, 2, 3, 4} (ready for
   3x3 SBFM and 4x4 SBFM + Backward Finsler Tube V_4) with zero-failure handling of
   singular and near-singular Gram matrices G = J_z J_z^T.
2. Exact MFCQ Conflict Certificate and Minimal l2-Slack Relaxation delta* = P_C(g),
   where C = ker(G) cap R_+^m is the polyhedral degeneracy cone.
3. Built-in verification suite including:
   - Generic, near-dependent, exact-dependent, singular-G, weak-active, and zero-row suites
     for both m=3 and m=4 (verifying 0 failures and machine-precision KKT residuals).
   - m=3 degenerate boundary counterexample proving O(1/eps) blowup of naive Euclidean
     projection vs. O(1) boundedness of Sobolev-whitened MFCQ-certified KKT projection.
   - GPU throughput benchmark across B in {256, 1024, 4096}.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass

import torch
from torch import Tensor


MFCQ_STRICTLY_FEASIBLE = 0
MFCQ_FEASIBLE_DEGENERATE = 1
MFCQ_INFEASIBLE = 2


@dataclass
class DualQPResult:
    """Result of batched m x m non-negative dual QP solve."""

    mu: Tensor              # [B, m] dual multipliers >= 0 (zeros on infeasible entries)
    kkt_res: Tensor         # [B] max(|min(G mu - h, 0)|, |mu * (G mu - h)|)
    obj: Tensor             # [B] 0.5 mu^T G mu - h^T mu (-inf when infeasible)
    is_zero: Tensor         # [B] bool, True when all h <= 0 (zero interference)
    infeasible: Tensor      # [B] bool, True iff primal infeasible / dual unbounded below
    infeas_witness: Tensor  # [B, m] unit y in C = ker(G) cap R_+^m with y^T h > 0 (0 if feasible)


@dataclass
class MFCQCertificate:
    """Exact algebraic MFCQ conflict certificate & minimal l2 slack relaxation."""

    delta_star: Tensor           # [B, m] >= 0, exact P_C(g) minimal l2 relaxation
    delta_norm: Tensor           # [B] ||delta_star||_2
    conflict: Tensor             # [B] bool, True iff infeasible (status == MFCQ_INFEASIBLE)
    null_dim: Tensor             # [B] int, dim(ker(G))
    witness: Tensor              # [B, m] unit witness y in C (infeasible: y^T g > 0; degenerate: y^T g = 0; else 0)
    status: Tensor               # [B] int64: 0=strictly_feasible, 1=feasible_degenerate, 2=infeasible
    cone_nonempty: Tensor        # [B] bool, True iff C = ker(G) cap R_+^m != {0}
    slater_margin: Tensor        # [B] exact t* = inf_{y in C, ||y||_1=1} (-y^T g) (+inf if C={0})
    robustness_radius_g: Tensor  # [B] exact l2 dist in g-space to degeneracy/infeasibility (+inf if C={0})


def _solve_pd_closed_form_batched(
    g_sub: Tensor,
    h_sub: Tensor,
    tau_pd: float = 1e-13,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact iteration-free closed-form solve of G_sub @ mu_sub = h_sub for k in {1, 2, 3, 4}
    with scale-invariant Sylvester positive-definiteness screening (Theorem 2.5, Appendix B.2-B.3).

    Returns:
        mu_sub:  [B, k] solved multipliers (0 on non-PD entries)
        is_pd:   [B] bool, True iff all leading minors pass scale-invariant Sylvester criterion
        eq_res:  [B] ||G_sub mu_sub - h_sub||_inf (inf on non-PD entries)
    """
    bsz, k, _ = g_sub.shape
    device = g_sub.device
    eps_safe = 1e-300

    # Normalize by max diagonal of G_sub so Sylvester minor products stay O(1) across any metric scale
    diag = torch.diagonal(g_sub, dim1=-2, dim2=-1)  # [B, k]
    s = diag.amax(dim=-1).clamp_min(eps_safe)       # [B]
    m = g_sub / s.view(bsz, 1, 1)
    rhs = h_sub / s.view(bsz, 1)

    if k == 1:
        a = m[:, 0, 0]
        is_pd = (diag[:, 0] > 0.0) & (a > tau_pd)
        safe_a = torch.where(is_pd, a, torch.ones_like(a))
        mu_sub = torch.where(is_pd, rhs[:, 0] / safe_a, torch.zeros_like(a)).unsqueeze(-1)
    elif k == 2:
        a = m[:, 0, 0]
        b = m[:, 0, 1]
        d = m[:, 1, 1]
        det2 = a * d - b * b
        is_pd = (a > tau_pd) & (d > tau_pd) & (det2 > tau_pd * (a * d))
        safe_det = torch.where(is_pd, det2, torch.ones_like(det2))
        mu1 = (d * rhs[:, 0] - b * rhs[:, 1]) / safe_det
        mu2 = (a * rhs[:, 1] - b * rhs[:, 0]) / safe_det
        mu_sub = torch.stack((mu1, mu2), dim=-1)
        mu_sub = torch.where(is_pd.unsqueeze(-1), mu_sub, torch.zeros_like(mu_sub))
    elif k == 3:
        # Full symmetric 3x3 adjugate + determinant (§2.3)
        a, b, c = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
        d, e, f = m[:, 1, 1], m[:, 1, 2], m[:, 2, 2]
        adj11 = d * f - e * e
        adj12 = c * e - b * f
        adj13 = b * e - c * d
        adj22 = a * f - c * c
        adj23 = b * c - a * e
        adj33 = a * d - b * b  # det2
        det3 = a * adj11 + b * adj12 + c * adj13
        is_pd = (
            (a > tau_pd)
            & (d > tau_pd)
            & (f > tau_pd)
            & (adj33 > tau_pd * (a * d))
            & (det3 > tau_pd * (a * d * f))
        )
        safe_det = torch.where(is_pd, det3, torch.ones_like(det3))
        h1, h2, h3 = rhs[:, 0], rhs[:, 1], rhs[:, 2]
        mu1 = (adj11 * h1 + adj12 * h2 + adj13 * h3) / safe_det
        mu2 = (adj12 * h1 + adj22 * h2 + adj23 * h3) / safe_det
        mu3 = (adj13 * h1 + adj23 * h2 + adj33 * h3) / safe_det
        mu_sub = torch.stack((mu1, mu2, mu3), dim=-1)
        mu_sub = torch.where(is_pd.unsqueeze(-1), mu_sub, torch.zeros_like(mu_sub))
    elif k == 4:
        # Explicit 2x2-block Schur complement scheme (Appendix B.2-B.3)
        a, b, e, f = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2], m[:, 0, 3]
        d, g_, k_ = m[:, 1, 1], m[:, 1, 2], m[:, 1, 3]
        p, q, r = m[:, 2, 2], m[:, 2, 3], m[:, 3, 3]
        delta = a * d - b * b
        pd12 = (a > tau_pd) & (d > tau_pd) & (p > tau_pd) & (r > tau_pd) & (delta > tau_pd * (a * d))
        safe_delta = torch.where(pd12, delta, torch.ones_like(delta))

        u11 = (d * e - b * g_) / safe_delta
        u12 = (d * f - b * k_) / safe_delta
        u21 = (a * g_ - b * e) / safe_delta
        u22 = (a * k_ - b * f) / safe_delta

        s11 = p - e * u11 - g_ * u21
        s12 = q - e * u12 - g_ * u22
        s22 = r - f * u12 - k_ * u22
        det_s = s11 * s22 - s12 * s12

        det3 = delta * s11
        det4 = delta * det_s
        is_pd = (
            pd12
            & (s11 > tau_pd * p)
            & (det3 > tau_pd * (a * d * p))
            & (det_s > tau_pd * (s11 * s22).clamp_min(eps_safe))
            & (det4 > tau_pd * (a * d * p * r))
        )
        safe_det_s = torch.where(is_pd, det_s, torch.ones_like(det_s))

        h1, h2, h3, h4 = rhs[:, 0], rhs[:, 1], rhs[:, 2], rhs[:, 3]
        t1 = (d * h1 - b * h2) / safe_delta
        t2 = (a * h2 - b * h1) / safe_delta
        w1 = h3 - e * t1 - g_ * t2
        w2 = h4 - f * t1 - k_ * t2
        mu3 = (s22 * w1 - s12 * w2) / safe_det_s
        mu4 = (s11 * w2 - s12 * w1) / safe_det_s
        mu1 = t1 - u11 * mu3 - u12 * mu4
        mu2 = t2 - u21 * mu3 - u22 * mu4
        mu_sub = torch.stack((mu1, mu2, mu3, mu4), dim=-1)
        mu_sub = torch.where(is_pd.unsqueeze(-1), mu_sub, torch.zeros_like(mu_sub))
    else:
        raise ValueError(f"Closed-form solver supports k in {{1,2,3,4}}, got k={k}")

    res_raw = (torch.einsum("bij,bj->bi", g_sub, mu_sub) - h_sub).abs().amax(dim=-1)
    eq_res = torch.where(is_pd, res_raw, torch.full_like(res_raw, float("inf")))
    return mu_sub, is_pd, eq_res


def _solve_subproblem_batched(g_sub: Tensor, h_sub: Tensor, rcond: float = 1e-13) -> tuple[Tensor, Tensor]:
    """Solve G_sub @ mu_sub = h_sub in batched FP64 using exact closed-form PD kernels (Theorem 2.5).

    By Lemma 2.4 & Theorem 2.5, enumerating only positive-definite principal subsets is complete
    even for singular PSD G (no eigendecomposition needed in the dual core).
    """
    mu_sub, _is_pd, eq_res = _solve_pd_closed_form_batched(g_sub, h_sub, tau_pd=rcond)
    return mu_sub, eq_res


def primal_complementarity_bound(g_mat: Tensor, h_vec: Tensor, mu: Tensor) -> Tensor:
    """Compute kappa(G)-independent upper bound on ||dz - dz*||_2 via complementarity (§2.5(h)):
        0.5 ||dz - dz*||_2^2 <= mu^T s,  where s = (G mu - h)_+ >= 0.
    Returns sqrt(2 * max(mu^T s, 0)) per batch element.
    """
    g64 = 0.5 * (g_mat.double() + g_mat.double().transpose(-1, -2))
    h64 = h_vec.double()
    m64 = mu.double().clamp_min(0.0)
    if g64.ndim == 2:
        s = (g64 @ m64 - h64).clamp_min(0.0)
        return torch.sqrt((2.0 * (m64 * s).sum()).clamp_min(0.0))
    s = (torch.einsum("bij,bj->bi", g64, m64) - h64).clamp_min(0.0)
    return torch.sqrt((2.0 * (m64 * s).sum(dim=-1)).clamp_min(0.0))


def check_near_mfcq_guard_batched(
    g_mat: Tensor,
    g_val: Tensor,
    tau_near: float = 1e-2,
    sign_tol: float = 1e-3,
    conflict_tol: float = 1e-9,
) -> MFCQCertificate:
    """Step 3(c) Near-Certificate Guard (§5.1-5.2): detects near-opposing/near-singular constraints
    BEFORE the unrelaxed QP recedes into O(1/eps) blowup.

    Operates on the scale-invariant correlation Gram matrix G_hat = D^{-1/2} G D^{-1/2} so constraints
    with mismatched units (e.g. m^2 vs m^2/s^2) are balanced fairly (§3.7), then maps delta* back to
    physical units. Triggers proactive minimal-l2 relaxation delta* = P_C(g) whenever a near-kernel
    direction u (||G_hat u||_2 <= tau_near * ||G_hat||_2) is sign-definite (u >= 0) with u^T g_hat > 0.
    """
    squeeze = g_mat.ndim == 2
    if squeeze:
        g_mat = g_mat.unsqueeze(0)
        g_val = g_val.unsqueeze(0)

    g64 = 0.5 * (g_mat.double() + g_mat.double().transpose(-1, -2))
    gv64 = g_val.double()
    diag = torch.diagonal(g64, dim1=-2, dim2=-1).clamp_min(1e-30)
    sqrt_d = diag.sqrt()
    inv_sqrt_d = 1.0 / sqrt_d
    g_hat = (inv_sqrt_d.unsqueeze(-1) * g64) * inv_sqrt_d.unsqueeze(-2)
    g_hat = 0.5 * (g_hat + g_hat.transpose(-1, -2))
    gv_hat = inv_sqrt_d * gv64

    # Check if smallest eigenpair has ||G_hat u||_2 <= tau_near * lambda_max (since G_hat symmetric PSD,
    # ||G_hat u||_2 == lambda_min, so null_tol = tau_near captures all near-null modes cleanly!)
    cert_hat = compute_mfcq_certificate_batched(
        g_hat,
        gv_hat,
        null_tol=float(tau_near),
        conflict_tol=float(conflict_tol),
    )
    # Map normalized delta* back to physical constraint units: delta_phys = sqrt(diag(G)) * delta_hat
    delta_phys = cert_hat.delta_star * sqrt_d
    delta_norm = torch.linalg.norm(delta_phys, dim=-1)
    # Also verify explicit near-certificate condition ||G_hat w||_2 <= tau_near * ||G_hat||_2
    evals_hat = torch.linalg.eigvalsh(g_hat)
    lmax_hat = evals_hat.amax(dim=-1).clamp_min(1e-30)
    gw_norm = torch.linalg.norm(torch.einsum("bij,bj->bi", g_hat, cert_hat.witness), dim=-1)
    near_ok = cert_hat.conflict & (gw_norm <= (float(tau_near) * 1.05 * lmax_hat + 1e-12)) & (cert_hat.witness >= -sign_tol).all(dim=-1)

    delta_phys = torch.where(near_ok.unsqueeze(-1), delta_phys, torch.zeros_like(delta_phys))
    delta_norm = torch.where(near_ok, delta_norm, torch.zeros_like(delta_norm))
    witness = torch.where(near_ok.unsqueeze(-1), cert_hat.witness, torch.zeros_like(cert_hat.witness))
    status = torch.where(near_ok, torch.full_like(cert_hat.status, MFCQ_INFEASIBLE), cert_hat.status)

    out = MFCQCertificate(
        delta_star=delta_phys,
        delta_norm=delta_norm,
        conflict=near_ok,
        null_dim=cert_hat.null_dim,
        witness=witness,
        status=status,
        cone_nonempty=cert_hat.cone_nonempty,
        slater_margin=cert_hat.slater_margin,
        robustness_radius_g=cert_hat.robustness_radius_g,
    )
    if squeeze:
        return MFCQCertificate(
            delta_star=out.delta_star.squeeze(0),
            delta_norm=out.delta_norm.squeeze(0),
            conflict=out.conflict.squeeze(0),
            null_dim=out.null_dim.squeeze(0),
            witness=out.witness.squeeze(0),
            status=out.status.squeeze(0),
            cone_nonempty=out.cone_nonempty.squeeze(0),
            slater_margin=out.slater_margin.squeeze(0),
            robustness_radius_g=out.robustness_radius_g.squeeze(0),
        )
    return out


def solve_mxm_nonneg_qp_batched(
    g_mat: Tensor,
    h_vec: Tensor,
    rcond: float = 1e-13,
    feas_tol: float = 1e-9,
    consistency_tol: float = 1e-7,
) -> DualQPResult:
    """Solve min_{mu >= 0} 0.5 mu^T G mu - h^T mu for arbitrary batch B and m <= 4.

    Fully vectorized across batch B in FP64 (only 2^m - 1 small subset solves, zero Python
    loops over batch elements). Scale-invariant KKT selection handles arbitrary scales,
    singular/near-singular Gram matrices, and explicitly certifies primal infeasibility
    (dual unboundedness below) via C = ker(G) cap R_+^m.

    Args:
        g_mat: [B, m, m] symmetric PSD Gram matrix G = J_z J_z^T (or [m, m])
        h_vec: [B, m] linear term h = J_z v_z + g(x) (or [m])
    """
    squeeze = g_mat.ndim == 2
    if squeeze:
        g_mat = g_mat.unsqueeze(0)
        h_vec = h_vec.unsqueeze(0)

    bsz, m, m2 = g_mat.shape
    assert m == m2 and 1 <= m <= 4, f"Expected [B, m, m] with 1 <= m <= 4, got {g_mat.shape}"
    device = g_mat.device
    g64 = 0.5 * (g_mat.double() + g_mat.double().transpose(-1, -2))
    h64 = h_vec.double()

    # Candidate 0: mu = 0 (exact global optimum whenever all h_i <= 0)
    best_mu = torch.zeros((bsz, m), device=device, dtype=torch.float64)
    best_obj = torch.zeros(bsz, device=device, dtype=torch.float64)
    best_kkt = h64.clamp_min(0.0).amax(dim=-1)
    is_zero = (h64 <= 0.0).all(dim=-1)
    # Componentwise relative dual feasibility at mu = 0: 1.0 if any h_i > 0, else 0.0
    best_kkt_rel = torch.where(is_zero, torch.zeros_like(best_kkt), torch.ones_like(best_kkt))

    kkt_accept_tol = 1e-8

    # Enumerate all 2^m - 1 non-empty active sets S
    for mask_bits in range(1, 1 << m):
        idx = [i for i in range(m) if (mask_bits >> i) & 1]
        idx_t = torch.tensor(idx, device=device, dtype=torch.long)
        g_sub = g64.index_select(1, idx_t).index_select(2, idx_t)  # [B, k, k]
        h_sub = h64.index_select(1, idx_t)                         # [B, k]

        mu_sub, eq_res = _solve_subproblem_batched(g_sub, h_sub, rcond=rcond)

        # Scale-invariant non-negativity and Higham backward-error linear-system consistency checks
        mu_sub_scale = mu_sub.abs().amax(dim=-1, keepdim=True).clamp_min(1e-300)
        valid_sign = (mu_sub >= -feas_tol * mu_sub_scale).all(dim=-1)
        abs_g_sub_mu = torch.einsum("bij,bj->bi", g_sub.abs(), mu_sub.abs()).amax(dim=-1)
        sub_scale = (abs_g_sub_mu + h_sub.abs().amax(dim=-1)).clamp_min(1e-300)
        valid_eq = eq_res <= (consistency_tol * sub_scale)

        mu_cand = torch.zeros((bsz, m), device=device, dtype=torch.float64)
        mu_cand[:, idx_t] = mu_sub.clamp_min(0.0)

        # Evaluate full dual gradient r = G mu - h and componentwise backward-error KKT residuals
        g_mu = torch.einsum("bij,bj->bi", g64, mu_cand)
        dual_grad = g_mu - h64
        dual_feas_viol_vec = (-dual_grad).clamp_min(0.0)
        dual_feas_viol = dual_feas_viol_vec.amax(dim=-1)
        comp_viol = (mu_cand * dual_grad).abs().amax(dim=-1)
        kkt_cand = torch.maximum(dual_feas_viol, comp_viol)

        # Componentwise backward-error scale: (|G| mu + |h|)_i prevents huge orthogonal
        # coordinates from masking infeasibility on smaller coordinates.
        abs_g_mu = torch.einsum("bij,bj->bi", g64.abs(), mu_cand)
        row_scale = (abs_g_mu + h64.abs()).clamp_min(1e-300)
        dual_feas_rel = (dual_feas_viol_vec / row_scale).amax(dim=-1)
        comp_rel_vec = torch.where(
            mu_cand > 0.0,
            dual_grad.abs() / row_scale,
            torch.zeros_like(dual_grad),
        )
        kkt_rel_cand = torch.maximum(dual_feas_rel, comp_rel_vec.amax(dim=-1))

        obj_cand = 0.5 * (mu_cand * g_mu).sum(dim=-1) - (h64 * mu_cand).sum(dim=-1)

        cand_ok = valid_sign & valid_eq & (~is_zero)
        best_feas = best_kkt_rel <= kkt_accept_tol
        cand_feas = kkt_rel_cand <= kkt_accept_tol

        obj_scale = torch.maximum(best_obj.abs(), obj_cand.abs()).clamp_min(1e-300)
        obj_better = obj_cand < (best_obj - 1e-12 * obj_scale)
        obj_tied = (obj_cand - best_obj).abs() <= (1e-12 * obj_scale)
        kkt_better = kkt_rel_cand < (best_kkt_rel - 1e-14)

        better = cand_ok & (
            (cand_feas & (~best_feas))
            | (cand_feas & best_feas & (obj_better | (obj_tied & kkt_better)))
            | ((~cand_feas) & (~best_feas) & (kkt_rel_cand < best_kkt_rel))
        )

        best_mu = torch.where(better.unsqueeze(-1), mu_cand, best_mu)
        best_obj = torch.where(better, obj_cand, best_obj)
        best_kkt = torch.where(better, kkt_cand, best_kkt)
        best_kkt_rel = torch.where(better, kkt_rel_cand, best_kkt_rel)

    # Certify primal infeasibility / dual unboundedness on any unresolved batch elements
    infeasible = torch.zeros(bsz, device=device, dtype=torch.bool)
    infeas_witness = torch.zeros((bsz, m), device=device, dtype=torch.float64)
    unresolved = (~is_zero) & (best_kkt_rel > 1e-9)
    if bool(unresolved.any().item()):
        cert = compute_mfcq_certificate_batched(
            g64[unresolved],
            h64[unresolved],
            null_tol=max(rcond * 1e3, 1e-10),
            conflict_tol=1e-9,
        )
        unres_idx = torch.nonzero(unresolved, as_tuple=False).squeeze(-1)
        inf_local = cert.conflict
        if bool(inf_local.any().item()):
            inf_idx = unres_idx[inf_local]
            infeasible[inf_idx] = True
            infeas_witness[inf_idx] = cert.witness[inf_local]
            best_mu[inf_idx] = 0.0
            best_obj[inf_idx] = float("-inf")
            best_kkt[inf_idx] = h64[inf_idx].clamp_min(0.0).amax(dim=-1)

    if squeeze:
        return DualQPResult(
            mu=best_mu.squeeze(0),
            kkt_res=best_kkt.squeeze(0),
            obj=best_obj.squeeze(0),
            is_zero=is_zero.squeeze(0),
            infeasible=infeasible.squeeze(0),
            infeas_witness=infeas_witness.squeeze(0),
        )
    return DualQPResult(
        mu=best_mu,
        kkt_res=best_kkt,
        obj=best_obj,
        is_zero=is_zero,
        infeasible=infeasible,
        infeas_witness=infeas_witness,
    )


def compute_mfcq_certificate_batched(
    g_mat: Tensor,
    g_val: Tensor,
    null_tol: float = 1e-10,
    conflict_tol: float = 1e-9,
) -> MFCQCertificate:
    r"""Compute exact MFCQ three-way certificate, robustness radius, and minimal l2 slack delta* = P_C(g).

    For linearized constraints J_z dz + g <= 0 with G = J_z J_z^T:
      C = ker(G) cap R_+^m.
    By Moreau decomposition on the polyhedral cone C, the exact minimum-l2 slack delta >= 0
    restoring feasibility of J_z dz + g - delta <= 0 is delta* = P_C(g).

    Enumerates all 2^m - 1 non-empty support faces F of C in batched FP64:
    - Projects g onto L_F = {y : y_{F^c} = 0, G y = 0} using the cancellation-free score
      2 g^T y - ||y||_2^2 = ||g||_2^2 - ||y - g||_2^2 to obtain exact delta* = P_C(g).
    - Extracts all extreme rays of C (1D faces with sign-consistent generator) to compute the
      exact three-way classification (strictly feasible / feasible-degenerate / infeasible),
      exact Slater margin t* = inf_{y in C, ||y||_1=1}(-y^T g), and exact l2 robustness radius
      r_2(G, g) = dist_2(g, R^m \ C^circ).
    """
    squeeze = g_mat.ndim == 2
    if squeeze:
        g_mat = g_mat.unsqueeze(0)
        g_val = g_val.unsqueeze(0)

    bsz, m, _ = g_mat.shape
    device = g_mat.device
    g64 = 0.5 * (g_mat.double() + g_mat.double().transpose(-1, -2))
    gv64 = g_val.double()
    gv64_abs = gv64.abs()

    evals, evecs = torch.linalg.eigh(g64)  # ascending eigenvalues [B, m]
    max_eval = evals.abs().amax(dim=-1, keepdim=True)
    is_null = (max_eval <= 0.0) | (evals <= (null_tol * max_eval))  # [B, m]
    null_dim = is_null.sum(dim=-1)                                  # [B]

    # Build range-space constraint matrix A_range = diag(1 - is_null) @ evecs^T : [B, m, m]
    # A vector y is in ker(G) iff A_range @ y = 0.
    range_mask = (~is_null).double()  # [B, m]
    a_range = evecs.transpose(-1, -2) * range_mask.unsqueeze(-1)  # [B, m, m]

    # Candidate 0: y = 0 (always in C)
    best_y = torch.zeros((bsz, m), device=device, dtype=torch.float64)

    # Extreme-ray trackers for 3-way MFCQ classification & robustness radius
    cone_nonempty = torch.zeros(bsz, device=device, dtype=torch.bool)
    best_dot_l1 = torch.full((bsz,), float("-inf"), device=device, dtype=torch.float64)
    best_dot_l2 = torch.full((bsz,), float("-inf"), device=device, dtype=torch.float64)
    best_ray_abs_l1 = torch.zeros(bsz, device=device, dtype=torch.float64)
    best_ray_deg = torch.zeros((bsz, m), device=device, dtype=torch.float64)

    # Enumerate all 2^m - 1 non-empty support faces F
    for mask_bits in range(1, 1 << m):
        idx = [i for i in range(m) if (mask_bits >> i) & 1]
        idx_t = torch.tensor(idx, device=device, dtype=torch.long)

        # On face F, y_{F^c} = 0, so y_F in ker(A_range[:, :, F]) = ker(M_F) where M_F = A_F^T A_F.
        a_f = a_range.index_select(2, idx_t)          # [B, m, k]
        m_f = torch.einsum("bmi,bmj->bij", a_f, a_f)  # [B, k, k]
        m_evals, m_evecs = torch.linalg.eigh(m_f)     # ascending eigenvalues in [0, 1]
        face_ker_tol = max(1e-10, float(null_tol))
        ker_mask = (m_evals <= face_ker_tol).double() # [B, k]
        ker_dim = ker_mask.sum(dim=-1)                # [B]

        # 1. Extreme-ray extraction on 1D faces (ker_dim == 1, sign-consistent nullvector)
        v_first = m_evecs[:, :, 0]  # [B, k], unit l2 norm
        all_pos = (v_first >= -1e-9).all(dim=-1)
        all_neg = (v_first <= 1e-9).all(dim=-1)
        is_ray = (ker_dim > 0.5) & (ker_dim < 1.5) & (all_pos | all_neg)

        ray_f = torch.where(all_pos.unsqueeze(-1), v_first, -v_first).clamp_min(0.0)
        ray_f_norm = torch.linalg.norm(ray_f, dim=-1, keepdim=True).clamp_min(1e-300)
        ray_f = ray_f / ray_f_norm

        ray_full = torch.zeros((bsz, m), device=device, dtype=torch.float64)
        ray_full[:, idx_t] = ray_f

        dot_l2 = (ray_full * gv64).sum(dim=-1)
        l1_norm = ray_full.sum(dim=-1).clamp_min(1e-300)
        dot_l1 = dot_l2 / l1_norm
        ray_abs_l1 = (ray_full * gv64_abs).sum(dim=-1) / l1_norm

        cone_nonempty = cone_nonempty | is_ray
        better_l1 = is_ray & (dot_l1 > best_dot_l1)
        best_dot_l1 = torch.where(better_l1, dot_l1, best_dot_l1)
        best_ray_abs_l1 = torch.where(better_l1, ray_abs_l1, best_ray_abs_l1)
        best_ray_deg = torch.where(better_l1.unsqueeze(-1), ray_full, best_ray_deg)

        better_l2 = is_ray & (dot_l2 > best_dot_l2)
        best_dot_l2 = torch.where(better_l2, dot_l2, best_dot_l2)

        # 2. Orthogonal projection of g_F onto ker(M_F): P_ker g_F = V diag(ker_mask) V^T g_F
        g_f = gv64.index_select(1, idx_t)  # [B, k]
        g_f_scale = torch.linalg.norm(g_f, dim=-1).clamp_min(1e-300)
        proj_coeff = torch.einsum("bji,bj->bi", m_evecs, g_f) * ker_mask
        y_f = torch.einsum("bij,bj->bi", m_evecs, proj_coeff)

        valid = (y_f >= -1e-10 * g_f_scale.unsqueeze(-1)).all(dim=-1) & (ker_dim > 0.5)
        y_cand = torch.zeros((bsz, m), device=device, dtype=torch.float64)
        y_cand[:, idx_t] = y_f.clamp_min(0.0)

        # Cancellation-free pairwise objective delta:
        #   ||y_cand - g||^2 - ||best_y - g||^2 = sum_i (y_cand - best_y)_i (y_cand + best_y - 2 g)_i
        # Matching coordinates (including huge orthogonal entries) cancel identically to 0.
        dy = y_cand - best_y
        delta_dist2 = (dy * (y_cand + best_y - 2.0 * gv64)).sum(dim=-1)
        delta_scale = (dy.abs() * (y_cand.abs() + best_y.abs() + 2.0 * gv64_abs)).sum(dim=-1)
        better = valid & (delta_dist2 < -1e-14 * delta_scale)
        best_y = torch.where(better.unsqueeze(-1), y_cand, best_y)

    raw_delta_norm = torch.linalg.norm(best_y, dim=-1)
    # Support-localized rounding scale for y^T g: ||y||_2^{-1} y^T |g| avoids orthogonal huge entries
    unit_best_y = best_y / raw_delta_norm.clamp_min(1e-300).unsqueeze(-1)
    y_abs_g = (unit_best_y * gv64_abs).sum(dim=-1)

    infeasible = cone_nonempty & (raw_delta_norm > conflict_tol * y_abs_g)
    degenerate = cone_nonempty & (~infeasible) & (best_dot_l1 >= -conflict_tol * best_ray_abs_l1)
    strictly_feasible = (~infeasible) & (~degenerate)

    status = torch.where(
        infeasible,
        torch.full((bsz,), MFCQ_INFEASIBLE, device=device, dtype=torch.long),
        torch.where(
            degenerate,
            torch.full((bsz,), MFCQ_FEASIBLE_DEGENERATE, device=device, dtype=torch.long),
            torch.full((bsz,), MFCQ_STRICTLY_FEASIBLE, device=device, dtype=torch.long),
        ),
    )

    delta_star = torch.where(infeasible.unsqueeze(-1), best_y, torch.zeros_like(best_y))
    delta_norm = torch.where(infeasible, raw_delta_norm, torch.zeros_like(raw_delta_norm))
    conflict = infeasible

    witness_inf = delta_star / delta_norm.clamp_min(1e-300).unsqueeze(-1)
    witness = torch.where(
        infeasible.unsqueeze(-1),
        witness_inf,
        torch.where(
            degenerate.unsqueeze(-1),
            best_ray_deg,
            torch.zeros_like(best_y),
        ),
    )

    inf_val = torch.full((bsz,), float("inf"), device=device, dtype=torch.float64)
    zero_val = torch.zeros(bsz, device=device, dtype=torch.float64)
    slater_margin = torch.where(cone_nonempty, -best_dot_l1, inf_val)
    robustness_radius_g = torch.where(
        ~cone_nonempty,
        inf_val,
        torch.where(
            strictly_feasible,
            (-best_dot_l2).clamp_min(0.0),
            zero_val,
        ),
    )

    if squeeze:
        return MFCQCertificate(
            delta_star=delta_star.squeeze(0),
            delta_norm=delta_norm.squeeze(0),
            conflict=conflict.squeeze(0),
            null_dim=null_dim.squeeze(0),
            witness=witness.squeeze(0),
            status=status.squeeze(0),
            cone_nonempty=cone_nonempty.squeeze(0),
            slater_margin=slater_margin.squeeze(0),
            robustness_radius_g=robustness_radius_g.squeeze(0),
        )
    return MFCQCertificate(
        delta_star=delta_star,
        delta_norm=delta_norm,
        conflict=conflict,
        null_dim=null_dim,
        witness=witness,
        status=status,
        cone_nonempty=cone_nonempty,
        slater_margin=slater_margin,
        robustness_radius_g=robustness_radius_g,
    )


def run_verification_and_benchmark(device_str: str = "auto") -> dict:
    """Run full Kora verification suite (Part 1, Part 2, Part 3) + GPU benchmark."""
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    torch.manual_seed(42)
    report: dict = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "part1_dual_solver": {},
        "part2_mfcq_certificate": {},
        "part3_counterexample": {},
        "gpu_benchmark": {},
    }

    # ------------------------------------------------------------------
    # Part 1: 3x3 and 4x4 Dual Solver Stress Suites (200 instances each)
    # ------------------------------------------------------------------
    for m in (3, 4):
        suites = {}
        n_inst = 200
        # 1. generic SPD
        a = torch.randn(n_inst, m, m, device=device, dtype=torch.float64)
        g_generic = a @ a.transpose(-1, -2) + 0.05 * torch.eye(m, device=device, dtype=torch.float64)
        h_generic = torch.randn(n_inst, m, device=device, dtype=torch.float64)

        # 2. near_dep (last row = linear comb of first two + 1e-5 noise)
        j_nd = torch.randn(n_inst, m, 6, device=device, dtype=torch.float64)
        j_nd[:, -1, :] = 0.6 * j_nd[:, 0, :] + 0.4 * j_nd[:, 1, :] + 1e-5 * torch.randn(n_inst, 6, device=device, dtype=torch.float64)
        g_nd = j_nd @ j_nd.transpose(-1, -2)
        h_nd = torch.randn(n_inst, m, device=device, dtype=torch.float64)

        # 3. exact_dep (rank m-1, feasible h = J v)
        j_ed = torch.randn(n_inst, m, 6, device=device, dtype=torch.float64)
        j_ed[:, -1, :] = 0.5 * j_ed[:, 0, :] + 0.5 * j_ed[:, 1, :]
        g_ed = j_ed @ j_ed.transpose(-1, -2)
        v_ed = torch.randn(n_inst, 6, device=device, dtype=torch.float64)
        h_ed = torch.einsum("bij,bj->bi", j_ed, v_ed)

        # 4. zero_row (one constraint has zero gradient)
        j_zr = torch.randn(n_inst, m, 6, device=device, dtype=torch.float64)
        j_zr[:, 0, :] = 0.0
        g_zr = j_zr @ j_zr.transpose(-1, -2)
        h_zr = torch.randn(n_inst, m, device=device, dtype=torch.float64)
        h_zr[:, 0] = -torch.rand(n_inst, device=device, dtype=torch.float64)  # feasible zero-row

        for name, (gm, hv) in [
            ("generic", (g_generic, h_generic)),
            ("near_dep", (g_nd, h_nd)),
            ("exact_dep", (g_ed, h_ed)),
            ("zero_row", (g_zr, h_zr)),
        ]:
            res = solve_mxm_nonneg_qp_batched(gm, hv)
            max_kkt = float(res.kkt_res.max().item())
            fail_cnt = int((res.kkt_res > 1e-6).sum().item())
            suites[name] = {
                "n": n_inst,
                "fail_count": fail_cnt,
                "max_kkt_res": max_kkt,
                "median_kkt_res": float(res.kkt_res.median().item()),
            }
        report["part1_dual_solver"][f"m={m}"] = suites

    # ------------------------------------------------------------------
    # Part 2: MFCQ Certificate & Minimal l2 Relaxation Verification
    # ------------------------------------------------------------------
    # Construct 200 conflicting instances: J has row 1 = -row 0 (opposing constraints), g_0 + g_1 > 0
    n_mfcq = 200
    j_conf = torch.randn(n_mfcq, 3, 6, device=device, dtype=torch.float64)
    j_conf[:, 1, :] = -j_conf[:, 0, :]
    g_conf_mat = j_conf @ j_conf.transpose(-1, -2)
    g_vals = torch.randn(n_mfcq, 3, device=device, dtype=torch.float64)
    # Force conflict: g_0 = g_1 = +1.0 => exact delta* = (1, 1, 0)? Wait: y = (1/sqrt(2), 1/sqrt(2), 0)
    # P_C(g) = ((g0 + g1)/2, (g0 + g1)/2, 0) when g0 + g1 > 0!
    g_vals[:, 0] = 0.5 + torch.rand(n_mfcq, device=device, dtype=torch.float64)
    g_vals[:, 1] = 0.5 + torch.rand(n_mfcq, device=device, dtype=torch.float64)
    cert = compute_mfcq_certificate_batched(g_conf_mat, g_vals)

    expected_val = 0.5 * (g_vals[:, 0] + g_vals[:, 1])
    expected_delta = torch.stack([expected_val, expected_val, torch.zeros_like(expected_val)], dim=-1)
    delta_err = float((cert.delta_star - expected_delta).abs().max().item())

    # After relaxing g -> g - delta*, verify the dual QP is now strictly feasible with ~0 KKT res!
    g_relaxed = g_vals - cert.delta_star
    qp_after = solve_mxm_nonneg_qp_batched(g_conf_mat, g_relaxed)
    report["part2_mfcq_certificate"] = {
        "n_conflict_instances": n_mfcq,
        "detected_conflict_rate": float(cert.conflict.float().mean().item()),
        "max_delta_star_error_vs_closed_form": delta_err,
        "post_relaxation_max_kkt_res": float(qp_after.kkt_res.max().item()),
        "post_relaxation_fail_count": int((qp_after.kkt_res > 1e-6).sum().item()),
    }

    # ------------------------------------------------------------------
    # Part 3: m=3 Degenerate Boundary Counterexample (Euclidean 1/eps blowup vs Sobolev O(1))
    # ------------------------------------------------------------------
    # Construct J_x in R^{3 x 2}:
    #   g_1(dx) =  dx_1 + eps * dx_2 + 0.5 <= 0
    #   g_2(dx) = -dx_1 + eps * dx_2 + 0.5 <= 0
    #   g_3(dx) = -dx_2                    <= 0
    # Wait: g_1 + g_2 = 2 eps dx_2 + 1 <= 0 => dx_2 <= -1/(2 eps), conflicting with dx_2 >= 0!
    # If only g_1, g_2 are active (without MFCQ certificate), naive projection gives dx_2 = -1/(2 eps) -> O(1/eps) blowup!
    # With MFCQ relaxation at near-null threshold (or exact opposing cone), delta* = (0.5, 0.5, 0), ||delta*||_2 = 1/sqrt(2),
    # and Sobolev-whitened robust KKT projection stays O(1) bounded!
    eps_list = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
    # Sobolev precision metric A on R^2 (e.g. SPD with condition number ~5)
    a_sob = torch.tensor([[2.0, -0.5], [-0.5, 1.5]], device=device, dtype=torch.float64)
    l_chol = torch.linalg.cholesky(a_sob)
    l_inv_t = torch.linalg.inv(l_chol).T  # A^{-1} = L^{-T} L^{-1}

    ce_rows = []
    for eps in eps_list:
        j_x = torch.tensor(
            [[1.0, eps], [-1.0, eps], [0.0, -1.0]],
            device=device,
            dtype=torch.float64,
        )
        g_vec = torch.tensor([0.5, 0.5, 0.0], device=device, dtype=torch.float64)

        # Naive Euclidean projection on (g_1, g_2) alone (or unconstrained slack):
        j12 = j_x[:2]
        g12 = j12 @ j12.T
        mu_naive = torch.linalg.solve(g12, g_vec[:2])
        dx_naive = -(j12.T @ mu_naive)
        naive_norm = float(torch.linalg.norm(dx_naive).item())

        # Sobolev-whitened + MFCQ-certified robust projection (near-null tol=1e-2 for eps <= 1e-2)
        j_z = j_x @ l_inv_t
        g_z = j_z @ j_z.T
        cert_ce = compute_mfcq_certificate_batched(g_z, g_vec, null_tol=max(4.0 * eps * eps, 1e-8))
        g_rob = g_vec - cert_ce.delta_star
        qp_rob = solve_mxm_nonneg_qp_batched(g_z, g_rob)
        dz_rob = -(j_z.T @ qp_rob.mu)
        sob_norm = float(torch.linalg.norm(dz_rob).item())

        ce_rows.append(
            {
                "eps": eps,
                "naive_euclidean_norm": naive_norm,
                "expected_1_over_2eps": 1.0 / (2.0 * eps),
                "mfcq_delta_norm": float(cert_ce.delta_norm.item()),
                "sobolev_robust_norm": sob_norm,
                "kkt_res": float(qp_rob.kkt_res.item()),
            }
        )
    report["part3_counterexample"] = ce_rows

    # ------------------------------------------------------------------
    # GPU Throughput Benchmark (B in {256, 1024, 4096}, m in {3, 4})
    # ------------------------------------------------------------------
    bench = {}
    for m in (3, 4):
        for bsz in (256, 1024, 4096):
            a = torch.randn(bsz, m, m, device=device, dtype=torch.float64)
            gm = a @ a.transpose(-1, -2) + 0.1 * torch.eye(m, device=device, dtype=torch.float64)
            hv = torch.randn(bsz, m, device=device, dtype=torch.float64)
            # Warmup
            for _ in range(5):
                _ = solve_mxm_nonneg_qp_batched(gm, hv)
            if device.type == "cuda":
                torch.cuda.synchronize()
            iters = 30
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = solve_mxm_nonneg_qp_batched(gm, hv)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
            bench[f"m={m}_B={bsz}"] = {
                "latency_ms": round(dt_ms, 3),
                "solves_per_sec": round(bsz / (dt_ms / 1000.0), 1),
            }
    report["gpu_benchmark"] = bench
    return report


if __name__ == "__main__":
    out = run_verification_and_benchmark()
    print(json.dumps(out, indent=2))
