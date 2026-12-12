"""In-Flow SBF Projector: 0-Parameter 3x3 KKT Sobolev-Barrier Projection.

Implements Module 2 of Sobolev-Barrier Flow Matching (SBFM):
1. Three decoupled non-negative violation potentials V(X) = (V_1, V_2, V_3) via `human52_fk_torch`:
   - V_1: Environment penetration (ground + static boxes + dynamic objects)
   - V_2: Self-collision + inter-actor penetration
   - V_3: Contact-mode-aware relative slip (STICK/PIVOT penalize relative velocity,
          exempting low-pelvis lying/rolling frames; SLIDE penalizes downward normal vel;
          FREE unconstrained)
2. Single-step A_FF-weighted convex QP in Lie-algebra tangent space (transl 3D + 22 x so(3)):
       min_{dX} 0.5 (dX - dX_theta)^T A_FF (dX - dX_theta)
       s.t.     g_i^T dX + alpha_k V_i(X) <= 0,    i in {1, 2, 3}
   Solved to global optimality via exact 2^3 = 8 active-set enumeration of the 3x3 dual QP:
       g_tilde_i = A_FF^{-1} g_i
       G_ij = <g_i, g_tilde_j> + delta * I_ij
       b_i  = <g_i, dX_theta> + alpha_k V_i(X)
       lam* = argmin_{lam >= 0} 0.5 lam^T G lam - b^T lam
       dX*  = dX_theta - sum_i lam*_i g_tilde_i
3. Properties:
   - 0 neural network parameters; microsecond-scale exact dual solve.
   - Exact 0.0 drift on `hard_lock` frames; C^2 smooth global coordination on free frames.
   - Zero interference (lam* = 0) whenever the nominal flow already satisfies constraints.
   - Geometric MFCQ CONFLICT certificate when active constraint gradients oppose or stall.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from g2h.kora2_runtime.certifier.eido_h_refiner import _compute_surface_velocities
from g2h.kora2_runtime.certifier.sbf_kkt_batched import (
    check_near_mfcq_guard_batched,
    compute_mfcq_certificate_batched,
    solve_mxm_nonneg_qp_batched,
)
from g2h.kora2_runtime.geometry.human_kinematics import (
    _fp32_autocast_disabled,
    compute_contact_sites_torch,
    compute_inter_actor_penetration_torch,
    compute_self_collision_penetration_torch,
    human52_fk_torch,
    matrix_to_rot6d_fp32,
    rot6d_to_matrix_fp32,
    so3_exp_fp32,
)
from g2h.kora2_runtime.geometry.scene_compiler import CompiledScene
from g2h.kora2_runtime.models.hybrid_dit import AttentionMode
from g2h.kora2_runtime.models.sobolev_bridge import SobolevBridge, SobolevStiffness
from g2h.kora2_runtime.schema.foundation_v2 import BODY_JOINTS, FPS, NUM_CONTACT_SITES, ContactGraph


@dataclass(frozen=True)
class SBFConfig:
    """Configuration for the 0-parameter In-Flow 3x3 KKT Sobolev-Barrier Projector."""

    # True Sobolev H^2 perturbation metric (lam0 > 0 prevents clamped-beam lever-arm arch & causal whip!)
    stiffness: SobolevStiffness = SobolevStiffness(lam1=1.2, lam2=0.8, lam3=0.0, eps_uncond=1e-2, lam0=0.35)
    # Crisper H^1+L^2 Sobolev metric for terminal tau=0 3x3 KKT polish (resolves local pen & micro-slip)
    polish_stiffness: SobolevStiffness = SobolevStiffness(lam1=0.6, lam2=0.15, lam3=0.0, eps_uncond=0.05, lam0=0.50)
    # Activation schedule during ODE (tau: 1 -> 0)
    tau_start: float = 0.45
    alpha_min: float = 0.40
    alpha_max: float = 0.95
    # Optional final tau=0 pure-KKT convergence steps (lightweight whole-body safety guard; 0 when clean)
    final_polish_steps: int = 8
    # Early-exit violation thresholds during terminal polish (skip extra steps once clean)
    polish_env_tol: float = 1e-6
    polish_col_tol: float = 2e-5
    polish_slip_tol: float = 5e-4
    polish_pin_tol: float = 1e-4
    polish_anchor_weight: float = 120.0
    # Numerical safeguards
    gram_reg: float = 1e-6
    v_tol: float = 1e-7
    max_transl_step_m: float = 0.08
    max_rot_step_rad: float = 0.25
    # Relative scaling between root translation (meters) and joint rotations (radians)
    rot_grad_scale: float = 1.0
    # Whether to allow Stage-2 root translation micro-adjustment (avoids Stage-1 height locking limbs)
    allow_root_transl_corr: bool = True
    # MFCQ conflict certificate & Step 3(c) Near-Certificate Guard thresholds
    mfcq_cond_max: float = 1e5
    mfcq_norm_cond_max: float = 200.0
    mfcq_near_tol: float = 0.015  # proactively relaxes opposing constraints (cos < -0.97) before blowup
    enable_mfcq_relaxation: bool = True
    fps: float = FPS
    stall_grad_ratio: float = 1e-4


@dataclass(frozen=True)
class SpatialPinSpec:
    """Sparse 3D joint/waypoint pinning or reachability constraint (V_4)."""

    frame_indices: Tensor  # long [K]
    joint_indices: Tensor  # long [K] in [0, 22)
    target_xyz: Tensor     # float32 [K, 3]
    radius_m: Tensor       # float32 [K] tolerance radius (>= 0)
    weight: float = 1.0


@dataclass
class SBFDiagnostics:
    """Per-step / terminal diagnostics and geometric CONFLICT certificate."""

    v_env: float = 0.0
    v_col: float = 0.0
    v_slip: float = 0.0
    v_pin: float = 0.0
    lambdas: tuple[float, float, float] = (0.0, 0.0, 0.0)
    lambdas_4: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    corr_transl_max_m: float = 0.0
    corr_rot_max_rad: float = 0.0
    mfcq_cond: float = 1.0
    mfcq_delta_norm: float = 0.0
    mfcq_witness: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mfcq_witness_4: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    mfcq_relaxed: bool = False
    conflict_detected: bool = False
    conflict_reason: str = ""


def solve_3x3_nonneg_qp(g_mat: Tensor, b_vec: Tensor) -> Tensor:
    """Solve min_{lam >= 0} 0.5 lam^T G lam - b^T lam to global optimality for dim <= 4.

    Delegates to the batched rank-safe FP64 active-set dual solver in `sbf_kkt_batched.py`.
    Args:
        g_mat: [m, m] (or [B, m, m]) symmetric PSD matrix with m <= 4
        b_vec: [m] (or [B, m]) linear term
    Returns:
        lam_star: [m] (or [B, m]) non-negative global optimum (FP32, same device as g_mat)
    """
    return solve_mxm_nonneg_qp_batched(g_mat, b_vec).mu.float()


def _build_detached_wholebody_anchors(
    sites: Tensor,
    stick_mask: Tensor,
    hard_lock: Tensor | None,
    floor_y: float,
    max_net_drift_m: float = 0.14,
) -> tuple[Tensor, Tensor]:
    """Compute detached contiguous-support 3D anchors [B, N_A, T, 10, 3] uniformly across ALL 10 contact sites.

    Treats feet, knees, hands, pelvis, and back identically (zero leg-only special cases) so
    walking, crawling, kneeling, and ground-get-up share the exact same physical law.
    """
    s_np = sites.detach().cpu().numpy()  # [B, N_A, T, 10, 3]
    b, n_a, t_len, n_s, _ = s_np.shape
    near_ground = s_np[..., 1] <= (float(floor_y) + 0.095)
    st_np = (stick_mask.detach().cpu().numpy() > 0.5) & near_ground
    if hard_lock is not None:
        lk_np = hard_lock.detach().cpu().bool().numpy()
    else:
        lk_np = np.zeros((b, n_a, t_len), dtype=bool)

    anc_np = s_np.copy()
    mask_np = np.zeros((b, n_a, t_len, n_s), dtype=np.float32)
    for bi in range(b):
        for ai in range(n_a):
            for si in range(n_s):
                ti = 0
                while ti < t_len:
                    if not st_np[bi, ai, ti, si]:
                        ti += 1
                        continue
                    tj = ti + 1
                    while tj < t_len and st_np[bi, ai, tj, si]:
                        tj += 1
                    net_span = float(np.linalg.norm(s_np[bi, ai, tj - 1, si, [0, 2]] - s_np[bi, ai, ti, si, [0, 2]]))
                    if tj - ti >= 2 and net_span <= float(max_net_drift_m):
                        locked_in_run = [f for f in range(ti, tj) if lk_np[bi, ai, f]]
                        if locked_in_run:
                            ref_f = locked_in_run[-1] if not lk_np[bi, ai, tj - 1] else locked_in_run[0]
                        else:
                            ref_f = (ti + tj) // 2
                        target_p = s_np[bi, ai, ref_f, si].copy()
                        target_p[1] = max(float(target_p[1]), float(floor_y))
                        anc_np[bi, ai, ti:tj, si] = target_p
                        mask_np[bi, ai, ti:tj, si] = 1.0
                    ti = tj
    dev = sites.device
    return (
        torch.as_tensor(anc_np, device=dev, dtype=torch.float32),
        torch.as_tensor(mask_np, device=dev, dtype=torch.float32),
    )


def compute_violation_potentials(
    transl: Tensor,
    body_rot6d: Tensor,
    rest_joints: Tensor,
    capsule_radii: Tensor,
    scene: CompiledScene,
    *,
    contact_graph: ContactGraph | None = None,
    object_pose: Tensor | None = None,
    hard_lock: Tensor | None = None,
    spatial_pins: SpatialPinSpec | None = None,
    use_stance_anchors: bool = False,
    anchor_weight: float = 120.0,
    fps: float = FPS,
    return_v4: bool = False,
) -> tuple[Tensor, ...]:
    """Compute decoupled non-negative violation potentials (V_env, V_col, V_slip[, V_pin]) in FP32.

    Args:
        transl:        [B, N_A, T, 3]
        body_rot6d:    [B, N_A, T, 22, 6]
        rest_joints:   [B, N_A, 52, 3]
        capsule_radii: [B, N_A, 28]
        spatial_pins:  optional sparse 3D joint pinning / reachability spec (V_4)
    Returns:
        (v_env, v_col, v_slip) by default, or (v_env, v_col, v_slip, v_pin) when `return_v4=True`.
    """
    with _fp32_autocast_disabled(transl.device):
        world_pos, global_rots = human52_fk_torch(
            body_rot6d.float(), transl.float(), rest_joints.float(), return_global_rots=True
        )
        # V_1: Environment penetration (ground + static boxes + dynamic objects)
        pen_dict = scene.capsule_penetration_torch(world_pos, capsule_radii.float(), object_pose)
        g_pen = pen_dict["ground_pen"]
        s_pen = pen_dict["static_box_pen"]
        o_pen = pen_dict["object_pen"]
        v_env = (g_pen * g_pen).sum() + (s_pen * s_pen).sum()
        if o_pen.numel() > 0:
            v_env = v_env + (o_pen * o_pen).sum()

        # V_2: Self-collision + inter-actor penetration
        self_pen = compute_self_collision_penetration_torch(world_pos, capsule_radii.float())
        inter_pen = compute_inter_actor_penetration_torch(world_pos, capsule_radii.float())
        v_col = (self_pen * self_pen).sum()
        if inter_pen.numel() > 0:
            v_col = v_col + (inter_pen * inter_pen).sum()

        # V_3: Uniform whole-body 10-site contact-mode relative slip (feet, knees, hands, pelvis, back)
        if contact_graph is None:
            v_slip = torch.zeros((), device=transl.device, dtype=torch.float32)
        else:
            sites = compute_contact_sites_torch(world_pos, global_rots, rest_joints.float())
            site_vel = (sites[:, :, 1:] - sites[:, :, :-1]) * float(fps)
            site_vel = F.pad(site_vel, (0, 0, 0, 0, 1, 0), mode="replicate")
            stick_pivot, slide_mask, surf_vel = _compute_surface_velocities(
                sites, contact_graph, object_pose, fps
            )
            # Require double-frame stance continuity across all 10 sites (matches verifier.py)
            if stick_pivot.shape[2] >= 2:
                double_stance = torch.zeros_like(stick_pivot)
                double_stance[:, :, 1:] = stick_pivot[:, :, 1:] * stick_pivot[:, :, :-1]
                stick_pivot_eff = double_stance
            else:
                stick_pivot_eff = stick_pivot

            rel_vel = site_vel - surf_vel
            slip_stick = stick_pivot_eff * (rel_vel * rel_vel).sum(dim=-1)
            slip_slide = slide_mask * (torch.relu(-rel_vel[..., 1]) ** 2)
            v_slip = (slip_stick + slip_slide).sum()
            if use_stance_anchors and float(anchor_weight) > 0.0:
                if bool((stick_pivot > 0.5).any()):
                    anc_t, anc_m = _build_detached_wholebody_anchors(
                        sites[..., :NUM_CONTACT_SITES, :], stick_pivot[..., :NUM_CONTACT_SITES], hard_lock, float(scene.floor_y)
                    )
                    anc_err = ((sites[..., :NUM_CONTACT_SITES, :] - anc_t).pow(2).sum(dim=-1) * anc_m).sum()
                    v_slip = v_slip + float(anchor_weight) * anc_err

        # V_4: Sparse 3D spatial joint pinning / reachability tube
        if spatial_pins is not None and spatial_pins.frame_indices.numel() > 0:
            f_idx = spatial_pins.frame_indices.to(device=transl.device, dtype=torch.long)
            j_idx = spatial_pins.joint_indices.to(device=transl.device, dtype=torch.long)
            tgt = spatial_pins.target_xyz.to(device=transl.device, dtype=torch.float32)
            rad = spatial_pins.radius_m.to(device=transl.device, dtype=torch.float32).clamp_min(0.0)
            p_sel = world_pos[:, 0, f_idx, j_idx, :]  # [B, K, 3]
            dist = torch.linalg.norm(p_sel - tgt.unsqueeze(0), dim=-1)  # [B, K]
            excess = torch.relu(dist - rad.unsqueeze(0))
            v_pin = float(spatial_pins.weight) * (excess * excess).sum()
        else:
            v_pin = torch.zeros((), device=transl.device, dtype=torch.float32)

        if return_v4:
            return v_env, v_col, v_slip, v_pin
        return v_env, v_col, v_slip


class SBFProjector:
    """0-Parameter 3x3 KKT Sobolev-Barrier Projector for In-Flow ODE & Terminal Polish."""

    def __init__(self, cfg: SBFConfig | None = None) -> None:
        self.cfg = cfg or SBFConfig()
        self.bridge = SobolevBridge(stiffness=self.cfg.stiffness)
        self.polish_bridge = SobolevBridge(stiffness=self.cfg.polish_stiffness)

    def alpha_for_tau(self, tau: float) -> float:
        """Linearly ramp discrete barrier decay alpha_k from alpha_min (tau_start) to alpha_max (0)."""
        if self.cfg.tau_start <= 1e-6:
            return self.cfg.alpha_max
        frac = 1.0 - max(0.0, min(1.0, float(tau) / float(self.cfg.tau_start)))
        return float(self.cfg.alpha_min + frac * (self.cfg.alpha_max - self.cfg.alpha_min))

    def project_step(
        self,
        transl: Tensor,
        body_rot6d: Tensor,
        rest_joints: Tensor,
        capsule_radii: Tensor,
        scene: CompiledScene,
        *,
        hard_lock: Tensor | None = None,
        contact_graph: ContactGraph | None = None,
        object_pose: Tensor | None = None,
        spatial_pins: SpatialPinSpec | None = None,
        obs_precision: Tensor | None = None,
        nominal_delta_transl: Tensor | None = None,
        nominal_delta_so3: Tensor | None = None,
        alpha: float = 0.75,
        attention_mode: AttentionMode = "bidirectional_evidence",
        bridge_override: SobolevBridge | None = None,
        use_stance_anchors: bool = False,
    ) -> tuple[Tensor, Tensor, SBFDiagnostics]:
        """Execute one exact mxm (m<=4) KKT Sobolev-Barrier projection step in Lie-algebra tangent space
        under the generalized path-space precision metric H_FF = A_FF + Lambda_obs."""
        b, n_a, t_len, _ = transl.shape
        device = transl.device
        if hard_lock is None:
            lock = torch.zeros((b, n_a, t_len), device=device, dtype=torch.bool)
        else:
            lock = hard_lock.bool()

        zero_t = torch.zeros((b, n_a, t_len, 3), device=device, dtype=torch.float32)
        zero_r = torch.zeros((b, n_a, t_len, BODY_JOINTS, 3), device=device, dtype=torch.float32)

        if bool(lock.all()):
            return zero_t, zero_r, SBFDiagnostics()

        with torch.enable_grad(), _fp32_autocast_disabled(device):
            base_t = transl.detach().float()
            base_rmat = rot6d_to_matrix_fp32(body_rot6d.detach().float())  # [B, N_A, T, 22, 3, 3]

            # Tangent-space perturbation variable xi = (d_transl [3], d_so3 [22*3]) at xi = 0
            d_t = torch.zeros_like(base_t, requires_grad=True)
            d_r = torch.zeros((b, n_a, t_len, BODY_JOINTS, 3), device=device, dtype=torch.float32, requires_grad=True)

            cur_t = base_t + d_t
            cur_rmat = torch.matmul(base_rmat, so3_exp_fp32(d_r))
            cur_r6 = matrix_to_rot6d_fp32(cur_rmat)

            v1, v2, v3, v4 = compute_violation_potentials(
                cur_t,
                cur_r6,
                rest_joints.detach().float(),
                capsule_radii.detach().float(),
                scene,
                contact_graph=contact_graph,
                object_pose=object_pose,
                hard_lock=lock,
                spatial_pins=spatial_pins,
                use_stance_anchors=use_stance_anchors,
                anchor_weight=self.cfg.polish_anchor_weight,
                fps=self.cfg.fps,
                return_v4=True,
            )

            vs = [v1, v2, v3, v4]
            v_vals = [float(v.detach().item()) for v in vs]
            diag = SBFDiagnostics(v_env=v_vals[0], v_col=v_vals[1], v_slip=v_vals[2], v_pin=v_vals[3])

            if max(v_vals) <= self.cfg.v_tol:
                return zero_t, zero_r, diag

            # Pack nominal ODE step dX_theta in tangent space [B, N_A, T, 69]
            nom_t = nominal_delta_transl.detach().float() if nominal_delta_transl is not None else zero_t
            nom_r = nominal_delta_so3.detach().float() if nominal_delta_so3 is not None else zero_r
            if not self.cfg.allow_root_transl_corr:
                nom_t = torch.zeros_like(nom_t)
            nom_xi = torch.cat((nom_t, nom_r.reshape(b, n_a, t_len, BODY_JOINTS * 3)), dim=-1)
            nom_xi = torch.where(lock.unsqueeze(-1), torch.zeros_like(nom_xi), nom_xi)

            # Compute exact gradients g_i and generalized Sobolev natural gradients g_tilde_i = H_FF^{-1} g_i
            grads: list[Tensor] = []
            nat_grads: list[Tensor] = []
            active_flags = [val > self.cfg.v_tol for val in v_vals]

            for idx_v, (v_tensor, is_act) in enumerate(zip(vs, active_flags)):
                if not is_act:
                    z_xi = torch.zeros((b, n_a, t_len, 3 + BODY_JOINTS * 3), device=device, dtype=torch.float32)
                    grads.append(z_xi)
                    nat_grads.append(z_xi)
                    continue
                retain = any(active_flags[idx_v + 1 :])
                gt, gr = torch.autograd.grad(
                    v_tensor, (d_t, d_r), retain_graph=retain, allow_unused=True
                )
                gt_f = gt.detach().float() if (gt is not None and self.cfg.allow_root_transl_corr) else zero_t
                gr_f = (
                    gr.detach().float() * float(self.cfg.rot_grad_scale)
                    if gr is not None
                    else zero_r
                )
                g_xi = torch.cat((gt_f, gr_f.reshape(b, n_a, t_len, BODY_JOINTS * 3)), dim=-1)
                g_xi = torch.where(lock.unsqueeze(-1), torch.zeros_like(g_xi), g_xi)
                active_bridge = bridge_override if bridge_override is not None else self.bridge
                g_tilde = active_bridge.solve_precision(
                    g_xi, lock, attention_mode=attention_mode, obs_precision=obs_precision
                )
                grads.append(g_xi)
                nat_grads.append(g_tilde)

        # Build 4x4 dual QP: G_ij = <g_i, g_tilde_j> + reg * I,  b_i = <g_i, dX_theta> + alpha * V_i
        m_dim = 4
        g_mat = torch.zeros((m_dim, m_dim), device=device, dtype=torch.float32)
        b_vec = torch.zeros((m_dim,), device=device, dtype=torch.float32)
        for i in range(m_dim):
            if not active_flags[i]:
                g_mat[i, i] = 1.0
                b_vec[i] = 0.0
                continue
            b_vec[i] = (grads[i] * nom_xi).sum() + float(alpha) * v_vals[i]
            for j in range(m_dim):
                if active_flags[j]:
                    g_mat[i, j] = (grads[i] * nat_grads[j]).sum()
            g_mat[i, i] = g_mat[i, i] + float(self.cfg.gram_reg)

        lam_star = solve_3x3_nonneg_qp(g_mat, b_vec)
        diag.lambdas = (float(lam_star[0].item()), float(lam_star[1].item()), float(lam_star[2].item()))
        diag.lambdas_4 = (
            float(lam_star[0].item()),
            float(lam_star[1].item()),
            float(lam_star[2].item()),
            float(lam_star[3].item()),
        )

        # Check scale-invariant MFCQ conditioning & exact algebraic conflict certificate delta* = P_C(b)
        act_idx = [i for i in range(m_dim) if active_flags[i]]
        c_names = ("env", "col", "slip", "pin")
        if len(act_idx) >= 2:
            g_raw = g_mat[act_idx][:, act_idx] - float(self.cfg.gram_reg) * torch.eye(
                len(act_idx), device=device, dtype=torch.float32
            )
            g_raw = 0.5 * (g_raw + g_raw.T)
            eigvals = torch.linalg.eigvalsh(g_raw)
            eig_max = float(eigvals.max().item())
            eig_min = float(eigvals.min().item())
            cond_raw = eig_max / max(eig_min, 1e-12) if eig_max > 0.0 else 1.0

            # Scale-invariant correlation Gram matrix G_hat = D G_raw D (unit diagonal, invariant to m vs m/s!)
            diag_g = torch.diag(g_raw).clamp_min(1e-12)
            inv_sqrt_d = diag_g.rsqrt()
            g_hat = (inv_sqrt_d.unsqueeze(1) * g_raw) * inv_sqrt_d.unsqueeze(0)
            g_hat = 0.5 * (g_hat + g_hat.T)
            eig_hat = torch.linalg.eigvalsh(g_hat)
            cond_norm = float(eig_hat.max().item()) / max(float(eig_hat.min().item()), 1e-12)
            diag.mfcq_cond = max(cond_raw, cond_norm)

            near_trigger = float(eig_hat.min().item()) <= float(self.cfg.mfcq_near_tol) * max(float(eig_hat.max().item()), 1e-12)
            if cond_raw > self.cfg.mfcq_cond_max or cond_norm > self.cfg.mfcq_norm_cond_max or near_trigger:
                b_act = b_vec[act_idx]
                tau_eff = max(float(self.cfg.mfcq_near_tol), 1.0 / float(self.cfg.mfcq_norm_cond_max), 1e-6)
                cert = check_near_mfcq_guard_batched(g_raw, b_act, tau_near=tau_eff)
                if bool(cert.conflict.item()) or cond_raw > self.cfg.mfcq_cond_max:
                    diag.conflict_detected = True
                    # Scale-invariant normalized conflict witness (unit-diagonal correlation space)
                    w_norm = cert.witness.to(inv_sqrt_d.dtype)
                    delta_phys = cert.delta_star.to(diag_g.dtype)
                    diag.mfcq_delta_norm = float(torch.linalg.norm(delta_phys).item())
                    w_full = [0.0, 0.0, 0.0, 0.0]
                    for local_k, orig_i in enumerate(act_idx):
                        w_full[orig_i] = float(w_norm[local_k].item())
                    diag.mfcq_witness = (w_full[0], w_full[1], w_full[2])
                    diag.mfcq_witness_4 = (w_full[0], w_full[1], w_full[2], w_full[3])
                    top_pairs = [c_names[i] for i in range(4) if w_full[i] > 0.15]
                    pair_tag = "+".join(top_pairs) if top_pairs else "singular"
                    diag.conflict_reason = (
                        f"mfcq_conflict[{pair_tag}](cond_norm={cond_norm:.1e},delta*={diag.mfcq_delta_norm:.2e})"
                    )
                    if bool(cert.conflict.item()) and self.cfg.enable_mfcq_relaxation:
                        b_relaxed = b_vec.clone()
                        b_relaxed[act_idx] = b_relaxed[act_idx] - delta_phys.to(b_vec.dtype)
                        lam_star = solve_3x3_nonneg_qp(g_mat, b_relaxed)
                        diag.mfcq_relaxed = True
                        diag.lambdas = (float(lam_star[0].item()), float(lam_star[1].item()), float(lam_star[2].item()))
                        diag.lambdas_4 = (
                            float(lam_star[0].item()),
                            float(lam_star[1].item()),
                            float(lam_star[2].item()),
                            float(lam_star[3].item()),
                        )
        if not diag.conflict_detected:
            for i in act_idx:
                g_norm = float(torch.linalg.norm(nat_grads[i]).item())
                if g_norm / max(v_vals[i] ** 0.5, 1e-12) < self.cfg.stall_grad_ratio:
                    diag.conflict_detected = True
                    diag.conflict_reason = f"kinematic_stall(v_idx={i}:{c_names[i]},ratio={g_norm / max(v_vals[i] ** 0.5, 1e-12):.2e})"
                    break

        # Assemble barrier correction: -sum_i lam*_i g_tilde_i
        corr_xi = -(
            lam_star[0] * nat_grads[0]
            + lam_star[1] * nat_grads[1]
            + lam_star[2] * nat_grads[2]
            + lam_star[3] * nat_grads[3]
        )
        corr_xi = torch.where(lock.unsqueeze(-1), torch.zeros_like(corr_xi), corr_xi)

        corr_t = corr_xi[..., :3]
        corr_r = corr_xi[..., 3:].reshape(b, n_a, t_len, BODY_JOINTS, 3)

        # Trust-region step clamp (protects against first-order Taylor overshoot in non-convex FK)
        t_norm = torch.linalg.norm(corr_t, dim=-1, keepdim=True)
        t_scale = torch.clamp(float(self.cfg.max_transl_step_m) / t_norm.clamp_min(1e-8), max=1.0)
        corr_t = corr_t * t_scale

        r_norm = torch.linalg.norm(corr_r, dim=-1, keepdim=True)
        r_scale = torch.clamp(float(self.cfg.max_rot_step_rad) / r_norm.clamp_min(1e-8), max=1.0)
        corr_r = corr_r * r_scale

        # Re-assert byte-exact 0.0 on hard_lock
        corr_t = torch.where(lock.unsqueeze(-1), torch.zeros_like(corr_t), corr_t)
        corr_r = torch.where(lock.unsqueeze(-1).unsqueeze(-1), torch.zeros_like(corr_r), corr_r)

        diag.corr_transl_max_m = float(torch.linalg.norm(corr_t, dim=-1).max().item()) if corr_t.numel() > 0 else 0.0
        diag.corr_rot_max_rad = float(torch.linalg.norm(corr_r, dim=-1).max().item()) if corr_r.numel() > 0 else 0.0
        return corr_t, corr_r, diag

    def apply_correction(
        self,
        transl: Tensor,
        body_rot6d: Tensor,
        corr_transl: Tensor,
        corr_so3: Tensor,
        hard_lock: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Apply Lie-algebra tangent correction (transl + corr_t, R @ exp(corr_so3)) with exact lock."""
        with _fp32_autocast_disabled(transl.device):
            new_t = transl.float() + corr_transl.float()
            rmat = rot6d_to_matrix_fp32(body_rot6d.float())
            new_r6 = matrix_to_rot6d_fp32(torch.matmul(rmat, so3_exp_fp32(corr_so3.float())))
            if hard_lock is not None and bool(hard_lock.any()):
                lk = hard_lock.bool()
                new_t = torch.where(lk.unsqueeze(-1), transl.float(), new_t)
                new_r6 = torch.where(lk.unsqueeze(-1).unsqueeze(-1), body_rot6d.float(), new_r6)
            return new_t.to(transl.dtype), new_r6.to(body_rot6d.dtype)

    def polish_trajectory(
        self,
        transl: Tensor,
        body_rot6d: Tensor,
        rest_joints: Tensor,
        capsule_radii: Tensor,
        scene: CompiledScene,
        *,
        hard_lock: Tensor | None = None,
        contact_graph: ContactGraph | None = None,
        object_pose: Tensor | None = None,
        spatial_pins: SpatialPinSpec | None = None,
        obs_precision: Tensor | None = None,
        num_steps: int | None = None,
        alpha: float = 0.85,
        attention_mode: AttentionMode = "bidirectional_evidence",
    ) -> tuple[Tensor, Tensor, list[SBFDiagnostics]]:
        """Run up to K zero-nominal-step KKT Sobolev-Barrier projection steps at tau=0 with backtracking guard."""
        steps = self.cfg.final_polish_steps if num_steps is None else int(num_steps)
        cur_t = transl.clone()
        cur_r6 = body_rot6d.clone()
        history: list[SBFDiagnostics] = []
        for _ in range(max(0, steps)):
            # Do not pin stance anchors inside obstacles while environment penetration is still active
            has_static_boxes = len(scene.static_boxes) > 0
            cur_anchors = True
            if has_static_boxes:
                with torch.no_grad():
                    wp_chk, _ = human52_fk_torch(cur_r6.float(), cur_t.float(), rest_joints.detach().float(), return_global_rots=True)
                    pen_chk = scene.capsule_penetration_torch(wp_chk, capsule_radii.detach().float(), object_pose)
                    if float(pen_chk["static_box_pen"].max().item()) > 1e-4:
                        cur_anchors = False
            ct, cr, diag = self.project_step(
                cur_t,
                cur_r6,
                rest_joints,
                capsule_radii,
                scene,
                hard_lock=hard_lock,
                contact_graph=contact_graph,
                object_pose=object_pose,
                spatial_pins=spatial_pins,
                obs_precision=obs_precision,
                alpha=alpha,
                attention_mode=attention_mode,
                bridge_override=self.polish_bridge,
                use_stance_anchors=cur_anchors,
            )
            history.append(diag)
            if (
                diag.v_env <= self.cfg.polish_env_tol
                and diag.v_col <= self.cfg.polish_col_tol
                and diag.v_slip <= self.cfg.polish_slip_tol
                and diag.v_pin <= self.cfg.polish_pin_tol
            ):
                break
            if diag.corr_transl_max_m <= 1e-8 and diag.corr_rot_max_rad <= 1e-8:
                break

            # Monotone backtracking guard: prevent non-convex FK overshoot from re-introducing penetration
            cur_merit = 100.0 * diag.v_env + 10.0 * diag.v_col + diag.v_slip + 25.0 * diag.v_pin
            accepted = False
            for scale in (1.0, 0.5, 0.25):
                cand_t, cand_r6 = self.apply_correction(
                    cur_t, cur_r6, ct * scale, cr * scale, hard_lock=hard_lock
                )
                with torch.no_grad():
                    nv1, nv2, nv3, nv4 = compute_violation_potentials(
                        cand_t,
                        cand_r6,
                        rest_joints.detach().float(),
                        capsule_radii.detach().float(),
                        scene,
                        contact_graph=contact_graph,
                        object_pose=object_pose,
                        hard_lock=hard_lock,
                        spatial_pins=spatial_pins,
                        use_stance_anchors=True,
                        anchor_weight=self.cfg.polish_anchor_weight,
                        fps=self.cfg.fps,
                        return_v4=True,
                    )
                    new_v1 = float(nv1.item())
                    new_merit = 100.0 * new_v1 + 10.0 * float(nv2.item()) + float(nv3.item()) + 25.0 * float(nv4.item())
                # Never allow a clean ground trajectory to regress into ground penetration
                if new_merit <= cur_merit * 1.005 and not (diag.v_env <= 1e-5 and new_v1 > 5e-5):
                    cur_t, cur_r6 = cand_t, cand_r6
                    accepted = True
                    break
            if not accepted:
                break
        return cur_t, cur_r6, history

    def project_macro_trajectory(
        self,
        transl: Tensor,
        scene: CompiledScene,
        *,
        hard_lock: Tensor | None = None,
        spatial_pins: SpatialPinSpec | None = None,
        obs_precision: Tensor | None = None,
        attention_mode: AttentionMode = "bidirectional_evidence",
        body_clearance_m: float = 0.28,
        num_steps: int = 8,
        alpha: float = 0.75,
    ) -> tuple[Tensor, bool]:
        """Hierarchical Stage-1 Macro In-Flow Sobolev-Barrier KKT Projection (V1_macro + V4_macro).

        Smoothly routes root translation C^2-around static 3D obstacles and through pelvis spatial pins
        under the exact same generalized precision metric H_FF = A_FF + Lambda_obs before BodyFlowDiT runs.
        Returns (updated_transl, modified_flag). Zero-overhead no-op when no boxes/pelvis pins exist.
        """
        has_boxes = len(scene.static_boxes) > 0
        pelvis_mask = None
        if spatial_pins is not None and spatial_pins.frame_indices.numel() > 0:
            pelvis_mask = spatial_pins.joint_indices == 0
        has_pelvis_pin = pelvis_mask is not None and bool(pelvis_mask.any().item())
        if not has_boxes and not has_pelvis_pin:
            return transl, False

        b, n_a, t_len, _ = transl.shape
        device = transl.device
        lock = torch.zeros((b, n_a, t_len), device=device, dtype=torch.bool) if hard_lock is None else hard_lock.bool()
        if bool(lock.all()):
            return transl, False

        # Smooth path-planning Sobolev metric for Stage-1 root trajectory routing
        macro_bridge = SobolevBridge(
            stiffness=SobolevStiffness(lam1=0.5, lam2=2.5, lam3=0.5, eps_uncond=1e-2, lam0=0.05)
        )
        cur_t = transl.detach().float().clone()
        modified = False

        for _ in range(max(1, int(num_steps))):
            with torch.enable_grad(), _fp32_autocast_disabled(device):
                d_t = torch.zeros_like(cur_t, requires_grad=True)
                t_eval = cur_t + d_t

                # V1_macro: 3-height body column clearance against static 3D boxes (steers horizontally in XZ)
                v1 = torch.zeros((), device=device, dtype=torch.float32)
                if has_boxes:
                    y_lo = torch.full_like(t_eval[..., 1:2], float(scene.floor_y) + 0.14)
                    y_md = torch.full_like(t_eval[..., 1:2], float(scene.floor_y) + 0.42)
                    y_hi = t_eval[..., 1:2].clamp_min(float(scene.floor_y) + 0.65)
                    col_pts = torch.stack(
                        (
                            torch.cat((t_eval[..., 0:1], y_lo, t_eval[..., 2:3]), dim=-1),
                            torch.cat((t_eval[..., 0:1], y_md, t_eval[..., 2:3]), dim=-1),
                            torch.cat((t_eval[..., 0:1], y_hi, t_eval[..., 2:3]), dim=-1),
                        ),
                        dim=-2,
                    )  # [B, N_A, T, 3, 3]
                    for box in scene.static_boxes:
                        if box.walkable:
                            continue
                        c_b = box.center.to(device)
                        hs_b = box.half_size.to(device)
                        r_b = box.rot_w2b.to(device)
                        local = torch.einsum("ij,...j->...i", r_b, col_pts - c_b)
                        b_sdf = scene._box_sdf_local(local, hs_b)
                        pen = torch.relu(float(body_clearance_m) - b_sdf)
                        # Mask locked frames out of gradient source
                        pen = torch.where(lock.unsqueeze(-1), torch.zeros_like(pen), pen)
                        v1 = v1 + (pen * pen).sum()

                # V4_macro: Pelvis 3D waypoint pinning
                v4 = torch.zeros((), device=device, dtype=torch.float32)
                if has_pelvis_pin and spatial_pins is not None and pelvis_mask is not None:
                    f_idx = spatial_pins.frame_indices[pelvis_mask].to(device=device, dtype=torch.long)
                    tgt = spatial_pins.target_xyz[pelvis_mask].to(device=device, dtype=torch.float32)
                    rad = spatial_pins.radius_m[pelvis_mask].to(device=device, dtype=torch.float32).clamp_min(0.0)
                    p_sel = t_eval[:, 0, f_idx, :]
                    dist = torch.linalg.norm(p_sel - tgt.unsqueeze(0), dim=-1)
                    exc = torch.relu(dist - rad.unsqueeze(0))
                    v4 = float(spatial_pins.weight) * (exc * exc).sum()

                v_vals = [float(v1.detach().item()), float(v4.detach().item())]
                if max(v_vals) <= 1e-6:
                    break

                grads: list[Tensor] = []
                nat_grads: list[Tensor] = []
                act = [v > 1e-6 for v in v_vals]
                for idx_v, (vt, is_a) in enumerate(zip((v1, v4), act)):
                    if not is_a:
                        z = torch.zeros_like(cur_t)
                        grads.append(z); nat_grads.append(z)
                        continue
                    gt = torch.autograd.grad(vt, d_t, retain_graph=(idx_v == 0 and act[1]), allow_unused=True)[0]
                    gt_f = gt.detach().float() if gt is not None else torch.zeros_like(cur_t)
                    if idx_v == 0:
                        # Horizontal XZ steering around non-walkable obstacles (never levitate vertically!)
                        gt_f[..., 1] = 0.0
                    gt_f = torch.where(lock.unsqueeze(-1), torch.zeros_like(gt_f), gt_f)
                    g_tilde = macro_bridge.solve_precision(gt_f, lock, attention_mode=attention_mode, obs_precision=obs_precision)
                    grads.append(gt_f)
                    nat_grads.append(g_tilde)

            g_mat = torch.eye(2, device=device, dtype=torch.float32)
            b_vec = torch.zeros(2, device=device, dtype=torch.float32)
            for i in range(2):
                if act[i]:
                    b_vec[i] = float(alpha) * v_vals[i]
                    for j in range(2):
                        g_mat[i, j] = (grads[i] * nat_grads[j]).sum() if act[j] else (1.0 if i == j else 0.0)
                    g_mat[i, i] = g_mat[i, i] + float(self.cfg.gram_reg)
            lam_s = solve_3x3_nonneg_qp(g_mat, b_vec)
            corr = -(lam_s[0] * nat_grads[0] + lam_s[1] * nat_grads[1])
            corr = torch.where(lock.unsqueeze(-1), torch.zeros_like(corr), corr)
            # Trust-region step cap (12cm per macro routing step)
            cnorm = torch.linalg.norm(corr, dim=-1, keepdim=True)
            corr = corr * torch.clamp(0.12 / cnorm.clamp_min(1e-8), max=1.0)
            if float(cnorm.max().item()) < 1e-6:
                break
            cur_t = torch.where(lock.unsqueeze(-1), transl.float(), cur_t + corr)
            modified = True

        return cur_t.to(transl.dtype), modified
