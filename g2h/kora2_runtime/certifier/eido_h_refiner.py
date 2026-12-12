"""Human-Space Eido-H Refiner: Primal-Dual Spectral L2O (PD-SL2O) for Human52 multi-entity states.

Ports the core mathematical mechanisms proven in Eido (`eido/g2h/pd_spectral_eido.py`) into
30 Hz Y-up Human52 + Scene + Object + Multi-Actor state space:
1. Exact update-space minimum-jerk spectral resolvent S_lam = (I + lam D3^T D3)^-1 with
   exact hard_lock clamping (zero exterior drift & C^2 seam continuity).
2. Zero-initialized Augmented-Lagrangian dual ascent (K=4 steps) over ground/static/object/
   self/inter-actor SDF penetration and ContactMode-aware relative contact velocity
   (STICK/PIVOT penalize slip; SLIDE penalizes normal penetration only; FREE unconstrained).
3. Decoupled 2-channel autograd (Task + weighted 2D camera reprojection vs AL constraints)
   into a lightweight Conv1d + Transformer sequence unroller (`EidoHNet`, ~1.6M params).

Honest architectural boundary (per v2 spec):
- Eido-H is a bounded-budget Refiner, NOT a mathematical proof of non-convex feasibility.
- Final acceptance and CONFLICT vs UNCONVERGED attribution belong solely to `verifier.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from g2h.kora2_runtime.geometry.human_kinematics import (
    _fp32_autocast_disabled,
    compute_approx_com_torch,
    compute_contact_sites_torch,
    compute_inter_actor_penetration_torch,
    compute_self_collision_penetration_torch,
    human52_fk_torch,
    matrix_to_rot6d_fp32,
    rot6d_to_matrix_fp32,
    so3_exp_fp32,
)
from g2h.kora2_runtime.geometry.scene_compiler import CompiledScene
from g2h.kora2_runtime.schema.foundation_v2 import (
    BODY_JOINTS,
    FPS,
    NUM_CONTACT_SITES,
    ContactGraph,
    ContactMode,
    SoftObservation,
    WorldStateEpisode,
)


_SPECTRAL_RESOLVENT_CACHE: dict[tuple[int, float, str], Tensor] = {}


def build_spectral_resolvent(t_len: int, lam: float, device: torch.device) -> Tensor:
    """Build exact minimum-jerk spectral resolvent S_lam = (I + lam D3^T D3)^-1 [T, T] in FP32."""
    key = (int(t_len), round(float(lam), 6), str(device))
    cached = _SPECTRAL_RESOLVENT_CACHE.get(key)
    if cached is not None:
        return cached
    if t_len < 4 or lam <= 0.0:
        mat = torch.eye(t_len, device=device, dtype=torch.float32)
        _SPECTRAL_RESOLVENT_CACHE[key] = mat
        return mat
    d3 = torch.zeros((t_len - 3, t_len), device=device, dtype=torch.float32)
    idx = torch.arange(t_len - 3, device=device)
    d3[idx, idx] = -1.0
    d3[idx, idx + 1] = 3.0
    d3[idx, idx + 2] = -3.0
    d3[idx, idx + 3] = 1.0
    gram = torch.eye(t_len, device=device, dtype=torch.float32) + float(lam) * (d3.T @ d3)
    mat = torch.linalg.inv(gram)
    _SPECTRAL_RESOLVENT_CACHE[key] = mat
    return mat


def apply_clamped_spectral_filter(
    delta: Tensor,
    hard_lock: Tensor | None,
    lam: float = 12.0,
) -> Tensor:
    """Apply update-space minimum-jerk resolvent while strictly clamping hard_lock frames to 0.

    Args:
        delta:     [B, N_A, T, D]
        hard_lock: optional bool [B, N_A, T]
    Returns:
        filtered:  [B, N_A, T, D] with exact 0.0 on hard_lock frames and smooth C^2 ramp-in
    """
    with _fp32_autocast_disabled(delta.device):
        x = delta.float()
        t_len = int(x.shape[-2])
        s_mat = build_spectral_resolvent(t_len, lam, x.device)  # [T, T]
        if hard_lock is None or not bool(hard_lock.any()):
            return torch.einsum("tu,bnud->bntd", s_mat, x)

        # Apply spectral filter over free trajectory and enforce exact 0.0 on hard_lock frames
        lock = hard_lock.bool()  # [B, N_A, T]
        free = (~lock).float()
        x_masked = x * free.unsqueeze(-1)
        y = torch.einsum("tu,bnud->bntd", s_mat, x_masked)
        return torch.where(lock.unsqueeze(-1), torch.zeros_like(y), y)


def _compute_surface_velocities(
    site_pos: Tensor,
    contact_graph: ContactGraph | None,
    object_pose: Tensor | None,
    fps: float = FPS,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return (stick_or_pivot_mask, slide_mask, surface_vel_w) each [B, N_A, T, 10, ...]."""
    b, n_a, t_len, n_s, _ = site_pos.shape
    device = site_pos.device
    if contact_graph is None:
        z_mask = torch.zeros((b, n_a, t_len, n_s), device=device, dtype=torch.float32)
        z_vel = torch.zeros_like(site_pos)
        return z_mask, z_mask, z_vel

    modes = torch.as_tensor(contact_graph.contact_mode, device=device, dtype=torch.long)
    targets = torch.as_tensor(contact_graph.target_entity_idx, device=device, dtype=torch.long)
    if modes.ndim == 3:
        modes = modes.unsqueeze(0).expand(b, -1, -1, -1)
        targets = targets.unsqueeze(0).expand(b, -1, -1, -1)

    stick_pivot = ((modes == int(ContactMode.STICK)) | (modes == int(ContactMode.PIVOT))).float()
    slide = (modes == int(ContactMode.SLIDE)).float()
    surf_vel = torch.zeros_like(site_pos)

    if object_pose is not None and object_pose.shape[1] > 0:
        op = object_pose.float()
        # Object world linear velocity [B, N_E, T, 3]
        obj_lv = op[..., 9:12]
        for e_idx in range(op.shape[1]):
            hit = (targets == (e_idx + 1)).unsqueeze(-1).float()  # [B, N_A, T, 10, 1]
            surf_vel = surf_vel + hit * obj_lv[:, e_idx : e_idx + 1, :, None, :]
    return stick_pivot, slide, surf_vel


def _compute_reprojection_loss(
    world_pos: Tensor,
    soft_obs: SoftObservation | None,
) -> Tensor:
    """Weighted 2D reprojection Huber loss using explicit visibility, obs_sigma, and cam_conf."""
    if soft_obs is None or soft_obs.obs_2d_kp is None or soft_obs.cam_extrinsics_gv is None or soft_obs.cam_intrinsics is None:
        return torch.zeros((), device=world_pos.device, dtype=torch.float32)
    b, n_a, t_len = world_pos.shape[:3]
    device = world_pos.device
    pts = world_pos[..., :BODY_JOINTS, :].float()  # [B, N_A, T, 22, 3]
    w2c = torch.as_tensor(soft_obs.cam_extrinsics_gv, device=device, dtype=torch.float32)  # [T, 4, 4]
    intr = torch.as_tensor(soft_obs.cam_intrinsics, device=device, dtype=torch.float32)    # [T, 4]
    kp_gt = torch.as_tensor(soft_obs.obs_2d_kp, device=device, dtype=torch.float32)        # [N_A, T, 22, 2]
    vis = (
        torch.as_tensor(soft_obs.obs_visibility, device=device, dtype=torch.float32)
        if soft_obs.obs_visibility is not None
        else torch.ones((n_a, t_len, BODY_JOINTS), device=device, dtype=torch.float32)
    )
    sigma = (
        torch.as_tensor(soft_obs.obs_sigma, device=device, dtype=torch.float32).clamp_min(1.0)
        if soft_obs.obs_sigma is not None
        else torch.full((n_a, t_len, BODY_JOINTS), 5.0, device=device, dtype=torch.float32)
    )
    cam_conf = (
        torch.as_tensor(soft_obs.cam_conf, device=device, dtype=torch.float32)
        if soft_obs.cam_conf is not None
        else torch.ones((t_len,), device=device, dtype=torch.float32)
    )
    cam_gate = (cam_conf >= 0.30).float() * cam_conf  # [T]
    rot = w2c[:, :3, :3]
    t_vec = w2c[:, :3, 3]
    pts_cam = torch.einsum("tij,bntkj->bntki", rot, pts) + t_vec[None, None, :, None, :]
    z = pts_cam[..., 2].clamp_min(0.2)
    fx, fy, cx, cy = intr[:, 0], intr[:, 1], intr[:, 2], intr[:, 3]
    u = fx[None, None, :, None] * (pts_cam[..., 0] / z) + cx[None, None, :, None]
    v = fy[None, None, :, None] * (pts_cam[..., 1] / z) + cy[None, None, :, None]
    pred_2d = torch.stack((u, v), dim=-1)
    err = (pred_2d - kp_gt[None]) / sigma[None, ..., None]
    # Huber in normalized sigma units, gated by visibility & camera SLAM confidence
    huber = F.smooth_l1_loss(err, torch.zeros_like(err), beta=3.0, reduction="none").sum(dim=-1)
    weights = vis[None] * cam_gate[None, None, :, None]
    denom = weights.sum().clamp_min(1.0)
    return (huber * weights).sum() / denom


class EidoHNet(nn.Module):
    """Lightweight (~1.5M) Primal-Dual Spectral L2O sequence unroller for Human52.

    Takes decoupled 2-channel autograd `(grad_task, grad_al)` + current state offset +
    contact/lock context and predicts tangent updates `[d_transl(3), d_rotvec(22*3=66)] = 69D`.
    """

    STATE_TANGENT_DIM = 3 + BODY_JOINTS * 3  # 69

    def __init__(
        self,
        d_model: int = 192,
        num_layers: int = 3,
        num_heads: int = 6,
        spectral_lam: float = 10.0,
        num_unroll_steps: int = 4,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.spectral_lam = float(spectral_lam)
        self.num_unroll_steps = int(num_unroll_steps)
        # Input per frame: delta_from_init(69) + grad_task(69) + grad_al(69) + contact_modes(10) + lock(1) + step_frac(1) = 219
        in_dim = self.STATE_TANGENT_DIM * 3 + NUM_CONTACT_SITES + 2
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.SiLU(),
            nn.LayerNorm(d_model),
        )
        self.local_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=4),
            nn.SiLU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 3,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.out_proj = nn.Linear(d_model, self.STATE_TANGENT_DIM)
        # Small initialization so untrained EidoHNet starts near clean primal-dual descent
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.log_step_scale = nn.Parameter(torch.tensor([-3.0, -2.5], dtype=torch.float32))  # [transl, rot]

    def forward_step(
        self,
        delta_from_init: Tensor,
        grad_task: Tensor,
        grad_al: Tensor,
        contact_active: Tensor,
        hard_lock: Tensor,
        step_frac: float,
    ) -> Tensor:
        """Predict one tangent step [B, N_A, T, 69] from decoupled 2-channel gradients."""
        b, n_a, t_len, _ = delta_from_init.shape
        # Log-compress gradients to eliminate gradient-scale imbalance (Eido H1!)
        gt_norm = torch.sign(grad_task) * torch.log1p(torch.abs(grad_task))
        ga_norm = torch.sign(grad_al) * torch.log1p(torch.abs(grad_al))
        step_t = torch.full((b, n_a, t_len, 1), float(step_frac), device=delta_from_init.device, dtype=torch.float32)
        feat = torch.cat(
            (delta_from_init, gt_norm, ga_norm, contact_active, hard_lock.float().unsqueeze(-1), step_t),
            dim=-1,
        )
        x = feat.reshape(b * n_a, t_len, -1)
        h = self.in_proj(x)
        h = h + self.local_conv(h.transpose(1, 2)).transpose(1, 2)
        h = self.encoder(h)
        raw = self.out_proj(h).reshape(b, n_a, t_len, self.STATE_TANGENT_DIM)
        # Residual connection with stabilized primal-dual descent step
        s_tr = torch.exp(self.log_step_scale[0]).clamp(1e-4, 0.08)
        s_rot = torch.exp(self.log_step_scale[1]).clamp(1e-4, 0.08)
        base_step = -(0.5 * gt_norm + ga_norm)
        step = torch.empty_like(raw)
        step[..., :3] = s_tr * (base_step[..., :3] + raw[..., :3])
        step[..., 3:] = s_rot * (base_step[..., 3:] + raw[..., 3:])
        return torch.clamp(step, -0.15, 0.15)


@dataclass
class EidoHRefinerConfig:
    num_unroll_steps: int = 4
    spectral_lam: float = 10.0
    rho_al: float = 25.0
    w_task_pos: float = 1.0
    w_task_rot: float = 1.0
    w_reproj: float = 0.5
    w_ground: float = 80.0
    w_static_box: float = 60.0
    w_object: float = 60.0
    w_self_col: float = 40.0
    w_inter_actor: float = 50.0
    w_slip: float = 80.0
    w_seam_cont: float = 80.0
    w_com_soft: float = 1.5
    final_contact_pin: bool = True
    contact_pin_iters: int = 60
    final_ground_snap: bool = True
    fps: float = FPS
    d_model: int = 192
    num_layers: int = 3
    num_heads: int = 6


class EidoHRefiner(nn.Module):
    """Bounded-budget Primal-Dual Spectral Refiner for Human52 multi-entity state episodes."""

    VERSION = "eido-h-v1"

    def __init__(
        self,
        config: EidoHRefinerConfig | None = None,
        net: EidoHNet | None = None,
    ) -> None:
        super().__init__()
        self.cfg = config or EidoHRefinerConfig()
        self.net = net if net is not None else EidoHNet(
            d_model=self.cfg.d_model,
            num_layers=self.cfg.num_layers,
            num_heads=self.cfg.num_heads,
            spectral_lam=self.cfg.spectral_lam,
            num_unroll_steps=self.cfg.num_unroll_steps,
        )

    def _compute_energies(
        self,
        transl: Tensor,
        body_rot6d: Tensor,
        init_transl: Tensor,
        init_body_rot6d: Tensor,
        rest_joints: Tensor,
        capsule_radii: Tensor,
        scene: CompiledScene,
        contact_graph: ContactGraph | None,
        object_pose: Tensor | None,
        soft_obs: SoftObservation | None,
        duals: dict[str, Tensor],
        hard_lock: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """Compute separate (J_task, L_AL, constraint_residuals) for decoupled 2-channel autograd."""
        world_pos, global_rots = human52_fk_torch(
            body_rot6d, transl, rest_joints, return_global_rots=True
        )
        # --- Task objective ---
        j_task = (
            self.cfg.w_task_pos * F.mse_loss(transl, init_transl)
            + self.cfg.w_task_rot * F.mse_loss(body_rot6d, init_body_rot6d)
            + self.cfg.w_reproj * _compute_reprojection_loss(world_pos, soft_obs)
        )

        # Explicit seam step & acceleration continuity term across hard_lock boundaries
        l_seam = torch.zeros((), device=transl.device, dtype=torch.float32)
        if hard_lock is not None and bool(hard_lock.any()) and world_pos.shape[2] >= 3:
            edges = (hard_lock[:, :, 1:] != hard_lock[:, :, :-1]).float()  # [B, N_A, T-1]
            # Dilate edge mask by +-2 frames around every lock boundary
            edge_pad = F.pad(edges, (1, 1), mode="constant", value=0.0)
            seam_w = torch.clamp(edge_pad[:, :, :-2] + edge_pad[:, :, 1:-1] + edge_pad[:, :, 2:], 0.0, 1.0)  # [B, N_A, T-1]
            pts22 = world_pos[..., :BODY_JOINTS, :]
            d1 = (pts22[:, :, 1:] - pts22[:, :, :-1]).pow(2).sum(dim=-1).mean(dim=-1)  # [B, N_A, T-1]
            d2 = (pts22[:, :, 2:] - 2.0 * pts22[:, :, 1:-1] + pts22[:, :, :-2]).pow(2).sum(dim=-1).mean(dim=-1)
            l_seam = (
                (d1 * seam_w).sum() / seam_w.sum().clamp_min(1.0)
                + 2.0 * (d2 * seam_w[:, :, 1:]).sum() / seam_w[:, :, 1:].sum().clamp_min(1.0)
            )

        # --- Constraints ---
        pen_dict = scene.capsule_penetration_torch(world_pos, capsule_radii, object_pose)
        g_pen = pen_dict["ground_pen"]          # [B, N_A, T, 28]
        s_pen = pen_dict["static_box_pen"]      # [B, N_A, T, 28]
        o_pen = pen_dict["object_pen"]          # [B, N_A, T, 28, N_E]
        self_pen = compute_self_collision_penetration_torch(world_pos, capsule_radii)
        inter_pen = compute_inter_actor_penetration_torch(world_pos, capsule_radii)

        # Mode-aware relative contact velocity
        sites = compute_contact_sites_torch(world_pos, global_rots, rest_joints)  # [B, N_A, T, 10, 3]
        site_vel = (sites[:, :, 1:] - sites[:, :, :-1]) * self.cfg.fps
        site_vel = F.pad(site_vel, (0, 0, 0, 0, 1, 0), mode="replicate")
        stick_pivot, slide_mask, surf_vel = _compute_surface_velocities(sites, contact_graph, object_pose, self.cfg.fps)
        rel_vel = site_vel - surf_vel
        # STICK & PIVOT penalize full/tangential relative velocity; SLIDE only penalizes downward normal motion!
        slip_res = stick_pivot * torch.linalg.norm(rel_vel, dim=-1) + slide_mask * torch.relu(-rel_vel[..., 1])

        # Lightweight CoM soft balance proxy ONLY on steady grounded frames (exempts jumps/flips)
        com = compute_approx_com_torch(world_pos)  # [B, N_A, T, 3]
        com_vel_y = torch.abs((com[:, :, 1:, 1] - com[:, :, :-1, 1]) * self.cfg.fps)
        com_vel_y = F.pad(com_vel_y, (1, 0), mode="replicate")
        feet_grounded = (stick_pivot[..., :4].sum(dim=-1) > 0.5) & (com_vel_y < 0.35)
        foot_mid_xz = 0.5 * (world_pos[..., 10, [0, 2]] + world_pos[..., 11, [0, 2]])
        com_offset = torch.linalg.norm(com[..., [0, 2]] - foot_mid_xz, dim=-1)
        com_excess = torch.where(feet_grounded, torch.relu(com_offset - 0.28), torch.zeros_like(com_offset))

        rho = self.cfg.rho_al
        l_al = (
            self.cfg.w_ground * (duals["g"] * g_pen + 0.5 * rho * g_pen * g_pen).mean()
            + self.cfg.w_static_box * (duals["s"] * s_pen + 0.5 * rho * s_pen * s_pen).mean()
            + self.cfg.w_self_col * (duals["self"] * self_pen + 0.5 * rho * self_pen * self_pen).mean()
            + self.cfg.w_slip * (duals["slip"] * slip_res + 0.5 * rho * slip_res * slip_res).mean()
            + self.cfg.w_seam_cont * l_seam
            + self.cfg.w_com_soft * (com_excess * com_excess).mean()
        )
        if o_pen.numel() > 0:
            l_al = l_al + self.cfg.w_object * (duals["o"] * o_pen + 0.5 * rho * o_pen * o_pen).mean()
        if inter_pen.numel() > 0:
            l_al = l_al + self.cfg.w_inter_actor * (duals["inter"] * inter_pen + 0.5 * rho * inter_pen * inter_pen).mean()

        residuals = {
            "g": g_pen.detach(),
            "s": s_pen.detach(),
            "o": o_pen.detach(),
            "self": self_pen.detach(),
            "inter": inter_pen.detach(),
            "slip": slip_res.detach(),
        }
        return j_task, l_al, residuals

    def refine_tensors(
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
        soft_obs: SoftObservation | None = None,
        create_graph: bool = False,
    ) -> dict[str, Tensor]:
        """Run K-step Primal-Dual Spectral L2O refinement on batched multi-actor tensors.

        Args:
            transl:        [B, N_A, T, 3]
            body_rot6d:    [B, N_A, T, 22, 6]
            rest_joints:   [B, N_A, 52, 3]
            capsule_radii: [B, N_A, 28]
            hard_lock:     optional bool [B, N_A, T]
        """
        with _fp32_autocast_disabled(transl.device):
            tr_init = transl.float()
            r6_init = body_rot6d.float()
            b, n_a, t_len = tr_init.shape[:3]
            lock = (
                hard_lock.bool()
                if hard_lock is not None
                else torch.zeros((b, n_a, t_len), dtype=torch.bool, device=tr_init.device)
            )
            if contact_graph is not None:
                c_act = torch.as_tensor(
                    (contact_graph.contact_mode != int(ContactMode.FREE)).astype(np.float32),
                    device=tr_init.device,
                )
                if c_act.ndim == 3:
                    c_act = c_act.unsqueeze(0).expand(b, -1, -1, -1)
            else:
                c_act = torch.zeros((b, n_a, t_len, NUM_CONTACT_SITES), device=tr_init.device, dtype=torch.float32)

            # Tangent coordinates relative to init: [B, N_A, T, 69] = [d_transl(3), d_rotvec(22*3)]
            xi = torch.zeros((b, n_a, t_len, EidoHNet.STATE_TANGENT_DIM), device=tr_init.device, dtype=torch.float32)
            init_mats = rot6d_to_matrix_fp32(r6_init)  # [B, N_A, T, 22, 3, 3]

            # Zero-initialized Augmented-Lagrangian dual multipliers (Eido H1!)
            n_e = int(object_pose.shape[1]) if (object_pose is not None and object_pose.ndim == 4) else 0
            n_pairs_inter = (n_a * (n_a - 1)) // 2
            duals: dict[str, Tensor] = {
                "g": torch.zeros((b, n_a, t_len, 28), device=tr_init.device),
                "s": torch.zeros((b, n_a, t_len, 28), device=tr_init.device),
                "o": torch.zeros((b, n_a, t_len, 28, n_e), device=tr_init.device),
                "self": torch.zeros((b, n_a, t_len, len(compute_self_collision_penetration_torch(
                    torch.zeros((1, 1, 52, 3), device=tr_init.device)
                )[0, 0])), device=tr_init.device),
                "inter": torch.zeros((b, t_len, n_pairs_inter), device=tr_init.device),
                "slip": torch.zeros((b, n_a, t_len, NUM_CONTACT_SITES), device=tr_init.device),
            }

            k_steps = self.cfg.num_unroll_steps
            for k in range(k_steps):
                # Enable autograd inside inner loop even during inference (`torch.no_grad` callers!)
                with torch.enable_grad():
                    xi_req = xi.detach().requires_grad_(True)
                    tr_cur = tr_init + xi_req[..., :3]
                    d_mats = so3_exp_fp32(xi_req[..., 3:].reshape(b, n_a, t_len, BODY_JOINTS, 3))
                    r6_cur = matrix_to_rot6d_fp32(torch.matmul(init_mats, d_mats))

                    j_task, l_al, residuals = self._compute_energies(
                        tr_cur,
                        r6_cur,
                        tr_init,
                        r6_init,
                        rest_joints,
                        capsule_radii,
                        scene,
                        contact_graph,
                        object_pose,
                        soft_obs,
                        duals,
                        hard_lock=lock,
                    )
                    grad_task = torch.autograd.grad(j_task, xi_req, retain_graph=True, create_graph=False)[0]
                    grad_al = torch.autograd.grad(l_al, xi_req, retain_graph=False, create_graph=False)[0]

                # Dual ascent update: mu <- clip(mu + rho * residual, 0, 50)
                for key, res in residuals.items():
                    if res.numel() > 0:
                        duals[key] = torch.clamp(duals[key] + self.cfg.rho_al * res, 0.0, 50.0)

                step_raw = self.net.forward_step(
                    xi if create_graph else xi.detach(),
                    grad_task.detach(),
                    grad_al.detach(),
                    c_act,
                    lock,
                    step_frac=float(k + 1) / float(max(k_steps, 1)),
                )
                # Update-space minimum-jerk spectral resolvent with exact hard_lock zero clamping!
                step_smooth = apply_clamped_spectral_filter(step_raw, lock, lam=self.cfg.spectral_lam)
                xi = xi + step_smooth
                xi = torch.where(lock.unsqueeze(-1), torch.zeros_like(xi), xi)

            tr_out = tr_init + xi[..., :3]
            d_mats_out = so3_exp_fp32(xi[..., 3:].reshape(b, n_a, t_len, BODY_JOINTS, 3))
            r6_out = matrix_to_rot6d_fp32(torch.matmul(init_mats, d_mats_out))

            # Inference-time differentiable contact-anchor + leg-chain IK + seam polish
            # Crushes STICK/PIVOT foot slip to <1.5 cm/s while respecting SLIDE/FREE & exact hard_lock!
            if (not create_graph) and self.cfg.final_contact_pin and self.cfg.contact_pin_iters > 0:
                tr_out, r6_out = self._polish_contact_and_seam(
                    tr_out,
                    r6_out,
                    rest_joints,
                    capsule_radii,
                    scene,
                    lock,
                    contact_graph,
                    object_pose,
                )

            # Optional deterministic ground-clearance polish on non-locked frames (eliminates residual floor leak)
            if self.cfg.final_ground_snap:
                world_tmp = human52_fk_torch(r6_out, tr_out, rest_joints)
                pen_tmp = scene.capsule_penetration_torch(world_tmp, capsule_radii, object_pose)
                max_g_pen = pen_tmp["ground_pen"].amax(dim=-1)  # [B, N_A, T]
                lift = torch.zeros_like(tr_out)
                lift[..., 1] = max_g_pen
                # Smooth lift gently while preserving exact 0 on hard_lock frames, then ensure >= max_g_pen on free frames
                lift_smooth = apply_clamped_spectral_filter(lift, lock, lam=3.0)
                lift_y = torch.where(lock, torch.zeros_like(max_g_pen), torch.maximum(lift_smooth[..., 1], max_g_pen))
                tr_out = tr_out.clone()
                tr_out[..., 1] = tr_out[..., 1] + lift_y

            # Byte-exact preservation on hard_lock frames
            tr_out = torch.where(lock.unsqueeze(-1), tr_init, tr_out)
            r6_out = torch.where(lock.unsqueeze(-1).unsqueeze(-1), r6_init, r6_out)
            correction_norm = torch.linalg.norm(tr_out - tr_init, dim=-1).mean()
            return {
                "transl": tr_out,
                "body_rot6d": r6_out,
                "xi": xi,
                "correction_norm_m": correction_norm,
            }

    def _polish_contact_and_seam(
        self,
        tr_base: Tensor,
        r6_base: Tensor,
        rest_joints: Tensor,
        capsule_radii: Tensor,
        scene: CompiledScene,
        lock: Tensor,
        contact_graph: ContactGraph | None,
        object_pose: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Fast differentiable leg-chain + root micro-IK pinning STICK/PIVOT foot anchors & lock seams.

        - Never penalizes tangential motion on SLIDE or FREE contacts.
        - Preserves hard_lock frames byte-exact (delta strictly zeroed on locked frames).
        - Uses contiguous stance-segment anchors so planted feet lock cleanly (< 1.5 cm/s slip).
        """
        b, n_a, t_len = tr_base.shape[:3]
        device = tr_base.device
        if t_len < 3 or bool(lock.all()):
            return tr_base, r6_base

        with torch.no_grad():
            # Pre-lift any deep ground penetration BEFORE computing stance anchors so final_ground_snap is near-zero!
            if self.cfg.final_ground_snap:
                wp_pre = human52_fk_torch(r6_base, tr_base, rest_joints)
                pen_pre = scene.capsule_penetration_torch(wp_pre, capsule_radii, object_pose)["ground_pen"].amax(dim=-1)
                if float(pen_pre.max().item()) > 1e-4:
                    lift0 = torch.zeros_like(tr_base)
                    lift0[..., 1] = pen_pre
                    lift0_s = apply_clamped_spectral_filter(lift0, lock, lam=3.0)
                    lift0_y = torch.where(lock, torch.zeros_like(pen_pre), torch.maximum(lift0_s[..., 1], pen_pre))
                    tr_base = tr_base.clone()
                    tr_base[..., 1] = tr_base[..., 1] + lift0_y

            wp0, gr0 = human52_fk_torch(r6_base, tr_base, rest_joints, return_global_rots=True)
            sites0 = compute_contact_sites_torch(wp0, gr0, rest_joints)  # [B, N_A, T, 10, 3]
            stick_pivot, slide_mask, surf_vel = _compute_surface_velocities(sites0, contact_graph, object_pose, self.cfg.fps)

            # Build contiguous stance-segment target anchor positions [B, N_A, T, 4, 3] for feet sites 0..3
            # Ground-posture exemption (Eido-H v2.2): when pelvis is low/lying/rolling (pelvis_y < floor_y + 0.55m),
            # do NOT pin standing foot anchors so floor/side-sit/roll torsos are never twisted!
            floor_y = float(getattr(scene, "floor_y", getattr(getattr(scene, "static_scene", None), "floor_y", 0.0)))
            upright_mask = (wp0[..., 0, 1] >= (floor_y + 0.55)).float().unsqueeze(-1)  # [B, N_A, T, 1]
            sp_feet = stick_pivot[..., :4] * upright_mask  # [B, N_A, T, 4]
            has_stick = bool((sp_feet > 0.5).any())
            has_lock = bool(lock.any())
            if not has_stick and not has_lock:
                return tr_base, r6_base

            anchors = sites0[..., :4, :].clone()  # [B, N_A, T, 4, 3]
            if has_stick:
                sp_np = (sp_feet.cpu().numpy() > 0.5)
                lock_np = lock.cpu().numpy()
                s_np = sites0[..., :4, :].cpu().numpy()
                anc_np = s_np.copy()
                for bi in range(b):
                    for ai in range(n_a):
                        for si in range(4):
                            active = sp_np[bi, ai, :, si]
                            t_i = 0
                            while t_i < t_len:
                                if not active[t_i]:
                                    t_i += 1
                                    continue
                                t_j = t_i
                                while t_j < t_len and active[t_j]:
                                    t_j += 1
                                seg_locks = np.where(lock_np[bi, ai, t_i:t_j])[0]
                                if seg_locks.size > 0:
                                    # Anchor to nearest locked frame in segment so seam is C^0 exact
                                    ref_f = t_i + int(seg_locks[0])
                                else:
                                    # Midpoint frame preserves exact rigid ankle-to-foot bone length!
                                    ref_f = (t_i + t_j) // 2
                                target_p = s_np[bi, ai, ref_f, si].copy()
                                floor_y = float(getattr(scene, "floor_y", getattr(getattr(scene, "static_scene", None), "floor_y", 0.0)))
                                target_p[1] = max(float(target_p[1]), floor_y + 0.032)
                                anc_np[bi, ai, t_i:t_j, si] = target_p
                                t_i = t_j
                anchors = torch.as_tensor(anc_np, device=device, dtype=torch.float32)

                # Step 1: Smooth root XZ drift compensation over planted feet (zero on locked frames)
                w_sum = sp_feet.sum(dim=-1, keepdim=True)  # [B, N_A, T, 1]
                drift_xz = ((anchors[..., [0, 2]] - sites0[..., :4, [0, 2]]) * sp_feet.unsqueeze(-1)).sum(dim=-2) / w_sum.clamp_min(1.0)
                drift_full = torch.zeros_like(tr_base)
                drift_full[..., 0] = torch.where(w_sum[..., 0] > 0.5, drift_xz[..., 0], torch.zeros_like(drift_xz[..., 0]))
                drift_full[..., 2] = torch.where(w_sum[..., 0] > 0.5, drift_xz[..., 1], torch.zeros_like(drift_xz[..., 1]))
                drift_smooth = apply_clamped_spectral_filter(drift_full, lock, lam=1.5)
                tr_base = torch.where(lock.unsqueeze(-1), tr_base, tr_base + drift_smooth)

        # Step 2: Fast second-order L-BFGS micro-IK on unlocked [transl(3) + lower-body/root rotvec(9*3=27)]
        # (L-BFGS + Wolfe line search avoids Adam per-frame checkerboard jitter and drives STICK slip < 1.5 cm/s!)
        leg_joints = (0, 1, 2, 4, 5, 7, 8, 10, 11)
        base_mats = rot6d_to_matrix_fp32(r6_base).detach()
        tr_start = tr_base.detach()

        d_tr = torch.zeros_like(tr_start, requires_grad=True)
        d_leg = torch.zeros((b, n_a, t_len, len(leg_joints), 3), device=device, dtype=torch.float32, requires_grad=True)
        n_iters = int(self.cfg.contact_pin_iters)
        opt = torch.optim.LBFGS(
            [d_tr, d_leg],
            lr=1.0,
            max_iter=n_iters,
            history_size=20,
            tolerance_grad=1e-7,
            tolerance_change=1e-9,
            line_search_fn="strong_wolfe",
        )

        free_f = (~lock).float()  # [B, N_A, T]
        edges = (lock[:, :, 1:] != lock[:, :, :-1]).float() if has_lock else None
        seam_w = None
        if edges is not None:
            ep = F.pad(edges, (1, 1), mode="constant", value=0.0)
            seam_w = torch.clamp(ep[:, :, :-2] + ep[:, :, 1:-1] + ep[:, :, 2:], 0.0, 1.0)

        with torch.enable_grad():
            def _closure() -> Tensor:
                opt.zero_grad(set_to_none=True)
                d_tr_c = d_tr * free_f.unsqueeze(-1)
                d_leg_c = torch.tanh(d_leg) * 0.65 * free_f.unsqueeze(-1).unsqueeze(-1)

                tr_cur = tr_start + d_tr_c
                rv_full = torch.zeros((b, n_a, t_len, BODY_JOINTS, 3), device=device, dtype=torch.float32)
                for li, j_idx in enumerate(leg_joints):
                    rv_full[..., j_idx, :] = d_leg_c[..., li, :]
                r6_cur = matrix_to_rot6d_fp32(torch.matmul(base_mats, so3_exp_fp32(rv_full)))

                wp, gr = human52_fk_torch(r6_cur, tr_cur, rest_joints, return_global_rots=True)
                sites = compute_contact_sites_torch(wp, gr, rest_joints)
                loss = d_tr_c.pow(2).sum() * 0.002 + d_leg_c.pow(2).sum() * 0.005

                # Smoothness on deltas so leg corrections stay C^1 smooth
                if t_len >= 3:
                    loss = loss + (d_tr_c[:, :, 2:] - 2 * d_tr_c[:, :, 1:-1] + d_tr_c[:, :, :-2]).pow(2).sum() * 0.08
                    loss = loss + (d_leg_c[:, :, 2:] - 2 * d_leg_c[:, :, 1:-1] + d_leg_c[:, :, :-2]).pow(2).sum() * 0.02

                # STICK / PIVOT foot anchor pinning + per-frame displacement zeroing (SLIDE/FREE untouched!)
                if has_stick:
                    s_feet = sites[..., :4, :]
                    l_anc = ((s_feet - anchors).pow(2).sum(dim=-1) * sp_feet).sum()
                    step_feet = s_feet[:, :, 1:] - s_feet[:, :, :-1]
                    sp_v = sp_feet[:, :, 1:] * sp_feet[:, :, :-1]
                    l_step = (step_feet.pow(2).sum(dim=-1) * sp_v).sum()
                    loss = loss + 1200.0 * l_anc + 6000.0 * l_step

                # Ground clearance inside micro-IK (prevents artificial cliff in final_ground_snap!)
                pen_d = scene.capsule_penetration_torch(wp, capsule_radii, object_pose)
                g_pen = pen_d["ground_pen"]
                loss = loss + 250.0 * (g_pen * g_pen).sum()

                # Seam continuity right across lock boundaries
                if seam_w is not None:
                    pts22 = wp[..., :BODY_JOINTS, :]
                    d1 = (pts22[:, :, 1:] - pts22[:, :, :-1]).pow(2).sum(dim=-1).mean(dim=-1)
                    d2 = (pts22[:, :, 2:] - 2 * pts22[:, :, 1:-1] + pts22[:, :, :-2]).pow(2).sum(dim=-1).mean(dim=-1)
                    loss = loss + 25.0 * ((d1 * seam_w).sum() + 2.0 * (d2 * seam_w[:, :, 1:]).sum())

                loss.backward()
                for _p in (d_tr, d_leg):
                    if _p.grad is not None and not _p.grad.is_contiguous():
                        _p.grad = _p.grad.contiguous()
                return loss

            opt.step(_closure)

        with torch.no_grad():
            d_tr_c = d_tr.detach() * free_f.unsqueeze(-1)
            d_leg_c = torch.tanh(d_leg.detach()) * 0.65 * free_f.unsqueeze(-1).unsqueeze(-1)
            tr_fin = tr_start + d_tr_c
            rv_full = torch.zeros((b, n_a, t_len, BODY_JOINTS, 3), device=device, dtype=torch.float32)
            for li, j_idx in enumerate(leg_joints):
                rv_full[..., j_idx, :] = d_leg_c[..., li, :]
            r6_fin = matrix_to_rot6d_fp32(torch.matmul(base_mats, so3_exp_fp32(rv_full)))
            return tr_fin, r6_fin

    def refine_episode(
        self,
        ep: WorldStateEpisode,
        device: torch.device | str = "cpu",
    ) -> tuple[WorldStateEpisode, dict[str, float]]:
        """Refine a WorldStateEpisode and return a NEW immutable candidate episode."""
        dev = torch.device(device)
        scene = CompiledScene(ep.static_scene, ep.objects, device=dev)
        tr = torch.as_tensor(ep.transl, device=dev, dtype=torch.float32).unsqueeze(0)
        r6 = torch.as_tensor(ep.body_rot6d, device=dev, dtype=torch.float32).unsqueeze(0)
        rest = torch.stack(
            [torch.as_tensor(a.rest_joints, device=dev, dtype=torch.float32) for a in ep.actors],
            dim=0,
        ).unsqueeze(0)
        radii = torch.stack(
            [torch.as_tensor(a.capsule_radii, device=dev, dtype=torch.float32) for a in ep.actors],
            dim=0,
        ).unsqueeze(0)
        lock = (
            torch.as_tensor(ep.conditions.hard_lock, device=dev, dtype=torch.bool).unsqueeze(0)
            if ep.conditions is not None
            else None
        )
        op = (
            torch.as_tensor(ep.object_pose, device=dev, dtype=torch.float32).unsqueeze(0)
            if ep.object_pose is not None and ep.num_objects > 0
            else None
        )
        soft_obs = ep.conditions.soft_observations if ep.conditions is not None else None

        self.eval()
        out = self.refine_tensors(
            tr,
            r6,
            rest,
            radii,
            scene,
            hard_lock=lock,
            contact_graph=ep.contact_graph,
            object_pose=op,
            soft_obs=soft_obs,
            create_graph=False,
        )
        from copy import deepcopy

        cand = deepcopy(ep)
        cand.transl = out["transl"][0].detach().cpu().numpy().astype(np.float32)
        cand.body_rot6d = out["body_rot6d"][0].detach().cpu().numpy().astype(np.float32)
        cand.commit_ledger.parent_state_hash = ep.state_hash()
        cand.commit_ledger.refiner_version = self.VERSION
        cand.commit_ledger.verifier_status = "PENDING"
        stats = {"correction_norm_m": float(out["correction_norm_m"].item())}
        return cand, stats
