"""On-the-fly synthetic complex camera motion, partial-body cropping, and shot-cut soft-observation generator.

Turns ANY clean 3D WorldStateEpisode into realistic noisy partial video observations
(`obs_2d_kp`, `obs_visibility`, `obs_sigma`, `cam_extrinsics_gv`, `cam_conf`, `shot_cut_flags`)
with zero manual video labeling cost.
"""

from __future__ import annotations

import math
import numpy as np
import torch
from torch import Tensor

from g2h.kora2_runtime.geometry.human_kinematics import _fp32_autocast_disabled, human52_fk_torch
from g2h.kora2_runtime.schema.foundation_v2 import BODY_JOINTS, SoftObservation


# Lower-body joint indices (hips, knees, ankles, feet) commonly cropped out in medium/close-up shots
LOWER_BODY_INDICES: tuple[int, ...] = (1, 2, 4, 5, 7, 8, 10, 11)


def _look_at_w2c(cam_pos: Tensor, target: Tensor) -> Tensor:
    """Build gravity-aligned Y-up world-to-camera SE(3) [T, 4, 4] looking from cam_pos to target."""
    fwd = target - cam_pos
    fwd = fwd / torch.clamp(torch.linalg.norm(fwd, dim=-1, keepdim=True), min=1e-6)
    world_up = torch.tensor([0.0, 1.0, 0.0], device=cam_pos.device, dtype=torch.float32).expand_as(fwd)
    right = torch.cross(fwd, world_up, dim=-1)
    right = right / torch.clamp(torch.linalg.norm(right, dim=-1, keepdim=True), min=1e-6)
    # Camera frame: +X right, -Y up (image down), +Z forward
    cam_y = torch.cross(fwd, right, dim=-1)
    rot = torch.stack((right, cam_y, fwd), dim=-2)  # [T, 3, 3] rows are camera axes in world
    t_vec = -torch.einsum("tij,tj->ti", rot, cam_pos)
    mat = torch.eye(4, device=cam_pos.device, dtype=torch.float32).unsqueeze(0).repeat(cam_pos.shape[0], 1, 1)
    mat[:, :3, :3] = rot
    mat[:, :3, 3] = t_vec
    return mat


def synthesize_partial_video_observations(
    body_rot6d: Tensor,
    transl: Tensor,
    rest_joints: Tensor | None = None,
    *,
    mode: str = "orbit_upper_closeup",
    img_w: float = 1280.0,
    img_h: float = 720.0,
    focal_px: float = 1000.0,
    kp_noise_px: float = 4.0,
    slam_dropout_prob: float = 0.0,
    seed: int = 0,
) -> SoftObservation:
    """Synthesize complex-camera + partial-body soft observations from clean 3D motion.

    Args:
        body_rot6d: [N_A, T, 22, 6]
        transl:     [N_A, T, 3]
        rest_joints: optional [N_A, 52, 3] or [52, 3]
        mode:
          - "orbit_full": smooth 180-deg orbiting camera, full body mostly visible
          - "orbit_upper_closeup": orbiting close-up framing torso/head -> lower body cropped (vis=0)
          - "handheld_shot_cuts": handheld jitter + mid-clip 90-deg shot cut + intermittent occlusion
    """
    with _fp32_autocast_disabled(body_rot6d.device):
        rng = np.random.default_rng(seed)
        n_a, t_len = int(transl.shape[0]), int(transl.shape[1])
        world_pts = human52_fk_torch(body_rot6d, transl, rest_joints)[..., :BODY_JOINTS, :]  # [N_A, T, 22, 3]
        # Track group center at chest/pelvis height
        group_pelvis = world_pts[:, :, 0, :].mean(dim=0)  # [T, 3]
        group_chest = world_pts[:, :, 9, :].mean(dim=0)   # [T, 3]

        t_norm = torch.linspace(0.0, 1.0, t_len, device=transl.device, dtype=torch.float32)
        shot_cuts = np.zeros(t_len, dtype=bool)

        if mode == "orbit_upper_closeup":
            az = 0.4 + 2.6 * t_norm
            radius = 2.0 + 0.15 * torch.sin(4.0 * math.pi * t_norm)
            target = group_chest + torch.tensor([0.0, 0.12, 0.0], device=transl.device)
            cam_y = target[:, 1] + 0.10 + 0.08 * torch.cos(3.0 * math.pi * t_norm)
            focal = focal_px * 1.45  # tight telephoto close-up crops out legs!
        elif mode == "handheld_shot_cuts":
            cut_t = t_len // 2
            shot_cuts[cut_t] = True
            az = torch.where(
                torch.arange(t_len, device=transl.device) < cut_t,
                0.2 + 0.5 * t_norm,
                1.8 + 0.6 * t_norm,
            )
            jitter = torch.as_tensor(rng.normal(0.0, 0.04, size=(t_len, 3)), device=transl.device, dtype=torch.float32)
            radius = torch.full((t_len,), 3.1, device=transl.device)
            target = group_pelvis + jitter
            cam_y = target[:, 1] + 0.35 + jitter[:, 1]
            focal = focal_px
        else:  # orbit_full
            az = -0.6 + 2.4 * t_norm
            radius = torch.full((t_len,), 3.6, device=transl.device)
            target = group_pelvis
            cam_y = target[:, 1] + 0.35
            focal = focal_px

        cam_pos = torch.stack(
            (target[:, 0] + radius * torch.sin(az), cam_y, target[:, 2] + radius * torch.cos(az)),
            dim=-1,
        )
        w2c = _look_at_w2c(cam_pos, target)  # [T, 4, 4]
        rot = w2c[:, :3, :3]
        t_vec = w2c[:, :3, 3]

        # Project [N_A, T, 22, 3] -> camera coords & 2D pixels
        pts_cam = torch.einsum("tij,ntkj->ntki", rot, world_pts) + t_vec[None, :, None, :]
        z_cam = pts_cam[..., 2]
        u = focal * (pts_cam[..., 0] / torch.clamp(z_cam, min=0.1)) + (img_w * 0.5)
        v = focal * (pts_cam[..., 1] / torch.clamp(z_cam, min=0.1)) + (img_h * 0.5)
        kp2d = torch.stack((u, v), dim=-1)

        # Frustum visibility check (never hallucinate out-of-frame lower limbs!)
        vis = (z_cam > 0.25) & (u >= 0.0) & (u <= img_w) & (v >= 0.0) & (v <= img_h)
        if mode == "orbit_upper_closeup":
            # Explicitly ensure lower-body occlusion stress test even if actor crouches
            vis[:, :, list(LOWER_BODY_INDICES)] = False
        elif mode == "handheld_shot_cuts":
            # Random 10% transient limb occlusion burst
            occ = torch.as_tensor(rng.random((n_a, t_len, BODY_JOINTS)) < 0.10, device=transl.device)
            vis = vis & (~occ)

        # Add detector noise + explicit obs_sigma
        noise = torch.as_tensor(
            rng.normal(0.0, kp_noise_px, size=(n_a, t_len, BODY_JOINTS, 2)),
            device=transl.device,
            dtype=torch.float32,
        )
        kp2d_noisy = torch.where(vis.unsqueeze(-1), kp2d + noise, torch.zeros_like(kp2d))
        sigma = torch.where(vis, torch.full_like(z_cam, kp_noise_px), torch.full_like(z_cam, 1e4))

        intr = torch.tensor([focal, focal, img_w * 0.5, img_h * 0.5], dtype=torch.float32, device=transl.device)
        intr = intr.unsqueeze(0).repeat(t_len, 1)

        cam_conf = np.full((t_len,), 0.92, dtype=np.float32)
        if slam_dropout_prob > 0.0:
            drop = rng.random(t_len) < slam_dropout_prob
            cam_conf[drop] = 0.05

        return SoftObservation(
            obs_2d_kp=kp2d_noisy.cpu().numpy().astype(np.float32),
            obs_visibility=vis.cpu().numpy().astype(np.uint8),
            obs_sigma=sigma.cpu().numpy().astype(np.float32),
            cam_intrinsics=intr.cpu().numpy().astype(np.float32),
            cam_extrinsics_gv=w2c.cpu().numpy().astype(np.float32),
            cam_conf=cam_conf,
            shot_cut_flags=shot_cuts,
        )
