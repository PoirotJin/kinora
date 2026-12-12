"""Analytical Stage 1 -> Stage 2 Macro Reachability Guard.

Directly addresses GPT Pro's Macro->Body feasibility mismatch diagnosis:
before feeding generated Stage-1 Macro trajectories into BodyFlowDiT, verifies:
1. Arm reach envelope for active hand contacts against dynamic objects / other actors;
2. Leg reach / root height envelope above local walkable terrain;
3. Minimum inter-actor pelvis clearance.

Provides both fast structured rejection (`check_macro_reachability`) and gentle
analytical projection (`project_macro_feasible`) to avoid forcing BodyFlowDiT
to solve impossible kinematic constraints.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import Tensor

from g2h.kora2_runtime.geometry.human_kinematics import (
    _fp32_autocast_disabled,
    rot6d_to_matrix_fp32,
)
from g2h.kora2_runtime.geometry.scene_compiler import CompiledScene
from g2h.kora2_runtime.schema.foundation_v2 import ActorEntity, ContactGraph, ContactMode


@dataclass
class ReachabilityReport:
    feasible: bool
    max_arm_overreach_m: float
    max_leg_overstretch_m: float
    min_pelvis_clearance_m: float
    violating_frames: list[int] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feasible": self.feasible,
            "max_arm_overreach_m": round(self.max_arm_overreach_m, 5),
            "max_leg_overstretch_m": round(self.max_leg_overstretch_m, 5),
            "min_pelvis_clearance_m": round(self.min_pelvis_clearance_m, 5),
            "num_violating_frames": len(self.violating_frames),
            "reasons": list(self.reasons),
        }


def check_macro_reachability(
    transl: Tensor,
    root_rot6d: Tensor,
    actors: list[ActorEntity],
    scene: CompiledScene,
    contact_graph: ContactGraph | None = None,
    object_pose: Tensor | None = None,
    *,
    arm_reach_margin: float = 1.06,
    leg_height_max_ratio: float = 1.18,
    min_pelvis_clearance_m: float = 0.30,
) -> ReachabilityReport:
    """Evaluate analytical Stage-1 Macro kinematic feasibility.

    Args:
        transl:      [N_A, T, 3]
        root_rot6d:  [N_A, T, 6]
        object_pose: optional [N_E, T, 15]
    """
    with _fp32_autocast_disabled(transl.device):
        tr = transl.float()
        r_mats = rot6d_to_matrix_fp32(root_rot6d.float())  # [N_A, T, 3, 3]
        n_a, t_len = int(tr.shape[0]), int(tr.shape[1])

        max_arm_overreach = 0.0
        max_leg_overstretch = 0.0
        min_clearance = float("inf")
        bad_frames: set[int] = set()
        reasons: list[str] = []

        # 1. Leg / standing clearance check against local terrain height
        for i, actor in enumerate(actors):
            rest0 = torch.as_tensor(actor.rest_joints[0], device=tr.device, dtype=torch.float32)
            pelvis_w = tr[i] + rest0[None, :]  # [T, 3]
            floor_h, _ = scene.query_floor_height_torch(pelvis_w[:, [0, 2]])
            clearance = pelvis_w[:, 1] - floor_h
            # Max reachable standing pelvis height ~ leg_length + foot thickness
            max_h = (actor.leg_length_m + 0.14) * leg_height_max_ratio
            over = torch.relu(clearance - max_h)
            if contact_graph is not None:
                # Only enforce leg overstretch when at least one foot is in active terrain contact
                foot_modes = contact_graph.contact_mode[i, :t_len, :4]
                foot_targets = contact_graph.target_entity_idx[i, :t_len, :4]
                foot_grounded = torch.as_tensor(
                    np.any((foot_modes != int(ContactMode.FREE)) & (foot_targets == 0), axis=-1),
                    device=tr.device,
                    dtype=torch.bool,
                )
                over = torch.where(foot_grounded, over, torch.zeros_like(over))
            val = float(over.max().item()) if over.numel() else 0.0
            if val > max_arm_overreach or val > 0.0:
                max_leg_overstretch = max(max_leg_overstretch, val)
            if val > 0.02:
                bad_idx = torch.nonzero(over > 0.02, as_tuple=False).flatten().tolist()
                bad_frames.update(int(f) for f in bad_idx)

        # 2. Arm reach envelope for active hand contacts on dynamic objects
        if contact_graph is not None and object_pose is not None and object_pose.shape[0] > 0:
            op = object_pose.float()
            n_e = int(op.shape[0])
            for i, actor in enumerate(actors):
                rest = torch.as_tensor(actor.rest_joints, device=tr.device, dtype=torch.float32)
                pelvis_w = tr[i] + rest[0][None, :]
                max_reach = actor.arm_length_m * arm_reach_margin + 0.08  # + shoulder/palm allowance
                for site_idx, sh_joint in ((6, 16), (7, 17)):  # left_hand/left_shoulder, right_hand/right_shoulder
                    sh_off = rest[sh_joint] - rest[0]
                    sh_w = pelvis_w + torch.einsum("tij,j->ti", r_mats[i], sh_off)
                    modes = contact_graph.contact_mode[i, :t_len, site_idx]
                    targets = contact_graph.target_entity_idx[i, :t_len, site_idx]
                    anchors = torch.as_tensor(
                        contact_graph.local_anchor[i, :t_len, site_idx, :3],
                        device=tr.device,
                        dtype=torch.float32,
                    )
                    for e_idx in range(n_e):
                        active_np = (modes != int(ContactMode.FREE)) & (targets == (e_idx + 1))
                        if not np.any(active_np):
                            continue
                        active = torch.as_tensor(active_np, device=tr.device, dtype=torch.bool)
                        obj_pos = op[e_idx, :, :3]
                        obj_rot = rot6d_to_matrix_fp32(op[e_idx, :, 3:9])
                        anchor_w = obj_pos + torch.einsum("tij,tj->ti", obj_rot, anchors)
                        dist = torch.linalg.norm(anchor_w - sh_w, dim=-1)
                        over = torch.where(active, torch.relu(dist - max_reach), torch.zeros_like(dist))
                        val = float(over.max().item())
                        max_arm_overreach = max(max_arm_overreach, val)
                        if val > 0.02:
                            bad_idx = torch.nonzero(over > 0.02, as_tuple=False).flatten().tolist()
                            bad_frames.update(int(f) for f in bad_idx)

        # 3. Inter-actor pelvis separation
        if n_a >= 2:
            for i in range(n_a):
                rest_i = torch.as_tensor(actors[i].rest_joints[0], device=tr.device, dtype=torch.float32)
                pi = tr[i] + rest_i[None, :]
                for j in range(i + 1, n_a):
                    rest_j = torch.as_tensor(actors[j].rest_joints[0], device=tr.device, dtype=torch.float32)
                    pj = tr[j] + rest_j[None, :]
                    dist_xz = torch.linalg.norm(pi[:, [0, 2]] - pj[:, [0, 2]], dim=-1)
                    d_min = float(dist_xz.min().item())
                    min_clearance = min(min_clearance, d_min)
                    if d_min < min_pelvis_clearance_m:
                        bad_idx = torch.nonzero(dist_xz < min_pelvis_clearance_m, as_tuple=False).flatten().tolist()
                        bad_frames.update(int(f) for f in bad_idx)
        else:
            min_clearance = 999.0

        if max_arm_overreach > 0.02:
            reasons.append(f"arm_overreach:{max_arm_overreach * 1000:.1f}mm")
        if max_leg_overstretch > 0.02:
            reasons.append(f"leg_overstretch:{max_leg_overstretch * 1000:.1f}mm")
        if n_a >= 2 and min_clearance < min_pelvis_clearance_m:
            reasons.append(f"pelvis_clearance:{min_clearance * 1000:.1f}mm<{min_pelvis_clearance_m * 1000:.0f}mm")

        return ReachabilityReport(
            feasible=len(reasons) == 0,
            max_arm_overreach_m=max_arm_overreach,
            max_leg_overstretch_m=max_leg_overstretch,
            min_pelvis_clearance_m=min_clearance if math.isfinite(min_clearance) else 999.0,
            violating_frames=sorted(bad_frames),
            reasons=reasons,
        )


import math  # noqa: E402


def project_macro_feasible(
    transl: Tensor,
    root_rot6d: Tensor,
    actors: list[ActorEntity],
    scene: CompiledScene,
    contact_graph: ContactGraph | None = None,
    object_pose: Tensor | None = None,
    hard_lock: Tensor | None = None,
    *,
    num_iters: int = 8,
) -> tuple[Tensor, Tensor | None]:
    """Fast analytical projection pulling infeasible Stage-1 Macro root/object tuples back inside reach."""
    with _fp32_autocast_disabled(transl.device):
        tr = transl.float().clone()
        t_len = int(tr.shape[1])
        op = object_pose.float().clone() if object_pose is not None else None
        r_mats = rot6d_to_matrix_fp32(root_rot6d.float())
        lock = hard_lock.bool() if hard_lock is not None else torch.zeros(tr.shape[:2], dtype=torch.bool, device=tr.device)

        for _ in range(num_iters):
            # Pull over-stretched grounded pelvis down toward max leg height
            for i, actor in enumerate(actors):
                rest0 = torch.as_tensor(actor.rest_joints[0], device=tr.device, dtype=torch.float32)
                pelvis_w = tr[i] + rest0[None, :]
                floor_h, _ = scene.query_floor_height_torch(pelvis_w[:, [0, 2]])
                max_h = (actor.leg_length_m + 0.14) * 1.12
                over = torch.relu((pelvis_w[:, 1] - floor_h) - max_h)
                if contact_graph is not None:
                    foot_grounded = torch.as_tensor(
                        np.any(
                            (contact_graph.contact_mode[i, :t_len, :4] != int(ContactMode.FREE))
                            & (contact_graph.target_entity_idx[i, :t_len, :4] == 0),
                            axis=-1,
                        ),
                        device=tr.device,
                        dtype=torch.bool,
                    )
                    over = torch.where(foot_grounded & (~lock[i]), over, torch.zeros_like(over))
                tr[i, :, 1] = tr[i, :, 1] - 0.5 * over

            # Pull over-reaching active hand-object pairs together
            if contact_graph is not None and op is not None and op.shape[0] > 0:
                for i, actor in enumerate(actors):
                    rest = torch.as_tensor(actor.rest_joints, device=tr.device, dtype=torch.float32)
                    max_reach = actor.arm_length_m * 1.02 + 0.05
                    for site_idx, sh_joint in ((6, 16), (7, 17)):
                        sh_off = rest[sh_joint] - rest[0]
                        pelvis_w = tr[i] + rest[0][None, :]
                        sh_w = pelvis_w + torch.einsum("tij,j->ti", r_mats[i], sh_off)
                        modes = contact_graph.contact_mode[i, :t_len, site_idx]
                        targets = contact_graph.target_entity_idx[i, :t_len, site_idx]
                        anchors = torch.as_tensor(
                            contact_graph.local_anchor[i, :t_len, site_idx, :3],
                            device=tr.device,
                            dtype=torch.float32,
                        )
                        for e_idx in range(op.shape[0]):
                            active_np = (modes != int(ContactMode.FREE)) & (targets == (e_idx + 1))
                            if not np.any(active_np):
                                continue
                            active = torch.as_tensor(active_np, device=tr.device, dtype=torch.bool)
                            obj_rot = rot6d_to_matrix_fp32(op[e_idx, :, 3:9])
                            anchor_w = op[e_idx, :, :3] + torch.einsum("tij,tj->ti", obj_rot, anchors)
                            delta = anchor_w - sh_w
                            dist = torch.linalg.norm(delta, dim=-1, keepdim=True).clamp_min(1e-6)
                            excess = torch.relu(dist - max_reach) * active.unsqueeze(-1).float()
                            dir_u = delta / dist
                            # Move unlocked actor root toward object (horizontal XZ) & gently pull object
                            actor_step = 0.35 * excess * (~lock[i]).unsqueeze(-1).float()
                            tr[i, :, 0] = tr[i, :, 0] + actor_step[:, 0] * dir_u[:, 0]
                            tr[i, :, 2] = tr[i, :, 2] + actor_step[:, 0] * dir_u[:, 2]
                            op[e_idx, :, 0] = op[e_idx, :, 0] - 0.35 * excess[:, 0] * dir_u[:, 0]
                            op[e_idx, :, 2] = op[e_idx, :, 2] - 0.35 * excess[:, 0] * dir_u[:, 2]

            # Separate overlapping actors in XZ
            n_a = tr.shape[0]
            if n_a >= 2:
                for i in range(n_a):
                    for j in range(i + 1, n_a):
                        delta_xz = tr[j, :, [0, 2]] - tr[i, :, [0, 2]]
                        dist = torch.linalg.norm(delta_xz, dim=-1, keepdim=True).clamp_min(1e-5)
                        need = torch.relu(0.32 - dist)
                        dir_xz = delta_xz / dist
                        wi = (~lock[i]).unsqueeze(-1).float()
                        wj = (~lock[j]).unsqueeze(-1).float()
                        tr[i, :, 0] = tr[i, :, 0] - 0.5 * need[:, 0] * dir_xz[:, 0] * wi[:, 0]
                        tr[i, :, 2] = tr[i, :, 2] - 0.5 * need[:, 0] * dir_xz[:, 1] * wi[:, 0]
                        tr[j, :, 0] = tr[j, :, 0] + 0.5 * need[:, 0] * dir_xz[:, 0] * wj[:, 0]
                        tr[j, :, 2] = tr[j, :, 2] + 0.5 * need[:, 0] * dir_xz[:, 1] * wj[:, 0]
        return tr, op
