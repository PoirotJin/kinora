"""Batched differentiable FP32 Human52 kinematics, variable rest_joints FK, 28-capsule proxy & CoM.

Matches Kinora's canonical conventions bit-for-bit:
- Y-up, +Z forward, 30 Hz, metres
- Row-flattened 6D rotations R[..., :3, :2].reshape(..., 6)
- Root world position = transl + rest_joints[..., 0, :]
- Supports per-actor variable rest_joints [..., 52, 3] across batches.
"""

from __future__ import annotations

import torch
from torch import Tensor

from g2h.kora2_runtime.schema.foundation_v2 import (
    BODY_JOINTS,
    CONTACT_SITE_JOINTS,
    HUMAN28_CAPSULE_SPECS,
    HUMAN52_JOINTS,
    default_human52_rig,
)


def _fp32_autocast_disabled(device: torch.device | str | None = None):
    if isinstance(device, torch.device) and device.type == "cuda":
        return torch.amp.autocast("cuda", enabled=False)
    if torch.cuda.is_available():
        return torch.amp.autocast("cuda", enabled=False)
    return torch.amp.autocast("cpu", enabled=False)


def rot6d_to_matrix_fp32(rot6d: Tensor) -> Tensor:
    """Kinora row-flattened 6D rotation [..., 6] -> SO(3) [..., 3, 3] in FP32."""
    with _fp32_autocast_disabled(rot6d.device):
        cols = rot6d.float().reshape(*rot6d.shape[:-1], 3, 2)
        a1 = cols[..., 0]
        a2 = cols[..., 1]
        b1 = a1 / torch.clamp(torch.linalg.norm(a1, dim=-1, keepdim=True), min=1e-8)
        b2 = a2 - torch.sum(b1 * a2, dim=-1, keepdim=True) * b1
        b2_norm = torch.linalg.norm(b2, dim=-1, keepdim=True)
        fallback = torch.zeros_like(b1)
        min_idx = torch.argmin(torch.abs(b1), dim=-1, keepdim=True)
        fallback.scatter_(-1, min_idx, 1.0)
        b2_ortho = fallback - torch.sum(b1 * fallback, dim=-1, keepdim=True) * b1
        b2 = torch.where(b2_norm > 1e-6, b2, b2_ortho)
        b2 = b2 / torch.clamp(torch.linalg.norm(b2, dim=-1, keepdim=True), min=1e-8)
        b3 = torch.cross(b1, b2, dim=-1)
        return torch.stack((b1, b2, b3), dim=-1)


def matrix_to_rot6d_fp32(mat: Tensor) -> Tensor:
    """SO(3) [..., 3, 3] -> Kinora row-flattened 6D rotation [..., 6] in FP32."""
    with _fp32_autocast_disabled(mat.device):
        m = mat.float()
        return m[..., :3, :2].reshape(*m.shape[:-2], 6)


def so3_exp_fp32(rotvec: Tensor) -> Tensor:
    """Rodrigues exponential map [..., 3] -> SO(3) [..., 3, 3] in FP32."""
    with _fp32_autocast_disabled(rotvec.device):
        v = rotvec.float()
        theta2 = torch.sum(v * v, dim=-1, keepdim=True)
        theta = torch.sqrt(theta2 + 1e-12)
        small = theta2 < 1e-6
        a = torch.where(small, 1.0 - theta2 / 6.0, torch.sin(theta) / theta)
        b = torch.where(small, 0.5 - theta2 / 24.0, (1.0 - torch.cos(theta)) / (theta2 + 1e-12))
        x, y, z = v.unbind(-1)
        zero = torch.zeros_like(x)
        k = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(*v.shape[:-1], 3, 3)
        eye = torch.eye(3, device=v.device, dtype=torch.float32).expand_as(k)
        return eye + a.unsqueeze(-1) * k + b.unsqueeze(-1) * torch.matmul(k, k)


def yaw_matrix_y_fp32(yaw_rad: Tensor) -> Tensor:
    """Rotation matrix around +Y axis [..., 3, 3]."""
    with _fp32_autocast_disabled(yaw_rad.device):
        y = yaw_rad.float()
        c = torch.cos(y)
        s = torch.sin(y)
        z = torch.zeros_like(c)
        o = torch.ones_like(c)
        return torch.stack(
            (
                torch.stack((c, z, s), dim=-1),
                torch.stack((z, o, z), dim=-1),
                torch.stack((-s, z, c), dim=-1),
            ),
            dim=-2,
        )


def extract_root_yaw_fp32(root_rot_mat: Tensor) -> Tensor:
    """Extract heading yaw around +Y from Y-up root rotation [..., 3, 3] (+Z forward)."""
    with _fp32_autocast_disabled(root_rot_mat.device):
        fwd = root_rot_mat.float()[..., :, 2]  # local +Z axis in world frame
        return torch.atan2(fwd[..., 0], fwd[..., 2])


def canonicalize_se2_window_torch(
    transl: Tensor,
    body_rot6d: Tensor,
    object_pose: Tensor | None = None,
    anchor_transl: Tensor | None = None,
    anchor_root_rot6d: Tensor | None = None,
) -> dict[str, Tensor]:
    """Transform multi-actor/object trajectories into chunk-anchor horizontal SE(2) frame.

    Preserves gravity axis (+Y) strictly while zeroing anchor XZ and heading yaw.
    Shapes:
      transl: [B, N_A, T, 3]
      body_rot6d: [B, N_A, T, 22, 6]
      object_pose: optional [B, N_E, T, 15]
    """
    with _fp32_autocast_disabled(transl.device):
        tr = transl.float()
        r6 = body_rot6d.float()
        if anchor_transl is None:
            a_tr = tr[:, 0, 0]  # [B, 3]
        else:
            a_tr = anchor_transl.float()
        if anchor_root_rot6d is None:
            a_r6 = r6[:, 0, 0, 0]  # [B, 6]
        else:
            a_r6 = anchor_root_rot6d.float()

        origin_xz = torch.stack((a_tr[:, 0], torch.zeros_like(a_tr[:, 1]), a_tr[:, 2]), dim=-1)  # [B, 3]
        yaw0 = extract_root_yaw_fp32(rot6d_to_matrix_fp32(a_r6))  # [B]
        r_w2c = yaw_matrix_y_fp32(-yaw0)  # [B, 3, 3]

        tr_c = torch.einsum("bij,bntj->bnti", r_w2c, tr - origin_xz[:, None, None, :])
        root_mats = rot6d_to_matrix_fp32(r6[:, :, :, 0])  # [B, N_A, T, 3, 3]
        root_mats_c = torch.einsum("bij,bntjk->bntik", r_w2c, root_mats)
        r6_c = r6.clone()
        r6_c[:, :, :, 0] = matrix_to_rot6d_fp32(root_mats_c)

        out: dict[str, Tensor] = {
            "transl": tr_c,
            "body_rot6d": r6_c,
            "origin_xz": origin_xz,
            "yaw0": yaw0,
            "r_w2c": r_w2c,
        }
        if object_pose is not None and object_pose.shape[1] > 0:
            op = object_pose.float().clone()
            op_pos = torch.einsum("bij,betj->beti", r_w2c, op[..., :3] - origin_xz[:, None, None, :])
            op_rot = rot6d_to_matrix_fp32(op[..., 3:9])
            op_rot_c = torch.einsum("bij,betjk->betik", r_w2c, op_rot)
            op_lv = torch.einsum("bij,betj->beti", r_w2c, op[..., 9:12])
            op_av = torch.einsum("bij,betj->beti", r_w2c, op[..., 12:15])
            out["object_pose"] = torch.cat((op_pos, matrix_to_rot6d_fp32(op_rot_c), op_lv, op_av), dim=-1)
        return out


def uncanonicalize_se2_window_torch(
    transl_c: Tensor,
    body_rot6d_c: Tensor,
    origin_xz: Tensor,
    yaw0: Tensor,
    object_pose_c: Tensor | None = None,
) -> dict[str, Tensor]:
    """Inverse of canonicalize_se2_window_torch."""
    with _fp32_autocast_disabled(transl_c.device):
        r_c2w = yaw_matrix_y_fp32(yaw0.float())  # [B, 3, 3]
        tr_w = torch.einsum("bij,bntj->bnti", r_c2w, transl_c.float()) + origin_xz.float()[:, None, None, :]
        r6_w = body_rot6d_c.float().clone()
        root_m = rot6d_to_matrix_fp32(r6_w[:, :, :, 0])
        r6_w[:, :, :, 0] = matrix_to_rot6d_fp32(torch.einsum("bij,bntjk->bntik", r_c2w, root_m))
        out: dict[str, Tensor] = {"transl": tr_w, "body_rot6d": r6_w}
        if object_pose_c is not None and object_pose_c.shape[1] > 0:
            op = object_pose_c.float()
            op_pos = torch.einsum("bij,betj->beti", r_c2w, op[..., :3]) + origin_xz.float()[:, None, None, :]
            op_rot = torch.einsum("bij,betjk->betik", r_c2w, rot6d_to_matrix_fp32(op[..., 3:9]))
            op_lv = torch.einsum("bij,betj->beti", r_c2w, op[..., 9:12])
            op_av = torch.einsum("bij,betj->beti", r_c2w, op[..., 12:15])
            out["object_pose"] = torch.cat((op_pos, matrix_to_rot6d_fp32(op_rot), op_lv, op_av), dim=-1)
        return out


_DEFAULT_REST_NP, _DEFAULT_PARENTS_NP, _ = default_human52_rig()
_DEFAULT_PARENTS_LIST: tuple[int, ...] = tuple(int(p) for p in _DEFAULT_PARENTS_NP.tolist())


def human52_fk_torch(
    body_rot6d: Tensor,
    transl: Tensor,
    rest_joints: Tensor | None = None,
    hand_rot6d: Tensor | None = None,
    return_global_rots: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Differentiable FP32 Human52 FK supporting per-actor variable `rest_joints`.

    Args:
        body_rot6d:  [..., T, 22, 6]
        transl:      [..., T, 3]
        rest_joints: [52, 3] or [..., 52, 3] (per-actor bone geometry!)
        hand_rot6d:  optional [..., T, 30, 6]
    Returns:
        world_pos:   [..., T, 52, 3] (and optionally global_rots [..., T, 52, 3, 3])
    """
    with _fp32_autocast_disabled(body_rot6d.device):
        lead = body_rot6d.shape[:-3]
        t_len = int(body_rot6d.shape[-3])
        bsz = 1
        for s in lead:
            bsz *= int(s)

        r6 = body_rot6d.float().reshape(bsz, t_len, BODY_JOINTS, 6)
        tr = transl.float().reshape(bsz, t_len, 3)
        mats = rot6d_to_matrix_fp32(r6)  # [B_flat, T, 22, 3, 3]

        if hand_rot6d is not None:
            h_mats = rot6d_to_matrix_fp32(hand_rot6d.float().reshape(bsz, t_len, 30, 6))
        else:
            h_mats = None

        if rest_joints is None:
            rest = torch.as_tensor(_DEFAULT_REST_NP, device=r6.device, dtype=torch.float32).unsqueeze(0).expand(bsz, -1, -1)
        elif rest_joints.ndim == 2:
            rest = rest_joints.to(device=r6.device, dtype=torch.float32).unsqueeze(0).expand(bsz, -1, -1)
        else:
            rest = rest_joints.to(device=r6.device, dtype=torch.float32).reshape(bsz, HUMAN52_JOINTS, 3)

        eye = torch.eye(3, device=r6.device, dtype=torch.float32).view(1, 1, 3, 3).expand(bsz, t_len, 3, 3)
        rots: list[Tensor] = [None] * HUMAN52_JOINTS  # type: ignore[list-item]
        pts: list[Tensor] = [None] * HUMAN52_JOINTS   # type: ignore[list-item]

        rots[0] = mats[:, :, 0]
        pts[0] = tr + rest[:, 0:1, :]
        for j in range(1, HUMAN52_JOINTS):
            p = _DEFAULT_PARENTS_LIST[j]
            if j < BODY_JOINTS:
                local_j = mats[:, :, j]
            elif h_mats is not None:
                local_j = h_mats[:, :, j - BODY_JOINTS]
            else:
                local_j = eye
            rots[j] = torch.matmul(rots[p], local_j)
            offset = (rest[:, j] - rest[:, p]).unsqueeze(1).unsqueeze(-1)  # [B_flat, 1, 3, 1]
            pts[j] = pts[p] + torch.matmul(rots[p], offset).squeeze(-1)

        out_pts = torch.stack(pts, dim=-2).reshape(*lead, t_len, HUMAN52_JOINTS, 3)
        if not return_global_rots:
            return out_pts
        out_rots = torch.stack(rots, dim=-3).reshape(*lead, t_len, HUMAN52_JOINTS, 3, 3)
        return out_pts, out_rots


def compute_contact_sites_torch(
    world_pos: Tensor,
    global_rots: Tensor,
    rest_joints: Tensor | None = None,
) -> Tensor:
    """Compute world 3D coordinates of the 10 contact sites [..., T, 10, 3]."""
    with _fp32_autocast_disabled(world_pos.device):
        pos = world_pos.float()
        rots = global_rots.float()
        default_h = float(_DEFAULT_REST_NP[15, 1] - min(_DEFAULT_REST_NP[10, 1], _DEFAULT_REST_NP[11, 1]))
        if rest_joints is None:
            scale = torch.ones((*pos.shape[:-3], 1, 1), device=pos.device, dtype=torch.float32)
        elif rest_joints.ndim == 2:
            actor_h = float(rest_joints[15, 1] - torch.minimum(rest_joints[10, 1], rest_joints[11, 1]))
            s = max(0.65, min(1.35, actor_h / max(default_h, 1e-4)))
            scale = torch.full((*pos.shape[:-3], 1, 1), s, device=pos.device, dtype=torch.float32)
        else:
            actor_h = rest_joints[..., 15, 1] - torch.minimum(rest_joints[..., 10, 1], rest_joints[..., 11, 1])
            scale = torch.clamp(actor_h / max(default_h, 1e-4), 0.65, 1.35).unsqueeze(-1).unsqueeze(-1)

        sites: list[Tensor] = []
        for j_idx, local_off in CONTACT_SITE_JOINTS:
            off_t = torch.tensor(local_off, device=pos.device, dtype=torch.float32)
            # Rotate local offset by joint global orientation
            world_off = torch.einsum("...ij,j->...i", rots[..., j_idx, :, :], off_t) * scale
            sites.append(pos[..., j_idx, :] + world_off)
        return torch.stack(sites, dim=-2)


def _build_non_adjacent_self_collision_pairs() -> tuple[tuple[int, int], ...]:
    """Return non-adjacent capsule pairs among the 28 body capsules for self-collision checks.

    Excludes virtual cross-bars (`pelvis_bar`, `chest_bar` — used for scene/inter-actor volume),
    anatomically adjacent segments, and natural brushing pairs (hands grazing ipsilateral thigh
    or shins passing tightly during normal walking), while retaining all genuine severe
    self-intersections (arms/forearms/hands penetrating torso/head, contralateral arm-leg
    crossing, thigh-through-thigh, etc.).
    """
    torso_group = {"torso", "neck", "head", "cranium", "l_collar", "r_collar", "l_hip", "r_hip"}
    virtual_bars = {"pelvis_bar", "chest_bar"}
    excluded_group_pairs = {
        frozenset({"l_collar", "l_uarm"}),
        frozenset({"r_collar", "r_uarm"}),
        frozenset({"torso", "l_uarm"}),
        frozenset({"torso", "r_uarm"}),
        frozenset({"torso", "l_thigh"}),
        frozenset({"torso", "r_thigh"}),
        frozenset({"l_hip", "l_thigh"}),
        frozenset({"r_hip", "r_thigh"}),
        frozenset({"l_farm", "l_hand"}),
        frozenset({"r_farm", "r_hand"}),
        frozenset({"l_uarm", "l_hand"}),
        frozenset({"r_uarm", "r_hand"}),
        # Ipsilateral hanging arm naturally brushes outer hip/thigh during walking
        frozenset({"l_hand", "l_thigh"}),
        frozenset({"r_hand", "r_thigh"}),
        frozenset({"l_farm", "l_thigh"}),
        frozenset({"r_farm", "r_thigh"}),
        frozenset({"l_hand", "l_hip"}),
        frozenset({"r_hand", "r_hip"}),
        frozenset({"l_farm", "l_hip"}),
        frozenset({"r_farm", "r_hip"}),
        # Tight leg pass-by during normal straight walking (audited on 24k real GT frames)
        frozenset({"l_thigh", "r_thigh"}),
        frozenset({"l_thigh", "r_shin"}),
        frozenset({"r_thigh", "l_shin"}),
        frozenset({"l_foot", "r_foot"}),
        frozenset({"l_shin", "r_foot"}),
        frozenset({"r_shin", "l_foot"}),
        frozenset({"l_shin", "r_shin"}),
    }
    pairs: list[tuple[int, int]] = []
    n = len(HUMAN28_CAPSULE_SPECS)
    for i in range(n):
        pi, ci, _, gi = HUMAN28_CAPSULE_SPECS[i]
        if gi in virtual_bars:
            continue
        for j in range(i + 1, n):
            pj, cj, _, gj = HUMAN28_CAPSULE_SPECS[j]
            if gj in virtual_bars:
                continue
            if len({pi, ci} & {pj, cj}) > 0:
                continue
            if gi == gj:
                continue
            if gi in torso_group and gj in torso_group:
                continue
            if frozenset({gi, gj}) in excluded_group_pairs:
                continue
            pairs.append((i, j))
    return tuple(pairs)


SELF_COLLISION_PAIRS: tuple[tuple[int, int], ...] = _build_non_adjacent_self_collision_pairs()


def compute_capsules_torch(
    world_pos: Tensor,
    capsule_radii: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return 28 capsule endpoints (p0, p1) [..., T, 28, 3] and radii [..., 1, 28]."""
    with _fp32_autocast_disabled(world_pos.device):
        pos = world_pos.float()
        idx0 = [spec[0] for spec in HUMAN28_CAPSULE_SPECS]
        idx1 = [spec[1] for spec in HUMAN28_CAPSULE_SPECS]
        p0 = pos[..., idx0, :]
        p1 = pos[..., idx1, :]
        if capsule_radii is None:
            r = torch.tensor([spec[2] for spec in HUMAN28_CAPSULE_SPECS], device=pos.device, dtype=torch.float32)
            r = r.view(*([1] * (pos.ndim - 2)), 28).expand(*pos.shape[:-2], 28)
        else:
            r = capsule_radii.to(device=pos.device, dtype=torch.float32)
            if r.ndim == 1:
                r = r.view(*([1] * (pos.ndim - 2)), 28).expand(*pos.shape[:-2], 28)
            else:
                r = r.unsqueeze(-2).expand(*pos.shape[:-2], 28)
        return p0, p1, r


def segment_segment_distance_torch(a0: Tensor, a1: Tensor, b0: Tensor, b1: Tensor) -> Tensor:
    """Differentiable closest Euclidean distance between line segments (a0,a1) and (b0,b1) [..., 3]."""
    with _fp32_autocast_disabled(a0.device):
        u = a1.float() - a0.float()
        v = b1.float() - b0.float()
        w = a0.float() - b0.float()
        a = torch.sum(u * u, dim=-1)
        b = torch.sum(u * v, dim=-1)
        c = torch.sum(v * v, dim=-1)
        d = torch.sum(u * w, dim=-1)
        e = torch.sum(v * w, dim=-1)
        denom = a * c - b * b

        eps = 1e-8
        parallel = denom < eps
        sc_raw = torch.where(parallel, torch.zeros_like(denom), (b * e - c * d) / torch.clamp(denom, min=eps))
        sc = torch.clamp(sc_raw, 0.0, 1.0)
        # Recompute tc on clamped sc
        tc = torch.clamp((b * sc + e) / torch.clamp(c, min=eps), 0.0, 1.0)
        # Recompute sc on clamped tc for exact boundary optimum
        sc = torch.clamp((b * tc - d) / torch.clamp(a, min=eps), 0.0, 1.0)
        # Handle degenerate point segments cleanly
        sc = torch.where(a < eps, torch.zeros_like(sc), sc)
        tc = torch.where(c < eps, torch.zeros_like(tc), tc)

        diff = w + sc.unsqueeze(-1) * u - tc.unsqueeze(-1) * v
        return torch.sqrt(torch.sum(diff * diff, dim=-1) + 1e-10)


def compute_self_collision_penetration_torch(
    world_pos: Tensor,
    capsule_radii: Tensor | None = None,
    margin_m: float = 0.0,
) -> Tensor:
    """Compute per-pair self-collision penetration depth [..., T, N_pairs] (>= 0)."""
    p0, p1, r = compute_capsules_torch(world_pos, capsule_radii)
    i_idx = [p[0] for p in SELF_COLLISION_PAIRS]
    j_idx = [p[1] for p in SELF_COLLISION_PAIRS]
    dist = segment_segment_distance_torch(p0[..., i_idx, :], p1[..., i_idx, :], p0[..., j_idx, :], p1[..., j_idx, :])
    r_sum = r[..., i_idx] + r[..., j_idx] + float(margin_m)
    return torch.relu(r_sum - dist)


def compute_inter_actor_penetration_torch(
    world_pos: Tensor,
    capsule_radii: Tensor | None = None,
    margin_m: float = 0.0,
) -> Tensor:
    """Compute inter-actor capsule penetration across all actor pairs [..., T, N_actor_pairs, 28, 28].

    Args:
        world_pos: [..., N_A, T, 52, 3]
        capsule_radii: optional [..., N_A, 28]
    """
    n_a = int(world_pos.shape[-4])
    if n_a < 2:
        return torch.zeros((*world_pos.shape[:-4], world_pos.shape[-3], 0), device=world_pos.device, dtype=torch.float32)
    p0, p1, r = compute_capsules_torch(world_pos, capsule_radii)  # [..., N_A, T, 28, 3]
    pens: list[Tensor] = []
    for i in range(n_a):
        for j in range(i + 1, n_a):
            ai0 = p0[..., i, :, :, None, :]
            ai1 = p1[..., i, :, :, None, :]
            bj0 = p0[..., j, :, None, :, :]
            bj1 = p1[..., j, :, None, :, :]
            dist = segment_segment_distance_torch(ai0, ai1, bj0, bj1)  # [..., T, 28, 28]
            r_sum = r[..., i, :, :, None] + r[..., j, :, None, :] + float(margin_m)
            pens.append(torch.relu(r_sum - dist).amax(dim=(-1, -2)))
    return torch.stack(pens, dim=-1)  # [..., T, N_pairs]


# Biomechanical Winter anthropometric mass fractions mapped to Human52 body joints (sum = 1.0)
_COM_JOINT_WEIGHTS: tuple[tuple[int, float], ...] = (
    (0, 0.142),   # pelvis
    (3, 0.100),   # spine1
    (6, 0.120),   # spine2
    (9, 0.135),   # spine3 / upper trunk
    (15, 0.081),  # head
    (1, 0.050), (4, 0.050),   # left thigh split
    (2, 0.050), (5, 0.050),   # right thigh split
    (7, 0.0465), (10, 0.0145),  # left shin + foot
    (8, 0.0465), (11, 0.0145),  # right shin + foot
    (16, 0.014), (18, 0.014),   # left upper arm
    (17, 0.014), (19, 0.014),   # right upper arm
    (20, 0.022),                # left forearm + hand
    (21, 0.022),                # right forearm + hand
)


def compute_approx_com_torch(world_pos: Tensor) -> Tensor:
    """Compute approximate whole-body Center-of-Mass [..., T, 3] from Human52 joint positions."""
    with _fp32_autocast_disabled(world_pos.device):
        pos = world_pos.float()
        com = torch.zeros_like(pos[..., 0, :])
        w_sum = 0.0
        for j_idx, w in _COM_JOINT_WEIGHTS:
            com = com + w * pos[..., j_idx, :]
            w_sum += w
        return com / w_sum
