"""Independent Human-Space Verifier and Commit Ledger for motion_foundation_v2.

Implements Decision 10 & GPT Pro's Refiner / Verifier / Scheduler separation:
- Evaluates explicit quality floors under declared 30 Hz discrete sampling & 28-capsule proxies.
- Strictly separates three outcomes:
    * PASS        : All applicable floors satisfied -> eligible to commit into history tilde_X.
    * CONFLICT    : Input constraints themselves are mutually contradictory (e.g., hard_lock frames
                    already penetrate obstacles or violate exterior immutability) -> do NOT blindly retry.
    * UNCONVERGED : Constraints appear consistent, but current trajectory did not reach floors within
                    solver budget -> returns exact violating frame intervals for localized inpainting/replan.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from g2h.kora2_runtime.geometry.human_kinematics import (
    compute_approx_com_torch,
    compute_contact_sites_torch,
    compute_inter_actor_penetration_torch,
    compute_self_collision_penetration_torch,
    human52_fk_torch,
    rot6d_to_matrix_fp32,
)
from g2h.kora2_runtime.geometry.scene_compiler import CompiledScene
from g2h.kora2_runtime.schema.foundation_v2 import (
    BODY_JOINTS,
    FPS,
    ContactMode,
    VerifierStatus,
    WorldStateEpisode,
    validate_episode,
)


@dataclass(frozen=True)
class VerifierThresholds:
    """Locked V1 non-negotiable quality floors (Decision 10)."""

    max_ground_pen_m: float = 0.0005           # 0.0 mm target (0.5 mm float tolerance)
    max_scene_obj_pen_m: float = 0.005         # < 5.0 mm against stairs/objects/self/inter-actor
    max_stick_slip_median_mps: float = 0.015   # < 1.5 cm/s median tangential slip on STICK
    max_stick_slip_p95_mps: float = 0.030      # < 3.0 cm/s p95 slip on STICK
    max_pivot_slip_median_mps: float = 0.020   # < 2.0 cm/s linear slip at PIVOT point
    max_seam_joint_step_m: float = 0.030       # < 3.0 cm joint step at edit/chunk seams
    max_seam_accel_mps2: float = 25.0          # < 25 m/s^2 at seams
    max_seam_rot_step_rad: float = 0.15        # < 0.15 rad rotation jump at seams
    max_reproj_median_px: float = 15.0         # < 15 px median on visible high-conf video joints
    max_steady_com_offset_m: float = 0.32      # soft steady-stance CoM proxy (airborne exempt)
    max_sustained_float_m: float = 0.25        # lowest joint > 25 cm above floor
    max_sustained_float_frames: int = 30       # for >= 30 consecutive frames (1.0s; allows jumps)


@dataclass
class VerificationReport:
    status: VerifierStatus
    metrics: dict[str, float]
    conflict_reasons: list[str] = field(default_factory=list)
    unconverged_reasons: list[str] = field(default_factory=list)
    violating_intervals: list[tuple[int, int]] = field(default_factory=list)
    scope_note: str = "30Hz discrete Human52 with 28-capsule anatomical proxy; not a hardware safety certificate."

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "metrics": {k: round(float(v), 6) for k, v in self.metrics.items()},
            "conflict_reasons": list(self.conflict_reasons),
            "unconverged_reasons": list(self.unconverged_reasons),
            "violating_intervals": [[int(a), int(b)] for a, b in self.violating_intervals],
            "scope_note": self.scope_note,
        }


def _frames_to_intervals(frame_indices: list[int], merge_gap: int = 4) -> list[tuple[int, int]]:
    if not frame_indices:
        return []
    uniq = sorted(set(int(f) for f in frame_indices))
    intervals: list[tuple[int, int]] = []
    start = prev = uniq[0]
    for f in uniq[1:]:
        if f <= prev + merge_gap:
            prev = f
        else:
            intervals.append((start, prev + 1))
            start = prev = f
    intervals.append((start, prev + 1))
    return intervals


def verify_episode(
    ep: WorldStateEpisode,
    *,
    reference_episode: WorldStateEpisode | None = None,
    seam_frames: list[int] | None = None,
    thresholds: VerifierThresholds | None = None,
    device: torch.device | str = "cpu",
) -> VerificationReport:
    """Run independent physical, geometric, contact-mode, and lock-contract verification."""
    validate_episode(ep)
    th = thresholds or VerifierThresholds()
    dev = torch.device(device)
    scene = CompiledScene(ep.static_scene, ep.objects, device=dev)

    tr = torch.as_tensor(ep.transl, device=dev, dtype=torch.float32).unsqueeze(0)
    r6 = torch.as_tensor(ep.body_rot6d, device=dev, dtype=torch.float32).unsqueeze(0)
    rest = torch.stack([torch.as_tensor(a.rest_joints, device=dev, dtype=torch.float32) for a in ep.actors], dim=0).unsqueeze(0)
    radii = torch.stack([torch.as_tensor(a.capsule_radii, device=dev, dtype=torch.float32) for a in ep.actors], dim=0).unsqueeze(0)
    op = (
        torch.as_tensor(ep.object_pose, device=dev, dtype=torch.float32).unsqueeze(0)
        if ep.object_pose is not None and ep.num_objects > 0
        else None
    )

    with torch.no_grad():
        world_pos, global_rots = human52_fk_torch(r6, tr, rest, return_global_rots=True)
        pen = scene.capsule_penetration_torch(world_pos, radii, op)
        g_pen = pen["ground_pen"][0]         # [N_A, T, 28]
        s_pen = pen["static_box_pen"][0]     # [N_A, T, 28]
        o_pen = pen["object_pen"][0]         # [N_A, T, 28, N_E]
        self_pen = compute_self_collision_penetration_torch(world_pos, radii)[0]  # [N_A, T, P]
        inter_pen = compute_inter_actor_penetration_torch(world_pos, radii)[0]    # [T, P_inter]

    conflict_reasons: list[str] = []
    unconverged_reasons: list[str] = []
    bad_frames: list[int] = []

    lock_np = ep.conditions.hard_lock if ep.conditions is not None else np.zeros((ep.num_actors, ep.num_frames), dtype=bool)
    lock_t = torch.as_tensor(lock_np, device=dev, dtype=torch.bool)

    # 1. Exact exterior immutability contract check against reference_episode
    exterior_max_diff = 0.0
    if reference_episode is not None and bool(lock_np.any()):
        dt_tr = float(np.max(np.abs(ep.transl[lock_np] - reference_episode.transl[lock_np])))
        dt_r6 = float(np.max(np.abs(ep.body_rot6d[lock_np] - reference_episode.body_rot6d[lock_np])))
        exterior_max_diff = max(dt_tr, dt_r6)
        if exterior_max_diff > 1e-6:
            conflict_reasons.append(f"hard_lock_mutated:max_diff={exterior_max_diff:.6f}")

    # 2. Detect intrinsic constraint CONFLICTS on hard_lock frames BEFORE blaming solver
    if bool(lock_np.any()):
        g_lock = float(g_pen.amax(dim=-1)[lock_t].max().item())
        s_lock = float(s_pen.amax(dim=-1)[lock_t].max().item())
        o_lock = float(o_pen.amax(dim=(-1, -2))[lock_t].max().item()) if o_pen.numel() > 0 else 0.0
        if g_lock > th.max_ground_pen_m * 4.0:
            conflict_reasons.append(f"hard_lock_ground_penetration_conflict:{g_lock * 1000:.2f}mm")
        if s_lock > th.max_scene_obj_pen_m:
            conflict_reasons.append(f"hard_lock_static_scene_penetration_conflict:{s_lock * 1000:.2f}mm")
        if o_lock > th.max_scene_obj_pen_m:
            conflict_reasons.append(f"hard_lock_object_penetration_conflict:{o_lock * 1000:.2f}mm")

    # 3. Penetration metrics across entire episode (and violating frame intervals on non-locked frames)
    max_g_pen = float(g_pen.max().item())
    max_s_pen = float(s_pen.max().item())
    max_o_pen = float(o_pen.max().item()) if o_pen.numel() > 0 else 0.0
    max_self_pen = float(self_pen.max().item()) if self_pen.numel() > 0 else 0.0
    max_inter_pen = float(inter_pen.max().item()) if inter_pen.numel() > 0 else 0.0

    free_mask = ~lock_t  # [N_A, T]
    if max_g_pen > th.max_ground_pen_m and bool(free_mask.any()):
        g_free_bad = (g_pen.amax(dim=-1) > th.max_ground_pen_m) & free_mask
        if bool(g_free_bad.any()):
            unconverged_reasons.append(f"ground_pen:{max_g_pen * 1000:.2f}mm>{th.max_ground_pen_m * 1000:.2f}mm")
            bad_frames.extend(torch.nonzero(g_free_bad.any(dim=0), as_tuple=False).flatten().tolist())
    if max_s_pen > th.max_scene_obj_pen_m:
        s_free_bad = (s_pen.amax(dim=-1) > th.max_scene_obj_pen_m) & free_mask
        if bool(s_free_bad.any()):
            unconverged_reasons.append(f"static_scene_pen:{max_s_pen * 1000:.2f}mm>{th.max_scene_obj_pen_m * 1000:.1f}mm")
            bad_frames.extend(torch.nonzero(s_free_bad.any(dim=0), as_tuple=False).flatten().tolist())
    if max_o_pen > th.max_scene_obj_pen_m:
        o_free_bad = (o_pen.amax(dim=(-1, -2)) > th.max_scene_obj_pen_m) & free_mask
        if bool(o_free_bad.any()):
            unconverged_reasons.append(f"object_pen:{max_o_pen * 1000:.2f}mm>{th.max_scene_obj_pen_m * 1000:.1f}mm")
            bad_frames.extend(torch.nonzero(o_free_bad.any(dim=0), as_tuple=False).flatten().tolist())
    if max_self_pen > th.max_scene_obj_pen_m:
        self_free_bad = (self_pen.amax(dim=-1) > th.max_scene_obj_pen_m) & free_mask
        if bool(self_free_bad.any()):
            unconverged_reasons.append(f"self_col_pen:{max_self_pen * 1000:.2f}mm>{th.max_scene_obj_pen_m * 1000:.1f}mm")
            bad_frames.extend(torch.nonzero(self_free_bad.any(dim=0), as_tuple=False).flatten().tolist())
    if max_inter_pen > th.max_scene_obj_pen_m:
        unconverged_reasons.append(f"inter_actor_pen:{max_inter_pen * 1000:.2f}mm>{th.max_scene_obj_pen_m * 1000:.1f}mm")
        bad_frames.extend(torch.nonzero((inter_pen.amax(dim=-1) > th.max_scene_obj_pen_m), as_tuple=False).flatten().tolist())

    # 4. Mode-aware relative contact slip (NEVER penalizes tangential motion on SLIDE!)
    with torch.no_grad():
        sites = compute_contact_sites_torch(world_pos, global_rots, rest)[0]  # [N_A, T, 10, 3]
        site_vel = (sites[:, 1:] - sites[:, :-1]) * float(ep.fps)  # [N_A, T-1, 10, 3]
    cg = ep.contact_graph
    stick_speeds: list[float] = []
    pivot_speeds: list[float] = []
    slide_normal_speeds: list[float] = []
    if cg is not None and ep.num_frames >= 2:
        vel_np = site_vel.cpu().numpy()
        obj_lv_np = ep.object_pose[:, 1:, 9:12] if (ep.object_pose is not None and ep.num_objects > 0) else None
        for a_idx in range(ep.num_actors):
            for f in range(ep.num_frames - 1):
                for s_idx in range(10):
                    m_prev = int(cg.contact_mode[a_idx, f, s_idx])
                    m = int(cg.contact_mode[a_idx, f + 1, s_idx])
                    if m == int(ContactMode.FREE) or m_prev != m:
                        continue
                    t_id = int(cg.target_entity_idx[a_idx, f + 1, s_idx])
                    sv = np.zeros(3, dtype=np.float32)
                    if obj_lv_np is not None and 1 <= t_id <= ep.num_objects:
                        sv = obj_lv_np[t_id - 1, f]
                    rv = vel_np[a_idx, f, s_idx] - sv
                    if m == int(ContactMode.STICK):
                        spd = float(np.linalg.norm(rv))
                        stick_speeds.append(spd)
                        if spd > th.max_stick_slip_p95_mps and not lock_np[a_idx, f + 1]:
                            bad_frames.append(f + 1)
                    elif m == int(ContactMode.PIVOT):
                        spd = float(np.linalg.norm(rv))
                        pivot_speeds.append(spd)
                    elif m == int(ContactMode.SLIDE):
                        # Only normal downward penetration speed matters for SLIDE
                        slide_normal_speeds.append(float(max(0.0, -rv[1])))

    stick_med = float(np.median(stick_speeds)) if stick_speeds else 0.0
    stick_p95 = float(np.percentile(stick_speeds, 95)) if stick_speeds else 0.0
    pivot_med = float(np.median(pivot_speeds)) if pivot_speeds else 0.0
    if stick_speeds and stick_med > th.max_stick_slip_median_mps:
        unconverged_reasons.append(f"stick_slip_median:{stick_med * 100:.2f}cm/s>{th.max_stick_slip_median_mps * 100:.2f}cm/s")
    if pivot_speeds and pivot_med > th.max_pivot_slip_median_mps:
        unconverged_reasons.append(f"pivot_slip_median:{pivot_med * 100:.2f}cm/s>{th.max_pivot_slip_median_mps * 100:.2f}cm/s")

    # 5. Seam & continuity checks (automatically infer lock-edge seams if seam_frames not supplied)
    inferred_seams: set[int] = set(seam_frames or [])
    for a_idx in range(ep.num_actors):
        edges = np.flatnonzero(lock_np[a_idx, 1:] != lock_np[a_idx, :-1]) + 1
        inferred_seams.update(int(e) for e in edges)

    pts_np = world_pos[0, :, :, :BODY_JOINTS, :].cpu().numpy()  # [N_A, T, 22, 3]
    mats_np = rot6d_to_matrix_fp32(r6[0]).cpu().numpy()         # [N_A, T, 22, 3, 3]
    step_all = np.linalg.norm(pts_np[:, 1:] - pts_np[:, :-1], axis=-1).max(axis=(0, 2))  # [T-1]
    dt = 1.0 / float(ep.fps)
    if ep.num_frames >= 3:
        accel_all = np.linalg.norm(pts_np[:, 2:] - 2.0 * pts_np[:, 1:-1] + pts_np[:, :-2], axis=-1).max(axis=(0, 2)) / (dt * dt)
    else:
        accel_all = np.zeros((0,), dtype=np.float32)

    # Rotation step trace formula: cos(theta) = (tr(R_t^T R_{t-1}) - 1) / 2
    rel_tr = np.einsum("antij,antij->ant", mats_np[:, 1:], mats_np[:, :-1])
    rot_step_all = np.arccos(np.clip((rel_tr - 1.0) * 0.5, -1.0, 1.0)).max(axis=(0, 2))  # [T-1]

    if inferred_seams:
        seam_steps, seam_accels, seam_rots = [], [], []
        for s in sorted(inferred_seams):
            for k in (s - 1, s):
                if 0 <= k < len(step_all):
                    seam_steps.append(float(step_all[k]))
                    seam_rots.append(float(rot_step_all[k]))
                if 0 <= k - 1 < len(accel_all):
                    seam_accels.append(float(accel_all[k - 1]))
        max_seam_step = max(seam_steps) if seam_steps else 0.0
        max_seam_accel = max(seam_accels) if seam_accels else 0.0
        max_seam_rot = max(seam_rots) if seam_rots else 0.0
    else:
        max_seam_step = float(step_all.max()) if len(step_all) else 0.0
        max_seam_accel = float(accel_all.max()) if len(accel_all) else 0.0
        max_seam_rot = float(rot_step_all.max()) if len(rot_step_all) else 0.0

    if inferred_seams:
        if max_seam_step > th.max_seam_joint_step_m:
            unconverged_reasons.append(f"seam_step:{max_seam_step:.4f}m>{th.max_seam_joint_step_m:.3f}m")
            bad_frames.extend(sorted(inferred_seams))
        if max_seam_accel > th.max_seam_accel_mps2:
            unconverged_reasons.append(f"seam_accel:{max_seam_accel:.2f}m/s2>{th.max_seam_accel_mps2:.1f}m/s2")
            bad_frames.extend(sorted(inferred_seams))
        if max_seam_rot > th.max_seam_rot_step_rad:
            unconverged_reasons.append(f"seam_rot:{max_seam_rot:.4f}rad>{th.max_seam_rot_step_rad:.2f}rad")
            bad_frames.extend(sorted(inferred_seams))

    # 6. Video 2D reprojection check (only when soft_observations present & cam_conf >= 0.3)
    reproj_med_px = 0.0
    so = ep.conditions.soft_observations if ep.conditions is not None else None
    if so is not None and so.obs_2d_kp is not None and so.cam_extrinsics_gv is not None and so.cam_intrinsics is not None:
        w2c = so.cam_extrinsics_gv
        intr = so.cam_intrinsics
        vis = so.obs_visibility.astype(bool) if so.obs_visibility is not None else np.ones((ep.num_actors, ep.num_frames, BODY_JOINTS), dtype=bool)
        cam_ok = (so.cam_conf >= 0.30) if so.cam_conf is not None else np.ones((ep.num_frames,), dtype=bool)
        pts_cam = np.einsum("tij,ntkj->ntki", w2c[:, :3, :3], pts_np) + w2c[None, :, None, :3, 3]
        z_c = np.maximum(pts_cam[..., 2], 0.2)
        u = intr[None, :, None, 0] * (pts_cam[..., 0] / z_c) + intr[None, :, None, 2]
        v = intr[None, :, None, 1] * (pts_cam[..., 1] / z_c) + intr[None, :, None, 3]
        err_px = np.linalg.norm(np.stack((u, v), axis=-1) - so.obs_2d_kp, axis=-1)
        valid_mask = vis & cam_ok[None, :, None]
        if np.any(valid_mask):
            reproj_med_px = float(np.median(err_px[valid_mask]))
            if reproj_med_px > th.max_reproj_median_px:
                unconverged_reasons.append(f"reproj_median:{reproj_med_px:.2f}px>{th.max_reproj_median_px:.1f}px")

    # 7. Lightweight steady-stance CoM soft proxy (exempts dynamic jumps/flips!)
    com_np = compute_approx_com_torch(world_pos)[0].cpu().numpy()  # [N_A, T, 3]
    steady_com_max = 0.0
    if cg is not None and ep.num_frames >= 2:
        com_vy = np.abs(np.diff(com_np[:, :, 1], axis=1, prepend=com_np[:, :1, 1])) * float(ep.fps)
        both_feet_stick = (
            ((cg.contact_mode[:, :, 0] == int(ContactMode.STICK)) | (cg.contact_mode[:, :, 1] == int(ContactMode.STICK)))
            & ((cg.contact_mode[:, :, 2] == int(ContactMode.STICK)) | (cg.contact_mode[:, :, 3] == int(ContactMode.STICK)))
            & (com_vy < 0.25)
        )
        if np.any(both_feet_stick):
            foot_mid_xz = 0.5 * (pts_np[:, :, 10, [0, 2]] + pts_np[:, :, 11, [0, 2]])
            off = np.linalg.norm(com_np[:, :, [0, 2]] - foot_mid_xz, axis=-1)
            steady_com_max = float(off[both_feet_stick].max())

    # 8. Sustained floating gate: catch runaway upward drift while exempting real jumps (< 1.0s)
    min_joint_h = pts_np[..., 1].min(axis=-1) - float(ep.static_scene.floor_y)  # [N_A, T]
    max_float_run = 0
    max_float_h_m = 0.0
    for a_i in range(ep.num_actors):
        cur_run = 0
        for f_i in range(ep.num_frames):
            h_val = float(min_joint_h[a_i, f_i])
            if h_val > th.max_sustained_float_m:
                cur_run += 1
                if cur_run > max_float_run:
                    max_float_run = cur_run
                if cur_run >= th.max_sustained_float_frames:
                    max_float_h_m = max(max_float_h_m, h_val)
                    bad_frames.append(f_i)
            else:
                cur_run = 0
    if max_float_run >= th.max_sustained_float_frames:
        unconverged_reasons.append(
            f"sustained_floating:{max_float_h_m * 1000:.1f}mm_for_{max_float_run}f"
        )

    if conflict_reasons:
        status: VerifierStatus = "CONFLICT"
    elif unconverged_reasons:
        status = "UNCONVERGED"
    else:
        status = "PASS"

    metrics = {
        "exterior_max_diff": exterior_max_diff,
        "max_ground_pen_mm": max_g_pen * 1000.0,
        "max_static_scene_pen_mm": max_s_pen * 1000.0,
        "max_object_pen_mm": max_o_pen * 1000.0,
        "max_self_col_pen_mm": max_self_pen * 1000.0,
        "max_inter_actor_pen_mm": max_inter_pen * 1000.0,
        "stick_slip_median_cmps": stick_med * 100.0,
        "stick_slip_p95_cmps": stick_p95 * 100.0,
        "pivot_slip_median_cmps": pivot_med * 100.0,
        "max_seam_step_m": max_seam_step,
        "max_seam_accel_mps2": max_seam_accel,
        "max_seam_rot_rad": max_seam_rot,
        "reproj_median_px": reproj_med_px,
        "steady_com_max_m": steady_com_max,
        "sustained_float_frames": float(max_float_run),
        "max_sustained_float_mm": max_float_h_m * 1000.0,
    }
    return VerificationReport(
        status=status,
        metrics=metrics,
        conflict_reasons=conflict_reasons,
        unconverged_reasons=unconverged_reasons,
        violating_intervals=_frames_to_intervals(bad_frames),
    )


def commit_verified_episode(
    ep: WorldStateEpisode,
    report: VerificationReport,
    *,
    force_commit_end_frame: int | None = None,
) -> WorldStateEpisode:
    """Record verifier report into commit_ledger; advance committed history ONLY on PASS."""
    out = deepcopy(ep)
    out.commit_ledger.verifier_status = report.status
    out.commit_ledger.verifier_summary = report.to_dict()
    if report.status == "PASS":
        out.commit_ledger.committed_history_end_frame = (
            int(force_commit_end_frame) if force_commit_end_frame is not None else ep.num_frames
        )
    return out
