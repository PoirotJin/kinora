"""Alignment-invariant seam boundary feature extraction (M3.1).

Extracts robust 120ms (4-frame at 30 fps) boundary features between clip A end and clip B start.
Deliberately omits raw unconstrained `heading_gap` (since SE(2) alignment zeroes it!),
recording `constrained_heading_err_deg` ONLY when commanded heading/waypoint fixes yaw.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

BODY_JOINTS = 22
WINDOW_FRAMES_30FPS = 4  # ~120ms robust boundary window

# Joint weights across the 22 SMPL-H body joints for pose geodesic distance
_JOINT_WEIGHTS = np.array([
    0.4,  # 0 pelvis (root handled via SE(2) / facing-rel velocity)
    1.2, 1.2,  # 1,2 L/R hip
    0.9,  # 3 spine1
    1.3, 1.3,  # 4,5 L/R knee
    0.8,  # 6 spine2
    1.1, 1.1,  # 7,8 L/R ankle
    0.8,  # 9 spine3
    0.9, 0.9,  # 10,11 L/R foot
    0.6,  # 12 neck
    0.7, 0.7,  # 13,14 L/R collar
    0.6,  # 15 head
    1.0, 1.0,  # 16,17 L/R shoulder
    0.9, 0.9,  # 18,19 L/R elbow
    0.6, 0.6,  # 20,21 L/R wrist
], dtype=np.float64)
_JOINT_WEIGHTS /= _JOINT_WEIGHTS.sum()

_SUPPORT_COMPAT: dict[tuple[str, str], float] = {
    ("double", "double"): 0.0,
    ("left", "left"): 0.0,
    ("right", "right"): 0.0,
    ("airborne", "airborne"): 0.0,
    ("double", "left"): 0.25,
    ("left", "double"): 0.25,
    ("double", "right"): 0.25,
    ("right", "double"): 0.25,
    ("left", "right"): 0.55,
    ("right", "left"): 0.55,
    ("double", "airborne"): 0.85,
    ("airborne", "double"): 0.85,
    ("left", "airborne"): 0.75,
    ("airborne", "left"): 0.75,
    ("right", "airborne"): 0.75,
    ("airborne", "right"): 0.75,
}


def support_compatibility_cost(sup_a: str, sup_b: str) -> float:
    a = (sup_a or "double").strip().lower()
    b = (sup_b or "double").strip().lower()
    return _SUPPORT_COMPAT.get((a, b), 0.5)


def _wrap_angle_rad(ang: float) -> float:
    return (ang + math.pi) % (2.0 * math.pi) - math.pi


def _yaw_from_world_joints(world_kp: np.ndarray) -> np.ndarray:
    """Compute Y-up heading yaw (radians) from hip-to-hip across vector (`kp[:,1] - kp[:,2]`)."""
    across = world_kp[:, 1, [0, 2]] - world_kp[:, 2, [0, 2]]  # left - right
    # Forward is perpendicular to left-right in Y-up (+Z forward when left=+X, right=-X)
    return np.arctan2(-across[:, 1], across[:, 0])


def _infer_support_from_world(world_kp: np.ndarray, fps: float) -> str:
    """Infer foot support state (`double|left|right|airborne`) over the provided boundary window."""
    l_y = np.minimum(world_kp[:, 7, 1], world_kp[:, 10, 1])
    r_y = np.minimum(world_kp[:, 8, 1], world_kp[:, 11, 1])
    l_med = float(np.median(l_y))
    r_med = float(np.median(r_y))
    _ = fps
    l_on = l_med <= 0.085
    r_on = r_med <= 0.085
    if l_on and r_on:
        return "double"
    if l_on:
        return "left"
    if r_on:
        return "right"
    return "airborne"


def _local_rot_mats_from_clip(clip: dict[str, Any], frames: slice) -> np.ndarray | None:
    """Return local body rotation matrices `(K, 22, 3, 3)` for slice if present."""
    if "smpl_poses" in clip:
        poses = np.asarray(clip["smpl_poses"], dtype=np.float64)[frames]
        n = len(poses)
        rv = poses[:, :BODY_JOINTS * 3].reshape(n * BODY_JOINTS, 3)
        return Rotation.from_rotvec(rv).as_matrix().reshape(n, BODY_JOINTS, 3, 3)
    if "native_rot6d" in clip:
        r6 = np.asarray(clip["native_rot6d"], dtype=np.float64)[frames, :BODY_JOINTS, :]
        a1 = r6[..., :3]
        a2 = r6[..., 3:6]
        b1 = a1 / np.clip(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-8, None)
        b2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
        b2 = b2 / np.clip(np.linalg.norm(b2, axis=-1, keepdims=True), 1e-8, None)
        b3 = np.cross(b1, b2, axis=-1)
        return np.stack((b1, b2, b3), axis=-1)
    return None


def _rotate_xz(vec_xz: np.ndarray, yaw_rad: float) -> np.ndarray:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([c * vec_xz[0] - s * vec_xz[1], s * vec_xz[0] + c * vec_xz[1]], dtype=np.float64)


def extract_seam_features_arrays(
    clip_a: dict[str, Any],
    clip_b: dict[str, Any],
    *,
    fps: float = 30.0,
    window_frames: int = WINDOW_FRAMES_30FPS,
    target_duration_s: float | None = None,
    actual_duration_s: float | None = None,
    commanded_heading_deg: float | None = None,
) -> dict[str, Any]:
    """Extract alignment-invariant boundary features between `clip_a` end and `clip_b` start."""
    kp_a = np.asarray(clip_a["native_keypoints3d"], dtype=np.float64)
    tr_a = np.asarray(clip_a["native_transl"], dtype=np.float64)
    kp_b = np.asarray(clip_b["native_keypoints3d"], dtype=np.float64)
    tr_b = np.asarray(clip_b["native_transl"], dtype=np.float64)

    fps_f = max(float(fps), 1.0)
    wa = min(window_frames, len(kp_a))
    wb = min(window_frames, len(kp_b))
    w_a = kp_a[-wa:, :BODY_JOINTS, :] + tr_a[-wa:, None, :]
    w_b = kp_b[:wb, :BODY_JOINTS, :] + tr_b[:wb, None, :]

    sup_a = _infer_support_from_world(w_a, fps_f)
    sup_b = _infer_support_from_world(w_b, fps_f)
    support_mismatch = support_compatibility_cost(sup_a, sup_b)

    # Root XZ velocities and yaw rates over boundary window
    if wa >= 2:
        vel_a = (w_a[-1, 0, [0, 2]] - w_a[0, 0, [0, 2]]) / ((wa - 1) / fps_f)
        vz_a = float((w_a[-1, 0, 1] - w_a[0, 0, 1]) / ((wa - 1) / fps_f))
        yaws_a = np.unwrap(_yaw_from_world_joints(w_a))
        yaw_a = float(yaws_a[-1])
        yaw_rate_a = float(math.degrees((yaws_a[-1] - yaws_a[0]) / ((wa - 1) / fps_f)))
    else:
        vel_a = np.zeros(2, dtype=np.float64)
        vz_a = 0.0
        yaw_a = float(_yaw_from_world_joints(w_a)[-1])
        yaw_rate_a = 0.0

    if wb >= 2:
        vel_b = (w_b[-1, 0, [0, 2]] - w_b[0, 0, [0, 2]]) / ((wb - 1) / fps_f)
        vz_b = float((w_b[-1, 0, 1] - w_b[0, 0, 1]) / ((wb - 1) / fps_f))
        yaws_b = np.unwrap(_yaw_from_world_joints(w_b))
        yaw_b = float(yaws_b[0])
        yaw_rate_b = float(math.degrees((yaws_b[-1] - yaws_b[0]) / ((wb - 1) / fps_f)))
    else:
        vel_b = np.zeros(2, dtype=np.float64)
        vz_b = 0.0
        yaw_b = float(_yaw_from_world_joints(w_b)[0])
        yaw_rate_b = 0.0

    speed_a = float(np.linalg.norm(vel_a))
    speed_b = float(np.linalg.norm(vel_b))
    speed_gap_mps = abs(speed_a - speed_b)

    # Facing-relative velocity difference: R(-yaw) @ v_xz
    rel_vel_a = _rotate_xz(vel_a, -yaw_a)
    rel_vel_b = _rotate_xz(vel_b, -yaw_b)
    facing_rel_vel_gap_mps = float(np.linalg.norm(rel_vel_a - rel_vel_b))

    yaw_rate_gap_dps = abs(yaw_rate_a - yaw_rate_b)
    pelvis_height_gap_m = abs(float(w_a[-1, 0, 1] - w_b[0, 0, 1]))
    pelvis_vz_gap_mps = abs(vz_a - vz_b)

    # Root-relative foot position gap after SE(2) alignment
    def _local_feet(w_pt: np.ndarray, yaw: float) -> np.ndarray:
        pelv = w_pt[0, [0, 2]]
        out = []
        for j in (7, 8, 10, 11):
            dxz = _rotate_xz(w_pt[j, [0, 2]] - pelv, -yaw)
            out.append([dxz[0], w_pt[j, 1], dxz[1]])
        return np.array(out, dtype=np.float64)

    foot_a = _local_feet(w_a[-1], yaw_a)
    foot_b = _local_feet(w_b[0], yaw_b)
    foot_pos_gap_m = float(np.mean(np.linalg.norm(foot_a - foot_b, axis=1)))

    # Weighted 22-joint body pose geodesic gap (ignoring root yaw at j=0 via SE(2) alignment)
    rot_a = _local_rot_mats_from_clip(clip_a, slice(len(kp_a) - 1, len(kp_a)))
    rot_b = _local_rot_mats_from_clip(clip_b, slice(0, 1))
    if rot_a is not None and rot_b is not None:
        # Compare body joints 1..21 in local frames (root yaw removed by SE(2))
        rel = rot_a[0, 1:].swapaxes(-1, -2) @ rot_b[0, 1:]
        angs = Rotation.from_matrix(rel).magnitude()
        w_body = _JOINT_WEIGHTS[1:] / _JOINT_WEIGHTS[1:].sum()
        pose_geodesic_gap_rad = float(np.sum(angs * w_body))
    else:
        # Fallback: normalized root-relative keypoint direction distance
        pa = w_a[-1] - w_a[-1, :1]
        pb = w_b[0] - w_b[0, :1]
        pose_geodesic_gap_rad = float(min(3.14, np.mean(np.linalg.norm(pa - pb, axis=1)) * 2.5))

    duration_slack_s = 0.0
    if target_duration_s is not None and actual_duration_s is not None:
        duration_slack_s = abs(float(actual_duration_s) - float(target_duration_s))

    feats: dict[str, Any] = {
        "support_a": sup_a,
        "support_b": sup_b,
        "support_mismatch": round(support_mismatch, 4),
        "speed_gap_mps": round(speed_gap_mps, 4),
        "facing_rel_vel_gap_mps": round(facing_rel_vel_gap_mps, 4),
        "yaw_rate_gap_dps": round(yaw_rate_gap_dps, 3),
        "pelvis_height_gap_m": round(pelvis_height_gap_m, 4),
        "pelvis_vz_gap_mps": round(pelvis_vz_gap_mps, 4),
        "foot_pos_gap_m": round(foot_pos_gap_m, 4),
        "pose_geodesic_gap_rad": round(pose_geodesic_gap_rad, 4),
        "duration_slack_s": round(duration_slack_s, 4),
    }
    if commanded_heading_deg is not None:
        actual_deg = math.degrees(_wrap_angle_rad(yaw_b - yaw_a))
        err_deg = abs(((actual_deg - float(commanded_heading_deg)) + 180.0) % 360.0 - 180.0)
        feats["constrained_heading_err_deg"] = round(err_deg, 3)
    return feats


def extract_seam_features_from_digests(
    dig_a: dict[str, Any],
    dig_b: dict[str, Any],
    *,
    target_duration_s: float | None = None,
    actual_duration_s: float | None = None,
) -> dict[str, Any]:
    """Fast alignment-invariant seam features using `motion-digest-v2` DB metadata (no NPZ load)."""
    sup_a = str(dig_a.get("end_support") or "double")
    sup_b = str(dig_b.get("start_support") or "double")
    spd_a = float(dig_a.get("end_speed_mps") or 0.0)
    spd_b = float(dig_b.get("start_speed_mps") or 0.0)
    ph_a = float(dig_a.get("pelvis_height_end_m") or 0.90)
    ph_b = float(dig_b.get("pelvis_height_start_m") or 0.90)
    speed_gap = abs(spd_a - spd_b)
    height_gap = abs(ph_a - ph_b)

    # Approximate facing-rel velocity gap from speed gap + coarse turning rate delta
    dur_a = max(0.5, float(dig_a.get("duration_s") or 2.0))
    dur_b = max(0.5, float(dig_b.get("duration_s") or 2.0))
    yr_a = float(dig_a.get("yaw_delta_deg") or 0.0) / dur_a
    yr_b = float(dig_b.get("yaw_delta_deg") or 0.0) / dur_b

    dur_slack = 0.0
    if target_duration_s is not None and actual_duration_s is not None:
        dur_slack = abs(float(actual_duration_s) - float(target_duration_s))

    return {
        "support_a": sup_a,
        "support_b": sup_b,
        "support_mismatch": round(support_compatibility_cost(sup_a, sup_b), 4),
        "speed_gap_mps": round(speed_gap, 4),
        "facing_rel_vel_gap_mps": round(speed_gap, 4),
        "yaw_rate_gap_dps": round(abs(yr_a - yr_b), 3),
        "pelvis_height_gap_m": round(height_gap, 4),
        "pelvis_vz_gap_mps": 0.0,
        "foot_pos_gap_m": round(min(0.8, 0.15 * speed_gap + 0.35 * height_gap), 4),
        "pose_geodesic_gap_rad": round(min(2.0, 0.25 * speed_gap + 1.2 * height_gap), 4),
        "duration_slack_s": round(dur_slack, 4),
        "digest_proxy": True,
    }
