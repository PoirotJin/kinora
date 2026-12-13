"""Native Human52 adapter between Kora 2 (JointFlowDiT) and Kinora's canonical .npz format.

Kora 2 operates directly in Kinora's Y-up, +Z-forward, 30 Hz, 52-joint SMPL-H rig
(bit-identical to `g2h/human_rig.py`), so no cross-skeleton retargeting is needed.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

from g2h.kimodo_adapter import fk, target_tpose_offsets

VERSION = 'kora2-human52-native-v1'
BODY_JOINTS = 22
HUMAN52_JOINTS = 52


def rot6d_to_matrix_np(rot6d: np.ndarray) -> np.ndarray:
    """Kinora row-flattened 6D rotation [..., 6] -> orthonormal SO(3) [..., 3, 3]."""
    cols = np.asarray(rot6d, dtype=np.float64).reshape(*rot6d.shape[:-1], 3, 2)
    a1 = cols[..., 0]
    a2 = cols[..., 1]
    b1 = a1 / np.clip(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-8, None)
    b2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2_norm = np.linalg.norm(b2, axis=-1, keepdims=True)
    fallback = np.zeros_like(b1)
    min_idx = np.argmin(np.abs(b1), axis=-1, keepdims=True)
    np.put_along_axis(fallback, min_idx, 1.0, axis=-1)
    b2_ortho = fallback - np.sum(b1 * fallback, axis=-1, keepdims=True) * b1
    b2 = np.where(b2_norm > 1e-6, b2, b2_ortho)
    b2 = b2 / np.clip(np.linalg.norm(b2, axis=-1, keepdims=True), 1e-8, None)
    b3 = np.cross(b1, b2, axis=-1)
    return np.stack((b1, b2, b3), axis=-1)


def smooth_motion_savgol(
    transl: np.ndarray,
    body_rot6d: np.ndarray,
    *,
    window: int = 7,
    polyorder: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-phase Savitzky-Golay smoothing on transl + 6D body rotations (preserves amplitude & phase)."""
    frames = int(transl.shape[0])
    win = int(window)
    if win < 5 or win % 2 == 0 or frames < win or polyorder >= win:
        return transl, body_rot6d
    tr_s = savgol_filter(transl, window_length=win, polyorder=int(polyorder), axis=0, mode='interp')
    r6_s = savgol_filter(body_rot6d, window_length=win, polyorder=int(polyorder), axis=0, mode='interp')
    return tr_s, r6_s


def to_kinora_arrays(
    transl: np.ndarray,
    body_rot6d: np.ndarray,
    rest_joints: np.ndarray,
    parents: np.ndarray,
    *,
    fps: int = 30,
    hand_rot6d: np.ndarray | None = None,
    preserve_root: bool = False,
    post_smooth: str | None = 'savgol-7-3',
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Convert Kora 2 (transl [T,3], body_rot6d [T,22,6]) to Kinora's canonical 11 .npz arrays."""
    tr = np.asarray(transl, dtype=np.float64)
    r6 = np.asarray(body_rot6d, dtype=np.float64)
    rest = np.asarray(rest_joints, dtype=np.float64)
    parents_arr = np.asarray(parents, dtype=int)
    if tr.ndim != 2 or tr.shape[1] != 3 or not np.isfinite(tr).all():
        raise ValueError('Invalid Kora 2 root translation shape or values')
    frames = int(tr.shape[0])
    if r6.shape != (frames, BODY_JOINTS, 6) or not np.isfinite(r6).all():
        raise ValueError('Invalid Kora 2 body_rot6d shape or values')
    if not 2 <= frames <= 3600 or float(fps) != 30:
        raise ValueError('Invalid Kora 2 motion frame count or frame rate')
    if parents_arr.shape != (HUMAN52_JOINTS,):
        raise ValueError('Expected the farm SMPL-H 52-joint rig')
    target_tpose_offsets(rest)

    applied_smooth = 'none'
    if post_smooth == 'savgol-7-3' and frames >= 7:
        tr, r6 = smooth_motion_savgol(tr, r6, window=7, polyorder=3)
        applied_smooth = 'savgol-7-3'

    local = np.broadcast_to(np.eye(3, dtype=np.float64), (frames, HUMAN52_JOINTS, 3, 3)).copy()
    local[:, :BODY_JOINTS] = rot6d_to_matrix_np(r6)
    if hand_rot6d is not None:
        hr6 = np.asarray(hand_rot6d, dtype=np.float64)
        if hr6.shape == (frames, HUMAN52_JOINTS - BODY_JOINTS, 6) and np.isfinite(hr6).all():
            local[:, BODY_JOINTS:] = rot6d_to_matrix_np(hr6)

    points, _ = fk(local, rest, parents_arr)
    translation = tr.copy()
    vertical_shift = 0.0
    if not preserve_root:
        # Uniform vertical morphology alignment (same principle as kimodo_adapter):
        # align the clip's lowest body contact plane cleanly to y=0 without per-frame snapping.
        world_body_y = (points[:, :BODY_JOINTS, :] + translation[:, None, :])[:, :, 1]
        min_body_y = float(world_body_y.min())
        if -0.35 <= min_body_y <= 0.35:
            vertical_shift = -min_body_y
            translation[:, 1] += vertical_shift
        elif min_body_y < -0.35:
            vertical_shift = -min_body_y
            translation[:, 1] += vertical_shift

    poses = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_rotvec().reshape(frames, 156)
    arrays: dict[str, np.ndarray] = {
        'fps': np.asarray(30),
        'native_keypoints3d': points.astype(np.float32),
        'native_transl': translation.astype(np.float32),
        'native_root_rotations_mat': local[:, 0].astype(np.float32),
        'native_rot6d': local[..., :2].reshape(frames, HUMAN52_JOINTS, 6).astype(np.float32),
        'smpl_poses': poses.astype(np.float32),
        'smpl_trans': translation.astype(np.float32),
        'smpl_betas': np.zeros((1, 16), dtype=np.float32),
        'smpl_mocap_framerate': np.asarray(30),
        'smpl_num_frames': np.asarray(frames),
        'smpl_Rh': poses[:, :3].astype(np.float32),
    }
    meta = {
        'version': VERSION,
        'source_skeleton': 'kora2_human52',
        'target_skeleton': 'farm_smplh52',
        'method': 'native_human52_direct_fk',
        'vertical_shift_m': float(vertical_shift),
        'root_xz_scaled': False,
        'post_smooth': applied_smooth,
        'finger_motion': 'hand_head' if hand_rot6d is not None else 'fixed_identity_unverified',
        'dynamics_verified': False,
    }
    return arrays, meta


def transform_static_boxes_to_se2(
    static_boxes: list[dict[str, Any]],
    origin_xz: np.ndarray,
    yaw0_rad: float,
    *,
    max_boxes: int = 16,
) -> list[dict[str, Any]]:
    """Transform world static boxes into a local horizontal SE(2) canonical window frame."""
    c_y, s_y = math.cos(-yaw0_rad), math.sin(-yaw0_rad)
    r_w2c = np.array([[c_y, 0.0, s_y], [0.0, 1.0, 0.0], [-s_y, 0.0, c_y]], dtype=np.float64)
    origin = np.array([float(origin_xz[0]), 0.0, float(origin_xz[2])], dtype=np.float64)
    yaw0_deg = math.degrees(yaw0_rad)
    out: list[dict[str, Any]] = []
    for item in static_boxes[:max_boxes]:
        c = np.asarray(item['center_m'], dtype=np.float64)
        c_local = r_w2c @ (c - origin)
        out.append({
            'id': str(item.get('id', 'box')),
            'center_m': [float(c_local[0]), float(c_local[1]), float(c_local[2])],
            'size_m': [float(v) for v in item['size_m']],
            'heading_deg': float(item.get('heading_deg', 0.0)) - yaw0_deg,
            'walkable': bool(item.get('walkable', False)),
        })
    return out


def kinora_scene_to_static_boxes(scene: dict[str, Any], frame_idx: int = 0, total_frames: int = 120) -> list[dict[str, Any]]:
    """Convert Kinora human_interaction_v1 objects into Kora 2 static_boxes at a reference frame."""
    from g2h.human_interaction import object_centers

    boxes: list[dict[str, Any]] = []
    idx = max(0, min(int(frame_idx), max(0, int(total_frames) - 1)))
    for obj in scene.get('objects', []):
        centers = object_centers(obj, max(1, int(total_frames)))
        center = centers[idx]
        size = [float(v) for v in obj['size_m']]
        top_y = float(center[1]) + 0.5 * size[1]
        # Low wide platforms/steps (<= 0.65m) can be stepped/sat on; taller boxes are obstacles.
        walkable = top_y <= 0.65 and min(size[0], size[2]) >= 0.25
        boxes.append({
            'id': str(obj['id']),
            'center_m': [float(center[0]), float(center[1]), float(center[2])],
            'size_m': size,
            'heading_deg': float(obj.get('heading_deg', 0.0)),
            'walkable': walkable,
        })
    return boxes


def kinora_scene_pins_for_window(
    scene: dict[str, Any],
    total_frames: int,
    win_start: int,
    win_len: int,
    origin_xz: np.ndarray,
    yaw0_rad: float,
    *,
    pelvis_y_default: float = 0.91,
    device: Any = 'cpu',
):
    """Build Kora 2 SpatialPinSpec (in local SE(2) frame) from Kinora waypoints & contacts."""
    import torch
    from g2h.human_interaction import object_centers
    from g2h.kora2_runtime.certifier.sbf_projector import SpatialPinSpec

    c_y, s_y = math.cos(-yaw0_rad), math.sin(-yaw0_rad)
    r_w2c = np.array([[c_y, 0.0, s_y], [0.0, 1.0, 0.0], [-s_y, 0.0, c_y]], dtype=np.float64)
    origin = np.array([float(origin_xz[0]), 0.0, float(origin_xz[2])], dtype=np.float64)

    f_idx: list[int] = []
    j_idx: list[int] = []
    xyz: list[list[float]] = []
    rad: list[float] = []

    for wp in scene.get('waypoints', []):
        frame = int(wp['frame'])
        if win_start <= frame < win_start + win_len:
            wx, wz = float(wp['xz_m'][0]), float(wp['xz_m'][1])
            p_local = r_w2c @ (np.array([wx, pelvis_y_default, wz], dtype=np.float64) - origin)
            f_idx.append(frame - win_start)
            j_idx.append(0)  # pelvis
            xyz.append([float(p_local[0]), float(p_local[1]), float(p_local[2])])
            rad.append(float(wp.get('tolerance_m', 0.25)))

    objects = {obj['id']: obj for obj in scene.get('objects', [])}
    for contact in scene.get('contacts', []):
        joint = int(contact['joint_index'])
        if not 0 <= joint < BODY_JOINTS:
            continue
        obj = objects.get(contact['object_id'])
        if obj is None:
            continue
        centers = object_centers(obj, total_frames)
        anchor_world = Rotation.from_euler('y', float(obj['heading_deg']), degrees=True).apply(
            np.asarray(contact['anchor_m'], dtype=np.float64)
        )
        start_f = max(win_start, int(contact['start_frame']))
        end_f = min(win_start + win_len, int(contact['end_frame']))
        if start_f >= end_f:
            continue
        # Subsample dense contact spans to keep KKT pin overhead tiny while covering start/mid/end.
        span = list(range(start_f, end_f, max(1, (end_f - start_f) // 6)))
        if (end_f - 1) not in span:
            span.append(end_f - 1)
        tol = float(contact.get('tolerance_m', 0.06))
        for frame in span:
            target_w = centers[frame] + anchor_world
            p_local = r_w2c @ (target_w - origin)
            f_idx.append(frame - win_start)
            j_idx.append(joint)
            xyz.append([float(p_local[0]), float(p_local[1]), float(p_local[2])])
            rad.append(tol)

    if not f_idx:
        return None
    return SpatialPinSpec(
        frame_indices=torch.tensor(f_idx, dtype=torch.long, device=device),
        joint_indices=torch.tensor(j_idx, dtype=torch.long, device=device),
        target_xyz=torch.tensor(xyz, dtype=torch.float32, device=device),
        radius_m=torch.tensor(rad, dtype=torch.float32, device=device),
        weight=1.0,
    )
