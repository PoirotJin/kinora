"""Pre-retarget motion preprocessing: detect and trim leading calibration T-pose frames."""
from __future__ import annotations

import numpy as np

# Static/non-temporal fields in SMPL-H motion dictionaries that must never be sliced along axis 0.
_STATIC_FIELDS = frozenset({'fps', 'root_origin', 'rest_joints', 'parents', 'scene_spec_json', 'scene_world'})


def detect_leading_tpose(motion: dict) -> dict:
    """Inspect frame 0 of a SMPL-H motion dict to detect a calibration T-pose frame.

    Returns a diagnostic dict with ``is_tpose`` (bool) and the measured metrics.
    Requires at least 3 frames so trimming frame 0 leaves >= 2 valid frames.
    """
    kp = np.asarray(motion.get('native_keypoints3d'), dtype=np.float64)
    tr = np.asarray(motion.get('native_transl'), dtype=np.float64)
    poses_raw = motion.get('smpl_poses')
    if kp.ndim != 3 or kp.shape[1:] != (52, 3) or tr.ndim != 2 or tr.shape != (len(kp), 3):
        return {'is_tpose': False, 'reason': 'invalid_shape'}
    t_frames = len(kp)
    if t_frames < 3:
        return {'is_tpose': False, 'reason': 'too_short', 'original_frames': t_frames}
    if poses_raw is None:
        return {'is_tpose': False, 'reason': 'missing_smpl_poses', 'original_frames': t_frames}

    poses = np.asarray(poses_raw, dtype=np.float64)
    if poses.ndim == 2 and poses.shape == (t_frames, 156):
        poses = poses.reshape(t_frames, 52, 3)
    elif poses.shape != (t_frames, 52, 3):
        return {'is_tpose': False, 'reason': 'invalid_pose_shape', 'original_frames': t_frames}

    p0 = poses[0]
    p1 = poses[1]
    if not (np.isfinite(p0).all() and np.isfinite(p1).all() and np.isfinite(tr[:2]).all() and np.isfinite(kp[:2, 0]).all()):
        return {'is_tpose': False, 'reason': 'non_finite', 'original_frames': t_frames}

    f0_max_abs = float(np.abs(p0).max())
    f0_body_max_abs = float(np.abs(p0[1:22]).max())
    f0_pose_norm = float(np.linalg.norm(p0))
    pose_jump_01 = float(np.linalg.norm(p1 - p0))
    transl_step_01 = float(np.linalg.norm(tr[1] - tr[0]))
    pelvis_step_01 = float(np.linalg.norm(kp[1, 0] - kp[0, 0]))
    root_step_01 = max(transl_step_01, pelvis_step_01)

    metrics = {
        'original_frames': t_frames,
        'f0_max_abs_rad': round(f0_max_abs, 6),
        'f0_body_max_abs_rad': round(f0_body_max_abs, 6),
        'f0_pose_norm_rad': round(f0_pose_norm, 6),
        'f0_f1_pose_jump_rad': round(pose_jump_01, 6),
        'f0_f1_root_step_m': round(root_step_01, 6),
    }

    # Case 1: Frame 0 is an exact/near-zero bind T-pose (all joint angles ~0)
    # followed by a real motion frame (root teleport or non-trivial pose jump).
    if f0_max_abs < 1e-3 and (root_step_01 > 0.25 or pose_jump_01 > 0.15):
        return {'is_tpose': True, 'reason': 'leading_zero_tpose_frame', **metrics}

    # Case 2: Frame 0 has body joints (1..21) in bind T-pose (< ~2.9 deg)
    # with a root teleport > 0.25 m into the capture volume (e.g. rotated BVH T-pose).
    if f0_body_max_abs < 0.05 and root_step_01 > 0.25:
        return {'is_tpose': True, 'reason': 'leading_body_tpose_with_root_jump', **metrics}

    return {'is_tpose': False, 'reason': 'not_tpose', **metrics}


def trim_leading_tpose(motion: dict) -> tuple[dict, dict]:
    """Return ``(processed_motion, info)``, trimming frame 0 if it is a leading T-pose.

    Never mutates ``motion`` in place. When trimmed (and no world-pinned scene is
    present), horizontally recenters ``native_transl`` and ``native_keypoints3d``
    so the new frame 0 starts at horizontal origin ``(x=0, z=0)`` in Y-up coordinates
    while preserving vertical height ``y``.
    """
    info = detect_leading_tpose(motion)
    if not info.get('is_tpose'):
        return motion, {'trimmed': False, 'trimmed_frames': 0, **info}

    t_frames = int(info['original_frames'])
    trimmed = {}
    for key, val in motion.items():
        if key in _STATIC_FIELDS:
            trimmed[key] = val
            continue
        arr = np.asarray(val)
        if arr.ndim >= 1 and arr.shape[0] == t_frames:
            trimmed[key] = arr[1:].copy()
        else:
            trimmed[key] = val

    recentered_xz = None
    has_scene = 'scene_spec_json' in trimmed or bool(
        np.asarray(trimmed.get('scene_world', False)).shape == ()
        and np.asarray(trimmed.get('scene_world', False)).dtype.kind == 'b'
        and np.asarray(trimmed.get('scene_world', False)).item()
    )
    if not has_scene:
        tr = trimmed['native_transl']
        kp = trimmed['native_keypoints3d']
        dx = float(tr[0, 0])
        dz = float(tr[0, 2])
        if abs(dx) > 1e-6 or abs(dz) > 1e-6:
            offset = np.array([dx, 0.0, dz], dtype=tr.dtype)
            trimmed['native_transl'] = tr - offset[None, :]
            trimmed['native_keypoints3d'] = kp - offset[None, None, :].astype(kp.dtype, copy=False)
            recentered_xz = [round(dx, 6), round(dz, 6)]

    result_info = {
        'trimmed': True,
        'trimmed_frames': 1,
        'new_frames': t_frames - 1,
        'recentered_xz': recentered_xz,
        **info,
    }
    return trimmed, result_info
