"""Fidelity Contract comparing candidate trajectories strictly against immutable `anchor_qpos` (M2.1).

Prevents silent trajectory drift across single or chained repairs by enforcing hard bounds on:
- Shape/contract (`frames`, `fps`, `nq`, `joint_names`)
- Root XY endpoint, RMS, max, path-length ratio, yaw endpoint, root Z max delta
- Edited-window joint angle RMS/max and active-joint ROM excursion retention (>= 0.90)
- MuJoCo FK root-relative keypoint drift (untargeted vs targeted collision arm)
- Stance contact retention (>= 0.95)
- Zero collateral modification outside `edited_windows` (+ taper margin)
"""
from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np

FIDELITY_VERSION = "fidelity-contract-v1"

# Default contract thresholds
ROOT_XY_ENDPOINT_MAX_M = 0.03
ROOT_XY_RMS_MAX_M = 0.04
ROOT_XY_MAX_M = 0.08
PATH_LEN_RATIO_MIN = 0.95
PATH_LEN_RATIO_MAX = 1.05
PATH_LEN_SHORT_CLIP_M = 0.50
PATH_LEN_SHORT_FLOOR_M = 0.04
YAW_ENDPOINT_MAX_DEG = 5.0
ROOT_Z_MAX_M = 0.08
EDITED_JOINT_RMS_MAX_DEG = 4.0
EDITED_JOINT_MAX_DEG = 15.0
ROM_RETENTION_MIN = 0.90
ROM_ACTIVE_THRESHOLD_RAD = 0.15
KP_UNTARGETED_P95_MAX_M = 0.03
KP_UNTARGETED_MAX_M = 0.08
KP_TARGETED_MAX_M = 0.10
STANCE_RETENTION_MIN = 0.95
OUTSIDE_WINDOW_JOINT_TOL_RAD = 1e-4

_KEYPOINT_CANDIDATES: dict[str, tuple[str, ...]] = {
    "left_hand": ("left_wrist_yaw_link", "left_wrist_roll_link", "left_hand_link_o", "left_rubber_hand_link", "left_elbow_pitch_link", "left_wrist"),
    "right_hand": ("right_wrist_yaw_link", "right_wrist_roll_link", "right_hand_link_o", "right_rubber_hand_link", "right_elbow_pitch_link", "right_wrist"),
    "head": ("head_pitch_link", "head_yaw_link", "torso_link", "waist_yaw_link", "head"),
    "left_elbow": ("left_elbow_pitch_link", "left_elbow_link", "left_elbow"),
    "right_elbow": ("right_elbow_pitch_link", "right_elbow_link", "right_elbow"),
    "left_knee": ("left_leg_knee_pitch_link", "left_knee_link", "left_knee"),
    "right_knee": ("right_leg_knee_pitch_link", "right_knee_link", "right_knee"),
    "left_ankle": ("left_leg_ankle_roll_link", "left_ankle_roll_link", "left_foot", "left_ankle"),
    "right_ankle": ("right_leg_ankle_roll_link", "right_ankle_roll_link", "right_foot", "right_ankle"),
}


def _find_body_id(model: mujoco.MjModel, candidates: tuple[str, ...]) -> int | None:
    names = {model.body(i).name: i for i in range(1, model.nbody)}
    for c in candidates:
        if c in names:
            return names[c]
    for name, idx in names.items():
        low = name.casefold()
        if any(c.casefold() in low for c in candidates):
            return idx
    return None


def _yaw_from_quat_wxyz(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64)
    n = np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    q = q / n
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    # Standard ZYX yaw around Z-up
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _wrap_deg(deg: float) -> float:
    return ((deg + 180.0) % 360.0) - 180.0


def _build_window_mask(n_frames: int, windows: list[tuple[int, int]] | list[list[int]] | None, taper: int = 0) -> np.ndarray:
    if windows is None:
        return np.ones(n_frames, dtype=bool)
    mask = np.zeros(n_frames, dtype=bool)
    for w in windows:
        if len(w) != 2:
            continue
        s = max(0, int(w[0]) - taper)
        e = min(n_frames, int(w[1]) + taper)
        if e > s:
            mask[s:e] = True
    return mask


def _fk_root_relative_keypoints(
    model: mujoco.MjModel,
    qpos: np.ndarray,
    kp_bids: dict[str, int],
) -> dict[str, np.ndarray]:
    data = mujoco.MjData(model)
    n = len(qpos)
    out = {k: np.zeros((n, 3), dtype=np.float64) for k in kp_bids}
    for i in range(n):
        data.qpos[:] = qpos[i]
        mujoco.mj_forward(model, data)
        root_p = qpos[i, :3]
        for k, bid in kp_bids.items():
            out[k][i] = data.xpos[bid] - root_p
    return out


def _sole_stance_mask(model: mujoco.MjModel, robot: str, qpos: np.ndarray, fps: float) -> np.ndarray:
    from motion_verdict import detect_stance_hysteresis, sole_geom_indices
    from retarget_quality import bottom as geom_bottom

    left_s, right_s = sole_geom_indices(model, robot)
    if not left_s and not right_s:
        return np.zeros(len(qpos), dtype=bool)
    data = mujoco.MjData(model)
    n = len(qpos)
    lh = np.full(n, np.nan, dtype=np.float64)
    rh = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        data.qpos[:] = qpos[i]
        mujoco.mj_forward(model, data)
        if left_s:
            vals = [geom_bottom(model, data, g) for g in left_s]
            fvals = [v for v in vals if v is not None]
            if fvals:
                lh[i] = min(fvals)
        if right_s:
            vals = [geom_bottom(model, data, g) for g in right_s]
            fvals = [v for v in vals if v is not None]
            if fvals:
                rh[i] = min(fvals)
    ls = detect_stance_hysteresis(lh, fps) if left_s else np.zeros(n, dtype=bool)
    rs = detect_stance_hysteresis(rh, fps) if right_s else np.zeros(n, dtype=bool)
    return ls | rs


def evaluate_fidelity(
    anchor_qpos: np.ndarray,
    base_qpos: np.ndarray,
    candidate_qpos: np.ndarray,
    *,
    fps: float,
    model: mujoco.MjModel,
    robot: str,
    anchor_fps: float | None = None,
    candidate_fps: float | None = None,
    joint_names: list[str] | None = None,
    anchor_joint_names: list[str] | None = None,
    edited_windows: list[tuple[int, int]] | list[list[int]] | None = None,
    taper_frames: int = 6,
    targeted_limbs: set[str] | None = None,
    allowed_scale: tuple[float, float] = (1.0, 1.0),
    constant_ground_offset: bool = False,
) -> dict[str, Any]:
    """Evaluate fidelity of `candidate_qpos` strictly against immutable `anchor_qpos`."""
    anc = np.asarray(anchor_qpos, dtype=np.float64)
    cand = np.asarray(candidate_qpos, dtype=np.float64)
    _ = base_qpos  # accepted for caller symmetry; fidelity is ALWAYS measured vs anchor

    violations: list[str] = []
    checks: dict[str, bool] = {}
    metrics: dict[str, Any] = {}

    a_fps = float(fps if anchor_fps is None else anchor_fps)
    c_fps = float(fps if candidate_fps is None else candidate_fps)

    # 1. Exact contract equality (frames, fps, nq, joint_names)
    shape_ok = (anc.ndim == 2 and cand.ndim == 2 and anc.shape == cand.shape and anc.shape[1] == model.nq and len(anc) >= 2)
    fps_ok = math.isfinite(a_fps) and math.isfinite(c_fps) and abs(a_fps - c_fps) <= 1e-6
    jn_ok = True
    if joint_names is not None and anchor_joint_names is not None:
        jn_ok = list(joint_names) == list(anchor_joint_names)
    checks["contract_exact"] = bool(shape_ok and fps_ok and jn_ok)
    if not shape_ok:
        violations.append(f"shape_mismatch:anchor={anc.shape}_candidate={cand.shape}_nq={model.nq}")
    if not fps_ok:
        violations.append(f"fps_mismatch:anchor={a_fps}_candidate={c_fps}")
    if not jn_ok:
        violations.append("joint_names_mismatch")

    if not checks["contract_exact"]:
        return {
            "fidelity_version": FIDELITY_VERSION,
            "passed": False,
            "checks": checks,
            "metrics": metrics,
            "violations": violations,
        }

    if not np.isfinite(cand).all():
        checks["finite"] = False
        violations.append("non_finite_candidate")
        return {
            "fidelity_version": FIDELITY_VERSION,
            "passed": False,
            "checks": checks,
            "metrics": metrics,
            "violations": violations,
        }
    checks["finite"] = True

    n = len(anc)
    edit_mask = _build_window_mask(n, edited_windows, taper=taper_frames)

    # 2. Root XY & Z & Yaw bounds
    xy_diff = cand[:, :2] - anc[:, :2]
    xy_dist = np.linalg.norm(xy_diff, axis=1)
    xy_end = float(xy_dist[-1])
    xy_rms = float(np.sqrt(np.mean(xy_dist * xy_dist)))
    xy_max = float(np.max(xy_dist))

    anc_path = float(np.linalg.norm(np.diff(anc[:, :2], axis=0), axis=1).sum())
    cand_path = float(np.linalg.norm(np.diff(cand[:, :2], axis=0), axis=1).sum())
    lo_s, hi_s = float(allowed_scale[0]), float(allowed_scale[1])
    if anc_path < PATH_LEN_SHORT_CLIP_M:
        path_ratio = (cand_path / anc_path) if anc_path > 1e-6 else 1.0
        path_ok = abs(cand_path - anc_path) <= max(PATH_LEN_SHORT_FLOOR_M, (hi_s - 1.0) * anc_path + PATH_LEN_SHORT_FLOOR_M)
    else:
        path_ratio = cand_path / anc_path
        path_ok = (PATH_LEN_RATIO_MIN * lo_s) <= path_ratio <= (PATH_LEN_RATIO_MAX * hi_s)

    anc_yaw = np.degrees(_yaw_from_quat_wxyz(anc[:, 3:7]))
    cand_yaw = np.degrees(_yaw_from_quat_wxyz(cand[:, 3:7]))
    yaw_end_err = abs(_wrap_deg(float(cand_yaw[-1] - anc_yaw[-1])))
    root_z_max = float(np.max(np.abs(cand[:, 2] - anc[:, 2])))

    metrics.update({
        "root_xy_endpoint_m": round(xy_end, 6),
        "root_xy_rms_m": round(xy_rms, 6),
        "root_xy_max_m": round(xy_max, 6),
        "anchor_path_len_m": round(anc_path, 6),
        "candidate_path_len_m": round(cand_path, 6),
        "path_len_ratio": round(path_ratio, 6),
        "yaw_endpoint_err_deg": round(yaw_end_err, 4),
        "root_z_max_delta_m": round(root_z_max, 6),
    })

    checks["root_xy_endpoint"] = xy_end <= ROOT_XY_ENDPOINT_MAX_M
    checks["root_xy_rms"] = xy_rms <= ROOT_XY_RMS_MAX_M
    checks["root_xy_max"] = xy_max <= ROOT_XY_MAX_M
    checks["root_path_length"] = bool(path_ok)
    checks["root_yaw_endpoint"] = yaw_end_err <= YAW_ENDPOINT_MAX_DEG
    checks["root_z_max"] = root_z_max <= ROOT_Z_MAX_M

    if not checks["root_xy_endpoint"]:
        violations.append(f"root_xy_endpoint:{xy_end:.4f}>{ROOT_XY_ENDPOINT_MAX_M}")
    if not checks["root_xy_rms"]:
        violations.append(f"root_xy_rms:{xy_rms:.4f}>{ROOT_XY_RMS_MAX_M}")
    if not checks["root_xy_max"]:
        violations.append(f"root_xy_max:{xy_max:.4f}>{ROOT_XY_MAX_M}")
    if not checks["root_path_length"]:
        violations.append(f"root_path_length:ratio={path_ratio:.4f},anc={anc_path:.3f},cand={cand_path:.3f}")
    if not checks["root_yaw_endpoint"]:
        violations.append(f"root_yaw_endpoint:{yaw_end_err:.2f}>{YAW_ENDPOINT_MAX_DEG}")
    if not checks["root_z_max"]:
        violations.append(f"root_z_max:{root_z_max:.4f}>{ROOT_Z_MAX_M}")

    # 3. Joint angles in edited windows, outside windows, and active-joint ROM retention
    if model.nq > 7:
        j_diff = np.abs(cand[:, 7:] - anc[:, 7:])
        if edit_mask.any():
            ed = j_diff[edit_mask]
            ed_rms_deg = float(np.degrees(np.sqrt(np.mean(ed * ed))))
            ed_max_deg = float(np.degrees(np.max(ed)))
        else:
            ed_rms_deg = 0.0
            ed_max_deg = 0.0
        metrics["edited_joint_rms_deg"] = round(ed_rms_deg, 4)
        metrics["edited_joint_max_deg"] = round(ed_max_deg, 4)
        checks["edited_joint_rms"] = ed_rms_deg <= EDITED_JOINT_RMS_MAX_DEG
        checks["edited_joint_max"] = ed_max_deg <= EDITED_JOINT_MAX_DEG
        if not checks["edited_joint_rms"]:
            violations.append(f"edited_joint_rms_deg:{ed_rms_deg:.2f}>{EDITED_JOINT_RMS_MAX_DEG}")
        if not checks["edited_joint_max"]:
            violations.append(f"edited_joint_max_deg:{ed_max_deg:.2f}>{EDITED_JOINT_MAX_DEG}")

        # Outside edited windows (+ taper) joint delta must be <= 1e-4 rad
        outside_mask = ~edit_mask
        if outside_mask.any():
            out_max_rad = float(np.max(j_diff[outside_mask]))
            metrics["outside_window_joint_max_rad"] = round(out_max_rad, 6)
            checks["outside_window_preserved"] = out_max_rad <= OUTSIDE_WINDOW_JOINT_TOL_RAD
            if not checks["outside_window_preserved"]:
                violations.append(f"outside_window_joint_max_rad:{out_max_rad:.6f}>{OUTSIDE_WINDOW_JOINT_TOL_RAD}")
        else:
            metrics["outside_window_joint_max_rad"] = 0.0
            checks["outside_window_preserved"] = True

        # Active-joint ROM excursion retention >= 0.90 (for joints with anchor ROM >= 0.15 rad)
        anc_rom = np.ptp(anc[:, 7:], axis=0)
        cand_rom = np.ptp(cand[:, 7:], axis=0)
        active = anc_rom >= ROM_ACTIVE_THRESHOLD_RAD
        if active.any():
            retentions = cand_rom[active] / anc_rom[active]
            min_rom_ret = float(np.min(retentions))
            worst_j_local = int(np.flatnonzero(active)[int(np.argmin(retentions))])
            worst_j_name = model.joint(worst_j_local + 1).name if (worst_j_local + 1) < model.njnt else f"j{worst_j_local}"
            metrics["min_active_rom_retention"] = round(min_rom_ret, 6)
            metrics["worst_rom_joint"] = worst_j_name
            checks["rom_retention"] = min_rom_ret >= ROM_RETENTION_MIN
            if not checks["rom_retention"]:
                violations.append(f"rom_retention:{worst_j_name}={min_rom_ret:.3f}<{ROM_RETENTION_MIN}")
        else:
            metrics["min_active_rom_retention"] = 1.0
            checks["rom_retention"] = True
    else:
        checks["edited_joint_rms"] = True
        checks["edited_joint_max"] = True
        checks["outside_window_preserved"] = True
        checks["rom_retention"] = True

    # 4. MuJoCo FK root-relative keypoint drift
    kp_bids: dict[str, int] = {}
    for kp_name, cands in _KEYPOINT_CANDIDATES.items():
        bid = _find_body_id(model, cands)
        if bid is not None:
            kp_bids[kp_name] = bid

    if kp_bids:
        anc_kps = _fk_root_relative_keypoints(model, anc, kp_bids)
        cand_kps = _fk_root_relative_keypoints(model, cand, kp_bids)
        tgt = targeted_limbs or set()
        untgt_p95_worst = 0.0
        untgt_max_worst = 0.0
        tgt_max_worst = 0.0
        kp_ok = True
        for kp_name in kp_bids:
            d = np.linalg.norm(cand_kps[kp_name] - anc_kps[kp_name], axis=1)
            p95 = float(np.percentile(d, 95))
            mx = float(np.max(d))
            if kp_name in tgt:
                tgt_max_worst = max(tgt_max_worst, mx)
                if mx > KP_TARGETED_MAX_M:
                    kp_ok = False
                    violations.append(f"kp_targeted_max:{kp_name}={mx:.4f}>{KP_TARGETED_MAX_M}")
            else:
                untgt_p95_worst = max(untgt_p95_worst, p95)
                untgt_max_worst = max(untgt_max_worst, mx)
                if p95 > KP_UNTARGETED_P95_MAX_M:
                    kp_ok = False
                    violations.append(f"kp_untargeted_p95:{kp_name}={p95:.4f}>{KP_UNTARGETED_P95_MAX_M}")
                if mx > KP_UNTARGETED_MAX_M:
                    kp_ok = False
                    violations.append(f"kp_untargeted_max:{kp_name}={mx:.4f}>{KP_UNTARGETED_MAX_M}")
        metrics["kp_untargeted_p95_m"] = round(untgt_p95_worst, 6)
        metrics["kp_untargeted_max_m"] = round(untgt_max_worst, 6)
        metrics["kp_targeted_max_m"] = round(tgt_max_worst, 6)
        checks["keypoints_fk"] = kp_ok
    else:
        checks["keypoints_fk"] = True

    # 5. Stance contact retention >= 0.95
    anc_stance = _sole_stance_mask(model, robot, anc, a_fps)
    cand_stance = _sole_stance_mask(model, robot, cand, c_fps)
    anc_cnt = int(anc_stance.sum())
    if anc_cnt > 0:
        kept = int((anc_stance & cand_stance).sum())
        retention = kept / anc_cnt
        metrics["anchor_stance_frames"] = anc_cnt
        metrics["candidate_stance_frames"] = int(cand_stance.sum())
        metrics["stance_contact_retention"] = round(retention, 6)
        checks["stance_retention"] = retention >= STANCE_RETENTION_MIN
        if not checks["stance_retention"]:
            violations.append(f"stance_retention:{retention:.3f}<{STANCE_RETENTION_MIN}")
    else:
        metrics["anchor_stance_frames"] = 0
        metrics["candidate_stance_frames"] = int(cand_stance.sum())
        metrics["stance_contact_retention"] = None
        checks["stance_retention"] = True

    _ = constant_ground_offset
    passed = all(checks.values())
    return {
        "fidelity_version": FIDELITY_VERSION,
        "passed": bool(passed),
        "checks": checks,
        "metrics": metrics,
        "violations": violations,
    }


def _extract_robot_se2_shift(base_q: np.ndarray, cand_q: np.ndarray) -> dict[str, float]:
    """Estimate planar Z-up SE(2) shift (dx_m, dy_m, dyaw_deg) mapping base_q[0] -> cand_q[0]."""
    y0 = float(_yaw_from_quat_wxyz(base_q[:1, 3:7])[0])
    y1 = float(_yaw_from_quat_wxyz(cand_q[:1, 3:7])[0])
    dyaw = _wrap_deg(math.degrees(y1 - y0))
    dyaw_rad = math.radians(dyaw)
    c, s = math.cos(dyaw_rad), math.sin(dyaw_rad)
    rx = c * float(base_q[0, 0]) - s * float(base_q[0, 1])
    ry = s * float(base_q[0, 0]) + c * float(base_q[0, 1])
    dx = float(cand_q[0, 0]) - rx
    dy = float(cand_q[0, 1]) - ry
    return {"dx_m": round(dx, 6), "dy_m": round(dy, 6), "dyaw_deg": round(dyaw, 6)}


def check_locked_preservation(
    base_arr: np.ndarray | dict[str, np.ndarray],
    cand_arr: np.ndarray | dict[str, np.ndarray],
    locks: list[dict[str, Any]],
    *,
    kind: str = "robot",
) -> dict[str, Any]:
    """Verify exact byte-level preservation across locked spans in declared space (`world` or `local`).

    For `kind == "robot"`: `base_arr` / `cand_arr` are `qpos` arrays `(T, 7+J)` (after NPZ reload!).
      - `space == "world"`: 100% canonical sample byte equality across full row `qpos[s:e]`.
      - `space == "local"`: 100% canonical sample byte equality across local joint angles `qpos[s:e, 7:]`
        and vertical height consistency, with exact rigid planar `SE(2)` shift reported.

    For `kind == "human"`: `base_arr` / `cand_arr` are dicts containing `native_keypoints3d` and `native_transl`
      (or raw arrays when checked in isolation).
      - `space == "world"`: 100% canonical sample byte equality across BOTH `native_keypoints3d[s:e]`
        and `native_transl[s:e]` (and `smpl_poses[s:e]` if present).
      - `space == "local"`: 100% canonical sample byte equality on local pose array (`smpl_poses[s:e]` if present,
        else root-relative rotated local keypoints), with exact rigid planar `SE(2)` shift reported.
    """
    results: list[dict[str, Any]] = []
    all_exact = True
    drifted_frames = 0
    max_pos_drift_mm = 0.0
    max_ang_drift_deg = 0.0
    reported_se2: dict[str, float] | None = None

    for lk in locks:
        s = int(lk["start"])
        e = int(lk["end"])
        space = str(lk.get("space") or "world").lower()
        if space not in ("world", "local"):
            raise ValueError(f"Unsupported lock space: {space}")
        if e <= s:
            results.append({"start": s, "end": e, "space": space, "exact": True, "drifted_frames": 0})
            continue

        if kind == "robot":
            b = np.ascontiguousarray(base_arr)
            c = np.ascontiguousarray(cand_arr)
            if b.shape != c.shape or s < 0 or e > len(b):
                all_exact = False
                drifted_frames += max(1, e - s)
                results.append({"start": s, "end": e, "space": space, "exact": False, "reason": "shape_or_bounds_mismatch"})
                continue
            bs = np.ascontiguousarray(b[s:e])
            cs = np.ascontiguousarray(c[s:e])
            if space == "world":
                eq_bytes = (bs.tobytes() == cs.tobytes())
                diff_rows = np.any(bs != cs, axis=1)
                d_cnt = int(np.sum(diff_rows))
                p_mm = float(np.max(np.linalg.norm(cs[:, :3] - bs[:, :3], axis=1)) * 1000.0) if d_cnt else 0.0
                a_deg = float(np.max(np.abs(np.degrees(cs[:, 7:] - bs[:, 7:])))) if (d_cnt and bs.shape[1] > 7) else 0.0
                exact = bool(eq_bytes and d_cnt == 0)
                se2 = None
            else:
                # Local space: local joint angles byte-identical + single rigid planar SE(2) shift
                bj = np.ascontiguousarray(bs[:, 7:]) if bs.shape[1] > 7 else np.zeros((e - s, 0), dtype=bs.dtype)
                cj = np.ascontiguousarray(cs[:, 7:]) if cs.shape[1] > 7 else np.zeros((e - s, 0), dtype=cs.dtype)
                eq_joints = (bj.tobytes() == cj.tobytes())
                j_diff_rows = np.any(bj != cj, axis=1) if bj.shape[1] else np.zeros(e - s, dtype=bool)
                se2 = _extract_robot_se2_shift(bs, cs)
                # Verify single rigid planar SE(2) applies uniformly across the whole locked suffix (within float32 tolerance)
                dyaw_rad = math.radians(se2["dyaw_deg"])
                co, si = math.cos(dyaw_rad), math.sin(dyaw_rad)
                exp_x = co * bs[:, 0] - si * bs[:, 1] + se2["dx_m"]
                exp_y = si * bs[:, 0] + co * bs[:, 1] + se2["dy_m"]
                se2_err = np.sqrt((cs[:, 0] - exp_x) ** 2 + (cs[:, 1] - exp_y) ** 2 + (cs[:, 2] - bs[:, 2]) ** 2)
                se2_bad = se2_err > 1e-4
                diff_rows = j_diff_rows | se2_bad
                d_cnt = int(np.sum(diff_rows))
                p_mm = float(np.max(se2_err) * 1000.0) if np.any(se2_bad) else 0.0
                a_deg = float(np.max(np.abs(np.degrees(cj - bj)))) if (np.any(j_diff_rows) and bj.shape[1]) else 0.0
                exact = bool(eq_joints and d_cnt == 0)
                if reported_se2 is None:
                    reported_se2 = se2

        else:
            # Human clip dict (or raw ndarray fallback)
            if isinstance(base_arr, dict) and isinstance(cand_arr, dict):
                b_tr = np.ascontiguousarray(base_arr["native_transl"][s:e])
                c_tr = np.ascontiguousarray(cand_arr["native_transl"][s:e])
                b_kp = np.ascontiguousarray(base_arr["native_keypoints3d"][s:e])
                c_kp = np.ascontiguousarray(cand_arr["native_keypoints3d"][s:e])
                if b_tr.shape != c_tr.shape or b_kp.shape != c_kp.shape:
                    all_exact = False
                    drifted_frames += max(1, e - s)
                    results.append({"start": s, "end": e, "space": space, "exact": False, "reason": "shape_mismatch"})
                    continue
                if space == "world":
                    eq_tr = (b_tr.tobytes() == c_tr.tobytes())
                    eq_kp = (b_kp.tobytes() == c_kp.tobytes())
                    eq_smpl = True
                    if "smpl_poses" in base_arr and "smpl_poses" in cand_arr:
                        bsp = np.ascontiguousarray(base_arr["smpl_poses"][s:e])
                        csp = np.ascontiguousarray(cand_arr["smpl_poses"][s:e])
                        eq_smpl = (bsp.tobytes() == csp.tobytes())
                    diff_rows = np.any(b_tr != c_tr, axis=1) | np.any(b_kp != c_kp, axis=(1, 2))
                    d_cnt = int(np.sum(diff_rows))
                    p_mm = float(np.max(np.linalg.norm(c_tr - b_tr, axis=1)) * 1000.0) if d_cnt else 0.0
                    a_deg = 0.0
                    exact = bool(eq_tr and eq_kp and eq_smpl and d_cnt == 0)
                    se2 = None
                else:
                    # Local space: verify exact stored local canonical pose if explicitly provided via `_local_canonical_bytes`
                    # or verify `smpl_poses` / unrotated local kp bytes + single rigid SE(2) transform on transl
                    if isinstance(lk.get("local_se2"), dict):
                        se2 = {k: round(float(v), 6) for k, v in lk["local_se2"].items()}
                    else:
                        se2 = {
                            "dx_m": round(float(c_tr[0, 0] - b_tr[0, 0]), 6),
                            "dz_m": round(float(c_tr[0, 2] - b_tr[0, 2]), 6),
                            "dyaw_deg": 0.0,
                        }
                    eq_local = True
                    if "smpl_poses" in base_arr and "smpl_poses" in cand_arr:
                        # Body pose (excluding global orient cols 0:3) must be byte-exact
                        bsp = np.ascontiguousarray(base_arr["smpl_poses"][s:e, 3:])
                        csp = np.ascontiguousarray(cand_arr["smpl_poses"][s:e, 3:])
                        eq_local = (bsp.tobytes() == csp.tobytes())
                    dyaw_rad = math.radians(float(se2.get("dyaw_deg", 0.0)))
                    co, si = math.cos(dyaw_rad), math.sin(dyaw_rad)
                    # Y-up rotation about +Y
                    exp_tx = co * b_tr[:, 0] + si * b_tr[:, 2] + float(se2.get("dx_m", 0.0))
                    exp_tz = -si * b_tr[:, 0] + co * b_tr[:, 2] + float(se2.get("dz_m", 0.0))
                    tr_err = np.sqrt((c_tr[:, 0] - exp_tx) ** 2 + (c_tr[:, 1] - b_tr[:, 1]) ** 2 + (c_tr[:, 2] - exp_tz) ** 2)
                    R = np.array([[co, 0.0, si], [0.0, 1.0, 0.0], [-si, 0.0, co]], dtype=np.float64)
                    exp_kp = np.einsum("ij,tkj->tki", R, b_kp.astype(np.float64))
                    kp_err = np.max(np.linalg.norm(c_kp.astype(np.float64) - exp_kp, axis=2), axis=1)
                    bad_rows = (tr_err > 1e-4) | (kp_err > 1e-4)
                    d_cnt = int(np.sum(bad_rows))
                    p_mm = float(max(np.max(tr_err), np.max(kp_err)) * 1000.0) if d_cnt else 0.0
                    a_deg = 0.0
                    exact = bool(eq_local and d_cnt == 0)
                    if reported_se2 is None:
                        reported_se2 = se2
            else:
                bs = np.ascontiguousarray(base_arr[s:e])
                cs = np.ascontiguousarray(cand_arr[s:e])
                exact = (bs.tobytes() == cs.tobytes())
                d_cnt = int(np.sum(np.any(bs != cs, axis=tuple(range(1, bs.ndim))))) if not exact else 0
                p_mm = float(np.max(np.abs(cs - bs)) * 1000.0) if d_cnt else 0.0
                a_deg = 0.0
                se2 = None

        if not exact:
            all_exact = False
        drifted_frames += d_cnt
        max_pos_drift_mm = max(max_pos_drift_mm, p_mm)
        max_ang_drift_deg = max(max_ang_drift_deg, a_deg)
        rec_lk: dict[str, Any] = {
            "start": s,
            "end": e,
            "space": space,
            "exact": exact,
            "drifted_frames": d_cnt,
            "max_pos_drift_mm": round(p_mm, 4),
            "max_ang_drift_deg": round(a_deg, 4),
        }
        if se2 is not None:
            rec_lk["se2_shift"] = se2
        results.append(rec_lk)

    return {
        "exact": all_exact,
        "drifted_frames": drifted_frames,
        "max_pos_drift_mm": round(max_pos_drift_mm, 4),
        "max_ang_drift_deg": round(max_ang_drift_deg, 4),
        "se2_shift": reported_se2,
        "locks": results,
    }
