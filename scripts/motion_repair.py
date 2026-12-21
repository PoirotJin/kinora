"""Zero-LLM Deterministic Staged Motion Repair Pipeline (M2.2).

Operators (strictly geometric/kinematic, zero LLM calls):
1. `op_temporal_and_limits`: quaternion hemisphere continuity + unit norm, joint-limit clamp
   `[lo+1e-3, hi-1e-3]`, 23-DoF wrist neutral `0.0`, cubic Hermite + SLERP spike interpolation
   for isolated `<= 5`-frame spikes.
2. `op_ground_surface`: stance-sole median offset (`|offset| <= 0.05 m`) + smooth 1D banded
   root-Z lift (`<= 0.08 m`, tapered over `0.25 s`) ensuring penetrating geoms clear ground
   without lifting stance soles `> 0.02 m`.
3. `op_mild_surface_collision`: for `< 0.03 m` arm collisions, per-frame damped least-squares
   (DLS) arm-subchain IK (`shoulder_pitch/roll/yaw`, `elbow`) over colliding intervals
   (`+6`-frame cosine taper) targeting `clearance >= 0.008 m` with `0.05 rad/iter` trust region,
   `<= 10` iters, joint-limit projection, and `libccd` line search (cleanly returns `INFEASIBLE`
   for `>= 0.03 m` penetrations or stance leg-leg collisions).
4. `op_foot_slide`: using v2 hysteresis stance episodes, median sole anchor + damped pelvis-XY
   pinning with minimum-jerk swing blend within Fidelity Contract bounds.

Independent serialize-reload acceptance gate:
Writes candidate NPZ bytes in memory, reloads strictly from bytes, runs `motion_verdict` v2 +
`fidelity_contract` vs immutable `anchor_qpos` + `no_regression` vs `base_verdict`.
Returns `ACCEPTED` ONLY when all three pass.
"""
from __future__ import annotations

from contextlib import closing
import hashlib
import io
import json
import math
import sqlite3
from typing import Any

import mujoco
import numpy as np

REPAIR_VERSION = "motion-repair-v2.1"
_MAX_SPIKE_RUN = 5
_COLLISION_TARGET_M = 0.008
_COLLISION_MIN_EXPORT_M = 0.005
_COLLISION_INFEASIBLE_PEN_M = 0.03
_COLLISION_TRUST_RAD = 0.05
_COLLISION_MAX_ITERS = 10
_COLLISION_TAPER = 6
_GROUND_MEDIAN_OFFSET_CAP_M = 0.05
_GROUND_LIFT_CAP_M = 0.08
_GROUND_LOCAL_DROP_CAP_M = 0.055
_GROUND_LOCAL_TARGET_M = 0.003
_GROUND_LOCAL_MARGIN_S = 0.15
_GROUND_LOCAL_MAX_RATE_MPS = 0.25
_GROUND_STANCE_LIFT_WARN_M = 0.02
_GROUND_TAPER_S = 0.25
_JOINT_CLAMP_EPS = 1e-3

_CHECK_RANK = {
    "schema_finite": 0,
    "root_quaternion": 1,
    "joint_limits": 2,
    "wrist_neutral": 3,
    "surface_collision": 4,
    "ground_surface": 5,
    "robot_ground_float": 6,
    "foot_slide_proxy": 7,
    "temporal_continuity": 8,
}


def _cosine_weight(dist: int, width: int) -> float:
    if width <= 0:
        return 1.0 if dist == 0 else 0.0
    if dist <= 0:
        return 1.0
    if dist >= width:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * dist / width))


def _slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    a = np.asarray(q0, dtype=np.float64)
    b = np.asarray(q1, dtype=np.float64)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    a = a / na if na > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])
    b = b / nb if nb > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        out = a + t * (b - a)
        return out / max(np.linalg.norm(out), 1e-12)
    theta_0 = math.acos(min(1.0, max(-1.0, dot)))
    sin_0 = math.sin(theta_0)
    theta = theta_0 * t
    s0 = math.sin(theta_0 - theta) / sin_0
    s1 = math.sin(theta) / sin_0
    out = s0 * a + s1 * b
    return out / max(np.linalg.norm(out), 1e-12)


def _quat_angle_rad(q0: np.ndarray, q1: np.ndarray) -> float:
    a = q0 / max(np.linalg.norm(q0), 1e-12)
    b = q1 / max(np.linalg.norm(q1), 1e-12)
    d = abs(float(np.dot(a, b)))
    return 2.0 * math.acos(min(1.0, max(-1.0, d)))


def _cubic_hermite(p0: np.ndarray, p1: np.ndarray, m0: np.ndarray, m1: np.ndarray, t: float) -> np.ndarray:
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1


def _find_short_runs(mask: np.ndarray, max_len: int) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if (j - i) <= max_len:
                runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def _min_jerk(t: float) -> float:
    u = max(0.0, min(1.0, float(t)))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


_ROBOT_SHA256_CACHE: dict[str, str] = {}


def _robot_model_sha256(robot: str) -> str:
    rid = str(robot or "").strip()
    if not rid:
        return ""
    cached = _ROBOT_SHA256_CACHE.get(rid)
    if cached is not None:
        return cached
    sha = ""
    try:
        from retarget_robots import model_path
        mp = model_path(rid)
        if mp.is_file():
            sha = hashlib.sha256(mp.read_bytes()).hexdigest()
    except Exception:
        sha = ""
    _ROBOT_SHA256_CACHE[rid] = sha
    return sha


def _serialize_robot_npz(qpos: np.ndarray, fps: float, joint_names: list[str], metadata: dict[str, Any]) -> bytes:
    meta = dict(metadata or {})
    if meta.get("robot") and not meta.get("robot_sha256"):
        sha = _robot_model_sha256(str(meta["robot"]))
        if sha:
            meta["robot_sha256"] = sha
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        qpos=np.asarray(qpos, dtype=np.float32),
        fps=np.array(float(fps), dtype=np.float32),
        joint_names=np.array(list(joint_names)),
        metadata=np.array(json.dumps(meta, ensure_ascii=False)),
    )
    return buf.getvalue()


def _reload_robot_npz(raw: bytes) -> tuple[np.ndarray, float, list[str], dict[str, Any]]:
    from motion_digest import _load_robot_npz_bytes
    return _load_robot_npz_bytes(raw)


# ---------------- Operator 1: Temporal & Limits ----------------

def _normalize_write_mask(n: int, write_mask: np.ndarray | None) -> np.ndarray | None:
    if write_mask is None:
        return None
    wm = np.asarray(write_mask, dtype=bool)
    if wm.shape != (n,):
        raise ValueError(f"write_mask must have shape ({n},), got {wm.shape}")
    return wm


def _extract_true_windows(mask: np.ndarray) -> list[tuple[int, int]]:
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    wins: list[tuple[int, int]] = []
    s = int(idx[0])
    p = s
    for v in idx[1:]:
        vi = int(v)
        if vi == p + 1:
            p = vi
        else:
            wins.append((s, p + 1))
            s = p = vi
    wins.append((s, p + 1))
    return wins


def _count_locked_write_attempts(pre_q: np.ndarray, cand_q: np.ndarray, wm: np.ndarray | None, tol: float = 1e-6) -> int:
    if wm is None:
        return 0
    locked = ~wm
    if not np.any(locked):
        return 0
    return int(np.sum(np.max(np.abs(cand_q[locked] - pre_q[locked]), axis=1) > tol))


def op_temporal_and_limits(
    qpos: np.ndarray,
    fps: float,
    model: mujoco.MjModel,
    robot: str,
    *,
    write_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any], list[tuple[int, int]]]:
    """Normalize quaternions (hemisphere + unit norm), clamp joint limits, lock 23-DoF wrists, heal <=5f spikes."""
    from motion_verdict import _is_23dof_robot

    q_in = np.asarray(qpos, dtype=np.float64)
    q = q_in.copy()
    n = len(q)
    wm = _normalize_write_mask(n, write_mask)
    edited: list[tuple[int, int]] = []
    stats = {"quats_fixed": 0, "joints_clamped": 0, "wrists_zeroed": 0, "spikes_healed": 0}

    # 1. Quaternion unit norm + hemisphere continuity (writable frames only)
    for i in range(n):
        if wm is not None and not wm[i]:
            continue
        norm = float(np.linalg.norm(q[i, 3:7]))
        if not math.isfinite(norm) or norm < 1e-6:
            q[i, 3:7] = [1.0, 0.0, 0.0, 0.0]
            stats["quats_fixed"] += 1
        elif abs(norm - 1.0) > 1e-6:
            q[i, 3:7] /= norm
            stats["quats_fixed"] += 1
        if i > 0 and float(np.dot(q[i - 1, 3:7], q[i, 3:7])) < 0.0:
            q[i, 3:7] = -q[i, 3:7]
            stats["quats_fixed"] += 1

    # 2. Joint limits clamp [lo+1e-3, hi-1e-3] & 23-DoF wrist neutral 0.0 (writable frames only)
    is_23dof = _is_23dof_robot(robot)
    for j in range(1, model.njnt):
        if model.jnt_type[j] not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            continue
        adr = int(model.jnt_qposadr[j])
        lo, hi = float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1])
        jname = model.joint(j).name
        if is_23dof and "wrist" in jname.casefold():
            target0 = float(np.clip(0.0, lo, hi)) if model.jnt_limited[j] else 0.0
            bad_m = np.abs(q[:, adr] - target0) > 1e-6
            if wm is not None:
                bad_m &= wm
            bad = np.flatnonzero(bad_m)
            if len(bad):
                q[bad, adr] = target0
                stats["wrists_zeroed"] += int(len(bad))
                edited.extend((int(f), int(f) + 1) for f in bad)
            continue
        if model.jnt_limited[j]:
            if (hi - lo) > 2.0 * _JOINT_CLAMP_EPS:
                c_lo, c_hi = lo + _JOINT_CLAMP_EPS, hi - _JOINT_CLAMP_EPS
            else:
                mid = 0.5 * (lo + hi)
                c_lo = c_hi = mid
            bad_m = (q[:, adr] < lo) | (q[:, adr] > hi)
            if wm is not None:
                bad_m &= wm
            bad = np.flatnonzero(bad_m)
            if len(bad):
                q[bad, adr] = np.clip(q[bad, adr], c_lo, c_hi)
                stats["joints_clamped"] += int(len(bad))
                edited.extend((int(f), int(f) + 1) for f in bad)

    # 3. Isolated <= 5-frame spike interpolation (cubic Hermite for pos/joints, SLERP for quat)
    if n >= 5:
        fps_f = max(float(fps), 1.0)
        # Detect isolated spikes relative to neighbor midpoint (read full clip, write only wm)
        spike_mask = np.zeros(n, dtype=bool)
        for i in range(1, n - 1):
            if wm is not None and not wm[i]:
                continue
            mid_p = 0.5 * (q[i - 1, :3] + q[i + 1, :3])
            p_err = float(np.linalg.norm(q[i, :3] - mid_p))
            r_err = _quat_angle_rad(q[i, 3:7], _slerp(q[i - 1, 3:7], q[i + 1, 3:7], 0.5))
            j_err = float(np.max(np.abs(q[i, 7:] - 0.5 * (q[i - 1, 7:] + q[i + 1, 7:])))) if model.nq > 7 else 0.0
            # Thresholds tuned to catch teleports / glitches without touching normal motion
            if p_err > 0.12 or r_err > 0.35 or j_err > 0.45:
                spike_mask[i] = True
        for s, e in _find_short_runs(spike_mask, _MAX_SPIKE_RUN):
            i0 = max(0, s - 1)
            i1 = min(n - 1, e)
            if i0 == s or i1 == e - 1 or i1 <= i0 + 1:
                continue
            span = float(i1 - i0)
            p_m0 = (q[i0, :3] - q[max(0, i0 - 1), :3]) * span if i0 > 0 else np.zeros(3)
            p_m1 = (q[min(n - 1, i1 + 1), :3] - q[i1, :3]) * span if i1 < n - 1 else np.zeros(3)
            if model.nq > 7:
                j_m0 = (q[i0, 7:] - q[max(0, i0 - 1), 7:]) * span if i0 > 0 else np.zeros(model.nq - 7)
                j_m1 = (q[min(n - 1, i1 + 1), 7:] - q[i1, 7:]) * span if i1 < n - 1 else np.zeros(model.nq - 7)
            for k in range(s, e):
                if wm is not None and not wm[k]:
                    continue
                t = (k - i0) / span
                q[k, :3] = _cubic_hermite(q[i0, :3], q[i1, :3], p_m0, p_m1, t)
                q[k, 3:7] = _slerp(q[i0, 3:7], q[i1, 3:7], t)
                if model.nq > 7:
                    q[k, 7:] = _cubic_hermite(q[i0, 7:], q[i1, 7:], j_m0, j_m1, t)
            stats["spikes_healed"] += (e - s)
            edited.append((s, e))

        # Re-clamp joints post-Hermite so overshoot cannot violate limits (writable frames only)
        for j in range(1, model.njnt):
            if model.jnt_limited[j] and model.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                adr = int(model.jnt_qposadr[j])
                lo, hi = float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1])
                if (hi - lo) > 2.0 * _JOINT_CLAMP_EPS:
                    if wm is not None:
                        q[wm, adr] = np.clip(q[wm, adr], lo + _JOINT_CLAMP_EPS, hi - _JOINT_CLAMP_EPS)
                    else:
                        q[:, adr] = np.clip(q[:, adr], lo + _JOINT_CLAMP_EPS, hi - _JOINT_CLAMP_EPS)
        _ = fps_f

    if wm is not None:
        stats["locked_write_attempts"] = _count_locked_write_attempts(q_in, q, wm)
        q[~wm] = q_in[~wm]
    return q, stats, edited


# ---------------- Operator 2: Ground Surface + Local Downward Grounding ----------------

def _solve_banded_ridge_1d(
    weights: np.ndarray,
    rhs: np.ndarray,
    lam1: float = 0.0,
    lam2: float = 25.0,
) -> np.ndarray:
    """Solve `min sum_t w_t (x_t - b_t)^2 + lam1 ||D x||^2 + lam2 ||D^2 x||^2` exactly.

    Builds exact symmetric banded matrix `(diag(w) + lam1 D^T D + lam2 D2^T D2)` for
    `scipy.linalg.solve_banded((2, 2), ab, rhs)` (with `ab[2 + i - j, j] = A[i, j]`).
    """
    n = len(rhs)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n < 3:
        return rhs / np.maximum(weights, 1e-9)

    ab = np.zeros((5, n), dtype=np.float64)
    # Main diagonal: index 2
    ab[2, :] = weights

    def _add(i: int, j: int, val: float) -> None:
        ab[2 + i - j, j] += val

    if lam1 > 0.0:
        for i in range(n - 1):
            _add(i, i, lam1)
            _add(i + 1, i + 1, lam1)
            _add(i, i + 1, -lam1)
            _add(i + 1, i, -lam1)
    if lam2 > 0.0:
        for i in range(n - 2):
            coeffs = ((i, 1.0), (i + 1, -2.0), (i + 2, 1.0))
            for r, cr in coeffs:
                for c, cc in coeffs:
                    _add(r, c, lam2 * cr * cc)
    try:
        from scipy.linalg import solve_banded
        return solve_banded((2, 2), ab, rhs, overwrite_ab=True, overwrite_b=False)
    except Exception:
        # Pure-numpy exact dense fallback (n is typically <= 600)
        A = np.zeros((n, n), dtype=np.float64)
        for k in range(5):
            off = 2 - k
            for j in range(n):
                i = j + off
                if 0 <= i < n:
                    A[i, j] = ab[k, j]
        return np.linalg.solve(A, rhs)


def _solve_banded_ridge_1d_pinned(
    target: np.ndarray,
    base: np.ndarray,
    write_mask: np.ndarray | None,
    lam_v: float = 0.0,
    lam_a: float = 25.0,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Exact pinned boundary elimination for 1D ridge smoothing over writable frames.

    Minimizes over `delta[t]` for `t in W = {write_mask == True}` with `delta[t] = 0` strictly
    eliminated on locked frames `L = {write_mask == False}` while keeping cross-boundary derivative
    terms `D(base + delta)` and `D^2(base + delta)` intact:
        sum_{t in W} w_t (delta_t - (target_t - base_t))^2
        + lam_v ||D (base + delta)||^2
        + lam_a ||D^2 (base + delta)||^2

    Returns full array `out = base + delta` with `out[~write_mask] == base[~write_mask]` bit-identically.
    """
    b = np.asarray(base, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    n = len(b)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if write_mask is None:
        wm = np.ones(n, dtype=bool)
    else:
        wm = np.asarray(write_mask, dtype=bool)
        if wm.shape != (n,):
            raise ValueError(f"write_mask shape mismatch: {wm.shape} vs ({n},)")
    free_idx = np.flatnonzero(wm)
    nf = len(free_idx)
    if nf == 0:
        return b.copy()

    w_full = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    out = b.copy()

    # Fast exact banded solve per contiguous writable segment when segments are separated
    # by >=2 locked frames (no derivative stencil couples them across locked walls).
    # For general masks, assemble each connected component of free frames directly.
    diff_idx = np.diff(free_idx)
    splits = np.flatnonzero(diff_idx > 2) + 1
    components = np.split(free_idx, splits)

    for comp in components:
        m = len(comp)
        loc_map = {int(t): i for i, t in enumerate(comp)}
        rhs = np.zeros(m, dtype=np.float64)
        # Diagonal weight + data term
        # Half-bandwidth <= 4 (in general index, at most 2 if contiguous; we use dense SPD for tiny gap or banded)
        is_contig = (m == 1) or (int(comp[-1]) - int(comp[0]) == m - 1)
        if is_contig:
            ab = np.zeros((5, m), dtype=np.float64)
            for i, t in enumerate(comp):
                ti = int(t)
                ab[2, i] = w_full[ti]
                rhs[i] = w_full[ti] * (tgt[ti] - b[ti])

            def _add_term(coeffs: tuple[tuple[int, float], ...], lam: float) -> None:
                if lam <= 0.0:
                    return
                # Compute known constant from base + locked frames: sum_k c_k * b[k]
                c_known = 0.0
                free_terms: list[tuple[int, float]] = []
                for idx_t, c in coeffs:
                    c_known += c * b[idx_t]
                    li = loc_map.get(idx_t)
                    if li is not None:
                        free_terms.append((li, c))
                if not free_terms:
                    return
                for r, cr in free_terms:
                    rhs[r] -= lam * cr * c_known
                    for col, cc in free_terms:
                        ab[2 + r - col, col] += lam * cr * cc

            lo_i = max(0, int(comp[0]) - 2)
            hi_i = min(n, int(comp[-1]) + 3)
            if lam_v > 0.0:
                for i in range(lo_i, min(n - 1, hi_i)):
                    _add_term(((i, -1.0), (i + 1, 1.0)), lam_v)
            if lam_a > 0.0:
                for i in range(lo_i, min(n - 2, hi_i)):
                    _add_term(((i, 1.0), (i + 1, -2.0), (i + 2, 1.0)), lam_a)

            try:
                from scipy.linalg import solve_banded
                delta_c = solve_banded((2, 2), ab, rhs, overwrite_ab=True, overwrite_b=False)
            except Exception:
                A = np.zeros((m, m), dtype=np.float64)
                for k in range(5):
                    off = 2 - k
                    for j in range(m):
                        r = j + off
                        if 0 <= r < m:
                            A[r, j] = ab[k, j]
                delta_c = np.linalg.solve(A, rhs)
            out[comp] = b[comp] + delta_c
        else:
            A = np.zeros((m, m), dtype=np.float64)
            for i, t in enumerate(comp):
                ti = int(t)
                A[i, i] = w_full[ti]
                rhs[i] = w_full[ti] * (tgt[ti] - b[ti])

            def _add_dense(coeffs: tuple[tuple[int, float], ...], lam: float) -> None:
                if lam <= 0.0:
                    return
                c_known = 0.0
                free_terms: list[tuple[int, float]] = []
                for idx_t, c in coeffs:
                    c_known += c * b[idx_t]
                    li = loc_map.get(idx_t)
                    if li is not None:
                        free_terms.append((li, c))
                if not free_terms:
                    return
                for r, cr in free_terms:
                    rhs[r] -= lam * cr * c_known
                    for col, cc in free_terms:
                        A[r, col] += lam * cr * cc

            lo_i = max(0, int(comp[0]) - 2)
            hi_i = min(n, int(comp[-1]) + 3)
            if lam_v > 0.0:
                for i in range(lo_i, min(n - 1, hi_i)):
                    _add_dense(((i, -1.0), (i + 1, 1.0)), lam_v)
            if lam_a > 0.0:
                for i in range(lo_i, min(n - 2, hi_i)):
                    _add_dense(((i, 1.0), (i + 1, -2.0), (i + 2, 1.0)), lam_a)
            out[comp] = b[comp] + np.linalg.solve(A, rhs)

    # Guarantee exact bit-identity on locked frames
    out[~wm] = b[~wm]
    return out


def _smooth_banded_lift(req: np.ndarray, lam: float = 25.0, cap: float = _GROUND_LIFT_CAP_M, write_mask: np.ndarray | None = None) -> np.ndarray:
    """Solve smooth 1D banded ridge problem `min ||dz - req||^2 + lam ||D2 dz||^2` then clamp."""
    n = len(req)
    if n < 3:
        out = np.clip(req, 0.0, cap)
        if write_mask is not None:
            out[~np.asarray(write_mask, dtype=bool)] = 0.0
        return out
    if write_mask is not None:
        wm = np.asarray(write_mask, dtype=bool)
        if not np.any(wm):
            return np.zeros(n, dtype=np.float64)
        base_z = np.zeros(n, dtype=np.float64)
        req_m = np.where(wm, req, 0.0)
        sol = _solve_banded_ridge_1d_pinned(req_m, base_z, wm, lam_v=0.0, lam_a=lam)
        dz = np.where(wm, np.clip(np.maximum(sol, req_m), -_GROUND_MEDIAN_OFFSET_CAP_M, cap), 0.0)
        return dz
    try:
        w = np.ones(n, dtype=np.float64)
        sol = _solve_banded_ridge_1d(w, req, lam1=0.0, lam2=lam)
        dz = np.maximum(sol, req)
        return np.clip(dz, -_GROUND_MEDIAN_OFFSET_CAP_M, cap)
    except Exception:
        out = req.copy()
        for _ in range(4):
            tmp = out.copy()
            tmp[1:-1] = 0.25 * out[:-2] + 0.5 * out[1:-1] + 0.25 * out[2:]
            out = np.maximum(tmp, req)
        return np.clip(out, -_GROUND_MEDIAN_OFFSET_CAP_M, cap)


def _clamp_rate_1d(d: np.ndarray, max_step: float) -> np.ndarray:
    """Forward-backward slew-rate limiter preserving `d[0] = d[-1] = 0` and `-cap <= d <= 0`."""
    out = d.copy()
    n = len(out)
    if n < 2:
        return out
    out[0] = 0.0
    out[-1] = 0.0
    for i in range(1, n):
        out[i] = max(out[i - 1] - max_step, min(out[i - 1] + max_step, out[i]))
    for i in range(n - 2, -1, -1):
        out[i] = max(out[i + 1] - max_step, min(out[i + 1] + max_step, out[i]))
    out[0] = 0.0
    out[-1] = 0.0
    return out


def op_local_grounding(
    qpos: np.ndarray,
    fps: float,
    model: mujoco.MjModel,
    robot: str,
    *,
    min_geom_z: np.ndarray,
    l_sole_z: np.ndarray,
    r_sole_z: np.ndarray,
    com_z: np.ndarray,
    nonfoot_h: np.ndarray,
    left_s: list[int],
    right_s: list[int],
    anchor_z: np.ndarray | None = None,
    source_stance_mask: np.ndarray | None = None,
    write_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], list[tuple[int, int]]]:
    """Smooth downward banded ridge QP grounding for localized non-ballistic hover windows `(0.015, 0.055] m`."""
    from motion_verdict import _eval_ground_float_v21, detect_stance_hysteresis

    q = np.asarray(qpos, dtype=np.float64).copy()
    n = len(q)
    wm = _normalize_write_mask(n, write_mask)
    fps_f = max(float(fps), 1.0)
    if n < 3 or (not left_s and not right_s):
        return q, np.zeros(n, dtype=np.float64), {"status": "NOOP", "windows": 0}, []

    l_st = detect_stance_hysteresis(l_sole_z, fps_f) if left_s else np.zeros(n, dtype=bool)
    r_st = detect_stance_hysteresis(r_sole_z, fps_f) if right_s else np.zeros(n, dtype=bool)
    gf = _eval_ground_float_v21(
        l_sole_h=l_sole_z,
        r_sole_h=r_sole_z,
        left_soles=left_s,
        right_soles=right_s,
        l_stance=l_st,
        r_stance=r_st,
        com_z=com_z,
        nonfoot_h=nonfoot_h,
        fps_f=fps_f,
        source_stance_mask=source_stance_mask,
    )
    if gf["passed"]:
        return q, np.zeros(n, dtype=np.float64), {"status": "NOOP", "windows": 0}, []

    min_sole_h = gf["min_sole_h"]
    # Target frames flagged by residual / bad float gate where sole height > 0.015m (exclude verified_flight!)
    target_mask = np.zeros(n, dtype=bool)
    if gf["bad_frames"]:
        target_mask[gf["bad_frames"]] = True
    target_mask &= ~gf["verified_flight"] & np.isfinite(min_sole_h) & (min_sole_h > 0.015)

    # Parse source stance mask for safety veto on real jumps
    src_sup: np.ndarray | None = None
    if source_stance_mask is not None:
        sm = np.asarray(source_stance_mask, dtype=bool)
        if sm.ndim == 2 and sm.shape == (n, 2):
            src_sup = sm[:, 0] | sm[:, 1]
        elif sm.ndim == 1 and len(sm) == n:
            src_sup = sm

    # Merge tiny gaps (<= 3 frames) inside hover windows
    raw_spans: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if target_mask[i]:
            j = i
            while j < n and target_mask[j]:
                j += 1
            if raw_spans and i - raw_spans[-1][1] <= 3:
                raw_spans[-1] = (raw_spans[-1][0], j)
            else:
                raw_spans.append((i, j))
            i = j
        else:
            i += 1

    if not raw_spans:
        return q, np.zeros(n, dtype=np.float64), {"status": "NOOP", "windows": 0}, []

    margin_f = max(2, int(round(_GROUND_LOCAL_MARGIN_S * fps_f)))
    total_d = np.zeros(n, dtype=np.float64)
    edited: list[tuple[int, int]] = []
    applied_windows = 0
    deep_hover_spans: list[list[int]] = []
    source_vetoed = 0
    max_step = _GROUND_LOCAL_MAX_RATE_MPS / fps_f
    anc_z = np.asarray(anchor_z, dtype=np.float64) if anchor_z is not None else q[:, 2].copy()

    for s, e in raw_spans:
        peak_h = float(np.nanmax(min_sole_h[s:e]))
        if peak_h > _GROUND_LOCAL_DROP_CAP_M:
            deep_hover_spans.append([int(s), int(e)])
            continue
        if src_sup is not None and float(np.mean(src_sup[s:e])) < 0.80:
            source_vetoed += 1
            continue

        ws = max(0, s - margin_f)
        we = min(n, e + margin_f)
        wlen = we - ws
        if wlen < 3:
            continue

        # Build weights: high inside hover window, small/zero taper inside margins, hard pin at edges
        w = np.full(wlen, 0.2, dtype=np.float64)
        rhs = np.zeros(wlen, dtype=np.float64)
        desired = np.clip(_GROUND_LOCAL_TARGET_M - min_sole_h[ws:we], -_GROUND_LOCAL_DROP_CAP_M, 0.0)
        for k in range(wlen):
            gi = ws + k
            if s <= gi < e and np.isfinite(min_sole_h[gi]) and min_sole_h[gi] > 0.015:
                w[k] = 10.0
                rhs[k] = w[k] * desired[k]
            else:
                # Cosine fade desired downward shift toward 0 in margin
                dist = (s - gi) if gi < s else (gi - (e - 1))
                cw = _cosine_weight(dist, margin_f)
                w[k] = 2.0
                rhs[k] = w[k] * (desired[k] * cw)
        # Pin endpoints to 0 unless flush with clip boundary AND entire clip hover? No, pin strictly to 0 if interior
        if ws > 0:
            w[0] = 1e6
            rhs[0] = 0.0
        if we < n:
            w[-1] = 1e6
            rhs[-1] = 0.0

        d_win = _solve_banded_ridge_1d(w, rhs, lam1=10.0, lam2=40.0)
        # Clamp strictly to [-0.055, 0.0], keep all geoms >= -0.005, cumulative |cand_z - anchor_z| <= 0.080
        geom_floor = -0.005 - min_geom_z[ws:we]
        anc_lo = (anc_z[ws:we] - 0.080) - q[ws:we, 2]
        anc_hi = (anc_z[ws:we] + 0.080) - q[ws:we, 2]
        lo_bound = np.maximum(-_GROUND_LOCAL_DROP_CAP_M, np.maximum(geom_floor, anc_lo))
        hi_bound = np.minimum(0.0, anc_hi)
        # Ensure lo_bound <= hi_bound (if geom_floor > 0, no downward drop allowed)
        hi_eff = np.maximum(lo_bound, hi_bound)
        d_win = np.clip(d_win, np.minimum(lo_bound, 0.0), np.minimum(hi_eff, 0.0))
        d_win = _clamp_rate_1d(d_win, max_step)
        # Re-enforce boundary zeros cleanly when interior
        if ws == 0:
            d_win[0] = float(np.clip(desired[0], max(-_GROUND_LOCAL_DROP_CAP_M, geom_floor[0], anc_lo[0]), 0.0))
        if we == n:
            d_win[-1] = float(np.clip(desired[-1], max(-_GROUND_LOCAL_DROP_CAP_M, geom_floor[-1], anc_lo[-1]), 0.0))
        # Final hard safety clamp
        d_win = np.clip(d_win, np.minimum(lo_bound, 0.0), 0.0)

        # Combine with any previously applied window shift (keep most negative safe shift, strictly inside write_mask)
        if wm is not None:
            wm_win = wm[ws:we]
            if not np.any(wm_win):
                continue
            d_win = np.where(wm_win, d_win, 0.0)
        total_d[ws:we] = np.minimum(total_d[ws:we], d_win)
        edited.append((int(ws), int(we)))
        applied_windows += 1

    # Re-apply cumulative anchor bound and apply to q
    if wm is not None:
        total_d[~wm] = 0.0
    if np.max(np.abs(total_d)) > 1e-6:
        total_d = np.clip(total_d, -_GROUND_LOCAL_DROP_CAP_M, 0.0)
        q[:, 2] += total_d

    if deep_hover_spans and applied_windows == 0:
        status = "INFEASIBLE"
        reason = f"deep_hover:{len(deep_hover_spans)}"
    elif applied_windows > 0:
        status = "OK" if not deep_hover_spans else "PARTIAL"
        reason = ""
    else:
        status = "NOOP"
        reason = "source_vetoed" if source_vetoed else "no_eligible_windows"

    stats = {
        "status": status,
        "reason": reason,
        "windows": applied_windows,
        "deep_hover_spans": deep_hover_spans,
        "source_vetoed": source_vetoed,
        "max_drop_m": round(float(-np.min(total_d)), 6),
    }
    return q, total_d, stats, edited


def op_ground_surface(
    qpos: np.ndarray,
    fps: float,
    model: mujoco.MjModel,
    robot: str,
    *,
    anchor_z: np.ndarray | None = None,
    source_stance_mask: np.ndarray | None = None,
    write_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any], list[tuple[int, int]]]:
    """Apply bounded stance-sole median offset, localized downward QP grounding, and smooth upward lift."""
    from motion_verdict import _nonfoot_support_geoms, detect_stance_hysteresis, sole_geom_indices
    from retarget_quality import bottom as geom_bottom

    q_in = np.asarray(qpos, dtype=np.float64)
    n = len(q_in)
    wm = _normalize_write_mask(n, write_mask)

    q = np.asarray(qpos, dtype=np.float64).copy()
    n = len(q)
    data = mujoco.MjData(model)
    geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] and (model.geom_contype[g] or model.geom_conaffinity[g])]
    left_s, right_s = sole_geom_indices(model, robot)
    soles = left_s + right_s
    nonfoot_g = _nonfoot_support_geoms(model)
    root_sub_id = 1 if model.nbody > 1 else 0

    min_geom_z = np.zeros(n, dtype=np.float64)
    min_sole_z = np.full(n, np.nan, dtype=np.float64)
    l_sole_z = np.full(n, np.nan, dtype=np.float64)
    r_sole_z = np.full(n, np.nan, dtype=np.float64)
    nonfoot_h = np.full(n, np.nan, dtype=np.float64)
    com_z = np.full(n, np.nan, dtype=np.float64)

    for i in range(n):
        data.qpos[:] = q[i]
        mujoco.mj_forward(model, data)
        com_z[i] = float(data.subtree_com[root_sub_id][2])
        lows = {g: geom_bottom(model, data, g) for g in geoms}
        fv = [v for v in lows.values() if v is not None]
        min_geom_z[i] = min(fv) if fv else 0.0
        if nonfoot_g:
            nfv = [lows[g] for g in nonfoot_g if lows.get(g) is not None]
            if nfv:
                nonfoot_h[i] = min(nfv)
        if left_s:
            lv = [lows[g] for g in left_s if lows.get(g) is not None]
            if lv:
                l_sole_z[i] = min(lv)
        if right_s:
            rv = [lows[g] for g in right_s if lows.get(g) is not None]
            if rv:
                r_sole_z[i] = min(rv)
        if soles:
            sv = [lows[g] for g in soles if lows.get(g) is not None]
            if sv:
                min_sole_z[i] = min(sv)

    # 1. Global stance-sole median offset (skipped when write_mask locks part of the clip!)
    median_offset = 0.0
    if (wm is None or bool(np.all(wm))) and soles and np.isfinite(min_sole_z).any():
        l_st = detect_stance_hysteresis(l_sole_z, fps) if left_s else np.zeros(n, dtype=bool)
        r_st = detect_stance_hysteresis(r_sole_z, fps) if right_s else np.zeros(n, dtype=bool)
        st = l_st | r_st
        ref_vals = min_sole_z[st] if st.any() else np.sort(min_sole_z[np.isfinite(min_sole_z)])[:max(1, n // 5)]
        med_sole = float(np.median(ref_vals))
        # Apply global shift only if sinking (< -0.002) or floating (> +0.012)
        if med_sole < -0.002 or med_sole > 0.012:
            target_h = 0.002
            raw_off = target_h - med_sole
            if abs(raw_off) <= _GROUND_MEDIAN_OFFSET_CAP_M:
                median_offset = raw_off
                q[:, 2] += median_offset
                min_geom_z += median_offset
                min_sole_z += median_offset
                l_sole_z += median_offset
                r_sole_z += median_offset
                nonfoot_h += median_offset
                com_z += median_offset

    # 2. Localized downward banded ridge QP grounding (M3.0.2)
    q, d_local, local_stats, local_edited = op_local_grounding(
        q, fps, model, robot,
        min_geom_z=min_geom_z,
        l_sole_z=l_sole_z,
        r_sole_z=r_sole_z,
        com_z=com_z,
        nonfoot_h=nonfoot_h,
        left_s=left_s,
        right_s=right_s,
        anchor_z=anchor_z,
        source_stance_mask=source_stance_mask,
        write_mask=wm,
    )
    if np.max(np.abs(d_local)) > 1e-6:
        min_geom_z += d_local
        min_sole_z += d_local
        l_sole_z += d_local
        r_sole_z += d_local
        nonfoot_h += d_local
        com_z += d_local

    # 3. Smooth 1D banded lift for remaining penetrating frames (< -0.005 margin target)
    pen_req = np.maximum(0.0, -min_geom_z - 0.005)
    taper_w = max(2, int(round(_GROUND_TAPER_S * float(fps))))
    if np.max(pen_req) > 0.0:
        req_env = pen_req.copy()
        nz = np.flatnonzero(pen_req > 0.0)
        for idx in nz:
            lo_i = max(0, idx - taper_w)
            hi_i = min(n, idx + taper_w + 1)
            for k in range(lo_i, hi_i):
                w = _cosine_weight(abs(k - idx), taper_w)
                req_env[k] = max(req_env[k], pen_req[idx] * w)
        dz = _smooth_banded_lift(req_env, lam=20.0, cap=_GROUND_LIFT_CAP_M, write_mask=wm)
        if wm is not None:
            dz[~wm] = 0.0
        q[:, 2] += dz
        max_lift = float(np.max(dz))
    else:
        dz = np.zeros(n, dtype=np.float64)
        max_lift = 0.0

    local_changed = float(np.max(np.abs(d_local))) > 1e-6 if len(d_local) else False
    changed = (abs(median_offset) > 1e-6) or local_changed or (max_lift > 1e-6)
    edited: list[tuple[int, int]] = []
    if abs(median_offset) > 1e-6:
        edited.append((0, n))
    else:
        edited.extend(local_edited)
        if max_lift > 1e-6:
            nz_dz = np.flatnonzero(dz > 1e-6)
            if len(nz_dz):
                edited.append((int(nz_dz[0]), int(nz_dz[-1]) + 1))

    stats = {
        "changed": changed,
        "median_offset_m": round(median_offset, 6),
        "max_lift_m": round(max_lift, 6),
        "local_grounding": local_stats,
        "stance_lift_over_2cm": bool(max_lift > _GROUND_STANCE_LIFT_WARN_M),
        "max_pen_before_m": round(float(max(0.0, -(min_geom_z.min() - median_offset - float(np.min(d_local) if len(d_local) else 0.0)))), 6),
    }
    return q, stats, edited


# ---------------- Operator 3: Mild Surface Collision (DLS Arm IK) ----------------

def _arm_joint_indices(model: mujoco.MjModel, side: str) -> list[int]:
    """Return qpos addresses for `side` arm joints (`shoulder_pitch/roll/yaw`, `elbow`)."""
    out: list[int] = []
    for j in range(1, model.njnt):
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        nm = model.joint(j).name.casefold()
        if nm.startswith(side + "_") and any(k in nm for k in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")):
            out.append(j)
    return out


def _is_leg_leg_pair(body_a: str, body_b: str) -> bool:
    a, b = body_a.casefold(), body_b.casefold()
    leg_kw = ("leg", "knee", "ankle", "foot", "hip")
    return any(k in a for k in leg_kw) and any(k in b for k in leg_kw) and (
        ("left" in a and "right" in b) or ("right" in a and "left" in b)
    )


def op_mild_surface_collision(
    qpos: np.ndarray,
    fps: float,
    model: mujoco.MjModel,
    robot: str,
    *,
    write_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any], list[tuple[int, int]], set[str]]:
    """DLS arm-subchain IK for `< 0.03 m` penetrations using libccd; refuses leg-leg or deep collisions."""
    from retarget_clearance import configure_collision_backend, geom_pairs, validate as clr_validate
    from retarget_quality import collision_pairs as default_pairs

    _ = fps
    q_in = np.asarray(qpos, dtype=np.float64)
    q = q_in.copy()
    n = len(q)
    wm = _normalize_write_mask(n, write_mask)
    configure_collision_backend(model)
    try:
        pairs = default_pairs(model, robot)
    except ValueError:
        return q, {"status": "UNSUPPORTED", "reason": "no_collision_pairs"}, [], set()

    clr = clr_validate(model, q, pairs, minimum=_COLLISION_MIN_EXPORT_M)
    if clr["passed"]:
        return q, {"status": "NOOP", "failed_frames_before": 0}, [], set()

    worst_dist = float((clr.get("worst") or {}).get("distance_m", 1.0))
    if worst_dist <= -_COLLISION_INFEASIBLE_PEN_M:
        return q, {
            "status": "INFEASIBLE",
            "reason": f"deep_penetration:{worst_dist:.4f}m",
            "worst_distance_m": round(worst_dist, 6),
        }, [], set()

    # Reject stance leg-leg collisions cleanly
    for pkey, info in (clr.get("pair_worst") or {}).items():
        if float(info["distance_m"]) < _COLLISION_MIN_EXPORT_M:
            ba, bb = info["bodies"]
            if _is_leg_leg_pair(ba, bb):
                return q, {
                    "status": "INFEASIBLE",
                    "reason": f"leg_leg_collision:{pkey}:{info['distance_m']:.4f}m",
                }, [], set()

    g_pairs = geom_pairs(model, pairs)
    left_arm_j = _arm_joint_indices(model, "left")
    right_arm_j = _arm_joint_indices(model, "right")
    if not left_arm_j and not right_arm_j:
        return q, {"status": "INFEASIBLE", "reason": "no_arm_joints"}, [], set()

    data = mujoco.MjData(model)
    failed_frames = clr.get("failed_frame_indices") or []
    deltas = np.zeros((n, model.nq), dtype=np.float64)
    solved_frames = 0
    targeted_limbs: set[str] = set()

    for f in failed_frames:
        q_cur = q[f].copy()
        data.qpos[:] = q_cur
        mujoco.mj_forward(model, data)

        # Find active arm collision pairs at frame f
        active_j_set: set[int] = set()
        for ga, gb, ba, bb in g_pairs:
            d = float(mujoco.mj_geomDistance(model, data, ga, gb, 0.05, None))
            if d < _COLLISION_TARGET_M:
                names_l = (ba + " " + bb).casefold()
                if "left" in names_l and any(k in names_l for k in ("shoulder", "elbow", "wrist", "hand")):
                    active_j_set.update(left_arm_j)
                    targeted_limbs.update(("left_hand", "left_elbow"))
                if "right" in names_l and any(k in names_l for k in ("shoulder", "elbow", "wrist", "hand")):
                    active_j_set.update(right_arm_j)
                    targeted_limbs.update(("right_hand", "right_elbow"))

        active_j = sorted(active_j_set)
        if not active_j:
            continue
        q_adrs = [int(model.jnt_qposadr[j]) for j in active_j]
        dof_adrs = [int(model.jnt_dofadr[j]) for j in active_j]
        lo_arr = np.array([float(model.jnt_range[j, 0]) + _JOINT_CLAMP_EPS if model.jnt_limited[j] else -1e9 for j in active_j])
        hi_arr = np.array([float(model.jnt_range[j, 1]) - _JOINT_CLAMP_EPS if model.jnt_limited[j] else 1e9 for j in active_j])

        # DLS IK loop with trust region & libccd line search
        for _it in range(_COLLISION_MAX_ITERS):
            data.qpos[:] = q_cur
            mujoco.mj_forward(model, data)
            rows_j: list[np.ndarray] = []
            rows_err: list[float] = []
            worst_f = 1.0
            for ga, gb, ba, bb in g_pairs:
                seg = np.zeros(6, dtype=np.float64)
                dist = float(mujoco.mj_geomDistance(model, data, ga, gb, 0.05, seg))
                worst_f = min(worst_f, dist)
                if dist < _COLLISION_TARGET_M:
                    p1, p2 = seg[:3], seg[3:6]
                    diff = p1 - p2
                    nrm = float(np.linalg.norm(diff))
                    if nrm < 1e-8:
                        diff = data.geom_xpos[ga] - data.geom_xpos[gb]
                        nrm = float(np.linalg.norm(diff))
                    if nrm < 1e-8:
                        continue
                    normal = diff / nrm
                    if dist < 0.0:
                        # For penetrating pairs mj_geomDistance points from p1->p2 inside opposite sign
                        normal = -normal
                    b1 = int(model.geom_bodyid[ga])
                    b2 = int(model.geom_bodyid[gb])
                    jacp1 = np.zeros((3, model.nv), dtype=np.float64)
                    jacp2 = np.zeros((3, model.nv), dtype=np.float64)
                    mujoco.mj_jac(model, data, jacp1, None, p1, b1)
                    mujoco.mj_jac(model, data, jacp2, None, p2, b2)
                    j_rel = normal @ (jacp1[:, dof_adrs] - jacp2[:, dof_adrs])
                    rows_j.append(j_rel)
                    rows_err.append(_COLLISION_TARGET_M - dist)
            if not rows_j or worst_f >= _COLLISION_TARGET_M:
                break
            J = np.vstack(rows_j)
            e = np.array(rows_err, dtype=np.float64)
            # Damped least-squares step: dq = J^T (J J^T + damp^2 I)^-1 e
            damp = 0.08
            A = J @ J.T + (damp * damp) * np.eye(len(rows_j))
            dq = J.T @ np.linalg.solve(A, e)
            dq = np.clip(dq, -_COLLISION_TRUST_RAD, _COLLISION_TRUST_RAD)

            # libccd line search ensuring minimum distance strictly improves
            improved = False
            for alpha in (1.0, 0.5, 0.25, 0.125):
                trial = q_cur.copy()
                trial[q_adrs] = np.clip(q_cur[q_adrs] + alpha * dq, lo_arr, hi_arr)
                data.qpos[:] = trial
                mujoco.mj_forward(model, data)
                d_min = min(float(mujoco.mj_geomDistance(model, data, ga, gb, 0.05, None)) for ga, gb, _, _ in g_pairs)
                if d_min > worst_f + 1e-5:
                    q_cur = trial
                    improved = True
                    break
            if not improved:
                break
        deltas[f, 7:] = q_cur[7:] - q[f, 7:]
        if np.max(np.abs(deltas[f, 7:])) > 1e-6:
            solved_frames += 1

    # Cosine taper deltas over +-6 frames around each solved frame
    tapered = deltas.copy()
    nz_frames = np.flatnonzero(np.max(np.abs(deltas[:, 7:]), axis=1) > 1e-6)
    edited: list[tuple[int, int]] = []
    if len(nz_frames):
        for f in nz_frames:
            for k in range(max(0, f - _COLLISION_TAPER), min(n, f + _COLLISION_TAPER + 1)):
                if k == f:
                    continue
                if np.max(np.abs(deltas[k, 7:])) > 1e-6:
                    continue
                w = _cosine_weight(abs(k - f), _COLLISION_TAPER)
                cand_d = deltas[f, 7:] * w
                cur_d = tapered[k, 7:]
                # Keep largest magnitude taper contribution per DOF
                tapered[k, 7:] = np.where(np.abs(cand_d) > np.abs(cur_d), cand_d, cur_d)
        if wm is not None:
            tapered[~wm, :] = 0.0
        q[:, 7:] += tapered[:, 7:]
        # Re-clamp joints (writable frames only)
        for j in range(1, model.njnt):
            if model.jnt_limited[j] and model.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                adr = int(model.jnt_qposadr[j])
                lo, hi = float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1])
                if (hi - lo) > 2.0 * _JOINT_CLAMP_EPS:
                    if wm is not None:
                        q[wm, adr] = np.clip(q[wm, adr], lo + _JOINT_CLAMP_EPS, hi - _JOINT_CLAMP_EPS)
                    else:
                        q[:, adr] = np.clip(q[:, adr], lo + _JOINT_CLAMP_EPS, hi - _JOINT_CLAMP_EPS)
        # Collect edited intervals
        mod_frames = np.flatnonzero(np.max(np.abs(tapered[:, 7:]), axis=1) > 1e-6)
        if len(mod_frames):
            s = prev = int(mod_frames[0])
            for mf in mod_frames[1:]:
                mfi = int(mf)
                if mfi <= prev + 1:
                    prev = mfi
                else:
                    edited.append((s, prev + 1))
                    s = prev = mfi
            edited.append((s, prev + 1))

    clr_after = clr_validate(model, q, pairs, minimum=_COLLISION_MIN_EXPORT_M)
    stats = {
        "status": "OK" if clr_after["passed"] else "PARTIAL",
        "failed_frames_before": len(failed_frames),
        "failed_frames_after": int(clr_after["failed_frames"]),
        "solved_frames": solved_frames,
        "worst_before_m": round(worst_dist, 6),
        "worst_after_m": round(float((clr_after.get("worst") or {}).get("distance_m", 1.0)), 6),
    }
    if wm is not None:
        stats["locked_write_attempts"] = _count_locked_write_attempts(q_in, q, wm)
        q[~wm] = q_in[~wm]
    return q, stats, edited, targeted_limbs


# ---------------- Operator 4: Foot Slide Pinning ----------------

def _compute_root_path_length(qpos: np.ndarray) -> float:
    if len(qpos) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(qpos[:, :2], axis=0), axis=1)))


def _measure_slide_mean_from_xy(
    sole_xy_mat: np.ndarray,
    sole_h_mat: np.ndarray,
    sole_geoms: list[int],
    left_set: set[int],
    l_st: np.ndarray,
    r_st: np.ndarray,
    fps_f: float,
    shift_xy: np.ndarray,
) -> float:
    vals: list[np.ndarray] = []
    for gi, g in enumerate(sole_geoms):
        side_st = l_st if g in left_set else r_st
        gh = sole_h_mat[:, gi]
        gm = side_st & np.isfinite(gh) & (gh < 0.025)
        pm = gm[:-1] & gm[1:]
        if pm.any():
            xy = sole_xy_mat[:, gi, :] + shift_xy
            spd = np.linalg.norm(np.diff(xy, axis=0), axis=1) * fps_f
            vals.append(spd[pm])
    if not vals:
        return 0.0
    return float(np.concatenate(vals).mean())


def op_foot_slide(
    qpos: np.ndarray,
    fps: float,
    model: mujoco.MjModel,
    robot: str,
    *,
    anchor_qpos: np.ndarray | None = None,
    write_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any], list[tuple[int, int]]]:
    """Damped pelvis-XY stance pinning with ridge smoothing and exact path-length line-search guard (v2.1)."""
    from motion_verdict import detect_stance_hysteresis, sole_geom_indices
    from retarget_quality import bottom as geom_bottom

    q_in = np.asarray(qpos, dtype=np.float64)
    q = q_in.copy()
    wm = _normalize_write_mask(len(q), write_mask)
    anc = np.asarray(anchor_qpos, dtype=np.float64) if anchor_qpos is not None else q.copy()
    n = len(q)
    fps_f = max(float(fps), 1.0)
    left_s, right_s = sole_geom_indices(model, robot)
    if not left_s and not right_s:
        return q, {"status": "UNSUPPORTED", "episodes": 0}, []
    sole_geoms = left_s + right_s
    left_set = set(left_s)

    data = mujoco.MjData(model)
    lh = np.full(n, np.nan, dtype=np.float64)
    rh = np.full(n, np.nan, dtype=np.float64)
    l_xy = np.zeros((n, 2), dtype=np.float64)
    r_xy = np.zeros((n, 2), dtype=np.float64)
    sole_h_mat = np.full((n, len(sole_geoms)), np.nan, dtype=np.float64)
    sole_xy_mat = np.zeros((n, len(sole_geoms), 2), dtype=np.float64)

    for i in range(n):
        data.qpos[:] = q[i]
        mujoco.mj_forward(model, data)
        if left_s:
            fvals = [(geom_bottom(model, data, g), g) for g in left_s]
            fvals = [(v, g) for v, g in fvals if v is not None]
            if fvals:
                lh[i] = min(v for v, _ in fvals)
                l_xy[i] = np.mean([data.geom_xpos[g, :2] for _, g in fvals], axis=0)
        if right_s:
            fvals = [(geom_bottom(model, data, g), g) for g in right_s]
            fvals = [(v, g) for v, g in fvals if v is not None]
            if fvals:
                rh[i] = min(v for v, _ in fvals)
                r_xy[i] = np.mean([data.geom_xpos[g, :2] for _, g in fvals], axis=0)
        for gi, g in enumerate(sole_geoms):
            v = geom_bottom(model, data, g)
            sole_h_mat[i, gi] = v if v is not None else float("nan")
            sole_xy_mat[i, gi] = data.geom_xpos[g, :2]

    l_st = detect_stance_hysteresis(lh, fps_f) if left_s else np.zeros(n, dtype=bool)
    r_st = detect_stance_hysteresis(rh, fps_f) if right_s else np.zeros(n, dtype=bool)

    raw_shift_xy = np.zeros((n, 2), dtype=np.float64)
    episodes = 0
    max_shift_cap = 0.03
    blend_w = max(2, int(round(0.12 * fps_f)))

    for st_mask, f_xy in ((l_st, l_xy), (r_st, r_xy)):
        i = 0
        while i < n:
            if st_mask[i]:
                j = i
                while j < n and st_mask[j]:
                    j += 1
                if (j - i) >= 3:
                    anchor = np.median(f_xy[i:j], axis=0)
                    err = anchor - f_xy[i:j]
                    if float(np.max(np.linalg.norm(err, axis=1))) > 0.005:
                        episodes += 1
                        norms = np.linalg.norm(err, axis=1, keepdims=True)
                        scale = np.where(norms > max_shift_cap, max_shift_cap / np.maximum(norms, 1e-12), 1.0)
                        clamped = err * scale
                        for k in range(i, j):
                            raw_shift_xy[k] += 0.5 * clamped[k - i]
                        for d in range(1, blend_w + 1):
                            w = 1.0 - _min_jerk(d / (blend_w + 1))
                            if i - d >= 0:
                                raw_shift_xy[i - d] += 0.5 * clamped[0] * w
                            if j - 1 + d < n:
                                raw_shift_xy[j - 1 + d] += 0.5 * clamped[-1] * w
                i = j
            else:
                i += 1

    if episodes == 0 or float(np.max(np.abs(raw_shift_xy))) <= 1e-6:
        return q, {"status": "NOOP", "episodes": episodes, "alpha": 0.0, "max_shift_m": 0.0}, []

    # Stronger banded ridge smoothing (lam_v ||D u||^2 + lam_a ||D^2 u||^2) eliminates micro-oscillations
    w_smooth = np.ones(n, dtype=np.float64)
    if n >= 2:
        w_smooth[0] = 20.0
        w_smooth[-1] = 20.0
    smooth_xy = np.zeros_like(raw_shift_xy)
    for col in (0, 1):
        if wm is not None:
            tgt_col = np.where(wm, raw_shift_xy[:, col], 0.0)
            smooth_xy[:, col] = _solve_banded_ridge_1d_pinned(
                tgt_col, np.zeros(n, dtype=np.float64), wm, lam_v=8.0, lam_a=30.0, weights=w_smooth
            )
        else:
            smooth_xy[:, col] = _solve_banded_ridge_1d(w_smooth, w_smooth * raw_shift_xy[:, col], lam1=8.0, lam2=30.0)
    # Clamp total XY shift to 0.035m and pin endpoints tightly
    norms = np.linalg.norm(smooth_xy, axis=1, keepdims=True)
    smooth_xy *= np.where(norms > 0.035, 0.035 / np.maximum(norms, 1e-12), 1.0)
    if n >= 2:
        smooth_xy[0] *= 0.25
        smooth_xy[-1] *= 0.25
    if wm is not None:
        smooth_xy[~wm, :] = 0.0

    anc_path = _compute_root_path_length(anc)
    base_slide = _measure_slide_mean_from_xy(
        sole_xy_mat, sole_h_mat, sole_geoms, left_set, l_st, r_st, fps_f, np.zeros((n, 2), dtype=np.float64)
    )

    def _path_ok(cand_xy: np.ndarray) -> tuple[bool, float]:
        q_tmp = q.copy()
        q_tmp[:, :2] = cand_xy
        cand_path = _compute_root_path_length(q_tmp)
        # Also guard cumulative root XY drift vs immutable anchor_qpos (prevents pass1+pass2 RMS creep)
        dxy = np.linalg.norm(cand_xy - anc[:, :2], axis=1)
        if float(np.sqrt(np.mean(dxy * dxy))) > 0.038:
            return False, cand_path
        if float(np.max(dxy)) > 0.075:
            return False, cand_path
        if len(dxy) and float(dxy[-1]) > 0.028:
            return False, cand_path
        if anc_path < 0.50:
            return abs(cand_path - anc_path) <= 0.035, cand_path
        ratio = cand_path / max(anc_path, 1e-9)
        return (0.955 <= ratio <= 1.045), cand_path

    chosen_alpha = 0.0
    chosen_shift = np.zeros((n, 2), dtype=np.float64)
    chosen_slide = base_slide
    chosen_path = _compute_root_path_length(q)

    for alpha in (1.0, 0.75, 0.5, 0.35, 0.25, 0.125):
        trial_shift = alpha * smooth_xy
        ok_p, c_path = _path_ok(q[:, :2] + trial_shift)
        if not ok_p:
            continue
        trial_slide = _measure_slide_mean_from_xy(
            sole_xy_mat, sole_h_mat, sole_geoms, left_set, l_st, r_st, fps_f, trial_shift
        )
        if trial_slide < base_slide - 1e-4:
            chosen_alpha = alpha
            chosen_shift = trial_shift
            chosen_slide = trial_slide
            chosen_path = c_path
            break

    q[:, :2] += chosen_shift
    max_shift = float(np.max(np.linalg.norm(chosen_shift, axis=1))) if n else 0.0
    edited = [(0, n)] if max_shift > 1e-5 else []
    path_ratio = round(chosen_path / anc_path, 6) if anc_path >= 1e-6 else 1.0
    return q, {
        "status": "OK" if chosen_alpha > 0.0 else "NOOP_PATH_GUARD",
        "episodes": episodes,
        "alpha": chosen_alpha,
        "max_shift_m": round(max_shift, 6),
        "slide_before_mps": round(base_slide, 6),
        "slide_after_mps": round(chosen_slide, 6),
        "path_ratio_vs_anchor": path_ratio,
    }, edited


# ---------------- No-Regression Gate ----------------

def _check_no_regression(base_verdict: dict[str, Any], cand_verdict: dict[str, Any]) -> tuple[bool, list[str]]:
    regressions: list[str] = []
    bc = base_verdict.get("checks") or {}
    cc = cand_verdict.get("checks") or {}
    for k in _CHECK_RANK:
        if bc.get(k) is True and cc.get(k) is False:
            regressions.append(f"check_regressed:{k}")
    if base_verdict.get("status") == "PASS" and cand_verdict.get("status") != "PASS":
        regressions.append(f"status_regressed:{base_verdict.get('status')}->{cand_verdict.get('status')}")
    return len(regressions) == 0, regressions


def _merge_windows(windows: list[tuple[int, int]]) -> list[list[int]]:
    if not windows:
        return []
    sw = sorted((int(a), int(b)) for a, b in windows if int(b) > int(a))
    out: list[list[int]] = []
    for a, b in sw:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


# ---------------- Unified Staged Repair + Acceptance Gate ----------------

def repair_robot_trajectory(
    anchor_qpos: np.ndarray,
    base_qpos: np.ndarray,
    fps: float,
    robot: str,
    *,
    joint_names: list[str] | None = None,
    model: mujoco.MjModel | None = None,
    declared_robot_sha256: str | None = None,
    collision_body_pairs: list[tuple[str, str]] | None = None,
    metadata: dict[str, Any] | None = None,
    max_level: str = "L2",
    constant_ground_offset: bool = False,
    source_stance_mask: np.ndarray | None = None,
    write_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run staged zero-LLM deterministic repair + independent serialize-reload acceptance gate.

    Returns dict containing `outcome in ("ACCEPTED", "REJECTED", "INFEASIBLE", "NOOP")`,
    `candidate_npz_bytes`, `base_verdict`, `candidate_verdict`, `fidelity`, `ops`, `no_regression`.
    """
    from fidelity_contract import evaluate_fidelity
    from motion_verdict import compute_robot_bundle_sha256, verify_robot_arrays

    if model is None:
        from retarget_robots import model_path
        mp = model_path(robot)
        model = mujoco.MjModel.from_xml_path(str(mp))
        actual_sha = hashlib.sha256(mp.read_bytes()).hexdigest()
    else:
        actual_sha = declared_robot_sha256 or ""

    jnames = list(joint_names) if joint_names else [model.joint(j).name for j in range(1, model.njnt)]
    try:
        bundle_sha = compute_robot_bundle_sha256(robot)
    except Exception:
        bundle_sha = actual_sha

    anc = np.asarray(anchor_qpos, dtype=np.float64)
    base = np.asarray(base_qpos, dtype=np.float64)
    wm = _normalize_write_mask(len(base), write_mask)
    locked_write_attempts = 0
    base_bytes = _serialize_robot_npz(base, fps, jnames, metadata or {"robot": robot, "robot_sha256": actual_sha})
    base_sha = hashlib.sha256(base_bytes).hexdigest()

    base_verdict = verify_robot_arrays(
        base, fps, robot, base_sha,
        joint_names=jnames,
        declared_robot_sha256=declared_robot_sha256 or actual_sha or None,
        max_level=max_level,
        model=model,
        expected_model_sha256=actual_sha or None,
        robot_bundle_sha256=bundle_sha or None,
        collision_body_pairs=collision_body_pairs,
        source_stance_mask=source_stance_mask,
    )

    if base_verdict["status"] == "PASS":
        fid_noop = evaluate_fidelity(anc, base, base, fps=fps, model=model, robot=robot, edited_windows=[])
        return {
            "repair_version": REPAIR_VERSION,
            "outcome": "NOOP",
            "reason": "already_pass",
            "base_verdict": base_verdict,
            "candidate_verdict": base_verdict,
            "fidelity": fid_noop,
            "no_regression": True,
            "regressions": [],
            "ops": {},
            "edited_windows": [],
            "candidate_npz_bytes": None,
        }

    # Staged 2-pass operators
    cur = base.copy()
    ops_report: dict[str, Any] = {}
    all_windows: list[tuple[int, int]] = []
    targeted_limbs: set[str] = set()
    infeasible_reason = ""

    cur_v = base_verdict
    for pass_idx in range(2):
        cc = cur_v.get("checks") or {}
        # 1. Temporal & limits (run only if any relevant check failed)
        if cc.get("root_quaternion") is False or cc.get("joint_limits") is False or cc.get("wrist_neutral") is False or cc.get("temporal_continuity") is False:
            cur, st1, w1 = op_temporal_and_limits(cur, fps, model, robot, write_mask=wm)
            locked_write_attempts += int(st1.get("locked_write_attempts") or 0)
            ops_report[f"pass{pass_idx + 1}_temporal_limits"] = st1
            all_windows.extend(w1)
        else:
            ops_report[f"pass{pass_idx + 1}_temporal_limits"] = {"status": "SKIP_ALREADY_PASS"}

        # 2. Ground surface + localized downward QP grounding (run if ground penetration or non-ballistic hover failed)
        if cc.get("ground_surface") is False or cc.get("robot_ground_float") is False:
            cur_pre_g = cur.copy()
            cur, st2, w2 = op_ground_surface(
                cur, fps, model, robot,
                anchor_z=anc[:, 2],
                source_stance_mask=source_stance_mask,
                write_mask=wm,
            )
            locked_write_attempts += _count_locked_write_attempts(cur_pre_g, cur, wm)
            if wm is not None:
                cur[~wm] = cur_pre_g[~wm]
            ops_report[f"pass{pass_idx + 1}_ground_surface"] = st2
            all_windows.extend(w2)
            if abs(float(st2.get("median_offset_m") or 0.0)) > 1e-6:
                constant_ground_offset = True
            # Recompute stance/verdict immediately so newly grounded stance frames get cleaned by op_foot_slide
            if st2.get("changed"):
                cur_v = verify_robot_arrays(
                    cur, fps, robot, "",
                    joint_names=jnames,
                    max_level=max_level,
                    model=model,
                    expected_model_sha256=actual_sha or None,
                    robot_bundle_sha256=bundle_sha or None,
                    collision_body_pairs=collision_body_pairs,
                    source_stance_mask=source_stance_mask,
                )
                cc = cur_v.get("checks") or {}
        else:
            ops_report[f"pass{pass_idx + 1}_ground_surface"] = {"status": "SKIP_ALREADY_PASS"}

        # 3. Mild surface collision (run only if surface_collision failed)
        if cc.get("surface_collision") is False:
            cur, st3, w3, limbs = op_mild_surface_collision(cur, fps, model, robot, write_mask=wm)
            locked_write_attempts += int(st3.get("locked_write_attempts") or 0)
            ops_report[f"pass{pass_idx + 1}_surface_collision"] = st3
            all_windows.extend(w3)
            targeted_limbs.update(limbs)
            if st3.get("status") == "INFEASIBLE":
                infeasible_reason = str(st3.get("reason") or "collision_infeasible")
                break
        else:
            ops_report[f"pass{pass_idx + 1}_surface_collision"] = {"status": "SKIP_ALREADY_PASS"}

        # 4. Foot slide pinning (run only if foot_slide_proxy actually failed!)
        if cc.get("foot_slide_proxy") is False:
            cur_pre_f = cur.copy()
            cur, st4, w4 = op_foot_slide(cur, fps, model, robot, anchor_qpos=anc, write_mask=wm)
            locked_write_attempts += _count_locked_write_attempts(cur_pre_f, cur, wm)
            if wm is not None:
                cur[~wm] = cur_pre_f[~wm]
            ops_report[f"pass{pass_idx + 1}_foot_slide"] = st4
            all_windows.extend(w4)
        else:
            ops_report[f"pass{pass_idx + 1}_foot_slide"] = {"status": "SKIP_ALREADY_PASS"}

        # Early check after pass 1 to avoid unnecessary pass 2
        if pass_idx == 0:
            mid_v = verify_robot_arrays(
                cur, fps, robot, "",
                joint_names=jnames,
                max_level=max_level,
                model=model,
                expected_model_sha256=actual_sha or None,
                robot_bundle_sha256=bundle_sha or None,
                collision_body_pairs=collision_body_pairs,
                source_stance_mask=source_stance_mask,
            )
            cur_v = mid_v
            if mid_v["status"] == "PASS":
                break

    merged_windows = _merge_windows(all_windows)

    # Independent serialize-reload acceptance gate
    cand_meta = dict(metadata or {})
    cand_meta.update({
        "robot": robot,
        "robot_sha256": actual_sha,
        "robot_bundle_sha256": bundle_sha,
        "repair_version": REPAIR_VERSION,
        "edited_windows": merged_windows,
    })
    cand_bytes = _serialize_robot_npz(cur, fps, jnames, cand_meta)
    cand_sha = hashlib.sha256(cand_bytes).hexdigest()
    reloaded_q, reloaded_fps, reloaded_jn, _reloaded_meta = _reload_robot_npz(cand_bytes)

    cand_verdict = verify_robot_arrays(
        reloaded_q, reloaded_fps, robot, cand_sha,
        joint_names=reloaded_jn or None,
        declared_robot_sha256=actual_sha or None,
        max_level=max_level,
        model=model,
        expected_model_sha256=actual_sha or None,
        robot_bundle_sha256=bundle_sha or None,
        collision_body_pairs=collision_body_pairs,
        source_stance_mask=source_stance_mask,
    )
    fidelity = evaluate_fidelity(
        anc, base, reloaded_q,
        fps=fps,
        anchor_fps=fps,
        candidate_fps=reloaded_fps,
        model=model,
        robot=robot,
        joint_names=reloaded_jn,
        anchor_joint_names=jnames,
        edited_windows=merged_windows,
        targeted_limbs=targeted_limbs or None,
        constant_ground_offset=constant_ground_offset,
    )
    no_reg, regs = _check_no_regression(base_verdict, cand_verdict)

    if infeasible_reason:
        outcome = "INFEASIBLE"
        reason = infeasible_reason
    elif cand_verdict["status"] == "PASS" and fidelity["passed"] and no_reg:
        outcome = "ACCEPTED"
        reason = "verdict_pass_and_fidelity_pass_and_no_regression"
    else:
        outcome = "REJECTED"
        rparts = []
        if cand_verdict["status"] != "PASS":
            rparts.append(f"verdict={cand_verdict['status']}:{','.join(cand_verdict.get('unconverged_reasons') or cand_verdict.get('conflict_reasons') or [])}")
        if not fidelity["passed"]:
            rparts.append(f"fidelity_failed:{','.join(fidelity.get('violations') or [])}")
        if not no_reg:
            rparts.append(f"regression:{','.join(regs)}")
        reason = "; ".join(rparts)

    return {
        "repair_version": REPAIR_VERSION,
        "outcome": outcome,
        "reason": reason,
        "base_verdict": base_verdict,
        "candidate_verdict": cand_verdict,
        "fidelity": fidelity,
        "no_regression": no_reg,
        "regressions": regs,
        "ops": ops_report,
        "edited_windows": merged_windows,
        "locked_write_attempts": locked_write_attempts,
        "candidate_npz_bytes": cand_bytes if outcome == "ACCEPTED" else None,
        "candidate_sha256": cand_sha,
    }


def repair_public_artifact(
    store,
    retarget,
    user: dict[str, Any],
    body: dict[str, Any],
) -> dict[str, Any]:
    """HTTP/Gadget entrypoint: repair a public collection retarget and optionally CAS-commit a new revision."""
    import artifact_revisions as ar
    import public_collections as pc
    import rights_policy as rp
    from motion_digest import _load_robot_npz_bytes

    if not isinstance(body, dict):
        raise ValueError("无效请求体")
    cid = str(body.get("collection_id") or "").strip()
    iid = str(body.get("item_id") or "").strip()
    robot = str(body.get("robot") or "").strip()
    intended_use = str(body.get("intended_use") or "").strip()
    dry_run = bool(body.get("dry_run", True))
    expected_head_id = body.get("expected_head_id")
    expected_generation = body.get("expected_generation")
    max_level = str(body.get("max_level") or "L2").strip().upper()

    if not (cid and iid and robot):
        raise ValueError("必须提供 collection_id、item_id 和 robot")

    col, rt = pc._get_retarget_row(store, cid, iid, robot, user, intended_use=intended_use)
    policy = pc.resolve_policy_for_row(col)
    # Enforce derive rights when committing a derived artifact
    if not dry_run:
        ok, reason = rp.allows_action(policy, "derive", "research")
        if not ok:
            from review_access import Forbidden
            raise Forbidden(f"rights_policy forbids derive: {reason}")

    artifact_id = f"public:{cid}:{iid}:{robot}"
    raw_base = pc._read_retarget_bytes(store, retarget, rt)
    base_q, base_fps, base_jn, base_meta = _load_robot_npz_bytes(raw_base)

    # Ensure origin revision exists lazily so anchor_qpos is always immutable
    with closing(store.reviews()) as db:
        db.execute("PRAGMA foreign_keys = ON")
        origin = ar.ensure_origin_revision(
            db,
            store.root,
            artifact_id=artifact_id,
            kind="retarget",
            blob_bytes=raw_base,
            robot=robot,
            fps=base_fps,
            n_frames=len(base_q),
            rights_policy=policy,
            producer_manifest={"collection_id": cid, "item_id": iid, "robot": robot, "note": rt.get("note") or ""},
        )
        rev_info = ar.list_revisions(db, artifact_id)
        head_id = rev_info["head_revision_id"]
        cur_gen = rev_info["generation"]
        head_rev = next(r for r in rev_info["revisions"] if r["id"] == head_id)
        anchor_id = head_rev["anchor_id"]
        anchor_rev = next(r for r in rev_info["revisions"] if r["id"] == anchor_id)
        raw_anchor = ar.read_cas_blob(store.root, anchor_rev["blob_relpath"], anchor_rev["blob_sha256"])
        raw_head = ar.read_cas_blob(store.root, head_rev["blob_relpath"], head_rev["blob_sha256"])

    anc_q, _anc_fps, _anc_jn, _anc_meta = _load_robot_npz_bytes(raw_anchor)
    cur_q, cur_fps, cur_jn, cur_meta = _load_robot_npz_bytes(raw_head)

    res = repair_robot_trajectory(
        anc_q,
        cur_q,
        cur_fps,
        robot,
        joint_names=cur_jn or None,
        declared_robot_sha256=cur_meta.get("robot_sha256") or rt.get("robot_sha256") or None,
        metadata=cur_meta,
        max_level=max_level,
    )

    committed = None
    if not dry_run and res["outcome"] == "ACCEPTED" and res["candidate_npz_bytes"] is not None:
        exp_h = int(expected_head_id) if expected_head_id is not None else int(head_id)
        exp_g = int(expected_generation) if expected_generation is not None else int(cur_gen)
        with closing(store.reviews()) as db:
            committed = ar.commit_revision_cas(
                db,
                store.root,
                artifact_id=artifact_id,
                kind="retarget",
                blob_bytes=res["candidate_npz_bytes"],
                base_id=int(head_id),
                expected_head_id=exp_h,
                expected_generation=exp_g,
                robot=robot,
                robot_bundle_sha256=res["candidate_verdict"].get("robot_bundle_sha256") or "",
                fps=cur_fps,
                n_frames=len(cur_q),
                op_kind="motion_repair",
                op_params={"repair_version": REPAIR_VERSION, "edited_windows": res["edited_windows"]},
                producer_manifest={"actor": user.get("username") or "user", "repair_version": REPAIR_VERSION},
                verdict=res["candidate_verdict"],
            )
            with db:
                db.execute(
                    "UPDATE public_collection_retargets SET head_revision_id=? WHERE collection_id=? AND item_id=? AND robot=?",
                    (int(committed["id"]), cid, iid, robot),
                )

    return {
        "artifact_id": artifact_id,
        "repair_version": res["repair_version"],
        "outcome": res["outcome"],
        "reason": res["reason"],
        "dry_run": dry_run,
        "no_regression": res["no_regression"],
        "regressions": res["regressions"],
        "edited_windows": res["edited_windows"],
        "ops": res["ops"],
        "base_verdict": res["base_verdict"],
        "candidate_verdict": res["candidate_verdict"],
        "fidelity": res["fidelity"],
        "committed_revision": committed,
        "origin_revision_id": int(origin["id"]),
    }
