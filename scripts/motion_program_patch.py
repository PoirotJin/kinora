#!/usr/bin/env python3
"""Incremental `patch_program` Recompilation, Exact Locks & CAS Commit Service (M4.1).

Core Principle:
    The user owns the timeline. The compiler owns execution, preservation, and verification.
    Optional hosted LLMs only propose bounded, typed IR patches.

Reuses existing modules strictly (zero duplicated routing/rights/verdict logic):
- `motion_program` (IR validation, program hash)
- `motion_program_executor` (retrieval, rights-checked operators, EIDO retarget, cubic splice)
- `motion_repair` (`_solve_banded_ridge_1d_pinned`, mask-native `repair_robot_trajectory`)
- `motion_verdict` (`verify_human_arrays`, `verify_robot_arrays`, `VERDICT_VERSION`)
- `fidelity_contract` (`check_locked_preservation`, `evaluate_fidelity`)
- `artifact_revisions` (CAS blobs, `program_executions`, `program_patch_jobs`, `artifact_revisions`)
- `rights_policy` (`meet_rights_policies`, `allows_action`)
"""
from __future__ import annotations

from contextlib import closing
import copy
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sqlite3
import struct
import threading
import time
from typing import Any, Callable
import uuid

import numpy as np

import artifact_revisions as ar
import fidelity_contract as fc
import motion_intent as mi
import motion_program as mp_ir
import motion_program_executor as mpe
import motion_repair as mr
import motion_verdict as mv
import review_preview as rprev
import rights_policy as rp

EXECUTION_SCHEMA = "motion-execution/v1"
DIGEST_SCHEMA = "motion-digest/v1"
COMPILER_VERSION = "motion-compiler-v1"
HALO_SWEEP: tuple[int, ...] = (4, 6, 8, 10)
PREVIEW_TTL_S = 24 * 3600.0
DEFAULT_FPS = 30.0

VALID_PATCH_OPS = frozenset((
    "replace_source",
    "replace_action",
    "set_tempo",
    "set_spatial_pin",
))

VALID_PRESERVE_MODES = frozenset(("local", "world"))

_IDEMPOTENCY_MEMO: dict[tuple[str, str, str], dict[str, Any]] = {}
_IDEMPOTENCY_LOCK = threading.Lock()


class PatchError(RuntimeError):
    """Structured HTTP-mapped error matching M4.2 error taxonomy."""

    def __init__(self, status_code: int, code: str, detail: str = "", extra: dict[str, Any] | None = None):
        super().__init__(detail or code)
        self.status_code = int(status_code)
        self.code = str(code)
        self.detail = str(detail or code)
        self.extra = dict(extra or {})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"ok": False, "error": self.code, "detail": self.detail}
        if self.extra:
            out.update(self.extra)
        return out


# ---------------- Helpers: Canonical Serialization & Geometry ----------------

def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_human_bytes(human: dict[str, Any]) -> bytes:
    """Deterministic binary digest of canonical human sample arrays."""
    kp = np.ascontiguousarray(np.asarray(human["native_keypoints3d"], dtype=np.float32))
    tr = np.ascontiguousarray(np.asarray(human["native_transl"], dtype=np.float32))
    h = hashlib.sha256()
    h.update(kp.tobytes())
    h.update(tr.tobytes())
    if "smpl_poses" in human:
        h.update(np.ascontiguousarray(np.asarray(human["smpl_poses"], dtype=np.float32)).tobytes())
    return h.digest()


def _serialize_human_npz_bytes(human: dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    payload: dict[str, np.ndarray] = {
        "native_keypoints3d": np.ascontiguousarray(np.asarray(human["native_keypoints3d"], dtype=np.float32)),
        "native_transl": np.ascontiguousarray(np.asarray(human["native_transl"], dtype=np.float32)),
        "fps": np.asarray(float(human.get("fps", DEFAULT_FPS)), dtype=np.float32),
    }
    if "smpl_poses" in human:
        payload["smpl_poses"] = np.ascontiguousarray(np.asarray(human["smpl_poses"], dtype=np.float32))
    np.savez_compressed(buf, **payload)
    return buf.getvalue()


def _load_human_npz_bytes(raw: bytes) -> dict[str, Any]:
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        out: dict[str, Any] = {k: np.ascontiguousarray(z[k].copy()) for k in z.files}
    if "fps" not in out:
        out["fps"] = np.float32(DEFAULT_FPS)
    return out


def _serialize_robot_npz_bytes(qpos: np.ndarray, fps: float, joint_names: list[str], metadata: dict[str, Any]) -> bytes:
    return mr._serialize_robot_npz(np.ascontiguousarray(qpos, dtype=np.float64), float(fps), list(joint_names), dict(metadata))


def _load_robot_npz_bytes(raw: bytes) -> tuple[np.ndarray, float, list[str], dict[str, Any]]:
    return mr._reload_robot_npz(raw)


def _is_sqlite_busy(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return isinstance(exc, sqlite3.OperationalError) and ("locked" in msg or "busy" in msg)


def _db_connect(store_root: Path | str) -> sqlite3.Connection:
    db_path = Path(store_root).resolve() / "review" / "reviews.sqlite3"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(db_path, timeout=30.0)
    db.row_factory = sqlite3.Row
    ar.setup(db)
    return db


def _db_connect_ro(store_root: Path | str) -> sqlite3.Connection | None:
    """Strictly read-only SQLite connection (returns None if DB does not exist)."""
    db_path = Path(store_root).resolve() / "review" / "reviews.sqlite3"
    if not db_path.is_file():
        return None
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10.0)
    db.row_factory = sqlite3.Row
    return db


def _require_owner(owner: str | None) -> str:
    own = str(owner or "").strip()
    if not own:
        raise PatchError(401, "AUTH_REQUIRED", "Authenticated owner is required")
    return own


def _source_key(source_kind: str, *, motion_id: str = "", collection_id: str = "", item_id: str = "") -> str:
    sk = str(source_kind or "").strip().lower()
    if sk == "motion":
        mid = str(motion_id or "").strip()
        if not mid:
            raise PatchError(400, "INVALID_PATCH", "motion_id is required for source_kind=motion")
        return f"motion:{mid}"
    if sk == "public_item":
        cid = str(collection_id or "").strip()
        iid = str(item_id or "").strip()
        if not (cid and iid):
            raise PatchError(400, "INVALID_PATCH", "collection_id and item_id are required for source_kind=public_item")
        return f"public_item:{cid}:{iid}"
    raise PatchError(400, "INVALID_PATCH", f"Invalid source_kind: {source_kind}")


def _quintic_smootherstep(u: np.ndarray) -> np.ndarray:
    uc = np.clip(u, 0.0, 1.0)
    return uc * uc * uc * (uc * (uc * 6.0 - 15.0) + 10.0)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], axis=-1)


def _quat_yaw_zup(q: np.ndarray) -> float:
    qn = q / max(float(np.linalg.norm(q)), 1e-12)
    w, x, y, z = float(qn[0]), float(qn[1]), float(qn[2]), float(qn[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _apply_se2_robot_suffix(base_suffix: np.ndarray, target_start_pose: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Compute rigid planar Z-up SE(2) transform mapping `base_suffix[0]` -> `target_start_pose`
    keeping local joint angles `[:, 7:]` and `z` strictly byte-identical.
    """
    b = np.asarray(base_suffix, dtype=np.float64)
    out = b.copy()
    yaw_b = _quat_yaw_zup(b[0, 3:7])
    yaw_t = _quat_yaw_zup(target_start_pose[3:7])
    dyaw = math.atan2(math.sin(yaw_t - yaw_b), math.cos(yaw_t - yaw_b))
    c, s = math.cos(dyaw), math.sin(dyaw)
    rx0 = c * b[0, 0] - s * b[0, 1]
    ry0 = s * b[0, 0] + c * b[0, 1]
    dx = float(target_start_pose[0]) - rx0
    dy = float(target_start_pose[1]) - ry0
    out[:, 0] = c * b[:, 0] - s * b[:, 1] + dx
    out[:, 1] = s * b[:, 0] + c * b[:, 1] + dy
    hq = np.array([math.cos(dyaw * 0.5), 0.0, 0.0, math.sin(dyaw * 0.5)], dtype=np.float64)
    out[:, 3:7] = _quat_mul(hq, b[:, 3:7])
    # Ensure unit norm & consistent hemisphere with target_start_pose
    norms = np.maximum(np.linalg.norm(out[:, 3:7], axis=1, keepdims=True), 1e-12)
    out[:, 3:7] /= norms
    if float(np.dot(out[0, 3:7], target_start_pose[3:7])) < 0.0:
        out[:, 3:7] = -out[:, 3:7]
    for i in range(1, len(out)):
        if float(np.dot(out[i - 1, 3:7], out[i, 3:7])) < 0.0:
            out[i, 3:7] = -out[i, 3:7]
    # Keep locked joint angles & root z verbatim
    out[:, 2] = b[:, 2]
    if b.shape[1] > 7:
        out[:, 7:] = b[:, 7:]
    return out, {"dx_m": round(dx, 6), "dy_m": round(dy, 6), "dyaw_deg": round(math.degrees(dyaw), 4)}


def _solve_2bone_leg_ik(
    hip: np.ndarray,
    target: np.ndarray,
    L1: float,
    L2: float,
    pole_dir: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytical 2-bone leg IK preserving exact thigh/shin lengths (L1, L2) and knee bend plane."""
    v = target - hip
    d = float(np.linalg.norm(v))
    max_d = max(1e-6, (L1 + L2) * 0.998)
    min_d = abs(L1 - L2) + 1e-4
    dir_v = np.array([0.0, -1.0, 0.0], dtype=np.float64) if d < 1e-8 else (v / d)
    dc = float(np.clip(d, min_d, max_d))
    tgt_eff = hip + dir_v * dc
    cos_a = float(np.clip((L1 * L1 + dc * dc - L2 * L2) / (2.0 * L1 * dc), -1.0, 1.0))
    a = math.acos(cos_a)
    proj = pole_dir - float(np.dot(pole_dir, dir_v)) * dir_v
    pn = float(np.linalg.norm(proj))
    if pn < 1e-6:
        fallback = np.array([0.0, 0.0, 1.0], dtype=np.float64) if abs(dir_v[2]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        proj = fallback - float(np.dot(fallback, dir_v)) * dir_v
        pn = float(np.linalg.norm(proj))
    bend = proj / max(pn, 1e-8)
    knee = hip + L1 * (math.cos(a) * dir_v + math.sin(a) * bend)
    return knee, tgt_eff


def _apply_spatial_pin_with_foot_ik(
    mid_clip: dict[str, Any],
    w: np.ndarray,
    dx_pin: float,
    dz_pin: float,
    fps: float,
) -> None:
    """Shift `mid_clip` root XZ smoothly by `w * (dx_pin, dz_pin)` while pinning stance feet via 2-bone IK."""
    kp_rel = np.asarray(mid_clip["native_keypoints3d"], dtype=np.float64)
    tr_base = np.asarray(mid_clip["native_transl"], dtype=np.float64)
    span = len(tr_base)
    d_root = np.zeros((span, 3), dtype=np.float64)
    d_root[:, 0] = w * dx_pin
    d_root[:, 2] = w * dz_pin
    tr_out = tr_base + d_root
    mid_clip["native_transl"] = tr_out.astype(np.float32)

    if kp_rel.ndim != 3 or kp_rel.shape[1] < 12 or span < 2:
        return

    w_base = kp_rel + tr_base[:, None, :]
    w_shifted = kp_rel + tr_out[:, None, :]
    leg = float(np.median(np.linalg.norm(w_base[:, 4] - w_base[:, 1], axis=1)))
    if not math.isfinite(leg) or leg <= 0.1:
        return
    scale = max(0.5, leg / 0.42)
    floor_y = float(np.percentile(w_base[:, [7, 8, 10, 11], 1].ravel(), 2))
    h_thr = floor_y + 0.05 * scale
    kp_out = kp_rel.copy()

    for hip_i, knee_i, ankle_i, toe_i in ((1, 4, 7, 10), (2, 5, 8, 11)):
        contact = (w_base[:, ankle_i, 1] <= h_thr) | (w_base[:, toe_i, 1] <= h_thr)
        for i in range(1, span - 1):
            if not contact[i] and contact[i - 1] and contact[i + 1]:
                contact[i] = True
        off_xz = d_root[:, [0, 2]].copy()
        idx = 0
        runs: list[tuple[int, int]] = []
        while idx < span:
            if contact[idx]:
                j = idx
                while j < span and contact[j]:
                    j += 1
                runs.append((idx, j))
                idx = j
            else:
                idx += 1
        run_offsets: list[tuple[int, int, np.ndarray]] = []
        for a, b in runs:
            if a == 0:
                val = d_root[0, [0, 2]].copy()
            elif b == span:
                val = d_root[-1, [0, 2]].copy()
            else:
                val = np.mean(d_root[a:b, [0, 2]], axis=0)
            off_xz[a:b] = val
            run_offsets.append((a, b, val))
        anchors: list[tuple[int, np.ndarray]] = []
        if not runs or runs[0][0] > 0:
            anchors.append((0, d_root[0, [0, 2]]))
        for a, b, val in run_offsets:
            anchors.append((a, val))
            if b - 1 > a:
                anchors.append((b - 1, val))
        if not runs or runs[-1][1] < span:
            anchors.append((span - 1, d_root[-1, [0, 2]]))
        for (i0, v0), (i1, v1) in zip(anchors[:-1], anchors[1:]):
            if i1 <= i0 + 1:
                continue
            if any(a <= i0 and i1 < b for a, b, _ in run_offsets):
                continue
            n_gap = i1 - i0
            ug = np.linspace(0.0, 1.0, n_gap + 1, dtype=np.float64)
            sg = _quintic_smootherstep(ug)
            off_xz[i0:i1 + 1] = v0[None, :] + sg[:, None] * (v1 - v0)[None, :]
        for k in range(span):
            hip = w_shifted[k, hip_i]
            knee0 = w_base[k, knee_i]
            ankle0 = w_base[k, ankle_i]
            toe0 = w_base[k, toe_i]
            L1 = float(np.linalg.norm(knee0 - w_base[k, hip_i]))
            L2 = float(np.linalg.norm(ankle0 - knee0))
            if L1 < 1e-4 or L2 < 1e-4:
                continue
            toe_delta = toe0 - ankle0
            tgt_ankle = np.array([ankle0[0] + off_xz[k, 0], ankle0[1], ankle0[2] + off_xz[k, 1]], dtype=np.float64)
            pole = knee0 - 0.5 * (w_base[k, hip_i] + ankle0)
            knee_new, ankle_new = _solve_2bone_leg_ik(hip, tgt_ankle, L1, L2, pole)
            kp_out[k, knee_i] = knee_new - tr_out[k]
            kp_out[k, ankle_i] = ankle_new - tr_out[k]
            kp_out[k, toe_i] = (ankle_new + toe_delta) - tr_out[k]
    _ = fps
    mid_clip["native_keypoints3d"] = kp_out.astype(np.float32)


def _compute_human_yaw_yup(clip: dict[str, Any], frame_idx: int) -> float:
    kp = np.asarray(clip["native_keypoints3d"], dtype=np.float64)
    idx = max(0, min(len(kp) - 1, int(frame_idx)))
    across = kp[idx, 1, [0, 2]] - kp[idx, 2, [0, 2]]  # L_hip - R_hip in XZ plane
    fwd_x = float(across[1])
    fwd_z = float(-across[0])
    return math.atan2(fwd_x, fwd_z)


def _apply_se2_human_suffix(base_suffix: dict[str, Any], target_transl_xz: tuple[float, float], target_yaw_rad: float) -> tuple[dict[str, Any], dict[str, float]]:
    """Apply single rigid planar Y-up SE(2) transform to human suffix preserving local motion verbatim."""
    b_tr = np.asarray(base_suffix["native_transl"], dtype=np.float64)
    b_kp = np.asarray(base_suffix["native_keypoints3d"], dtype=np.float64)
    yaw_b = _compute_human_yaw_yup(base_suffix, 0)
    dyaw = math.atan2(math.sin(target_yaw_rad - yaw_b), math.cos(target_yaw_rad - yaw_b))
    c, s = math.cos(dyaw), math.sin(dyaw)
    R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    rx0 = c * b_tr[0, 0] + s * b_tr[0, 2]
    rz0 = -s * b_tr[0, 0] + c * b_tr[0, 2]
    dx = float(target_transl_xz[0]) - rx0
    dz = float(target_transl_xz[1]) - rz0
    c_tr = b_tr.copy()
    c_tr[:, 0] = c * b_tr[:, 0] + s * b_tr[:, 2] + dx
    c_tr[:, 2] = -s * b_tr[:, 0] + c * b_tr[:, 2] + dz
    c_kp = np.einsum("ij,tkj->tki", R, b_kp)
    out: dict[str, Any] = {
        "native_keypoints3d": np.ascontiguousarray(c_kp, dtype=np.float32),
        "native_transl": np.ascontiguousarray(c_tr, dtype=np.float32),
        "fps": np.float32(float(base_suffix.get("fps", DEFAULT_FPS))),
    }
    if "smpl_poses" in base_suffix:
        sp = np.asarray(base_suffix["smpl_poses"], dtype=np.float32).copy()
        # Preserve body pose cols [3:] verbatim; rotate only global orient [0:3] via axis-angle approx around Y
        if sp.shape[1] >= 3:
            sp[:, 1] = sp[:, 1] + np.float32(dyaw)
        out["smpl_poses"] = np.ascontiguousarray(sp, dtype=np.float32)
    return out, {"dx_m": round(dx, 6), "dz_m": round(dz, 6), "dyaw_deg": round(math.degrees(dyaw), 4)}


def _resample_human_clip_fixed(clip: dict[str, Any], target_frames: int) -> dict[str, Any]:
    """Deterministically resample a human clip to exact `target_frames` (fixed duration policy)."""
    kp = np.asarray(clip["native_keypoints3d"], dtype=np.float64)
    tr = np.asarray(clip["native_transl"], dtype=np.float64)
    src_n = len(tr)
    dst_n = max(1, int(target_frames))
    if src_n == dst_n:
        out = {
            "native_keypoints3d": np.ascontiguousarray(kp, dtype=np.float32),
            "native_transl": np.ascontiguousarray(tr, dtype=np.float32),
            "fps": np.float32(float(clip.get("fps", DEFAULT_FPS))),
        }
        if "smpl_poses" in clip:
            out["smpl_poses"] = np.ascontiguousarray(np.asarray(clip["smpl_poses"], dtype=np.float32))
        return out
    if src_n == 1:
        out = {
            "native_keypoints3d": np.repeat(kp.astype(np.float32), dst_n, axis=0),
            "native_transl": np.repeat(tr.astype(np.float32), dst_n, axis=0),
            "fps": np.float32(float(clip.get("fps", DEFAULT_FPS))),
        }
        if "smpl_poses" in clip:
            out["smpl_poses"] = np.repeat(np.asarray(clip["smpl_poses"], dtype=np.float32), dst_n, axis=0)
        return out
    src_x = np.linspace(0.0, 1.0, src_n)
    dst_x = np.linspace(0.0, 1.0, dst_n)
    tr_out = np.stack([np.interp(dst_x, src_x, tr[:, d]) for d in range(3)], axis=1)
    kp_flat = kp.reshape(src_n, -1)
    kp_out = np.stack([np.interp(dst_x, src_x, kp_flat[:, d]) for d in range(kp_flat.shape[1])], axis=1).reshape(dst_n, kp.shape[1], 3)
    out = {
        "native_keypoints3d": np.ascontiguousarray(kp_out, dtype=np.float32),
        "native_transl": np.ascontiguousarray(tr_out, dtype=np.float32),
        "fps": np.float32(float(clip.get("fps", DEFAULT_FPS))),
    }
    if "smpl_poses" in clip:
        sp = np.asarray(clip["smpl_poses"], dtype=np.float64)
        sp_out = np.stack([np.interp(dst_x, src_x, sp[:, d]) for d in range(sp.shape[1])], axis=1)
        out["smpl_poses"] = np.ascontiguousarray(sp_out, dtype=np.float32)
    return out


# ---------------- Lock Derivation & Dependency Invalidation ----------------

def derive_lock_spec(
    frame_count: int,
    selection: tuple[int, int] | list[int],
    preserve_mode: str = "world",
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Server-side derivation of locked complement `L = [0, start) U [end, T)`.

    - Prefix `[0, start)` is ALWAYS `world`-exact.
    - Suffix `[end, T)` is `world`-exact when `preserve_mode == "world"`,
      or `local`-exact (single rigid SE(2)) when `preserve_mode == "local"`.
    """
    T = int(frame_count)
    if T <= 0:
        raise PatchError(400, "INVALID_PATCH", "frame_count must be positive")
    if len(selection) != 2:
        raise PatchError(400, "INVALID_PATCH", "selection must be [start_frame, end_frame)")
    s, e = int(selection[0]), int(selection[1])
    if s < 0 or e > T or e <= s:
        raise PatchError(400, "INVALID_PATCH", f"Invalid selection [{s}, {e}) for clip length {T}")
    mode = str(preserve_mode or "world").strip().lower()
    if mode not in VALID_PRESERVE_MODES:
        raise PatchError(400, "INVALID_PATCH", f"Invalid preserve_mode: {mode}")

    locks: list[dict[str, Any]] = []
    if s > 0:
        locks.append({"start": 0, "end": s, "space": "world", "role": "prefix"})
    if e < T:
        locks.append({"start": e, "end": T, "space": mode, "role": "suffix"})

    write_mask = np.zeros(T, dtype=bool)
    write_mask[s:e] = True
    return locks, write_mask


def compute_dirty_region(
    blocks: list[dict[str, Any]],
    selection: tuple[int, int] | list[int],
) -> dict[str, Any]:
    """Compute exact block partition, splitting partially intersected blocks deterministically.

    Returns:
      - `partitioned_blocks`: new block list with exact contiguous frame spans covering `[0, T)`
      - `reused_blocks`: block IDs wholly outside `[start, end)` (reused byte-for-byte!)
      - `recompiled_blocks`: block IDs inside `[start, end)` (recompiled!)
      - `dirty_range`: `[start, end)`
      - `is_partial_block_edit`: bool
    """
    s, e = int(selection[0]), int(selection[1])
    new_blocks: list[dict[str, Any]] = []
    reused: list[str] = []
    recompiled: list[str] = []
    is_partial = False

    for b in blocks:
        bs, be = int(b["frame_range"][0]), int(b["frame_range"][1])
        if be <= s or bs >= e:
            new_blocks.append(copy.deepcopy(b))
            reused.append(str(b["block_id"]))
            continue
        if bs >= s and be <= e:
            nb = copy.deepcopy(b)
            new_blocks.append(nb)
            recompiled.append(str(nb["block_id"]))
            continue
        # Partial intersection -> deterministic split into [prefix?, editable_middle, suffix?]
        is_partial = True
        if bs < s:
            pre = copy.deepcopy(b)
            pre["block_id"] = f"{b['block_id']}_pre"
            pre["frame_range"] = [bs, s]
            pre["parent_block_id"] = b["block_id"]
            pre["is_slice"] = True
            new_blocks.append(pre)
            reused.append(pre["block_id"])
        mid_s = max(bs, s)
        mid_e = min(be, e)
        mid = copy.deepcopy(b)
        mid["block_id"] = f"{b['block_id']}_mid"
        mid["frame_range"] = [mid_s, mid_e]
        mid["parent_block_id"] = b["block_id"]
        mid["is_slice"] = True
        new_blocks.append(mid)
        recompiled.append(mid["block_id"])
        if be > e:
            suf = copy.deepcopy(b)
            suf["block_id"] = f"{b['block_id']}_suf"
            suf["frame_range"] = [e, be]
            suf["parent_block_id"] = b["block_id"]
            suf["is_slice"] = True
            new_blocks.append(suf)
            reused.append(suf["block_id"])

    return {
        "partitioned_blocks": new_blocks,
        "reused_blocks": reused,
        "recompiled_blocks": recompiled,
        "dirty_range": [s, e],
        "is_partial_block_edit": is_partial,
    }


def _reconcile_robot_boundary(
    q_base: np.ndarray,
    q_eido: np.ndarray,
    selection: tuple[int, int],
    preserve_mode: str,
    halo_w: int,
    *,
    fps: float,
    robot: str,
    joint_names: list[str],
    write_mask: np.ndarray,
    source_stance_mask: np.ndarray | None = None,
    model: Any = None,
) -> dict[str, Any]:
    """Reconcile full-clip EIDO trajectory against exact locked robot frames with quintic halo + pinned ridge + mask-native repair."""
    T = len(q_base)
    s, e = int(selection[0]), int(selection[1])
    span = e - s
    hw = max(1, min(int(halo_w), max(1, span // 3)))

    cand = q_eido.copy()
    se2_shift: dict[str, float] | None = None

    # Restore locked prefix (ALWAYS world-exact verbatim)
    if s > 0:
        cand[:s] = q_base[:s]
    # Restore locked suffix (world verbatim OR local joint angles + single rigid SE(2))
    if e < T:
        if preserve_mode == "world":
            cand[e:] = q_base[e:]
        else:
            ref_pose = q_eido[max(0, e - 1)]
            suf_reloc, se2_shift = _apply_se2_robot_suffix(q_base[e:], ref_pose)
            cand[e:] = suf_reloc

    # Stage 1: C2 Quintic smootherstep initializer inside writable halos [s, s+hw) and [e-hw, e)
    # Blends from exact locked boundary value toward raw EIDO edit interior.
    if s > 0:
        end_l = min(e, s + hw)
        cnt = max(1, end_l - s)
        u = np.linspace(0.0, 1.0, cnt + 2)[1:-1]
        w = _quintic_smootherstep(u)
        b_left = cand[s - 1]
        for k in range(cnt):
            f = s + k
            wk = float(w[k])
            cand[f, :3] = (1.0 - wk) * b_left[:3] + wk * q_eido[f, :3]
            cand[f, 3:7] = mr._slerp(b_left[3:7], q_eido[f, 3:7], wk)
            if cand.shape[1] > 7:
                cand[f, 7:] = (1.0 - wk) * b_left[7:] + wk * q_eido[f, 7:]
    if e < T:
        start_r = max(s, e - hw)
        cnt = max(1, e - start_r)
        u = np.linspace(0.0, 1.0, cnt + 2)[1:-1]
        w = _quintic_smootherstep(1.0 - u)
        b_right = cand[e]
        for k in range(cnt):
            f = start_r + k
            wk = float(w[k])
            cand[f, :3] = (1.0 - wk) * q_eido[f, :3] + wk * b_right[:3]
            cand[f, 3:7] = mr._slerp(q_eido[f, 3:7], b_right[3:7], wk)
            if cand.shape[1] > 7:
                cand[f, 7:] = (1.0 - wk) * q_eido[f, 7:] + wk * b_right[7:]

    # Stage 2: Exact pinned banded-ridge smoothing over writable frames ONLY (root pos + joint angles)
    tgt = cand.copy()
    for col in range(3):
        cand[:, col] = mr._solve_banded_ridge_1d_pinned(tgt[:, col], cand[:, col], write_mask, lam_v=0.5, lam_a=8.0)
    if cand.shape[1] > 7:
        for col in range(7, cand.shape[1]):
            cand[:, col] = mr._solve_banded_ridge_1d_pinned(tgt[:, col], cand[:, col], write_mask, lam_v=0.3, lam_a=6.0)

    # Normalize quaternions strictly inside write_mask only
    for f in range(s, e):
        qn = float(np.linalg.norm(cand[f, 3:7]))
        cand[f, 3:7] = cand[f, 3:7] / qn if qn > 1e-6 else np.array([1.0, 0.0, 0.0, 0.0])
        if f > 0 and float(np.dot(cand[f - 1, 3:7], cand[f, 3:7])) < 0.0:
            cand[f, 3:7] = -cand[f, 3:7]

    # Clamp joint limits strictly inside write_mask if model available
    if model is not None:
        import mujoco
        for j in range(1, model.njnt):
            if model.jnt_limited[j] and model.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                adr = int(model.jnt_qposadr[j])
                lo, hi = float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1])
                if (hi - lo) > 2e-3:
                    cand[write_mask, adr] = np.clip(cand[write_mask, adr], lo + 1e-3, hi - 1e-3)

    # Stage 3: Mask-native repair-v2.1 (read entire clip, write strictly inside write_mask!)
    pre_rep = cand.copy()
    rep = mr.repair_robot_trajectory(
        cand, cand, fps, robot,
        joint_names=joint_names,
        model=model,
        max_level="L2",
        source_stance_mask=source_stance_mask,
        write_mask=write_mask,
    )
    locked_attempts = int(rep.get("locked_write_attempts") or 0)
    if rep["outcome"] == "ACCEPTED" and rep["candidate_npz_bytes"] is not None:
        raw_bytes = rep["candidate_npz_bytes"]
        repair_outcome = "ACCEPTED"
    else:
        # Transactional invariant: keep pre-repair candidate (never corrupt delivered trajectory)
        raw_bytes = _serialize_robot_npz_bytes(pre_rep, fps, joint_names, {"robot": robot, "patch_halo": hw})
        repair_outcome = str(rep["outcome"])

    # Stage 4: Serialize-reload round-trip + exact lock preservation + full-clip verdict-v2.1
    reloaded_q, reloaded_fps, reloaded_jn, _ = _load_robot_npz_bytes(raw_bytes)
    locks_spec, _ = derive_lock_spec(T, selection, preserve_mode)
    lock_check = fc.check_locked_preservation(q_base, reloaded_q, locks_spec, kind="robot")
    verdict = mv.verify_robot_arrays(
        reloaded_q, reloaded_fps, robot, _sha256(raw_bytes),
        joint_names=reloaded_jn,
        model=model,
        max_level="L2",
        source_stance_mask=source_stance_mask,
    )
    # Boundary kinematics check (max root step velocity at seam cuts)
    b_steps: list[float] = []
    if s > 0:
        b_steps.append(float(np.linalg.norm(reloaded_q[s, :3] - reloaded_q[s - 1, :3])) * fps)
    if e < T:
        b_steps.append(float(np.linalg.norm(reloaded_q[e, :3] - reloaded_q[e - 1, :3])) * fps)
    max_b_vel = max(b_steps) if b_steps else 0.0
    boundary_ok = (max_b_vel <= 2.8) and bool(lock_check["exact"]) and (locked_attempts == 0)
    passed = boundary_ok and (verdict["status"] == "PASS")

    return {
        "halo_w": hw,
        "passed": passed,
        "boundary_ok": boundary_ok,
        "max_boundary_vel_mps": round(max_b_vel, 4),
        "locked_write_attempts": locked_attempts,
        "lock_check": lock_check,
        "verdict": verdict,
        "repair_outcome": repair_outcome,
        "se2_shift": se2_shift,
        "npz_bytes": raw_bytes,
        "qpos": reloaded_q,
        "fps": reloaded_fps,
        "joint_names": reloaded_jn,
    }


def _build_digest_v1(
    manifest: dict[str, Any],
    *,
    changed_range: list[int] | None = None,
    locked_ranges: list[dict[str, Any]] | None = None,
    prev_violations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build compact `MotionDigestV1` driving Kinora Desktop Timeline pills & Leica Red violation bars."""
    blocks = manifest.get("blocks") or []
    seams = manifest.get("seams") or []
    phases = [
        {
            "block_id": b["block_id"],
            "action": b.get("action") or "generic",
            "label": b.get("action") or b.get("block_id"),
            "kind": b.get("kind") or "retrieve",
            "start_frame": int(b["frame_range"][0]),
            "end_frame": int(b["frame_range"][1]),
            "locked": bool(locked_ranges and all(
                not (int(b["frame_range"][1]) <= int(lr["start"]) or int(b["frame_range"][0]) >= int(lr["end"]))
                and int(b["frame_range"][0]) >= int(lr["start"]) and int(b["frame_range"][1]) <= int(lr["end"])
                for lr in locked_ranges if True
            ) and any(
                int(b["frame_range"][0]) >= int(lr["start"]) and int(b["frame_range"][1]) <= int(lr["end"])
                for lr in locked_ranges
            )),
        }
        for b in blocks
    ]
    # Extract active violation intervals from robot verdicts
    violations: list[dict[str, Any]] = []
    for r_id, rob in (manifest.get("robots") or {}).items():
        vd = rob.get("verdict") or {}
        if vd.get("status") != "PASS":
            reasons = list(vd.get("unconverged_reasons") or vd.get("conflict_reasons") or [])
            metrics = vd.get("metrics") or {}
            # Map check windows when available, else full clip interval
            for rsn in reasons:
                base_r = str(rsn).split(":")[0]
                is_inh = False
                span = [0, int(manifest.get("frame_count") or 1)]
                if changed_range:
                    s_c, e_c = int(changed_range[0]), int(changed_range[1])
                    # Tag violations inside locked region as inherited if present previously
                    if prev_violations and any(pv.get("reason") == base_r and pv.get("robot") == r_id for pv in prev_violations):
                        is_inh = True
                        if s_c > 0:
                            span = [0, s_c]
                    else:
                        span = [s_c, e_c]
                violations.append({
                    "robot": r_id,
                    "reason": base_r,
                    "detail": str(rsn),
                    "start_frame": span[0],
                    "end_frame": span[1],
                    "inherited": is_inh,
                    "severity": "error",
                })
                _ = metrics

    return {
        "schema": DIGEST_SCHEMA,
        "summary": (manifest.get("program_spec") or {}).get("text", ""),
        "frame_count": int(manifest.get("frame_count") or 0),
        "fps": float((manifest.get("timebase") or {}).get("num", 30)) / max(1.0, float((manifest.get("timebase") or {}).get("den", 1))),
        "phases": phases,
        "seams": [{"seam_id": sm["seam_id"], "start_frame": int(sm["frame_range"][0]), "end_frame": int(sm["frame_range"][1]), "method": sm.get("method", "cubic_splice")} for sm in seams],
        "changed_ranges": [list(changed_range)] if changed_range else [],
        "locked_ranges": list(locked_ranges or []),
        "violations": violations,
    }


# ---------------- Legacy Single-Clip Onboarding ----------------

def onboard_legacy_clip(
    store_root: Path | str,
    *,
    program_id: str,
    human_clip: dict[str, Any],
    robot_clips: dict[str, dict[str, Any]] | None = None,
    action: str = "generic",
    text: str = "",
    intended_use: str = "research",
    owner: str = "",
    rights_policy: dict[str, Any] | None = None,
    source_key: str = "",
    source_ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically wrap any existing single-clip motion as a 1-block `MotionExecutionRecordV1` (`generation=1`)."""
    root = Path(store_root).resolve()
    own = str(owner or "").strip()
    fps = float(human_clip.get("fps", DEFAULT_FPS))
    T = int(len(human_clip["native_transl"]))
    if T <= 0:
        raise PatchError(400, "INVALID_PATCH", "human_clip is empty")

    pol = dict(rights_policy or rp.resolve_collection_policy({"id": "cc0_local", "license": "CC0-1.0"}))
    ok_r, r_reason = rp.allows_action(pol, "derive", intended_use)
    if not ok_r:
        raise PatchError(403, "RIGHTS_DENIED", f"Legacy clip denied for {intended_use}: {r_reason}")

    h_bytes = _serialize_human_npz_bytes(human_clip)
    h_sha, h_rel = ar.write_cas_blob(root, h_bytes, ext=".npz")
    h_verdict = mv.verify_human_arrays(
        np.asarray(human_clip["native_keypoints3d"], dtype=np.float64),
        np.asarray(human_clip["native_transl"], dtype=np.float64),
        fps, h_sha, max_level="L1", text=text,
    )

    prog = mp_ir.validate_program({
        "program_version": mp_ir.PROGRAM_VERSION,
        "program_id": program_id,
        "text": text or f"{action} clip",
        "duration_s": round(T / max(fps, 1.0), 4),
        "intended_use": intended_use,
        "target_robots": list((robot_clips or {"casbot02_27dof": {}}).keys()),
        "blocks": [{
            "block_id": "b1",
            "kind": "retrieve",
            "action": action,
            "query": text or action,
            "duration_s": [round(T / max(fps, 1.0), 3), round(T / max(fps, 1.0), 3)],
        }],
    })

    robots_manifest: dict[str, Any] = {}
    with closing(_db_connect(root)) as db:
        h_rev = ar.create_derived_anchor_revision(
            db, root,
            artifact_id=f"program:{program_id}:human",
            kind="human",
            blob_bytes=h_bytes,
            op_kind="source",
            parents=[],
            fps=fps,
            n_frames=T,
            origin_rights_policy=pol,
            verdict=h_verdict,
        )
        for r_id, rc in (robot_clips or {}).items():
            q = np.ascontiguousarray(np.asarray(rc["qpos"], dtype=np.float64))
            r_fps = float(rc.get("fps", fps))
            r_jn = list(rc.get("joint_names") or [])
            r_bytes = _serialize_robot_npz_bytes(q, r_fps, r_jn, {"robot": r_id})
            r_sha, r_rel = ar.write_cas_blob(root, r_bytes, ext=".npz")
            r_v = rc.get("verdict") or mv.verify_robot_arrays(q, r_fps, r_id, r_sha, joint_names=r_jn or None, max_level="L2")
            r_rev = ar.create_derived_anchor_revision(
                db, root,
                artifact_id=f"program:{program_id}:{r_id}",
                kind="retarget",
                blob_bytes=r_bytes,
                op_kind="retarget",
                parents=[(int(h_rev["id"]), "human_source")],
                robot=r_id,
                fps=r_fps,
                n_frames=len(q),
                checkpoint_policies=[rp.resolve_checkpoint_policy(f"eido_{r_id}")],
                verdict=r_v,
            )
            robots_manifest[r_id] = {
                "revision_id": int(r_rev["id"]),
                "eido_blob_relpath": r_rel,
                "final_blob_relpath": r_rel,
                "final_blob_sha256": r_sha,
                "canonical_qpos_sha256": _sha256(np.ascontiguousarray(q, dtype=np.float64).tobytes()),
                "eido_checkpoint_sha256": str(rc.get("eido_checkpoint_sha256") or ""),
                "joint_names": r_jn,
                "verdict": r_v,
                "fidelity": None,
                "repair_outcome": "NOOP",
            }

        exec_id = f"exec_{_sha256(f'{program_id}:{h_sha}:{time.time_ns()}'.encode())[:16]}"
        blk_src_ref = dict(source_ref or {"collection_id": "legacy", "item_id": program_id, "trim": [0, T]})
        manifest: dict[str, Any] = {
            "schema": EXECUTION_SCHEMA,
            "execution_id": exec_id,
            "program_id": program_id,
            "revision_id": int(h_rev["id"]),
            "parent_revision_id": None,
            "generation": 1,
            "program_hash": prog["program_hash"],
            "source_key": str(source_key or ""),
            "timebase": {"num": int(round(fps)), "den": 1},
            "frame_count": T,
            "intended_use": intended_use,
            "target_robots": list(prog["target_robots"]),
            "versions": {
                "compiler": COMPILER_VERSION,
                "executor": mpe.EXECUTOR_VERSION,
                "verdict": mv.VERDICT_VERSION,
                "repair": mr.REPAIR_VERSION,
            },
            "program_spec": prog,
            "blocks": [{
                "block_id": "b1",
                "spec_hash": _sha256(json.dumps(prog["blocks"][0], sort_keys=True).encode()),
                "kind": "retrieve",
                "action": action,
                "frame_range": [0, T],
                "time_offset": 0,
                "source_ref": blk_src_ref,
                "local_segment_blob": {"relpath": h_rel, "sha256": h_sha},
                "anchor_se2": {"dx": 0.0, "dz": 0.0, "dyaw_rad": 0.0},
                "rights_policy": pol,
            }],
            "seams": [],
            "human": {
                "revision_id": int(h_rev["id"]),
                "blob_relpath": h_rel,
                "blob_sha256": h_sha,
                "canonical_samples_sha256": _canonical_human_bytes(human_clip).hex(),
                "verdict": h_verdict,
            },
            "robots": robots_manifest,
            "rights_meet": pol,
            "reused_blocks": [],
            "recompiled_blocks": ["b1"],
        }
        manifest["digest"] = _build_digest_v1(manifest)
        saved = ar.commit_program_execution_cas(
            db,
            program_id=program_id,
            new_execution_id=exec_id,
            new_revision_id=int(h_rev["id"]),
            new_manifest=manifest,
            base_revision_id=None,
            expected_generation=0,
            owner=own,
        )
        return saved


def _deterministic_program_id(owner: str, src_key: str) -> str:
    return f"mp_{_sha256(f'{owner}:{src_key}'.encode('utf-8'))[:16]}"


def _lookup_source_metadata(
    store_root: Path,
    *,
    source_kind: str,
    motion_id: str = "",
    collection_id: str = "",
    item_id: str = "",
    intended_use: str = "research",
    owner: str = "",
    is_admin: bool = False,
    store: Any = None,
) -> dict[str, Any]:
    """Strictly read-only lookup of a motion or public_item source and its rights policy."""
    sk = str(source_kind or "").strip().lower()
    src_key = _source_key(sk, motion_id=motion_id, collection_id=collection_id, item_id=item_id)
    if sk == "public_item":
        db = _db_connect_ro(store_root)
        if db is None:
            raise PatchError(404, "NOT_FOUND", "Public item not found")
        with closing(db):
            cols_exists = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='public_collections'").fetchone()
            if not cols_exists:
                raise PatchError(404, "NOT_FOUND", "Public collections unavailable")
            col_r = db.execute("SELECT * FROM public_collections WHERE id=?", (collection_id,)).fetchone()
            if col_r is None:
                raise PatchError(404, "NOT_FOUND", "Public item not found")
            col_d = dict(col_r)
            if not col_d.get("published") and not is_admin:
                raise PatchError(404, "NOT_FOUND", "Public item not found")
            it_r = db.execute("SELECT * FROM public_collection_items WHERE collection_id=? AND item_id=?", (collection_id, item_id)).fetchone()
            if it_r is None:
                raise PatchError(404, "NOT_FOUND", "Public item not found")
            it_d = dict(it_r)
        pol = rp.resolve_collection_policy(col_d)
        ok_r, r_rsn = rp.allows_action(pol, "derive", intended_use)
        return {
            "source_kind": "public_item",
            "source_key": src_key,
            "collection_id": collection_id,
            "item_id": item_id,
            "motion_id": str(it_d.get("motion_id") or ""),
            "source_relpath": str(it_d.get("source_relpath") or ""),
            "title": str(it_d.get("title") or item_id),
            "rights_policy": pol,
            "derive_allowed": bool(ok_r),
            "deny_reason": "" if ok_r else str(r_rsn),
            "source_ref": {"collection_id": collection_id, "item_id": item_id},
        }

    # source_kind == "motion"
    pol = rp.resolve_collection_policy({"id": "kinora_owned", "license": "CC0-1.0"})
    if store is not None and hasattr(store, "load_motion"):
        try:
            rec = store.load_motion(motion_id)
        except Exception:
            rec = None
        if rec is None:
            raise PatchError(404, "NOT_FOUND", "Motion not found")
        rec_owner = str(rec.get("owner") or "")
        if rec_owner and rec_owner != owner and not is_admin:
            raise PatchError(404, "NOT_FOUND", "Motion not found")
        title = str(rec.get("text") or rec.get("label") or motion_id)
        if isinstance(rec.get("rights_policy"), dict):
            pol = dict(rec["rights_policy"])
    else:
        # Check DB/filesystem fallback without writing anything
        db_ro = _db_connect_ro(store_root)
        if db_ro is not None:
            with closing(db_ro):
                mo_tbl = db_ro.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='motion_owners'").fetchone()
                if mo_tbl:
                    mo_row = db_ro.execute("SELECT username FROM motion_owners WHERE motion_id=?", (motion_id,)).fetchone()
                    if mo_row is not None and str(mo_row[0] or "") and str(mo_row[0]) != owner and not is_admin:
                        raise PatchError(404, "NOT_FOUND", "Motion not found")
        title = motion_id
        npz_cand = (store_root / "motions" / f"{motion_id}.npz").resolve()
        if not npz_cand.is_file():
            # Also check review/motions/<id>/motion.npz
            alt = (store_root / "review" / "motions" / motion_id / "motion.npz").resolve()
            if not alt.is_file():
                raise PatchError(404, "NOT_FOUND", "Motion not found")
    ok_r, r_rsn = rp.allows_action(pol, "derive", intended_use)
    return {
        "source_kind": "motion",
        "source_key": src_key,
        "motion_id": motion_id,
        "collection_id": "",
        "item_id": "",
        "source_relpath": "",
        "title": title,
        "rights_policy": pol,
        "derive_allowed": bool(ok_r),
        "deny_reason": "" if ok_r else str(r_rsn),
        "source_ref": {"collection_id": "motion", "item_id": motion_id},
    }


def resolve_motion_program(
    store_root: Path | str,
    *,
    source_kind: str,
    motion_id: str = "",
    collection_id: str = "",
    item_id: str = "",
    robot: str = "casbot02_27dof",
    intended_use: str = "research",
    owner: str = "",
    is_admin: bool = False,
    store: Any = None,
) -> dict[str, Any]:
    """Strictly read-only check ("Resolve on Open") with ZERO DB writes."""
    own = _require_owner(owner)
    root = Path(store_root).resolve()
    info = _lookup_source_metadata(
        root,
        source_kind=source_kind,
        motion_id=motion_id,
        collection_id=collection_id,
        item_id=item_id,
        intended_use=intended_use,
        owner=own,
        is_admin=is_admin,
        store=store,
    )
    prog_id = _deterministic_program_id(own, info["source_key"])
    head = None
    db = _db_connect_ro(root)
    if db is not None:
        with closing(db):
            tbl = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='program_executions'").fetchone()
            if tbl:
                cand = ar.get_program_head(db, prog_id)
                if cand is not None and str(cand.get("owner") or "") == own:
                    head = cand
    _ = robot
    if head is not None:
        m = head.get("manifest") or {}
        return {
            "ok": True,
            "patchable": bool(info["derive_allowed"]),
            "program_id": head["program_id"],
            "revision_id": head["revision_id"],
            "generation": head["generation"],
            "rights_policy": m.get("rights_meet") or info["rights_policy"],
            "digest": m.get("digest") or None,
            "source_key": info["source_key"],
            "deny_reason": info["deny_reason"],
        }
    return {
        "ok": True,
        "patchable": bool(info["derive_allowed"]),
        "program_id": None,
        "revision_id": None,
        "generation": None,
        "rights_policy": info["rights_policy"],
        "digest": None,
        "source_key": info["source_key"],
        "deny_reason": info["deny_reason"],
    }


def onboard_motion_program(
    store_root: Path | str,
    payload: dict[str, Any],
    *,
    owner: str = "",
    is_admin: bool = False,
    store: Any = None,
    retarget_fn: Callable[[dict[str, Any], str], dict[str, Any]] | None = None,
    load_clip_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Idempotently resolve existing `(owner, source_key)` HEAD or onboard via EIDO retarget.

    NEVER accepts arbitrary file paths or client-supplied `owner`.
    """
    own = _require_owner(owner)
    root = Path(store_root).resolve()
    source_kind = str(payload.get("source_kind") or "").strip().lower()
    motion_id = str(payload.get("motion_id") or "").strip()
    collection_id = str(payload.get("collection_id") or "").strip()
    item_id = str(payload.get("item_id") or "").strip()
    robot = str(payload.get("robot") or "casbot02_27dof").strip()
    intended_use = str(payload.get("intended_use") or "research").strip().lower()

    info = _lookup_source_metadata(
        root,
        source_kind=source_kind,
        motion_id=motion_id,
        collection_id=collection_id,
        item_id=item_id,
        intended_use=intended_use,
        owner=own,
        is_admin=is_admin,
        store=store,
    )
    if not info["derive_allowed"]:
        raise PatchError(403, "RIGHTS_DENIED", f"Source denied for {intended_use}: {info['deny_reason']}")

    prog_id = _deterministic_program_id(own, info["source_key"])
    try:
        with closing(_db_connect(root)) as db:
            existing = ar.get_program_head(db, prog_id)
            if existing is not None and str(existing.get("owner") or "") == own:
                m = existing.get("manifest") or {}
                return {
                    "ok": True,
                    "created": False,
                    "program_id": existing["program_id"],
                    "execution_id": existing["execution_id"],
                    "revision_id": existing["revision_id"],
                    "generation": existing["generation"],
                    "manifest_sha256": existing["manifest_sha256"],
                    "rights_policy": m.get("rights_meet") or info["rights_policy"],
                    "digest": m.get("digest") or {},
                    "source_key": info["source_key"],
                }
            if existing is not None and str(existing.get("owner") or "") != own:
                raise PatchError(404, "NOT_FOUND", "Program not found")
    except sqlite3.OperationalError as exc:
        if _is_sqlite_busy(exc):
            raise PatchError(503, "TRANSIENT_DB_BUSY", "Database busy, retry shortly") from exc
        raise

    # Load human clip strictly from server-resolved source record (never arbitrary paths)
    if load_clip_fn is not None:
        human_clip = load_clip_fn(info)
    elif source_kind == "public_item":
        if info["source_relpath"]:
            human_clip = mpe._load_item_human_clip(root, info["source_relpath"])
        elif info["motion_id"] and store is not None and hasattr(store, "load_motion"):
            rec = store.load_motion(info["motion_id"])
            human_clip = dict(rec["motion"])
        else:
            raise PatchError(422, "LOCKED_ARTIFACT_MISSING", "Public item has no human source NPZ")
    else:
        if store is not None and hasattr(store, "load_motion"):
            rec = store.load_motion(motion_id)
            human_clip = dict(rec["motion"])
        else:
            cand = (root / "motions" / f"{motion_id}.npz").resolve()
            if not cand.is_file():
                cand = (root / "review" / "motions" / motion_id / "motion.npz").resolve()
            if not cand.is_file():
                raise PatchError(404, "NOT_FOUND", "Motion source file not found")
            human_clip = _load_human_npz_bytes(cand.read_bytes())

    rt = retarget_fn(human_clip, robot) if retarget_fn is not None else mpe.eido_retarget_human(human_clip, robot, job_id=f"onboard_{prog_id}")
    robot_clips = {
        robot: {
            "qpos": rt["qpos"],
            "fps": rt.get("fps", float(human_clip.get("fps", DEFAULT_FPS))),
            "joint_names": list(rt.get("joint_names") or []),
            "eido_checkpoint_sha256": str(rt.get("eido_checkpoint_sha256") or ""),
        }
    }
    try:
        saved = onboard_legacy_clip(
            root,
            program_id=prog_id,
            human_clip=human_clip,
            robot_clips=robot_clips,
            action="generic",
            text=info["title"],
            intended_use=intended_use,
            owner=own,
            rights_policy=info["rights_policy"],
            source_key=info["source_key"],
            source_ref=info["source_ref"],
        )
    except ar.ProgramVersionConflict:
        # Concurrent onboard won the race — return the winning HEAD idempotently!
        with closing(_db_connect(root)) as db:
            existing = ar.get_program_head(db, prog_id)
            if existing is None or str(existing.get("owner") or "") != own:
                raise PatchError(404, "NOT_FOUND", "Program not found")
            saved = existing
    except sqlite3.OperationalError as exc:
        if _is_sqlite_busy(exc):
            raise PatchError(503, "TRANSIENT_DB_BUSY", "Database busy, retry shortly") from exc
        raise

    m = saved.get("manifest") or {}
    return {
        "ok": True,
        "created": True,
        "program_id": saved["program_id"],
        "execution_id": saved["execution_id"],
        "revision_id": saved["revision_id"],
        "generation": saved["generation"],
        "manifest_sha256": saved["manifest_sha256"],
        "rights_policy": m.get("rights_meet") or info["rights_policy"],
        "digest": m.get("digest") or {},
        "source_key": info["source_key"],
    }


# ---------------- 1. Propose (Deterministic First; Optional Bounded LLM) ----------------

def propose_motion_program(
    store_root: Path | str,
    payload: dict[str, Any],
    *,
    owner: str = "",
) -> dict[str, Any]:
    """Parse natural-language instruction + frame selection -> typed P1 patch ops."""
    own = _require_owner(owner)
    instruction = str(payload.get("instruction") or "").strip()
    if not instruction:
        raise PatchError(400, "INVALID_PATCH", "instruction is required")
    program_id = str(payload.get("program_id") or "").strip()
    sel = payload.get("selection") or []
    preserve_mode = str(payload.get("preserve_mode") or "local").strip().lower()
    if preserve_mode not in VALID_PRESERVE_MODES:
        preserve_mode = "local"
    allow_llm = bool(payload.get("allow_hosted_llm", False))
    intended_use = str(payload.get("intended_use") or "research").strip().lower()

    head_manifest: dict[str, Any] = {}
    if program_id:
        with closing(_db_connect(store_root)) as db:
            head = ar.get_program_head(db, program_id)
            if head is not None and str(head.get("owner") or "") == own:
                head_manifest = head["manifest"]
                intended_use = str(head_manifest.get("intended_use") or intended_use)

    # Deterministic parser first (0 tokens!) — strictly 4 real trajectory-transforming ops
    low = instruction.lower()
    ops: list[dict[str, Any]] = []
    llm_usage = {"called": False, "tokens": 0, "model": None}

    # Check explicit source replacement
    if payload.get("collection_id") and payload.get("item_id"):
        ops.append({
            "op": "replace_source",
            "selection": list(sel) if len(sel) == 2 else None,
            "collection_id": str(payload["collection_id"]),
            "item_id": str(payload["item_id"]),
        })
    elif any(k in low for k in ("faster", "slower", "speed", "快点", "慢点", "加速", "减速")):
        scale = 1.35 if any(k in low for k in ("faster", "speed up", "快", "加速")) else 0.72
        ops.append({"op": "set_tempo", "selection": list(sel) if len(sel) == 2 else None, "speed_scale": scale})
    elif any(k in low for k in ("waypoint", "to (", "move to", "heading", "朝向", "走到")):
        m_xy = re.search(r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)", instruction)
        m_deg = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:deg|degree|degrees|度)", instruction, re.I)
        wp = [float(m_xy.group(1)), float(m_xy.group(2))] if m_xy else [1.0, 0.0]
        hd = float(m_deg.group(1)) if m_deg else 0.0
        ops.append({"op": "set_spatial_pin", "selection": list(sel) if len(sel) == 2 else None, "waypoint_xz_m": wp, "heading_deg": hd})
    else:
        parsed = mi.parse_text_to_intent(instruction, duration_s=3.0, intended_use=intended_use, allow_hosted_llm=False)
        phs = parsed.get("phases") or []
        action = str(phs[0]["action"]) if phs else "generic"
        query = str(phs[0]["text"]) if phs else instruction[:200]
        ops.append({
            "op": "replace_action",
            "selection": list(sel) if len(sel) == 2 else None,
            "action": action,
            "query": query,
            "instruction": instruction[:240],
        })

    # Optional single bounded LLM call ONLY if user explicitly opted in
    if allow_llm:
        api_key = mpe._load_dashscope_key()
        if api_key:
            prog_ctx = head_manifest.get("program_spec") or {"text": instruction, "blocks": [{"block_id": "b1", "kind": "retrieve", "action": ops[0].get("action", "generic"), "query": instruction}]}
            patch_cand, meta_l = mpe._call_hosted_llm_patch(
                prog_ctx, "USER_PROPOSE", instruction, call_idx=0, remaining_tokens=1200,
            )
            llm_usage = {
                "called": bool(meta_l.get("called")),
                "tokens": int(meta_l.get("tokens") or 0),
                "model": meta_l.get("model"),
                "error_kind": meta_l.get("error_kind"),
            }
            if isinstance(patch_cand, dict) and patch_cand.get("op") in ("rewrite_query", "substitute_block_kind"):
                ops[0]["query"] = str(patch_cand.get("query") or ops[0].get("query") or instruction)[:240]

    # Live rights preview
    rights_preview = {
        "intended_use": intended_use,
        "kora2_allowed": intended_use != "commercial",
        "motionbricks_allowed": intended_use != "commercial",
    }
    _ = owner
    return {
        "ok": True,
        "program_id": program_id,
        "selection": list(sel) if len(sel) == 2 else None,
        "preserve_mode": preserve_mode,
        "ops": ops,
        "rights_preview": rights_preview,
        "llm_usage": llm_usage,
        "requires_confirmation": True,
    }


# ---------------- 2. Incremental Patch (Sync Preview) ----------------

def _read_cas_verified(store_root: Path, relpath: str, expected_sha256: str) -> bytes:
    """Read immutable CAS blob and verify SHA-256; raise `LOCKED_ARTIFACT_MISSING` on drift/absence."""
    full = (store_root / "review" / "cas_blobs" / relpath).resolve()
    if not full.is_file():
        raise PatchError(422, "LOCKED_ARTIFACT_MISSING", f"Locked blob missing on disk: {relpath}")
    data = full.read_bytes()
    actual = _sha256(data)
    if expected_sha256 and actual != expected_sha256:
        raise PatchError(422, "LOCKED_ARTIFACT_MISSING", f"Locked blob SHA mismatch: {relpath}")
    return data


def patch_motion_program(
    store_root: Path | str,
    payload: dict[str, Any],
    *,
    owner: str = "",
    retrieve_fn: Callable[[dict[str, Any], str, list[str]], list[dict[str, Any]]] | None = None,
    load_clip_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    retarget_fn: Callable[[dict[str, Any], str], dict[str, Any]] | None = None,
    model_loader_fn: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Execute incremental `patch_program` -> immutable preview `pv_<hex16>` (NEVER advances HEAD!)."""
    t0 = time.perf_counter()
    root = Path(store_root).resolve()
    own = _require_owner(owner)

    program_id = str(payload.get("program_id") or "").strip()
    if not program_id:
        raise PatchError(400, "INVALID_PATCH", "program_id is required")
    base_rev_id = int(payload.get("base_revision_id") or 0)
    expected_gen = int(payload.get("expected_generation") or 0)
    sel_raw = payload.get("selection")
    preserve_mode = str(payload.get("preserve_mode") or "world").strip().lower()
    ops_raw = payload.get("ops")
    if not isinstance(ops_raw, list) or len(ops_raw) == 0:
        raise PatchError(422, "EMPTY_PATCH", "ops must contain exactly one supported patch operation")
    if len(ops_raw) > 1:
        raise PatchError(422, "MULTI_OP_NOT_SUPPORTED", f"Only single-op patches are supported (got {len(ops_raw)} ops)")
    ops = list(ops_raw)
    op_d = ops[0]
    if not isinstance(op_d, dict):
        raise PatchError(422, "UNSUPPORTED_PATCH_OP", "Patch op must be an object")
    op_name_chk = str(op_d.get("op") or "").strip().lower()
    if op_name_chk not in VALID_PATCH_OPS:
        raise PatchError(422, "UNSUPPORTED_PATCH_OP", f"Unsupported patch op: {op_name_chk}. Supported: {sorted(VALID_PATCH_OPS)}")
    for forbidden in ("intended_use", "rights_policy", "verifier_thresholds", "allow_hosted_llm"):
        if forbidden in op_d:
            raise PatchError(422, "UNSUPPORTED_PATCH_OP", f"Patch op is forbidden from mutating {forbidden}")

    target_robots_override = payload.get("target_robots")
    idem_key = str(payload.get("idempotency_key") or "").strip()
    if idem_key:
        with _IDEMPOTENCY_LOCK:
            cached = _IDEMPOTENCY_MEMO.get((own, program_id, idem_key))
            if cached is not None:
                return cached

    is_admin = bool(payload.get("_is_admin", False))
    try:
        with closing(_db_connect(root)) as db:
            head = ar.get_program_head(db, program_id)
            if head is None or str(head.get("owner") or "") != own:
                raise PatchError(404, "NOT_FOUND", f"Program not found: {program_id}")
            if expected_gen and int(head["generation"]) != expected_gen:
                raise PatchError(
                    409, "VERSION_CONFLICT",
                    f"Expected generation {expected_gen}, current {head['generation']}",
                    extra={
                        "expected_generation": expected_gen,
                        "current_generation": int(head["generation"]),
                        "current_revision_id": head["revision_id"],
                        "changed_blocks": (head["manifest"].get("recompiled_blocks") or []),
                    },
                )
            if base_rev_id and head["revision_id"] is not None and int(head["revision_id"]) != base_rev_id:
                raise PatchError(
                    409, "VERSION_CONFLICT",
                    f"Expected revision {base_rev_id}, current {head['revision_id']}",
                    extra={
                        "expected_generation": expected_gen or int(head["generation"]),
                        "current_generation": int(head["generation"]),
                        "current_revision_id": head["revision_id"],
                        "changed_blocks": (head["manifest"].get("recompiled_blocks") or []),
                    },
                )
            base_manifest = copy.deepcopy(head["manifest"])
            base_exec_id = head["execution_id"]
            base_gen = int(head["generation"])
            base_rev_actual = head["revision_id"]
    except sqlite3.OperationalError as exc:
        if _is_sqlite_busy(exc):
            raise PatchError(503, "TRANSIENT_DB_BUSY", "Database busy, retry shortly") from exc
        raise

    T = int(base_manifest["frame_count"])
    fps = float((base_manifest.get("timebase") or {}).get("num", 30)) / max(1.0, float((base_manifest.get("timebase") or {}).get("den", 1)))
    raw_purpose = payload.get("intended_use")
    if raw_purpose is not None and str(raw_purpose).strip():
        purpose = str(raw_purpose).strip().lower()
    else:
        purpose = str(base_manifest.get("intended_use") or "research").strip().lower()
    if purpose not in rp.VALID_PURPOSES:
        raise PatchError(400, "INVALID_PATCH", f"Invalid intended_use: {purpose}")
    target_robots = list(target_robots_override or base_manifest.get("target_robots") or ["casbot02_27dof"])

    # Derive selection from explicit payload or first op
    if isinstance(sel_raw, (list, tuple)) and len(sel_raw) == 2:
        selection = (int(sel_raw[0]), int(sel_raw[1]))
    else:
        first_sel = ops[0].get("selection")
        if isinstance(first_sel, (list, tuple)) and len(first_sel) == 2:
            selection = (int(first_sel[0]), int(first_sel[1]))
        else:
            # Resolve by block_id or seam_id
            bid = ops[0].get("block_id")
            sid = ops[0].get("seam_id")
            matched = None
            if bid:
                for b in base_manifest.get("blocks") or []:
                    if b["block_id"] == bid:
                        matched = (int(b["frame_range"][0]), int(b["frame_range"][1]))
                        break
            elif sid:
                for sm in base_manifest.get("seams") or []:
                    if sm["seam_id"] == sid:
                        matched = (int(sm["frame_range"][0]), int(sm["frame_range"][1]))
                        break
            if matched is None:
                raise PatchError(400, "INVALID_PATCH", "selection [start, end) or valid block_id/seam_id is required")
            selection = matched

    s, e = selection
    locks_spec, write_mask = derive_lock_spec(T, selection, preserve_mode)

    # Check lock conflicts: spatial pins under world suffix cannot contradict locked boundary
    op0 = ops[0]
    if op0["op"] == "set_spatial_pin" and preserve_mode == "world" and e < T and (e - s) < 8:
        raise PatchError(
            422, "LOCK_CONFLICT",
            "Spatial pin on short selection conflicts with world-locked suffix; widen selection or switch to local SE(2) mode.",
            extra={"suggested_preserve_mode": "local", "suggested_min_frames": 12},
        )

    # Preflight base verification before EIDO so base failures report distinctly
    h_base_meta = base_manifest["human"]
    h_base_bytes = _read_cas_verified(root, h_base_meta["blob_relpath"], h_base_meta["blob_sha256"])
    h_base = _load_human_npz_bytes(h_base_bytes)
    h_base_verdict_st = str((h_base_meta.get("verdict") or {}).get("status") or "")
    if h_base_verdict_st and h_base_verdict_st != "PASS":
        raise PatchError(
            422, "BASE_VERIFICATION_FAILED",
            f"Base human trajectory failed preflight verification: {h_base_verdict_st}",
            extra={"stage": "human", "base_verdict_status": h_base_verdict_st},
        )
    for r_id_pf in target_robots:
        br_pf = (base_manifest.get("robots") or {}).get(r_id_pf)
        if br_pf is not None:
            r_vst = str((br_pf.get("verdict") or {}).get("status") or "")
            if r_vst and r_vst not in ("PASS", "NOT_EVALUATED"):
                raise PatchError(
                    422, "BASE_VERIFICATION_FAILED",
                    f"Base robot trajectory ({r_id_pf}) failed preflight verification: {r_vst}",
                    extra={"stage": "robot", "robot": r_id_pf, "base_verdict_status": r_vst},
                )

    # Step 2: Dependency invalidation & Human incremental recompile
    t_h0 = time.perf_counter()
    dep = compute_dirty_region(base_manifest.get("blocks") or [], selection)
    new_blocks = dep["partitioned_blocks"]
    reused_blocks = dep["reused_blocks"]
    recompiled_blocks = dep["recompiled_blocks"]

    # Collect rights policies of reused blocks + new segment
    parent_policies: list[dict[str, Any]] = []
    for b in new_blocks:
        if b["block_id"] in reused_blocks and isinstance(b.get("rights_policy"), dict):
            parent_policies.append(b["rights_policy"])

    # Materialize edited middle `[s, e)` with exact fixed frame count `span = e - s`
    span = e - s
    new_mid_policy = dict(base_manifest.get("rights_meet") or rp.resolve_collection_policy({"id": "cc0_local", "license": "CC0-1.0"}))
    raw_mid: dict[str, Any] | None = None
    op_name = str(op0["op"]).lower()
    pin_frame: int | None = None
    is_interior_world_pin = False

    if op_name == "replace_source":
        cid = str(op0.get("collection_id") or "")
        iid = str(op0.get("item_id") or "")
        if not (cid and iid):
            raise PatchError(400, "INVALID_PATCH", "replace_source requires collection_id and item_id")
        try:
            with closing(_db_connect(root)) as db:
                col_r = db.execute("SELECT * FROM public_collections WHERE id=?", (cid,)).fetchone()
                if col_r is None:
                    raise PatchError(404, "NOT_FOUND", f"Source item not found: {cid}:{iid}")
                col_d = dict(col_r)
                if not col_d.get("published") and not is_admin:
                    raise PatchError(404, "NOT_FOUND", f"Source item not found: {cid}:{iid}")
                pol_s = rp.resolve_collection_policy(col_d)
                ok_s, rsn_s = rp.allows_action(pol_s, "derive", purpose)
                if not ok_s:
                    raise PatchError(403, "RIGHTS_DENIED", f"Source {cid}:{iid} denied for {purpose}: {rsn_s}")
                it_r = db.execute("SELECT * FROM public_collection_items WHERE collection_id=? AND item_id=?", (cid, iid)).fetchone()
                if it_r is None:
                    raise PatchError(404, "NOT_FOUND", f"Source item not found: {cid}:{iid}")
                src_rel = str(it_r["source_relpath"])
        except sqlite3.OperationalError as exc:
            if _is_sqlite_busy(exc):
                raise PatchError(503, "TRANSIENT_DB_BUSY", "Database busy, retry shortly") from exc
            raise
        new_mid_policy = pol_s
        raw_mid = load_clip_fn({"collection_id": cid, "item_id": iid, "source_relpath": src_rel}) if load_clip_fn else mpe._load_item_human_clip(root, src_rel)
    elif op_name == "replace_action":
        q_txt = str(op0.get("query") or op0.get("instruction") or "")
        blk_q = {
            "block_id": "patch_mid",
            "action": str(op0.get("action") or "generic"),
            "query": q_txt,
            "raw_query": q_txt,
            "duration_s": [round(span / max(fps, 1.0) * 0.7, 3), round(span / max(fps, 1.0) * 1.4, 3)],
        }
        cands = retrieve_fn(blk_q, purpose, target_robots) if retrieve_fn else mpe.retrieve_candidates_for_block(root, blk_q, intended_use=purpose, target_robots=target_robots)
        if not cands:
            raise PatchError(422, "NO_ELIGIBLE_PLAN", f"No rights-eligible clip found for action/query '{q_txt}'")
        pick = cands[0]
        new_mid_policy = dict(pick.get("rights_policy") or new_mid_policy)
        ok_p, rsn_p = rp.allows_action(new_mid_policy, "derive", purpose)
        if not ok_p:
            raise PatchError(403, "RIGHTS_DENIED", f"Candidate denied for {purpose}: {rsn_p}")
        raw_mid = load_clip_fn(pick) if load_clip_fn else mpe._load_item_human_clip(root, pick["source_relpath"])
    elif op_name == "set_tempo":
        # Fixed total duration: internally speed up/slow down content inside [s, e) then resample to `span`
        scale = max(0.4, min(2.5, float(op0.get("speed_scale") or 1.0)))
        base_slice = {
            "native_keypoints3d": h_base["native_keypoints3d"][s:e],
            "native_transl": h_base["native_transl"][s:e],
            "fps": np.float32(fps),
        }
        if "smpl_poses" in h_base:
            base_slice["smpl_poses"] = h_base["smpl_poses"][s:e]
        inner_n = max(2, int(round(span / scale)))
        warped = _resample_human_clip_fixed(base_slice, inner_n)
        # Pad/crop symmetrically to exact `span` while keeping endpoint anchored
        if len(warped["native_transl"]) >= span:
            raw_mid = {
                "native_keypoints3d": warped["native_keypoints3d"][:span],
                "native_transl": warped["native_transl"][:span],
                "fps": np.float32(fps),
            }
            if "smpl_poses" in warped:
                raw_mid["smpl_poses"] = warped["smpl_poses"][:span]
        else:
            pad_n = span - len(warped["native_transl"])
            raw_mid = {
                "native_keypoints3d": np.concatenate([warped["native_keypoints3d"], np.repeat(warped["native_keypoints3d"][-1:], pad_n, axis=0)], axis=0),
                "native_transl": np.concatenate([warped["native_transl"], np.repeat(warped["native_transl"][-1:], pad_n, axis=0)], axis=0),
                "fps": np.float32(fps),
            }
            if "smpl_poses" in warped:
                raw_mid["smpl_poses"] = np.concatenate([warped["smpl_poses"], np.repeat(warped["smpl_poses"][-1:], pad_n, axis=0)], axis=0)
    elif op_name == "set_spatial_pin":
        is_interior_world_pin = (preserve_mode == "world" and e < T)
        pin_frame = ((s + e) // 2) if is_interior_world_pin else (e - 1)
        ops[0] = dict(op0, pin_frame=pin_frame)
        raw_mid = {
            "native_keypoints3d": h_base["native_keypoints3d"][s:e].copy(),
            "native_transl": h_base["native_transl"][s:e].copy(),
            "fps": np.float32(fps),
        }
        if "smpl_poses" in h_base:
            raw_mid["smpl_poses"] = h_base["smpl_poses"][s:e].copy()
    else:
        raise PatchError(422, "UNSUPPORTED_PATCH_OP", f"Unsupported patch op: {op_name}")

    parent_policies.append(new_mid_policy)
    rights_meet = rp.meet_rights_policies(parent_policies)
    ok_meet, meet_reason = rp.allows_action(rights_meet, "derive", purpose)
    if not ok_meet:
        raise PatchError(403, "RIGHTS_DENIED", f"Transitive rights meet denied for {purpose}: {meet_reason}")

    # Fit exact fixed duration `span`
    mid_clip = _resample_human_clip_fixed(raw_mid, span)

    # Align start of edited middle to prefix boundary (if prefix exists) using SE(2)
    if s > 0:
        pref_clip = {
            "native_keypoints3d": h_base["native_keypoints3d"][:s],
            "native_transl": h_base["native_transl"][:s],
            "fps": np.float32(fps),
        }
        mid_clip = mpe._se2_align_clip_b_to_a(pref_clip, mid_clip)

    # Apply set_spatial_pin AFTER prefix SE(2) alignment so t_pin lands accurately while boundaries stay anchored
    if op_name == "set_spatial_pin" and pin_frame is not None:
        k_pin = max(0, min(span - 1, pin_frame - s))
        if is_interior_world_pin:
            u_lin = np.linspace(0.0, 1.0, span, dtype=np.float64)
            w_raw = 16.0 * ((u_lin * (1.0 - u_lin)) ** 2)
            w_pin = float(w_raw[k_pin])
            w = (w_raw / w_pin) if w_pin > 1e-9 else w_raw
            w[0] = 0.0
            w[-1] = 0.0
            w[k_pin] = 1.0
        else:
            w = _quintic_smootherstep(np.linspace(0.0, 1.0, span, dtype=np.float64))
            w[0] = 0.0
            w[-1] = 1.0
        if isinstance(op0.get("waypoint_xz_m"), (list, tuple)) and len(op0["waypoint_xz_m"]) == 2:
            wx, wz = float(op0["waypoint_xz_m"][0]), float(op0["waypoint_xz_m"][1])
            dx_pin = wx - float(mid_clip["native_transl"][k_pin, 0])
            dz_pin = wz - float(mid_clip["native_transl"][k_pin, 2])
            _apply_spatial_pin_with_foot_ik(mid_clip, w, dx_pin, dz_pin, fps)
        hd_raw = op0.get("heading_deg")
        if hd_raw is not None:
            try:
                hd_deg = float(hd_raw)
            except (TypeError, ValueError):
                hd_deg = 0.0
            if math.isfinite(hd_deg) and abs(hd_deg) > 1e-6:
                kp_bumped = np.asarray(mid_clip["native_keypoints3d"], dtype=np.float64).copy()
                hd_rad = math.radians(hd_deg)
                for k_i in range(span):
                    wk = float(w[k_i])
                    if abs(wk) > 1e-9:
                        R_y = mpe._rotate_y_matrix(wk * hd_rad)
                        kp_bumped[k_i] = kp_bumped[k_i] @ R_y.T
                mid_clip["native_keypoints3d"] = kp_bumped.astype(np.float32)

    # Assemble canonical human trajectory H' with EXACT byte preservation on locked regions!
    h_kp_new = np.ascontiguousarray(h_base["native_keypoints3d"].copy(), dtype=np.float32)
    h_tr_new = np.ascontiguousarray(h_base["native_transl"].copy(), dtype=np.float32)
    h_kp_new[s:e] = np.asarray(mid_clip["native_keypoints3d"], dtype=np.float32)
    h_tr_new[s:e] = np.asarray(mid_clip["native_transl"], dtype=np.float32)
    h_sp_new = None
    if "smpl_poses" in h_base:
        h_sp_new = np.ascontiguousarray(h_base["smpl_poses"].copy(), dtype=np.float32)
        if "smpl_poses" in mid_clip:
            h_sp_new[s:e] = np.asarray(mid_clip["smpl_poses"], dtype=np.float32)

    # Smooth human seam transitions strictly inside writable region [s, e)
    h_blend_w = max(1, min(6, span // 3))
    if s > 0:
        u = _quintic_smootherstep(np.linspace(0.0, 1.0, h_blend_w + 2)[1:-1])
        for k in range(h_blend_w):
            f = s + k
            wk = float(u[k])
            h_kp_new[f] = ((1.0 - wk) * h_kp_new[s - 1] + wk * h_kp_new[f]).astype(np.float32)
            h_tr_new[f] = ((1.0 - wk) * h_tr_new[s - 1] + wk * h_tr_new[f]).astype(np.float32)

    # Handle suffix lock (ALWAYS world-exact prefix; suffix is world-exact OR single rigid SE(2))
    human_se2_shift: dict[str, float] | None = None
    locks_for_human = copy.deepcopy(locks_spec)
    if e < T:
        if preserve_mode == "world":
            # Smooth right boundary inside [e - h_blend_w, e)
            u = _quintic_smootherstep(np.linspace(0.0, 1.0, h_blend_w + 2)[1:-1])
            for k in range(h_blend_w):
                f = e - h_blend_w + k
                wk = float(u[k])
                h_kp_new[f] = ((1.0 - wk) * h_kp_new[f] + wk * h_kp_new[e]).astype(np.float32)
                h_tr_new[f] = ((1.0 - wk) * h_tr_new[f] + wk * h_tr_new[e]).astype(np.float32)
            # Reassert EXACT canonical bytes on locked suffix
            h_kp_new[e:] = h_base["native_keypoints3d"][e:]
            h_tr_new[e:] = h_base["native_transl"][e:]
            if h_sp_new is not None:
                h_sp_new[e:] = h_base["smpl_poses"][e:]
        else:
            suf_base = {
                "native_keypoints3d": h_base["native_keypoints3d"][e:],
                "native_transl": h_base["native_transl"][e:],
                "fps": np.float32(fps),
            }
            if "smpl_poses" in h_base:
                suf_base["smpl_poses"] = h_base["smpl_poses"][e:]
            tgt_xz = (float(h_tr_new[e - 1, 0]), float(h_tr_new[e - 1, 2]))
            tgt_yaw = _compute_human_yaw_yup({"native_keypoints3d": h_kp_new}, e - 1)
            suf_reloc, human_se2_shift = _apply_se2_human_suffix(suf_base, tgt_xz, tgt_yaw)
            h_kp_new[e:] = suf_reloc["native_keypoints3d"]
            h_tr_new[e:] = suf_reloc["native_transl"]
            if h_sp_new is not None and "smpl_poses" in suf_reloc:
                h_sp_new[e:] = suf_reloc["smpl_poses"]
            for lk in locks_for_human:
                if lk.get("role") == "suffix":
                    lk["local_se2"] = human_se2_shift

    # Reassert EXACT canonical bytes on prefix (always world-exact)
    if s > 0:
        h_kp_new[:s] = h_base["native_keypoints3d"][:s]
        h_tr_new[:s] = h_base["native_transl"][:s]
        if h_sp_new is not None:
            h_sp_new[:s] = h_base["smpl_poses"][:s]

    human_cand: dict[str, Any] = {
        "native_keypoints3d": np.ascontiguousarray(h_kp_new, dtype=np.float32),
        "native_transl": np.ascontiguousarray(h_tr_new, dtype=np.float32),
        "fps": np.float32(fps),
    }
    if h_sp_new is not None:
        human_cand["smpl_poses"] = np.ascontiguousarray(h_sp_new, dtype=np.float32)

    # Serialize -> reload round-trip -> EXACT human lock verification + L1 verdict
    h_new_bytes = _serialize_human_npz_bytes(human_cand)
    h_new_sha, h_new_rel = ar.write_cas_blob(root, h_new_bytes, ext=".npz")
    h_reloaded = _load_human_npz_bytes(h_new_bytes)
    h_lock_check = fc.check_locked_preservation(h_base, h_reloaded, locks_for_human, kind="human")
    h_verdict = mv.verify_human_arrays(
        np.asarray(h_reloaded["native_keypoints3d"], dtype=np.float64),
        np.asarray(h_reloaded["native_transl"], dtype=np.float64),
        fps, h_new_sha, max_level="L1",
    )
    human_compile_ms = round((time.perf_counter() - t_h0) * 1000.0, 2)

    # Step 3: Robot-space reconciliation & global verification per target robot
    t_e0 = time.perf_counter()
    src_stance = mpe.derive_human_source_stance_mask(h_reloaded)
    robots_out: dict[str, Any] = {}
    all_robots_committable = True
    blocked_reason = ""
    eido_total_ms = 0.0

    for r_id in target_robots:
        t_r0 = time.perf_counter()
        if retarget_fn is not None:
            rt = retarget_fn(h_reloaded, r_id)
        else:
            rt = mpe.eido_retarget_human(h_reloaded, r_id, job_id=f"patch_{program_id}_{r_id}")
        eido_total_ms += (time.perf_counter() - t_r0) * 1000.0

        q_eido = np.ascontiguousarray(np.asarray(rt["qpos"], dtype=np.float64))
        r_fps = float(rt.get("fps", fps))
        r_jn = list(rt.get("joint_names") or [])

        # Base robot final blob (if present in base manifest)
        base_r_meta = (base_manifest.get("robots") or {}).get(r_id)
        if base_r_meta is not None:
            q_base_bytes = _read_cas_verified(root, base_r_meta["final_blob_relpath"], base_r_meta["final_blob_sha256"])
            q_base, _, base_jn, _ = _load_robot_npz_bytes(q_base_bytes)
            if not r_jn:
                r_jn = base_jn
        else:
            q_base = q_eido.copy()

        # Load MuJoCo model once for halo sweep
        r_model = None
        if model_loader_fn is not None:
            r_model = model_loader_fn(r_id)
        else:
            try:
                import mujoco
                from retarget_robots import model_path
                r_model = mujoco.MjModel.from_xml_path(str(model_path(r_id)))
            except Exception:
                r_model = None

        # Sweep writable halos [4, 6, 8, 10] strictly inside [s, e)
        best_res: dict[str, Any] | None = None
        halo_trials: list[dict[str, Any]] = []
        for hw in HALO_SWEEP:
            if hw > max(1, span // 2) and halo_trials:
                continue
            res_h = _reconcile_robot_boundary(
                q_base, q_eido, selection, preserve_mode, hw,
                fps=r_fps, robot=r_id, joint_names=r_jn,
                write_mask=write_mask, source_stance_mask=src_stance, model=r_model,
            )
            halo_trials.append({
                "halo_w": res_h["halo_w"],
                "passed": res_h["passed"],
                "boundary_ok": res_h["boundary_ok"],
                "max_boundary_vel_mps": res_h["max_boundary_vel_mps"],
                "verdict": res_h["verdict"]["status"],
                "locks_exact": res_h["lock_check"]["exact"],
            })
            if best_res is None or (int(res_h["passed"]), int(res_h["boundary_ok"]), -res_h["max_boundary_vel_mps"]) > (
                int(best_res["passed"]), int(best_res["boundary_ok"]), -best_res["max_boundary_vel_mps"]
            ):
                best_res = res_h
            if res_h["passed"]:
                break

        assert best_res is not None
        r_fin_sha, r_fin_rel = ar.write_cas_blob(root, best_res["npz_bytes"], ext=".npz")
        eido_bytes = _serialize_robot_npz_bytes(q_eido, r_fps, r_jn, {"robot": r_id, "stage": "eido_raw"})
        _, r_eido_rel = ar.write_cas_blob(root, eido_bytes, ext=".npz")

        if not (best_res["passed"] and best_res["lock_check"]["exact"] and best_res["locked_write_attempts"] == 0):
            all_robots_committable = False
            if not blocked_reason:
                if not best_res["boundary_ok"]:
                    blocked_reason = "LOCK_BOUNDARY_INFEASIBLE"
                else:
                    blocked_reason = "PATCH_VERIFICATION_FAILED"

        robots_out[r_id] = {
            "revision_id": None,
            "eido_blob_relpath": r_eido_rel,
            "final_blob_relpath": r_fin_rel,
            "final_blob_sha256": r_fin_sha,
            "canonical_qpos_sha256": _sha256(np.ascontiguousarray(best_res["qpos"], dtype=np.float64).tobytes()),
            "eido_checkpoint_sha256": str(rt.get("eido_checkpoint_sha256") or ""),
            "joint_names": best_res["joint_names"],
            "verdict": best_res["verdict"],
            "base_verdict_status": (base_r_meta.get("verdict") or {}).get("status", "NOT_EVALUATED") if base_r_meta else "NOT_EVALUATED",
            "fidelity": None,
            "repair_outcome": best_res["repair_outcome"],
            "lock_check": best_res["lock_check"],
            "locked_write_attempts": best_res["locked_write_attempts"],
            "selected_halo_w": best_res["halo_w"],
            "max_boundary_vel_mps": best_res["max_boundary_vel_mps"],
            "se2_shift": best_res["se2_shift"],
            "halo_trials": halo_trials,
        }

    # Update seams list
    new_seams: list[dict[str, Any]] = []
    for i in range(len(new_blocks) - 1):
        b0, b1 = new_blocks[i], new_blocks[i + 1]
        cut = int(b0["frame_range"][1])
        new_seams.append({
            "seam_id": f"s{i + 1}",
            "from_block": b0["block_id"],
            "to_block": b1["block_id"],
            "method": "quintic_halo_pinned_ridge",
            "frame_range": [max(0, cut - 6), min(T, cut + 6)],
        })

    # Update block actions metadata for recompiled middle
    for b in new_blocks:
        if b["block_id"] in recompiled_blocks:
            if op0.get("action"):
                b["action"] = str(op0["action"])
            if pin_frame is not None:
                b["pin_frame"] = pin_frame

    preview_id = f"pv_{uuid.uuid4().hex[:16]}"
    committable = bool(h_lock_check["exact"] and all_robots_committable and h_verdict["status"] == "PASS")
    if not committable and not blocked_reason:
        blocked_reason = "LOCK_INFEASIBLE" if not h_lock_check["exact"] else "PATCH_VERIFICATION_FAILED"
    new_prog_spec = copy.deepcopy(base_manifest.get("program_spec") or {})
    new_prog_spec["program_hash"] = _sha256(json.dumps({"base": base_manifest["program_hash"], "ops": ops, "sel": list(selection)}, sort_keys=True).encode())

    manifest: dict[str, Any] = {
        "schema": EXECUTION_SCHEMA,
        "execution_id": preview_id,
        "program_id": program_id,
        "revision_id": None,
        "parent_revision_id": base_rev_actual,
        "parent_execution_id": base_exec_id,
        "base_generation": base_gen,
        "generation": base_gen,
        "program_hash": new_prog_spec["program_hash"],
        "timebase": base_manifest["timebase"],
        "frame_count": T,
        "intended_use": purpose,
        "target_robots": target_robots,
        "preserve_mode": preserve_mode,
        "selection": [s, e],
        "ops": ops,
        "versions": {
            "compiler": COMPILER_VERSION,
            "executor": mpe.EXECUTOR_VERSION,
            "verdict": mv.VERDICT_VERSION,
            "repair": mr.REPAIR_VERSION,
        },
        "program_spec": new_prog_spec,
        "blocks": new_blocks,
        "seams": new_seams,
        "human": {
            "revision_id": None,
            "blob_relpath": h_new_rel,
            "blob_sha256": h_new_sha,
            "canonical_samples_sha256": _canonical_human_bytes(h_reloaded).hex(),
            "verdict": h_verdict,
            "lock_check": h_lock_check,
            "se2_shift": human_se2_shift,
        },
        "robots": robots_out,
        "rights_meet": rights_meet,
        "reused_blocks": reused_blocks,
        "recompiled_blocks": recompiled_blocks,
        "committable": committable,
        "blocked_reason": blocked_reason if not committable else "",
        "compile_ms": {
            "human_compile_ms": human_compile_ms,
            "eido_ms": round(eido_total_ms, 2),
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        },
        "llm_usage": {"calls": 0, "tokens": 0},
    }
    prev_viols = (base_manifest.get("digest") or {}).get("violations") or []
    manifest["digest"] = _build_digest_v1(
        manifest,
        changed_range=[s, e],
        locked_ranges=locks_spec,
        prev_violations=prev_viols,
    )

    try:
        with closing(_db_connect(root)) as db:
            saved = ar.save_program_execution(
                db,
                execution_id=preview_id,
                program_id=program_id,
                manifest=manifest,
                status="PREVIEW",
                owner=own,
                idempotency_key=idem_key,
                parent_execution_id=base_exec_id,
                generation=base_gen,
                is_head=False,
                expires_at=time.time() + PREVIEW_TTL_S,
            )
            db.commit()
    except sqlite3.OperationalError as exc:
        if _is_sqlite_busy(exc):
            raise PatchError(503, "TRANSIENT_DB_BUSY", "Database busy, retry shortly") from exc
        raise

    resp = {
        "ok": True,
        "preview_id": preview_id,
        "preview_manifest_hash": saved["manifest_sha256"],
        "program_id": program_id,
        "base_revision_id": base_rev_actual,
        "expected_generation": base_gen,
        "committable": committable,
        "state": "READY" if committable else "BLOCKED",
        "blocked_reason": blocked_reason if not committable else "",
        "suggested_hint": ("Try switching preserve_mode to 'local' or widening the selection by 4-8 frames." if blocked_reason == "LOCK_BOUNDARY_INFEASIBLE" else ""),
        "selection": [s, e],
        "preserve_mode": preserve_mode,
        "reused_blocks": reused_blocks,
        "recompiled_blocks": recompiled_blocks,
        "human_lock_check": h_lock_check,
        "human_verdict": h_verdict["status"],
        "robots": {
            r_id: {
                "verdict_before": rv["base_verdict_status"],
                "verdict_after": rv["verdict"]["status"],
                "locks_exact": rv["lock_check"]["exact"],
                "drifted_frames": rv["lock_check"]["drifted_frames"],
                "max_pos_drift_mm": rv["lock_check"]["max_pos_drift_mm"],
                "max_ang_drift_deg": rv["lock_check"]["max_ang_drift_deg"],
                "locked_write_attempts": rv["locked_write_attempts"],
                "selected_halo_w": rv["selected_halo_w"],
                "max_boundary_vel_mps": rv["max_boundary_vel_mps"],
                "se2_shift": rv["se2_shift"],
                "repair_outcome": rv["repair_outcome"],
            }
            for r_id, rv in robots_out.items()
        },
        "digest": manifest["digest"],
        "compile_ms": manifest["compile_ms"],
        "llm_usage": manifest["llm_usage"],
    }
    if pin_frame is not None:
        resp["pin_frame"] = pin_frame
    if idem_key:
        with _IDEMPOTENCY_LOCK:
            _IDEMPOTENCY_MEMO[(own, program_id, idem_key)] = resp
    return resp


# ---------------- 3. Atomic CAS Commit ----------------

def commit_motion_patch(
    store_root: Path | str,
    payload: dict[str, Any],
    *,
    owner: str = "",
) -> dict[str, Any]:
    """Atomically commit a verified `preview_id` onto HEAD via strict `(owner, base_revision_id, expected_generation)` CAS."""
    root = Path(store_root).resolve()
    own = _require_owner(owner)
    program_id = str(payload.get("program_id") or "").strip()
    preview_id = str(payload.get("preview_id") or "").strip()
    exp_hash = str(payload.get("preview_manifest_hash") or "").strip()
    base_rev_id = payload.get("base_revision_id")
    exp_gen = int(payload.get("expected_generation") or 0)
    idem_key = str(payload.get("idempotency_key") or "").strip()

    if not (program_id and preview_id):
        raise PatchError(400, "INVALID_PATCH", "program_id and preview_id are required")

    try:
        with closing(_db_connect(root)) as db:
            # Persistent SQLite idempotency: lost-ack retry with same (owner, program_id, preview_id, idempotency_key)
            # returns the already-committed revision instead of 409!
            if idem_key:
                prev_commit = ar.get_program_execution_by_idempotency(db, own, program_id, idem_key)
                if prev_commit is not None:
                    prev_m = prev_commit.get("manifest") or {}
                    prev_pv = str(prev_m.get("committed_from_preview_id") or "")
                    if not prev_pv or prev_pv == preview_id:
                        return {
                            "ok": True,
                            "idempotent_replay": True,
                            "execution_id": prev_commit["execution_id"],
                            "program_id": program_id,
                            "revision_id": prev_commit["revision_id"],
                            "generation": prev_commit["generation"],
                            "manifest_sha256": prev_commit["manifest_sha256"],
                            "digest": prev_m.get("digest") or {},
                        }

            pv = ar.get_program_execution(db, preview_id)
            if pv is None or pv["program_id"] != program_id or str(pv.get("owner") or "") != own:
                raise PatchError(404, "NOT_FOUND", f"Preview not found: {preview_id}")
            if pv["expires_at"] and time.time() > float(pv["expires_at"]):
                raise PatchError(410, "PREVIEW_EXPIRED", f"Preview {preview_id} expired")
            if exp_hash and pv["manifest_sha256"] != exp_hash:
                raise PatchError(409, "VERSION_CONFLICT", "preview_manifest_hash mismatch")

            manifest = copy.deepcopy(pv["manifest"])
            if not manifest.get("committable"):
                raise PatchError(422, manifest.get("blocked_reason") or "PATCH_VERIFICATION_FAILED", "Preview is not committable")
            # Recheck rights freshly before commit
            purpose = str(manifest.get("intended_use") or "research")
            ok_r, r_rsn = rp.allows_action(manifest.get("rights_meet") or {}, "derive", purpose)
            if not ok_r:
                raise PatchError(403, "RIGHTS_DENIED", f"Rights denied at commit: {r_rsn}")
            # Verify locked blobs still exist with exact SHA
            h_bytes = _read_cas_verified(root, manifest["human"]["blob_relpath"], manifest["human"]["blob_sha256"])

            new_exec_id = f"exec_{uuid.uuid4().hex[:16]}"
            fps = float((manifest.get("timebase") or {}).get("num", 30)) / max(1.0, float((manifest.get("timebase") or {}).get("den", 1)))
            T = int(manifest["frame_count"])
            manifest["committed_from_preview_id"] = preview_id

            db.execute("BEGIN IMMEDIATE")
            try:
                # Re-check owner & idempotency inside BEGIN IMMEDIATE write lock!
                if idem_key:
                    prev_commit = ar.get_program_execution_by_idempotency(db, own, program_id, idem_key)
                    if prev_commit is not None:
                        prev_m = prev_commit.get("manifest") or {}
                        prev_pv = str(prev_m.get("committed_from_preview_id") or "")
                        if not prev_pv or prev_pv == preview_id:
                            db.rollback()
                            return {
                                "ok": True,
                                "idempotent_replay": True,
                                "execution_id": prev_commit["execution_id"],
                                "program_id": program_id,
                                "revision_id": prev_commit["revision_id"],
                                "generation": prev_commit["generation"],
                                "manifest_sha256": prev_commit["manifest_sha256"],
                                "digest": prev_m.get("digest") or {},
                            }

                head = ar.get_program_head(db, program_id)
                if head is None or str(head.get("owner") or "") != own:
                    db.rollback()
                    raise PatchError(404, "NOT_FOUND", f"Program not found: {program_id}")
                pv_fresh = ar.get_program_execution(db, preview_id)
                if pv_fresh is None or pv_fresh["program_id"] != program_id or str(pv_fresh.get("owner") or "") != own:
                    db.rollback()
                    raise PatchError(404, "NOT_FOUND", f"Preview not found: {preview_id}")

                parent_h_rev_id = int(head["revision_id"]) if head["revision_id"] is not None else None
                cur_gen = int(head["generation"])
                cur_rev = int(head["revision_id"]) if head["revision_id"] is not None else None
                if cur_gen != exp_gen or (base_rev_id is not None and int(base_rev_id) != cur_rev):
                    db.rollback()
                    raise PatchError(
                        409, "VERSION_CONFLICT",
                        f"Version conflict: expected gen={exp_gen}/rev={base_rev_id}, current gen={cur_gen}/rev={cur_rev}",
                        extra={
                            "expected_generation": exp_gen,
                            "current_generation": cur_gen,
                            "current_revision_id": cur_rev,
                            "changed_blocks": (head["manifest"].get("recompiled_blocks") or []),
                        },
                    )
                h_rev = ar.create_derived_anchor_revision(
                    db, root,
                    artifact_id=f"program:{program_id}:human",
                    kind="human",
                    blob_bytes=h_bytes,
                    op_kind="compose",
                    parents=[(parent_h_rev_id, "base")] if parent_h_rev_id else [],
                    fps=fps,
                    n_frames=T,
                    op_params={"preview_id": preview_id, "ops": manifest.get("ops") or [], "selection": manifest.get("selection"), "allow_single_parent": True},
                    origin_rights_policy=manifest.get("rights_meet"),
                    verdict=manifest["human"]["verdict"],
                )
                manifest["human"]["revision_id"] = int(h_rev["id"])
                for r_id, rv in (manifest.get("robots") or {}).items():
                    r_bytes = _read_cas_verified(root, rv["final_blob_relpath"], rv["final_blob_sha256"])
                    r_rev = ar.create_derived_anchor_revision(
                        db, root,
                        artifact_id=f"program:{program_id}:{r_id}",
                        kind="retarget",
                        blob_bytes=r_bytes,
                        op_kind="retarget",
                        parents=[(int(h_rev["id"]), "human_source")],
                        robot=r_id,
                        fps=fps,
                        n_frames=T,
                        checkpoint_policies=[rp.resolve_checkpoint_policy(f"eido_{r_id}")],
                        verdict=rv["verdict"],
                    )
                    rv["revision_id"] = int(r_rev["id"])

                saved = ar.commit_program_execution_cas(
                    db,
                    program_id=program_id,
                    new_execution_id=new_exec_id,
                    new_revision_id=int(h_rev["id"]),
                    new_manifest=manifest,
                    base_revision_id=int(base_rev_id) if base_rev_id is not None else cur_rev,
                    expected_generation=exp_gen,
                    owner=own,
                    idempotency_key=idem_key,
                    parent_execution_id=head["execution_id"],
                    mark_preview_id=preview_id,
                )
                db.commit()
            except ar.ProgramNotFound:
                if db.in_transaction:
                    db.rollback()
                raise PatchError(404, "NOT_FOUND", f"Program not found: {program_id}")
            except ar.ProgramVersionConflict as exc:
                if db.in_transaction:
                    db.rollback()
                raise PatchError(
                    409, "VERSION_CONFLICT", str(exc),
                    extra={
                        "expected_generation": exc.expected_generation,
                        "current_generation": exc.current_generation,
                        "current_revision_id": exc.current_revision_id,
                        "changed_blocks": exc.changed_blocks,
                    },
                )
            except PatchError:
                if db.in_transaction:
                    db.rollback()
                raise
            except Exception:
                if db.in_transaction:
                    db.rollback()
                raise
    except sqlite3.OperationalError as exc:
        if _is_sqlite_busy(exc):
            raise PatchError(503, "TRANSIENT_DB_BUSY", "Database busy, retry shortly") from exc
        raise

    return {
        "ok": True,
        "execution_id": saved["execution_id"],
        "program_id": program_id,
        "revision_id": saved["revision_id"],
        "generation": saved["generation"],
        "manifest_sha256": saved["manifest_sha256"],
        "digest": saved["manifest"]["digest"],
    }


# ---------------- 4. Append-Only Revert ----------------

def revert_motion_revision(
    store_root: Path | str,
    payload: dict[str, Any],
    *,
    owner: str = "",
) -> dict[str, Any]:
    """Append a NEW revision (`generation + 1`) referencing a target prior revision's immutable blobs."""
    root = Path(store_root).resolve()
    own = _require_owner(owner)
    program_id = str(payload.get("program_id") or "").strip()
    target_rev_id = int(payload.get("target_revision_id") or 0)
    exp_gen = int(payload.get("expected_generation") or 0)
    idem_key = str(payload.get("idempotency_key") or "").strip()
    if not (program_id and target_rev_id):
        raise PatchError(400, "INVALID_PATCH", "program_id and target_revision_id are required")

    try:
        with closing(_db_connect(root)) as db:
            if idem_key:
                prev = ar.get_program_execution_by_idempotency(db, own, program_id, idem_key)
                if prev is not None:
                    prev_m = prev.get("manifest") or {}
                    return {
                        "ok": True,
                        "idempotent_replay": True,
                        "execution_id": prev["execution_id"],
                        "program_id": program_id,
                        "revision_id": prev["revision_id"],
                        "generation": prev["generation"],
                        "reverted_to_revision_id": prev_m.get("reverted_from_revision_id", target_rev_id),
                        "digest": prev_m.get("digest") or {},
                    }

            head = ar.get_program_head(db, program_id)
            if head is None or str(head.get("owner") or "") != own:
                raise PatchError(404, "NOT_FOUND", f"Program not found: {program_id}")
            cur_gen = int(head["generation"])
            if cur_gen != exp_gen:
                raise PatchError(
                    409, "VERSION_CONFLICT",
                    f"Expected generation {exp_gen}, current {cur_gen}",
                    extra={
                        "expected_generation": exp_gen,
                        "current_generation": cur_gen,
                        "current_revision_id": head["revision_id"],
                    },
                )
            row = db.execute(
                "SELECT execution_id FROM program_executions WHERE program_id=? AND owner=? AND revision_id=? AND status IN ('COMMITTED', 'SUPERSEDED') LIMIT 1",
                (program_id, own, target_rev_id),
            ).fetchone()
            if row is None:
                raise PatchError(404, "NOT_FOUND", f"Target revision {target_rev_id} not found for {program_id}")
            tgt_exec = ar.get_program_execution(db, str(row["execution_id"]))
            assert tgt_exec is not None
            tgt_manifest = copy.deepcopy(tgt_exec["manifest"])

            # Recheck rights & blob integrity
            purpose = str(tgt_manifest.get("intended_use") or "research")
            ok_r, r_rsn = rp.allows_action(tgt_manifest.get("rights_meet") or {}, "derive", purpose)
            if not ok_r:
                raise PatchError(403, "RIGHTS_DENIED", f"Target revision denied for {purpose}: {r_rsn}")
            h_bytes = _read_cas_verified(root, tgt_manifest["human"]["blob_relpath"], tgt_manifest["human"]["blob_sha256"])

            new_exec_id = f"exec_{uuid.uuid4().hex[:16]}"
            fps = float((tgt_manifest.get("timebase") or {}).get("num", 30)) / max(1.0, float((tgt_manifest.get("timebase") or {}).get("den", 1)))
            T = int(tgt_manifest["frame_count"])

            db.execute("BEGIN IMMEDIATE")
            try:
                if idem_key:
                    prev_in = ar.get_program_execution_by_idempotency(db, own, program_id, idem_key)
                    if prev_in is not None:
                        prev_m = prev_in.get("manifest") or {}
                        db.rollback()
                        return {
                            "ok": True,
                            "idempotent_replay": True,
                            "execution_id": prev_in["execution_id"],
                            "program_id": program_id,
                            "revision_id": prev_in["revision_id"],
                            "generation": prev_in["generation"],
                            "reverted_to_revision_id": prev_m.get("reverted_from_revision_id", target_rev_id),
                            "digest": prev_m.get("digest") or {},
                        }
                head_in = ar.get_program_head(db, program_id)
                if head_in is None or str(head_in.get("owner") or "") != own:
                    db.rollback()
                    raise PatchError(404, "NOT_FOUND", f"Program not found: {program_id}")
                h_rev = ar.create_derived_anchor_revision(
                    db, root,
                    artifact_id=f"program:{program_id}:human",
                    kind="human",
                    blob_bytes=h_bytes,
                    op_kind="compose",
                    parents=[(int(head_in["revision_id"]), "base")] if head_in["revision_id"] else [],
                    fps=fps,
                    n_frames=T,
                    op_params={"revert_to_revision_id": target_rev_id, "allow_single_parent": True},
                    origin_rights_policy=tgt_manifest.get("rights_meet"),
                    verdict=tgt_manifest["human"]["verdict"],
                )
                tgt_manifest["human"]["revision_id"] = int(h_rev["id"])
                tgt_manifest["reverted_from_revision_id"] = target_rev_id
                saved = ar.commit_program_execution_cas(
                    db,
                    program_id=program_id,
                    new_execution_id=new_exec_id,
                    new_revision_id=int(h_rev["id"]),
                    new_manifest=tgt_manifest,
                    base_revision_id=head_in["revision_id"],
                    expected_generation=exp_gen,
                    owner=own,
                    idempotency_key=idem_key,
                    parent_execution_id=head_in["execution_id"],
                )
                db.commit()
            except ar.ProgramNotFound:
                if db.in_transaction:
                    db.rollback()
                raise PatchError(404, "NOT_FOUND", f"Program not found: {program_id}")
            except ar.ProgramVersionConflict as exc:
                if db.in_transaction:
                    db.rollback()
                raise PatchError(409, "VERSION_CONFLICT", str(exc))
    except sqlite3.OperationalError as exc:
        if _is_sqlite_busy(exc):
            raise PatchError(503, "TRANSIENT_DB_BUSY", "Database busy, retry shortly") from exc
        raise

    return {
        "ok": True,
        "execution_id": saved["execution_id"],
        "program_id": program_id,
        "revision_id": saved["revision_id"],
        "generation": saved["generation"],
        "reverted_to_revision_id": target_rev_id,
        "digest": saved["manifest"]["digest"],
    }


# ---------------- 5. Status / Cancel / Previews ----------------

def get_motion_program_status(
    store_root: Path | str,
    *,
    program_id: str = "",
    job_id: str = "",
    owner: str = "",
) -> dict[str, Any]:
    own = _require_owner(owner)
    if bool(program_id) == bool(job_id):
        raise PatchError(400, "INVALID_PATCH", "Provide exactly one of program_id or job_id")
    try:
        with closing(_db_connect(store_root)) as db:
            if job_id:
                job = ar.get_patch_job(db, job_id)
                if job is None or str(job.get("owner") or "") != own:
                    raise PatchError(404, "NOT_FOUND", f"Job not found: {job_id}")
                return {"ok": True, "job": job}
            head = ar.get_program_head(db, program_id)
            if head is None or str(head.get("owner") or "") != own:
                raise PatchError(404, "NOT_FOUND", f"Program not found: {program_id}")
            revs = ar.list_program_revisions(db, program_id, owner=own)
            return {
                "ok": True,
                "program_id": program_id,
                "execution_id": head["execution_id"],
                "revision_id": head["revision_id"],
                "generation": head["generation"],
                "manifest_sha256": head["manifest_sha256"],
                "intended_use": head["manifest"].get("intended_use"),
                "target_robots": head["manifest"].get("target_robots") or [],
                "frame_count": head["manifest"].get("frame_count"),
                "digest": head["manifest"].get("digest") or {},
                "revisions": revs,
            }
    except sqlite3.OperationalError as exc:
        if _is_sqlite_busy(exc):
            raise PatchError(503, "TRANSIENT_DB_BUSY", "Database busy, retry shortly") from exc
        raise


def cancel_motion_patch(store_root: Path | str, job_id: str, *, owner: str = "") -> dict[str, Any]:
    own = _require_owner(owner)
    if not job_id:
        raise PatchError(400, "INVALID_PATCH", "job_id is required")
    try:
        with closing(_db_connect(store_root)) as db:
            job = ar.request_cancel_patch_job(db, job_id, owner=own)
            db.commit()
    except sqlite3.OperationalError as exc:
        if _is_sqlite_busy(exc):
            raise PatchError(503, "TRANSIENT_DB_BUSY", "Database busy, retry shortly") from exc
        raise
    if job is None:
        raise PatchError(404, "NOT_FOUND", f"Job not found: {job_id}")
    return {"ok": True, "job_id": job["job_id"], "state": job["state"]}


def _lookup_owned_execution(
    root: Path,
    *,
    owner: str,
    preview_id: str = "",
    revision_id: int | None = None,
) -> dict[str, Any]:
    if not preview_id and revision_id is None:
        raise PatchError(400, "INVALID_PATCH", "Provide preview_id or revision_id")
    try:
        with closing(_db_connect(root)) as db:
            if preview_id:
                ex = ar.get_program_execution(db, preview_id)
            else:
                row = db.execute(
                    "SELECT execution_id FROM program_executions WHERE revision_id=? AND owner=? LIMIT 1",
                    (int(revision_id), owner),
                ).fetchone()
                ex = ar.get_program_execution(db, str(row["execution_id"])) if row else None
    except sqlite3.OperationalError as exc:
        if _is_sqlite_busy(exc):
            raise PatchError(503, "TRANSIENT_DB_BUSY", "Database busy, retry shortly") from exc
        raise
    if ex is None or str(ex.get("owner") or "") != owner:
        raise PatchError(404, "NOT_FOUND", "Preview or revision not found")
    return ex


def _encode_canonical_human_preview(human: dict[str, Any], motion_id: str) -> bytes:
    """Encode human clip via canonical `review_preview.encode_binary` matching `public_collections._build_npz_preview_bin`."""
    from g2h.human_rig import definition

    kp = np.asarray(human["native_keypoints3d"], dtype=np.float32)
    tr = np.asarray(human["native_transl"], dtype=np.float32)
    fps = float(np.asarray(human.get("fps", DEFAULT_FPS)).reshape(-1)[0])
    c_template, c_parents, c_names = definition()
    n_j = int(kp.shape[1])
    if n_j == len(c_parents):
        template, parents, names = c_template, c_parents, c_names
    elif n_j == 22:
        template, parents, names = c_template[:22], c_parents[:22], c_names[:22]
    else:
        raise PatchError(422, "UNSUPPORTED_SKELETON", f"Unsupported human joint count: {n_j}")
    world, implementation = rprev.world_coordinates(kp, tr, template[0])
    meta = {
        "motion_id": str(motion_id),
        "fps": fps,
        "frames": int(len(world)),
        "joint_count": int(len(parents)),
        "parents": parents.tolist(),
        "names": list(names),
        "quality": {},
        "coordinates": "Y up, metres; original world trajectory",
        "duration_s": float(len(world) / max(fps, 1e-6)),
        "preview_version": rprev.VERSION,
        "preview_backend": implementation,
    }
    return rprev.encode_binary(meta, world)


def get_human_preview_binary(
    store_root: Path | str,
    *,
    preview_id: str = "",
    revision_id: int | None = None,
    owner: str = "",
) -> bytes:
    own = _require_owner(owner)
    root = Path(store_root).resolve()
    ex = _lookup_owned_execution(root, owner=own, preview_id=preview_id, revision_id=revision_id)
    h_meta = ex["manifest"]["human"]
    raw = _read_cas_verified(root, h_meta["blob_relpath"], h_meta["blob_sha256"])
    human = _load_human_npz_bytes(raw)
    mid = f"{ex['program_id']}:{ex['execution_id']}"
    return _encode_canonical_human_preview(human, mid)


def get_robot_preview_json(
    store_root: Path | str,
    *,
    preview_id: str = "",
    revision_id: int | None = None,
    robot: str = "casbot02_27dof",
    owner: str = "",
) -> dict[str, Any]:
    """Return canonical MuJoCo FK per-mesh world poses `[x,y,z,qx,qy,qz,qw]` matching `RobotView.View.load(clip)`."""
    import public_collections as pc

    own = _require_owner(owner)
    root = Path(store_root).resolve()
    ex = _lookup_owned_execution(root, owner=own, preview_id=preview_id, revision_id=revision_id)
    r_meta = (ex["manifest"].get("robots") or {}).get(robot)
    if r_meta is None:
        raise PatchError(404, "NOT_FOUND", f"Robot {robot} not available on this execution")
    # Verify CAS blob SHA before returning preview
    _read_cas_verified(root, r_meta["final_blob_relpath"], r_meta["final_blob_sha256"])
    final_blob_path = (root / "review" / "cas_blobs" / r_meta["final_blob_relpath"]).resolve()
    data = pc._standalone_mesh_preview(root, final_blob_path, robot)
    data = dict(data)
    data["verdict"] = r_meta.get("verdict") or {}
    data["lock_check"] = r_meta.get("lock_check") or {}
    data["scene"] = (ex["manifest"].get("program_spec") or {}).get("scene") or {}
    return data
