"""Hybrid Choreography MotionProgram Executor (M3.1).

Executes canonical `MotionProgram` v1 across 4 clean stages:
1. `retrieve_public` with strict G1 `intended_use` rights filter & `kinora-verdict-v2.1` robot-pass prior.
2. Global Viterbi DP / Beam Search (`beam_width=16`) with deterministic SHA tie-breaking.
3. Purpose-aware rights-filtered fallback ladder (`F0 se2_align` -> `F1 cubic_splice` ->
   `F2 motionbricks_inbetween` -> `F3 next_candidate` -> `F4 insert_step` -> `F5 inpaint_seam/generate`
   -> `F6 llm_event_wakeup`).
4. Single-pass EIDO retarget + `kinora-verdict-v2.1` (with `source_stance_mask` from H) +
   `motion-repair-v2.1` + transactional multi-parent `artifact_revisions` lineage commit.
"""
from __future__ import annotations

from contextlib import closing
import hashlib
import io
import json
import math
import os
from pathlib import Path
import socket
import sqlite3
import struct
import time
from typing import Any, Callable

import numpy as np

import artifact_revisions as ar
import fidelity_contract as fc
import motion_backend_compiler as mbc
import motion_program as mp_ir
import motion_repair as mr
import motion_seam_cost as msc
import motion_seam_features as msf
import motion_verdict as mv
import rights_policy as rp

EXECUTOR_VERSION = "motion-executor-v1"
DEFAULT_MOTIONBRICKS_SOCK = "/run/motionfarm-motionbricks/daemon.sock"
DEFAULT_EIDO_SOCK = "/run/motionfarm-eido.sock"
BEAM_WIDTH = 16
TOP_K_RETRIEVE = 32
RETAIN_PER_BLOCK = 12


# ---------------- Serialization helpers ----------------

def serialize_human_npz(arrays: dict[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    with np.errstate(all="ignore"):
        np.savez_compressed(buf, **{k: np.asarray(v) for k, v in arrays.items()})
    return buf.getvalue()


def _serialize_robot_npz(qpos: np.ndarray, fps: float, joint_names: list[str], metadata: dict[str, Any]) -> bytes:
    return mr._serialize_robot_npz(qpos, fps, joint_names, metadata)


def derive_human_source_stance_mask(human: dict[str, Any]) -> np.ndarray:
    """Derive boolean `(T, 2)` `[left_stance, right_stance]` mask from canonical Y-up human H."""
    kp = np.asarray(human["native_keypoints3d"], dtype=np.float64)
    tr = np.asarray(human["native_transl"], dtype=np.float64)
    world = kp[:, :22, :] + tr[:, None, :]
    fps = float(human.get("fps", 30.0))
    l_y = np.minimum(world[:, 7, 1], world[:, 10, 1])
    r_y = np.minimum(world[:, 8, 1], world[:, 11, 1])
    # Slightly generous foot height relative to clip floor min
    floor_y = float(np.percentile(np.minimum(l_y, r_y), 5))
    lh = l_y - floor_y
    rh = r_y - floor_y
    l_st = mv.detect_stance_hysteresis(lh, fps, enter_h=0.055, enter_vz=0.25, exit_h=0.085, exit_vz=0.35, min_run_s=0.08)
    r_st = mv.detect_stance_hysteresis(rh, fps, enter_h=0.055, enter_vz=0.25, exit_h=0.085, exit_vz=0.35, min_run_s=0.08)
    return np.stack([l_st, r_st], axis=1)


# ---------------- Socket clients (MotionBricks & EIDO) ----------------

def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Daemon closed connection unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def _unix_rpc(sock_path: str, header: dict[str, Any], payload: bytes = b"", timeout: float = 30.0) -> tuple[dict[str, Any], bytes]:
    if not Path(sock_path).exists():
        raise FileNotFoundError(f"Daemon socket not found: {sock_path}")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(timeout)
        conn.connect(sock_path)
        hdr_b = json.dumps(header, separators=(",", ":")).encode("utf-8")
        conn.sendall(struct.pack(">II", len(hdr_b), len(payload)))
        conn.sendall(hdr_b)
        if payload:
            conn.sendall(payload)
        hlen, plen = struct.unpack(">II", _recv_exact(conn, 8))
        if hlen > 1_000_000 or plen > 512_000_000:
            raise ValueError("Daemon response too large")
        resp_hdr = json.loads(_recv_exact(conn, hlen).decode("utf-8"))
        resp_payload = _recv_exact(conn, plen) if plen else b''
    if not resp_hdr.get("ok"):
        raise RuntimeError(str(resp_hdr.get("error") or "Daemon RPC error"))
    return resp_hdr, resp_payload


def motionbricks_available(sock_path: str | None = None) -> bool:
    if os.environ.get("KINORA_MOTIONBRICKS_NO_DAEMON") == "1":
        return False
    sp = sock_path or os.environ.get("KINORA_MOTIONBRICKS_SOCK", DEFAULT_MOTIONBRICKS_SOCK)
    try:
        hdr, _ = _unix_rpc(sp, {"op": "info"}, timeout=1.5)
        return bool(hdr.get("ok"))
    except Exception:
        return False


def motionbricks_join(
    clip_a: dict[str, Any],
    clip_b: dict[str, Any],
    frames: int,
    *,
    sock_path: str | None = None,
    timeout: float = 30.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Join two canonical clips using live MotionBricks CUDA daemon (uses `g2h.motionbricks_splice` if present)."""
    sp = sock_path or os.environ.get("KINORA_MOTIONBRICKS_SOCK", DEFAULT_MOTIONBRICKS_SOCK)
    try:
        from g2h import motionbricks_splice as mbs
        joined, report = mbs.join(clip_a, clip_b, int(frames), sock_path=sp, timeout=timeout)
        return joined, report
    except ImportError:
        pass

    # Built-in exact wire-protocol fallback matching motionbricks_splice_daemon.py
    from g2h import cubic_splice, motion_splice as ms
    clip_b, rest, parents = cubic_splice.align_rest_origins(clip_a, clip_b)
    shared = sorted(set(ms._channels(clip_a)) & set(ms._channels(clip_b)))
    local_a = ms._local(clip_a)
    local_b = ms._local(clip_b)
    hips_a = np.asarray(clip_a["native_transl"], dtype=np.float64) + rest[0]
    hips_b = np.asarray(clip_b["native_transl"], dtype=np.float64) + rest[0]

    def _pad_win(arr: np.ndarray, cnt: int, from_end: bool) -> np.ndarray:
        if len(arr) >= cnt:
            return arr[-cnt:] if from_end else arr[:cnt]
        edge = arr[:1] if from_end else arr[-1:]
        pad = np.repeat(edge, cnt - len(arr), axis=0)
        return np.concatenate((pad, arr), axis=0) if from_end else np.concatenate((arr, pad), axis=0)

    payload = (
        np.ascontiguousarray(_pad_win(local_a, 4, True), dtype="<f8").tobytes()
        + np.ascontiguousarray(_pad_win(hips_a, 4, True), dtype="<f8").tobytes()
        + np.ascontiguousarray(_pad_win(local_b, 4, False), dtype="<f8").tobytes()
        + np.ascontiguousarray(_pad_win(hips_b, 4, False), dtype="<f8").tobytes()
        + np.ascontiguousarray(rest, dtype="<f8").tobytes()
        + np.ascontiguousarray(parents, dtype="<i4").tobytes()
    )
    t0 = time.perf_counter()
    resp_hdr, resp_payload = _unix_rpc(sp, {"op": "inbetween", "transition_frames": int(frames)}, payload, timeout=timeout)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    s_rot = frames * 52 * 3 * 3 * 8
    s_tr = frames * 3 * 8
    s_fc = frames * 4 * 8
    if len(resp_payload) != s_rot + s_tr + s_fc:
        raise ValueError(f"MotionBricks payload size mismatch: {len(resp_payload)} != {s_rot + s_tr + s_fc}")
    local = np.frombuffer(resp_payload[:s_rot], dtype="<f8").reshape(frames, 52, 3, 3).copy()
    transl = np.frombuffer(resp_payload[s_rot:s_rot + s_tr], dtype="<f8").reshape(frames, 3).copy()
    dtypes = {k: (np.result_type(clip_a[k], clip_b[k]), clip_a[k].shape[1:]) for k in shared}
    middle = ms._fill(local, transl, shared, dtypes, rest, parents)
    out: dict[str, Any] = {}
    for k in shared:
        sfx = middle[k].shape[1:]
        out[k] = np.concatenate((clip_a[k].reshape((-1,) + sfx), middle[k], clip_b[k].reshape((-1,) + sfx)))
    for k in ("smpl_betas",):
        if k in clip_a and k in clip_b and np.array_equal(clip_a[k], clip_b[k]):
            out[k] = clip_a[k]
    out.update(fps=np.asarray(30), rest_joints=rest, parents=parents, root_origin=rest[0].copy())
    return out, {
        "planner": "motionbricks-splice-v1",
        "transition_frames": int(frames),
        "motionbricks_solve_ms": round(dt_ms, 2),
        "motionbricks_segments": int(resp_hdr.get("segments", 1)),
    }


def eido_retarget_human(
    human: dict[str, Any],
    robot: str,
    *,
    sock_path: str | None = None,
    job_id: str = "",
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Retarget canonical 30 fps SMPL-H52 human motion `H` via persistent `/run/motionfarm-eido.sock`."""
    sp = sock_path or os.environ.get("KINORA_EIDO_SOCK", DEFAULT_EIDO_SOCK)
    fam_map = {
        "casbot02_27dof": "casbot02_27dof",
        "casbot02_23dof": "casbot02",
        "unitree_g1_23dof": "g1",
    }
    family = fam_map.get(robot, robot)
    kp = np.ascontiguousarray(human["native_keypoints3d"], dtype="<f8")
    tr = np.ascontiguousarray(human["native_transl"], dtype="<f8")
    fps = float(human.get("fps", 30.0))
    payload = kp.tobytes() + tr.tobytes()
    hdr, out_p = _unix_rpc(
        sp,
        {
            "op": "retarget",
            "family": family,
            "kp_shape": list(kp.shape),
            "tr_shape": list(tr.shape),
            "src_fps": fps,
            "job_id": job_id or f"m3_{robot}",
        },
        payload,
        timeout=timeout,
    )
    shapes = hdr["shapes"]
    rp_sh, rq_sh, qf_sh = tuple(shapes["root_pos"]), tuple(shapes["root_quat_wxyz"]), tuple(shapes["q_full"])
    n_rp = int(np.prod(rp_sh)) * 8
    n_rq = int(np.prod(rq_sh)) * 8
    n_qf = int(np.prod(qf_sh)) * 8
    rp_arr = np.frombuffer(out_p[:n_rp], dtype="<f8").reshape(rp_sh).copy()
    rq_arr = np.frombuffer(out_p[n_rp:n_rp + n_rq], dtype="<f8").reshape(rq_sh).copy()
    qf_arr = np.frombuffer(out_p[n_rp + n_rq:n_rp + n_rq + n_qf], dtype="<f8").reshape(qf_sh).copy()
    src_jnames = list(hdr.get("joint_names") or [])
    # Project EIDO DoFs onto exact target robot MJCF joint order (matches public_retarget_backfill._align_dof)
    out_jnames = src_jnames
    try:
        import mujoco
        from retarget_robots import model_path
        m_tgt = mujoco.MjModel.from_xml_path(str(model_path(robot)))
        tgt_jnames = [m_tgt.joint(j).name for j in range(1, m_tgt.njnt)]
        if tgt_jnames and tgt_jnames != src_jnames:
            idx_map = {n: i for i, n in enumerate(src_jnames)}
            dof_aligned = np.zeros((qf_arr.shape[0], len(tgt_jnames)), dtype=np.float64)
            for j, name in enumerate(tgt_jnames):
                if name in idx_map:
                    dof_aligned[:, j] = qf_arr[:, idx_map[name]]
            qf_arr = dof_aligned
            out_jnames = tgt_jnames
    except Exception:
        pass
    qpos = np.concatenate([rp_arr, rq_arr, qf_arr], axis=1)
    return {
        "robot": robot,
        "qpos": qpos,
        "fps": float(hdr.get("fps", fps)),
        "joint_names": out_jnames,
        "engine_version": str(hdr.get("engine_version") or ""),
        "eido_checkpoint_sha256": str(hdr.get("eido_checkpoint_sha256") or ""),
        "solve_s": float(hdr.get("solve_s") or 0.0),
    }


def _rotate_y_matrix(yaw_rad: float) -> np.ndarray:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _se2_align_clip_b_to_a(clip_a: dict[str, Any], clip_b: dict[str, Any]) -> dict[str, Any]:
    """Align `clip_b` start pelvis XZ & heading yaw to `clip_a` end (supports SO(3) AND keypoint-only NPZs)."""
    kp_a = np.asarray(clip_a["native_keypoints3d"], dtype=np.float64)
    tr_a = np.asarray(clip_a["native_transl"], dtype=np.float64)
    kp_b = np.asarray(clip_b["native_keypoints3d"], dtype=np.float64)
    tr_b = np.asarray(clip_b["native_transl"], dtype=np.float64)
    w_a = kp_a[-1:, :22, :] + tr_a[-1:, None, :]
    w_b = kp_b[:1, :22, :] + tr_b[:1, None, :]

    yaw_a = float(msf._yaw_from_world_joints(w_a)[0])
    yaw_b = float(msf._yaw_from_world_joints(w_b)[0])
    dyaw_rad = msf._wrap_angle_rad(yaw_a - yaw_b)
    dyaw_deg = float(np.clip(math.degrees(dyaw_rad), -180.0, 180.0))

    if "smpl_poses" in clip_b:
        from g2h import motion_splice as ms
        n_b = int(len(clip_b["native_transl"]))
        aligned = dict(ms.transform(clip_b, 0, n_b, turn_right_deg=-dyaw_deg, offset_x_m=0.0, offset_z_m=0.0))
    else:
        # Pure SE(2) Y-up rotation on keypoints3d + transl for keypoint-only public collection NPZs
        R = _rotate_y_matrix(dyaw_rad)
        kp_rot = np.einsum("ij,tkj->tki", R, kp_b)
        pivot = tr_b[0:1]
        tr_rot = np.einsum("ij,tj->ti", R, tr_b - pivot) + pivot
        aligned = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in clip_b.items()}
        aligned["native_keypoints3d"] = kp_rot.astype(np.float32)
        aligned["native_transl"] = tr_rot.astype(np.float32)

    p_a_end = kp_a[-1, 0] + tr_a[-1]
    p_b_start = np.asarray(aligned["native_keypoints3d"][0, 0], dtype=np.float64) + np.asarray(aligned["native_transl"][0], dtype=np.float64)
    tr_new = np.asarray(aligned["native_transl"], dtype=np.float64).copy()
    tr_new[:, 0] += float(p_a_end[0] - p_b_start[0])
    tr_new[:, 2] += float(p_a_end[2] - p_b_start[2])
    aligned["native_transl"] = tr_new.astype(np.float32)
    if "smpl_trans" in aligned:
        aligned["smpl_trans"] = tr_new.astype(np.float32)
    return aligned


def _cubic_hermite_join_kp(clip_a: dict[str, Any], clip_b: dict[str, Any], frames: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """C1 cubic Hermite splice directly on `(native_keypoints3d, native_transl)` for keypoint-only NPZs."""
    kp_a = np.asarray(clip_a["native_keypoints3d"], dtype=np.float64)
    tr_a = np.asarray(clip_a["native_transl"], dtype=np.float64)
    kp_b = np.asarray(clip_b["native_keypoints3d"], dtype=np.float64)
    tr_b = np.asarray(clip_b["native_transl"], dtype=np.float64)

    n_mid = max(2, int(frames))
    # Estimate smooth endpoint velocities (clamped to prevent overshoot)
    va_kp = (kp_a[-1] - kp_a[-min(3, len(kp_a))]) / max(1, min(2, len(kp_a) - 1))
    vb_kp = (kp_b[min(2, len(kp_b) - 1)] - kp_b[0]) / max(1, min(2, len(kp_b) - 1))
    va_tr = (tr_a[-1] - tr_a[-min(3, len(tr_a))]) / max(1, min(2, len(tr_a) - 1))
    vb_tr = (tr_b[min(2, len(tr_b) - 1)] - tr_b[0]) / max(1, min(2, len(tr_b) - 1))

    # Scale tangent vectors softly to avoid wild loops across large pose gaps
    scale_t = float(n_mid + 1) * 0.65
    m0_kp = np.clip(va_kp * scale_t, -0.35, 0.35)
    m1_kp = np.clip(vb_kp * scale_t, -0.35, 0.35)
    m0_tr = np.clip(va_tr * scale_t, -1.2, 1.2)
    m1_tr = np.clip(vb_tr * scale_t, -1.2, 1.2)

    u = np.arange(1, n_mid + 1, dtype=np.float64) / float(n_mid + 1)
    u2 = u * u
    u3 = u2 * u
    h00 = (2.0 * u3 - 3.0 * u2 + 1.0)
    h10 = (u3 - 2.0 * u2 + u)
    h01 = (-2.0 * u3 + 3.0 * u2)
    h11 = (u3 - u2)

    kp_mid = (
        h00[:, None, None] * kp_a[-1][None]
        + h10[:, None, None] * m0_kp[None]
        + h01[:, None, None] * kp_b[0][None]
        + h11[:, None, None] * m1_kp[None]
    )
    tr_mid = (
        h00[:, None] * tr_a[-1][None]
        + h10[:, None] * m0_tr[None]
        + h01[:, None] * tr_b[0][None]
        + h11[:, None] * m1_tr[None]
    )
    # Prevent foot sinking below y=0 inside transition bridge
    w_foot_y = (kp_mid[:, [7, 8, 10, 11], 1] + tr_mid[:, 1:2]).min(axis=1)
    lift = np.maximum(0.0, -w_foot_y)
    tr_mid[:, 1] += lift

    out = {
        "fps": np.asarray(30),
        "native_keypoints3d": np.concatenate([kp_a, kp_mid, kp_b], axis=0).astype(np.float32),
        "native_transl": np.concatenate([tr_a, tr_mid, tr_b], axis=0).astype(np.float32),
    }
    return out, {"planner": "cubic-hermite-kp-v1", "transition_frames": n_mid}


def _rot_between_vecs(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Minimal-arc 3x3 rotation matrix mapping unit vector `v_from` -> `v_to`."""
    n1 = float(np.linalg.norm(v_from))
    n2 = float(np.linalg.norm(v_to))
    if n1 < 1e-6 or n2 < 1e-6:
        return np.eye(3, dtype=np.float64)
    a = v_from / n1
    b = v_to / n2
    c = float(np.dot(a, b))
    if c > 1.0 - 1e-7:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-7:
        axis = np.cross(a, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(axis) < 1e-5:
            axis = np.cross(a, np.array([0.0, 1.0, 0.0]))
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    v = np.cross(a, b)
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) / (1.0 + c)


def _kp52_to_local_rot_52(kp: np.ndarray, rest: np.ndarray, parents: np.ndarray) -> np.ndarray:
    """Estimate smooth `(T, 52, 3, 3)` local SO(3) rotations from 52-joint keypoints3d for MotionBricks."""
    n_t = len(kp)
    glob = np.broadcast_to(np.eye(3, dtype=np.float64), (n_t, 52, 3, 3)).copy()
    # Pelvis global frame from hip-across (X) & hip->spine1 (Y)
    hip_x = kp[:, 1] - kp[:, 2]
    hip_y = kp[:, 3] - kp[:, 0]
    for t in range(n_t):
        x = hip_x[t]
        nx = np.linalg.norm(x)
        x = x / nx if nx > 1e-6 else np.array([1.0, 0.0, 0.0])
        y = hip_y[t] - np.dot(hip_y[t], x) * x
        ny = np.linalg.norm(y)
        y = y / ny if ny > 1e-6 else np.array([0.0, 1.0, 0.0])
        z = np.cross(x, y)
        glob[t, 0] = np.stack([x, y, z], axis=1)

    # First child mapping for major body joints 1..21
    first_child = {1: 4, 2: 5, 3: 6, 4: 7, 5: 8, 6: 9, 7: 10, 8: 11, 9: 12, 12: 15, 13: 16, 14: 17, 16: 18, 17: 19, 18: 20, 19: 21}
    local = np.broadcast_to(np.eye(3, dtype=np.float64), (n_t, 52, 3, 3)).copy()
    local[:, 0] = glob[:, 0]
    for j in range(1, 22):
        p = int(parents[j])
        ch = first_child.get(j)
        if ch is None:
            glob[:, j] = glob[:, p]
            local[:, j] = np.eye(3, dtype=np.float64)
            continue
        v_rest = rest[ch] - rest[j]
        for t in range(n_t):
            v_cur = kp[t, ch] - kp[t, j]
            v_pred = glob[t, p] @ v_rest
            dR = _rot_between_vecs(v_pred, v_cur)
            glob[t, j] = dR @ glob[t, p]
            local[t, j] = glob[t, p].T @ glob[t, j]
    return local


def _motionbricks_join_kp(
    clip_a: dict[str, Any],
    clip_b: dict[str, Any],
    frames: int,
    *,
    sock_path: str | None = None,
    timeout: float = 30.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run live MotionBricks CUDA daemon on keypoint-only public clips via bone-rotation recovery + FK."""
    from g2h.human_rig import load as load_human_rig
    from g2h.kimodo_adapter import fk

    sp = sock_path or os.environ.get("KINORA_MOTIONBRICKS_SOCK", DEFAULT_MOTIONBRICKS_SOCK)
    rest, parents = load_human_rig()
    kp_a = np.asarray(clip_a["native_keypoints3d"], dtype=np.float64)
    tr_a = np.asarray(clip_a["native_transl"], dtype=np.float64)
    kp_b = np.asarray(clip_b["native_keypoints3d"], dtype=np.float64)
    tr_b = np.asarray(clip_b["native_transl"], dtype=np.float64)

    def _pad_win(arr: np.ndarray, cnt: int, from_end: bool) -> np.ndarray:
        if len(arr) >= cnt:
            return arr[-cnt:] if from_end else arr[:cnt]
        edge = arr[:1] if from_end else arr[-1:]
        pad = np.repeat(edge, cnt - len(arr), axis=0)
        return np.concatenate((pad, arr), axis=0) if from_end else np.concatenate((arr, pad), axis=0)

    loc_a4 = _kp52_to_local_rot_52(_pad_win(kp_a, 4, True), rest, parents)
    loc_b4 = _kp52_to_local_rot_52(_pad_win(kp_b, 4, False), rest, parents)
    hips_a4 = _pad_win(tr_a, 4, True) + rest[0]
    hips_b4 = _pad_win(tr_b, 4, False) + rest[0]

    payload = (
        np.ascontiguousarray(loc_a4, dtype="<f8").tobytes()
        + np.ascontiguousarray(hips_a4, dtype="<f8").tobytes()
        + np.ascontiguousarray(loc_b4, dtype="<f8").tobytes()
        + np.ascontiguousarray(hips_b4, dtype="<f8").tobytes()
        + np.ascontiguousarray(rest, dtype="<f8").tobytes()
        + np.ascontiguousarray(parents, dtype="<i4").tobytes()
    )
    t0 = time.perf_counter()
    resp_hdr, resp_payload = _unix_rpc(sp, {"op": "inbetween", "transition_frames": int(frames)}, payload, timeout=timeout)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    s_rot = frames * 52 * 3 * 3 * 8
    s_tr = frames * 3 * 8
    s_fc = frames * 4 * 8
    if len(resp_payload) != s_rot + s_tr + s_fc:
        raise ValueError(f"MotionBricks payload size mismatch: {len(resp_payload)} != {s_rot + s_tr + s_fc}")
    local_mid = np.frombuffer(resp_payload[:s_rot], dtype="<f8").reshape(frames, 52, 3, 3).copy()
    transl_mid = np.frombuffer(resp_payload[s_rot:s_rot + s_tr], dtype="<f8").reshape(frames, 3).copy()
    kp_mid, _ = fk(local_mid, rest, parents)

    # Tiny residual endpoint alignment (absorbs minor SMPL-H bone-length diff between public dataset & rest rig)
    err_0_kp = kp_a[-1] - kp_mid[0]
    err_1_kp = kp_b[0] - kp_mid[-1]
    err_0_tr = tr_a[-1] - transl_mid[0]
    err_1_tr = tr_b[0] - transl_mid[-1]
    u = np.linspace(0.0, 1.0, frames, dtype=np.float64)
    kp_mid = kp_mid + (1.0 - u)[:, None, None] * err_0_kp[None] + u[:, None, None] * err_1_kp[None]
    transl_mid = transl_mid + (1.0 - u)[:, None] * err_0_tr[None] + u[:, None] * err_1_tr[None]
    # Floor clamp inside transition
    w_foot_y = (kp_mid[:, [7, 8, 10, 11], 1] + transl_mid[:, 1:2]).min(axis=1)
    transl_mid[:, 1] += np.maximum(0.0, -w_foot_y)

    out = {
        "fps": np.asarray(30),
        "native_keypoints3d": np.concatenate([kp_a, kp_mid, kp_b], axis=0).astype(np.float32),
        "native_transl": np.concatenate([tr_a, transl_mid, tr_b], axis=0).astype(np.float32),
    }
    return out, {
        "planner": "motionbricks-splice-v1",
        "transition_frames": int(frames),
        "motionbricks_solve_ms": round(dt_ms, 2),
        "motionbricks_segments": int(resp_hdr.get("segments", 1)),
    }


def join_clips_cubic(clip_a: dict[str, Any], clip_b: dict[str, Any], frames: int = 18) -> tuple[dict[str, Any], dict[str, Any]]:
    """Unified F1 cubic splice dispatcher (SO(3) if `smpl_poses` present, else C1 keypoint Hermite)."""
    if "smpl_poses" in clip_a and "smpl_poses" in clip_b:
        from g2h import cubic_splice
        return cubic_splice.join(clip_a, clip_b, int(frames))
    return _cubic_hermite_join_kp(clip_a, clip_b, int(frames))


def join_clips_motionbricks(clip_a: dict[str, Any], clip_b: dict[str, Any], frames: int, *, sock_path: str | None = None, timeout: float = 30.0) -> tuple[dict[str, Any], dict[str, Any]]:
    """Unified F2 MotionBricks dispatcher (SO(3) if `smpl_poses` present, else analytical bone-rot + FK)."""
    if "smpl_poses" in clip_a and "smpl_poses" in clip_b:
        return motionbricks_join(clip_a, clip_b, int(frames), sock_path=sock_path, timeout=timeout)
    return _motionbricks_join_kp(clip_a, clip_b, int(frames), sock_path=sock_path, timeout=timeout)


def _check_seam_continuity(joined: dict[str, Any], cut_left: int, cut_right: int) -> dict[str, Any]:
    """Check geometric seam continuity across `[cut_left, cut_right]` (root step, rot step, skate spike)."""
    kp = np.asarray(joined["native_keypoints3d"], dtype=np.float64)
    tr = np.asarray(joined["native_transl"], dtype=np.float64)
    world = kp[:, :22, :] + tr[:, None, :]
    n = len(world)
    lo = max(1, cut_left - 2)
    hi = min(n, cut_right + 3)
    if hi <= lo:
        return {"passed": True, "root_step_max_m": 0.0, "rot_step_max_deg": 0.0, "skate_spike_mps": 0.0}
    root_steps = np.linalg.norm(np.diff(world[lo - 1:hi, 0, :], axis=0), axis=1)
    root_step_max = float(root_steps.max(initial=0.0))

    rot_step_max = 0.0
    if "smpl_poses" in joined:
        from scipy.spatial.transform import Rotation
        poses = np.asarray(joined["smpl_poses"], dtype=np.float64)[lo - 1:hi, :66]
        if len(poses) >= 2:
            r0 = Rotation.from_rotvec(poses[:-1].reshape(-1, 3))
            r1 = Rotation.from_rotvec(poses[1:].reshape(-1, 3))
            angs = (r0.inv() * r1).magnitude()
            rot_step_max = float(np.rad2deg(angs.max(initial=0.0)))

    # Foot skate spike around seam during low foot frames
    skate_max = 0.0
    for fj in (7, 8, 10, 11):
        fy = world[lo - 1:hi, fj, 1]
        low_m = (fy[:-1] < 0.08) & (fy[1:] < 0.08)
        if low_m.any():
            fspd = np.linalg.norm(np.diff(world[lo - 1:hi, fj, [0, 2]], axis=0), axis=1) * 30.0
            skate_max = max(skate_max, float(fspd[low_m].max()))

    passed = (root_step_max < 0.15) and (rot_step_max < 30.0) and (skate_max <= 0.50)
    return {
        "passed": passed,
        "root_step_max_m": round(root_step_max, 4),
        "rot_step_max_deg": round(rot_step_max, 2),
        "skate_spike_mps": round(skate_max, 4),
    }


def _trim_human_clip(clip: dict[str, Any], max_frames: int) -> dict[str, Any]:
    n = len(clip["native_transl"])
    if max_frames <= 0 or n <= max_frames:
        return clip
    out: dict[str, Any] = {}
    for k, v in clip.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n:
            out[k] = v[:max_frames].copy()
        else:
            out[k] = v
    if "smpl_num_frames" in out:
        out["smpl_num_frames"] = np.asarray(max_frames)
    return out


# ---------------- Stage 1: Retrieval with Rights & Verdict v2.1 Prior ----------------

_RETRIEVE_CACHE: dict[tuple[str, str, str, int], list[dict[str, Any]]] = {}


def _canonical_search_queries(block: dict[str, Any]) -> list[str]:
    """Ordered candidate queries: original -> concise action keyword -> raw_query."""
    qs: list[str] = []
    q0 = str(block.get("query") or "").strip()
    act = str(block.get("action") or "").strip().lower()
    raw = str(block.get("raw_query") or "").strip()
    if q0:
        qs.append(q0)
    # Trim trailing adverbs that reduce lexical recall ("steadily", "smoothly", "respectfully", "cleanly")
    if q0:
        tokens = [t for t in q0.split() if t.lower() not in ("steadily", "smoothly", "respectfully", "cleanly", "balanced", "simple", "rhythmic", "upper", "body", "in", "greeting", "and", "land", "with", "one", "leg", "a", "hand", "degrees")]
        q_short = " ".join(tokens).strip()
        if q_short and q_short != q0:
            qs.append(q_short)
    if act and act not in ("generic", "") and act not in qs:
        qs.append(act)
    if raw and raw not in qs:
        qs.append(raw)
    return qs


def retrieve_candidates_for_block(
    store_root: Path | str,
    block: dict[str, Any],
    *,
    intended_use: str = "research",
    target_robot: str = "casbot02_27dof",
    target_robots: list[str] | None = None,
    top_k: int = TOP_K_RETRIEVE,
    retain: int = RETAIN_PER_BLOCK,
    use_cache: bool = True,
) -> list[dict[str, Any]]:
    """Query public collections semantic search with strict G1 `intended_use` + multi-robot `verdict-v2.1` prior."""
    root = Path(store_root).resolve()
    db_path = root / "review" / "reviews.sqlite3"
    if not db_path.is_file():
        return []

    robots_list = list(dict.fromkeys([str(r) for r in (target_robots or [target_robot]) if str(r).strip()]))
    if not robots_list:
        robots_list = [target_robot]
    primary_robot = robots_list[0]

    cand_queries = _canonical_search_queries(block)
    if not cand_queries:
        return []

    cache_key = (cand_queries[0], intended_use, tuple(robots_list), int(retain))
    if use_cache and cache_key in _RETRIEVE_CACHE:
        return _RETRIEVE_CACHE[cache_key]

    import public_collections as pc

    class _ReadShim:
        def __init__(self, r: Path):
            self.root = r

        def reviews(self):
            con = sqlite3.connect(self.root / "review" / "reviews.sqlite3", timeout=30)
            con.row_factory = sqlite3.Row
            return con

    store = _ReadShim(root)
    admin_user = {"username": "m3_executor", "role": "admin"}

    raw_items: list[dict[str, Any]] = []
    used_query = cand_queries[0]
    for qtext in cand_queries:
        try:
            resp = pc.semantic_search(
                store,
                admin_user,
                {
                    "q": [qtext],
                    "intended_use": [intended_use],
                    "robot": [primary_robot],
                    "limit": [str(top_k)],
                },
            )
            found = list(resp.get("items") or resp.get("results") or [])
            if found:
                raw_items = found
                used_query = qtext
                break
        except Exception:
            continue
    if not raw_items:
        return []

    # Normalize scores cleanly when lexical BM25/tag scorer returns values > 1.0
    max_raw_sc = max((float(it.get("score") or 0.0) for it in raw_items), default=1.0)
    sc_scale = max(1.0, max_raw_sc) if max_raw_sc > 1.0 else 1.0

    enriched: list[dict[str, Any]] = []
    with closing(sqlite3.connect(db_path, timeout=30)) as con:
        con.row_factory = sqlite3.Row
        for rank_i, it in enumerate(raw_items):
            cid = str(it.get("collection_id") or "")
            iid = str(it.get("item_id") or "")
            if not (cid and iid):
                continue
            raw_sc = float(it.get("score") if it.get("score") is not None else max(0.0, 1.0 - 0.04 * rank_i))
            sem_score = raw_sc / sc_scale
            if sem_score < msc.SEMANTIC_SCORE_FLOOR:
                continue
            col_r = con.execute("SELECT * FROM public_collections WHERE id=?", (cid,)).fetchone()
            pol = rp.resolve_collection_policy(dict(col_r) if col_r else {"id": cid})
            ok_use, _ = rp.allows_action(pol, "derive", intended_use)
            if not ok_use:
                continue
            it_r = con.execute("SELECT * FROM public_collection_items WHERE collection_id=? AND item_id=?", (cid, iid)).fetchone()
            if it_r is None:
                continue
            kin_r = con.execute(
                "SELECT * FROM public_item_kinematics WHERE collection_id=? AND item_id=?",
                (cid, iid),
            ).fetchone()
            # M4.0: Multi-robot verdict-v2.1 compatibility prior across ALL target_robots
            per_robot_verdicts: dict[str, dict[str, str]] = {}
            n_failed = 0
            n_pass_v21 = 0
            n_pass_any = 0
            n_unknown = 0
            for rob_i in robots_list:
                verd_r = con.execute(
                    """SELECT status, validation_level, verdict_version FROM public_retarget_verdicts
                       WHERE collection_id=? AND item_id=? AND robot=?
                       ORDER BY CASE WHEN verdict_version=? THEN 0 ELSE 1 END, updated DESC LIMIT 1""",
                    (cid, iid, rob_i, mv.VERDICT_VERSION),
                ).fetchone()
                vs = str(verd_r["status"]) if verd_r else "NOT_EVALUATED"
                vv = str(verd_r["verdict_version"]) if verd_r else ""
                per_robot_verdicts[rob_i] = {"status": vs, "verdict_version": vv}
                if vs == "UNCONVERGED" or vs == "FAIL":
                    n_failed += 1
                elif vs == "PASS" and vv == mv.VERDICT_VERSION:
                    n_pass_v21 += 1
                    n_pass_any += 1
                elif vs == "PASS":
                    n_pass_any += 1
                else:
                    n_unknown += 1

            n_rob = max(1, len(robots_list))
            worst_pass = 0.0 if n_failed > 0 else (1.0 if n_pass_v21 == n_rob else 0.5)
            mean_pass = n_pass_v21 / n_rob
            v_status = per_robot_verdicts[primary_robot]["status"]
            v_ver = per_robot_verdicts[primary_robot]["verdict_version"]
            verdict_bonus = 0.25 * mean_pass + (0.12 * ((n_pass_any - n_pass_v21) / n_rob))
            fail_penalty = 0.45 * n_failed
            dur_s = float(kin_r["duration_s"]) if kin_r and kin_r["duration_s"] else float(it_r["duration_s"] or 2.5)
            dmin, dmax = block["duration_s"]
            dur_pen = 0.0
            if dur_s < dmin:
                dur_pen = min(0.6, 0.25 * (dmin - dur_s))
            elif dur_s > dmax * 2.5:
                dur_pen = 0.25
            node_cost = max(0.0, (1.0 - min(1.0, sem_score)) - verdict_bonus + fail_penalty + dur_pen)
            dig = dict(kin_r) if kin_r else {
                "end_support": "double",
                "start_support": "double",
                "start_speed_mps": 0.0,
                "end_speed_mps": 0.0,
                "pelvis_height_start_m": 0.90,
                "pelvis_height_end_m": 0.90,
                "yaw_delta_deg": 0.0,
                "duration_s": dur_s,
            }
            enriched.append({
                "collection_id": cid,
                "item_id": iid,
                "source_relpath": str(it_r["source_relpath"] or ""),
                "source_sha256": str(it_r["source_sha256"] or ""),
                "title": str(it_r["title"] or ""),
                "matched_query": used_query,
                "semantic_score": round(sem_score, 4),
                "node_cost": round(node_cost, 4),
                "verdict_status": v_status,
                "verdict_version": v_ver,
                "per_robot_verdicts": per_robot_verdicts,
                "verdict_n_failed": n_failed,
                "verdict_worst_pass": worst_pass,
                "verdict_mean_pass": round(mean_pass, 4),
                "duration_s": round(dur_s, 3),
                "rights_policy": pol,
                "digest": dig,
                "tie_sha": hashlib.sha256(f"{cid}:{iid}".encode("utf-8")).hexdigest()[:12],
            })

    enriched.sort(key=lambda c: (c["verdict_n_failed"], -c["verdict_worst_pass"], c["node_cost"], c["tie_sha"]))
    out = enriched[:retain]
    if use_cache:
        _RETRIEVE_CACHE[cache_key] = out
    return out


# ---------------- Stage 2: Global Viterbi DP / Beam Search ----------------

def plan_beam_paths(
    block_candidates: list[list[dict[str, Any]]],
    blocks: list[dict[str, Any]],
    *,
    beam_width: int = BEAM_WIDTH,
    banned_edges: set[tuple[str, str]] | None = None,
    max_paths: int = 6,
) -> list[dict[str, Any]]:
    """Global Viterbi beam search minimizing `sum C_node + sum C_seam` with deterministic SHA tie-breaks."""
    n_blk = len(block_candidates)
    if n_blk == 0 or any(len(cands) == 0 for cands in block_candidates):
        return []
    banned = banned_edges or set()

    # beam entries: (total_cost, path_tie_sha, [cand_idx_per_block], [seam_cost_dicts])
    beam: list[tuple[float, str, list[dict[str, Any]], list[dict[str, Any]]]] = []
    for c in block_candidates[0]:
        beam.append((float(c["node_cost"]), c["tie_sha"], [c], []))
    beam.sort(key=lambda x: (x[0], x[1]))
    beam = beam[:beam_width]

    for bi in range(1, n_blk):
        nxt_beam: list[tuple[float, str, list[dict[str, Any]], list[dict[str, Any]]]] = []
        d_tgt = 0.5 * (blocks[bi]["duration_s"][0] + blocks[bi]["duration_s"][1])
        for tot, tsha, path, scosts in beam:
            prev_c = path[-1]
            prev_id = f"{prev_c['collection_id']}:{prev_c['item_id']}"
            for cur_c in block_candidates[bi]:
                cur_id = f"{cur_c['collection_id']}:{cur_c['item_id']}"
                if (prev_id, cur_id) in banned:
                    continue
                sfeat = msf.extract_seam_features_from_digests(
                    prev_c["digest"],
                    cur_c["digest"],
                    target_duration_s=d_tgt,
                    actual_duration_s=cur_c["duration_s"],
                )
                sc = msc.score_seam_features(sfeat, enforce_caps=True)
                new_tot = tot + float(cur_c["node_cost"]) + float(sc["cost"])
                new_sha = hashlib.sha256(f"{tsha}|{cur_c['tie_sha']}".encode("utf-8")).hexdigest()[:12]
                nxt_beam.append((new_tot, new_sha, path + [cur_c], scosts + [sc]))
        if not nxt_beam:
            return []
        nxt_beam.sort(key=lambda x: (x[0], x[1]))
        beam = nxt_beam[:beam_width]

    return [
        {
            "total_cost": round(tot, 5),
            "path_sha": tsha,
            "candidates": path,
            "seam_scores": scosts,
        }
        for tot, tsha, path, scosts in beam[:max_paths]
    ]


# ---------------- Stage 3: F6 Optional Hosted LLM Event Wakeup ----------------

def _load_dashscope_key() -> str:
    api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if api_key:
        return api_key
    for kp in (
        Path.home() / ".config/gen2humanoid/dashscope_api_key",
        Path("/home/jfc/.config/gen2humanoid/dashscope_api_key"),
    ):
        if kp.is_file():
            try:
                val = kp.read_text(encoding="utf-8", errors="ignore").strip()
                if val:
                    return val
            except OSError:
                pass
    env_p = Path("/etc/motionfarm/dashscope.env")
    if env_p.is_file():
        for line in env_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("DASHSCOPE_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def parse_strict_json_object(raw_content: str, *, finish_reason: str = "") -> tuple[dict[str, Any] | None, str]:
    """Strictly parse a single complete JSON object. Never auto-closes truncated JSON."""
    if str(finish_reason or "").strip().lower() == "length":
        return None, "truncated"
    s = str(raw_content or "").strip()
    if not s:
        return None, "parse_error"
    # Strip optional single markdown fence ONLY when it wraps a complete JSON object
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            inner = "\n".join(lines[1:-1]).strip()
            if inner.startswith("{") and inner.endswith("}"):
                s = inner
            else:
                return None, "parse_error"
        else:
            return None, "truncated"
    if not (s.startswith("{") and s.endswith("}")):
        return None, "parse_error"
    try:
        obj = json.loads(s)
    except Exception:
        return None, "parse_error"
    if not isinstance(obj, dict):
        return None, "schema_invalid"
    return obj, ""


def _call_hosted_llm_patch(
    program: dict[str, Any],
    event_name: str,
    event_detail: str,
    *,
    call_idx: int,
    remaining_tokens: int,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Call DashScope `qwen4-35b-a3b` (or `qwen4-max` on call 3) for compact single-line JSON IR patch."""
    api_key = _load_dashscope_key()
    if not api_key or remaining_tokens < 400:
        return None, {"called": False, "reason": "no_api_key_or_budget", "tokens": 0, "error_kind": "no_api_key_or_budget"}

    model_name = "qwen4-max" if call_idx >= 2 else "qwen4-35b-a3b"
    base_url = os.environ.get("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1").rstrip("/")
    max_tok = min(1200, max(200, remaining_tokens))

    sys_msg = (
        "You are a constrained MotionProgram IR patcher. Return ONLY one compact single-line JSON object matching ONE patch op: "
        '{"op":"rewrite_query|substitute_block_kind|split_block|merge_blocks|relax_soft_constraint", ...}. '
        "Never alter intended_use, rights, verifier thresholds, allow_hosted_llm, or HARD constraints. "
        "Keep queries concise English motion descriptions. No markdown fences."
    )
    usr_msg = json.dumps({
        "event": event_name,
        "detail": event_detail[:400],
        "text": program["text"],
        "blocks": [{"block_id": b["block_id"], "kind": b["kind"], "action": b["action"], "query": b["query"]} for b in program["blocks"]],
        "constraints": [c for c in program["constraints"] if c.get("priority") == "soft"],
    }, ensure_ascii=False)

    import urllib.request
    total_tok = 0
    t0 = time.perf_counter()
    last_err = "parse_error"
    for attempt in range(2):
        req_body = json.dumps({
            "model": model_name,
            "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
            "temperature": 0.0 if attempt else 0.15,
            "max_tokens": max_tok,
            "enable_thinking": False,
            "response_format": {"type": "json_object"},
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=req_body,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            usage = data.get("usage") or {}
            pt = int(usage.get("prompt_tokens") or 0)
            ct = int(usage.get("completion_tokens") or 0)
            total_tok += int(usage.get("total_tokens") or (pt + ct))
            choice = (data.get("choices") or [{}])[0]
            finish_reason = str(choice.get("finish_reason") or "")
            content = str((choice.get("message") or {}).get("content") or "")
            patch, err_kind = parse_strict_json_object(content, finish_reason=finish_reason)
            if patch is None:
                last_err = err_kind
                continue
            if str(patch.get("op") or "") not in mp_ir.VALID_PATCH_OPS:
                last_err = "schema_invalid"
                continue
            if any(k in patch for k in ("intended_use", "rights_policy", "verifier_thresholds", "allow_hosted_llm", "budget")):
                last_err = "constraint_loss"
                continue
            return patch, {
                "called": True,
                "model": model_name,
                "tokens": total_tok,
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "attempts": attempt + 1,
                "finish_reason": finish_reason,
                "latency_s": round(time.perf_counter() - t0, 3),
            }
        except Exception as exc:
            last_err = f"{type(exc).__name__}"
    return None, {
        "called": True,
        "model": model_name,
        "error_kind": last_err,
        "tokens": total_tok,
        "attempts": 2,
        "latency_s": round(time.perf_counter() - t0, 3),
    }


# ---------------- Main Hybrid Executor ----------------

def _load_item_human_clip(store_root: Path, relpath: str) -> dict[str, Any]:
    from motion_digest import _load_human_npz_bytes
    p = (store_root / "review" / "public_collections" / relpath).resolve()
    raw = p.read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        out = {k: z[k].copy() for k in z.files}
    if "native_keypoints3d" not in out or "native_transl" not in out:
        kp, tr, fps = _load_human_npz_bytes(raw)
        out["native_keypoints3d"] = kp
        out["native_transl"] = tr
        out["fps"] = np.asarray(int(round(fps)))
    if "fps" not in out:
        out["fps"] = np.asarray(30)
    if "smpl_betas" in out:
        # Ensure consistent canonical betas dtype for cross-dataset splicing
        out["smpl_betas"] = np.zeros((1, 16), dtype=np.float32)
    return out


def _rights_allow_operator(parent_policies: list[dict[str, Any]], ckpt_id: str, intended_use: str) -> tuple[bool, dict[str, Any]]:
    cp = rp.resolve_checkpoint_policy(ckpt_id)
    met = rp.meet_rights_policies(parent_policies, checkpoint_policies=[cp])
    ok, _ = rp.allows_action(met, "derive", intended_use)
    return ok, cp


def runtime_candidate_rank(ev: dict[str, Any]) -> tuple[int, int, int, int, int, float, float, float]:
    """Deployable runtime-only candidate ranking tuple (ZERO oracle reads!).

    Uses strictly runtime signals:
      1. `rights_ok` (transitive rights meet passes intended_use)
      2. `verdict_status == 'PASS'` (verdict-v2.1 geometric/kinematic check)
      3. `fidelity_passed` (motion-repair-v2.1 transactional fidelity)
      4. `seam_passed` (runtime cubic/motionbricks seam check)
      5. `boundary_ok` (runtime boundary velocity/continuity check)
      6. Negative waypoint residual (m), negative max boundary velocity (m/s),
         negative relative duration error.
    """
    rights_ok = int(bool(ev.get("rights_ok", False)))
    v_stat = str(ev.get("verdict_status") or (ev.get("verdict") or {}).get("status") or "")
    v_pass = int(v_stat == "PASS")
    fid_ok = int(bool(ev.get("fidelity_passed", True)))
    seam_ok = int(bool(ev.get("seam_passed", True)))
    bnd_ok = int(bool(ev.get("boundary_ok", True)))
    wp_res = float(ev.get("waypoint_residual_m") or 0.0)
    b_vel = float(ev.get("max_boundary_vel_mps") or 0.0)
    dur_err = float(ev.get("duration_rel_err") or 0.0)
    return (rights_ok, v_pass, fid_ok, seam_ok, bnd_ok, -round(wp_res, 4), -round(b_vel, 4), -round(dur_err, 4))


def execute_motion_program(
    program_or_intent: dict[str, Any] | str,
    *,
    store_root: Path | str | None = None,
    budget: dict[str, Any] | None = None,
    allow_hosted_llm: bool | None = None,
    intended_use: str | None = None,
    dry_run: bool = False,
    commit_lineage: bool = False,
    owner: str = "",
    retrieve_fn: Callable[[dict[str, Any], str, str], list[dict[str, Any]]] | None = None,
    load_clip_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    generator_fn: Callable[[dict[str, Any], int], dict[str, Any]] | None = None,
    retarget_fn: Callable[[dict[str, Any], str], dict[str, Any]] | None = None,
    motionbricks_fn: Callable[[dict[str, Any], dict[str, Any], int], tuple[dict[str, Any], dict[str, Any]]] | None = None,
    llm_patch_fn: Callable[[dict[str, Any], str, str, int, int], tuple[dict[str, Any] | None, dict[str, Any]]] | None = None,
    force_disable_motionbricks: bool = False,
    force_disable_kora_fallback: bool = False,
    prefer_motionbricks: bool = False,
    allow_kp_motionbricks: bool = False,
    skip_robot_eval: bool = False,
) -> dict[str, Any]:
    """Execute a canonical MotionProgram v1 end-to-end with strict rights pre-filtering & L1/L2 verification."""
    t_start = time.perf_counter()
    if isinstance(program_or_intent, dict) and program_or_intent.get("program_version") == mp_ir.PROGRAM_VERSION:
        program = mp_ir.validate_program(program_or_intent)
        if allow_hosted_llm is not None:
            program["allow_hosted_llm"] = bool(allow_hosted_llm)
        if intended_use is not None:
            program["intended_use"] = intended_use
        if budget is not None:
            program["budget"] = mp_ir.validate_budget(budget)
        program["program_hash"] = mp_ir.compute_program_hash(program)
    else:
        program = mp_ir.compile_intent_to_program(
            program_or_intent,
            budget=budget,
            intended_use=intended_use,
            allow_hosted_llm=allow_hosted_llm,
        )

    root = Path(store_root).resolve() if store_root else None
    purpose = str(program["intended_use"])
    target_robots = list(program["target_robots"])
    primary_robot = target_robots[0]
    b_cfg = program["budget"]

    mb_ok = (not force_disable_motionbricks) and (motionbricks_fn is not None or motionbricks_available())
    if motionbricks_fn is None:
        motionbricks_fn = join_clips_motionbricks

    seam_trace: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    llm_usage = {"calls": 0, "tokens": 0, "models": [], "patches": []}
    seen_hashes: set[str] = set()
    used_checkpoint_ids: set[str] = set()

    def _run_once(cur_prog: dict[str, Any]) -> dict[str, Any]:
        blocks = cur_prog["blocks"]
        block_cands: list[list[dict[str, Any]]] = []
        block_parent_policies: list[dict[str, Any]] = []
        used_gen_blocks = False

        # Stage 1: retrieve or mark generate
        for blk in blocks:
            if blk["kind"] == "generate":
                block_cands.append([{"kind": "generate", "block": blk, "collection_id": "gen", "item_id": blk["block_id"], "node_cost": 0.5, "tie_sha": blk["block_id"], "duration_s": 0.5 * sum(blk["duration_s"]), "digest": {"end_support": "double", "start_support": "double", "duration_s": 0.5 * sum(blk["duration_s"])}, "rights_policy": rp.resolve_checkpoint_policy("kora2_bronze_v2")["rights_policy"]}])
                continue
            if retrieve_fn is not None:
                cands = retrieve_fn(blk, purpose, primary_robot)
            elif root is not None:
                cands = retrieve_candidates_for_block(root, blk, intended_use=purpose, target_robots=target_robots)
            else:
                cands = []
            if not cands:
                # Zero candidates above semantic floor -> route block to generate
                blk_gen = dict(blk, kind="generate")
                block_cands.append([{"kind": "generate", "block": blk_gen, "collection_id": "gen", "item_id": blk["block_id"], "node_cost": 0.6, "tie_sha": blk["block_id"], "duration_s": 0.5 * sum(blk["duration_s"]), "digest": {"end_support": "double", "start_support": "double", "duration_s": 0.5 * sum(blk["duration_s"])}, "rights_policy": rp.resolve_checkpoint_policy("kora2_bronze_v2")["rights_policy"]}])
                events.append({"event": "RETRIEVE_EMPTY_TO_GENERATE", "block_id": blk["block_id"], "query": blk["query"]})
            else:
                block_cands.append(cands)

        if dry_run:
            paths = plan_beam_paths(block_cands, blocks, beam_width=BEAM_WIDTH, max_paths=3)
            return {
                "status": "DRY_RUN",
                "program": cur_prog,
                "candidate_paths": paths,
                "events": events,
                "seam_trace": seam_trace,
                "llm_usage": llm_usage,
            }

        # Stage 2: Global Viterbi DP beam search
        paths = plan_beam_paths(block_cands, blocks, beam_width=BEAM_WIDTH, max_paths=max(2, b_cfg["max_candidates"] * 2))
        if not paths:
            return {"status": "INFEASIBLE", "reason": "no_beam_paths", "events": events}

        # Helper to load or generate one node clip
        def _materialize_node(cand: dict[str, Any], blk: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], str | None]:
            if cand.get("kind") == "generate":
                nonlocal used_gen_blocks
                ok_g, cp_k2 = _rights_allow_operator([rp.resolve_checkpoint_policy("kora2_bronze_v2")["rights_policy"]], "kora2_bronze_v2", purpose)
                if not ok_g:
                    raise PermissionError(f"kora2_bronze_v2 rights deny derive for {purpose}")
                if force_disable_kora_fallback or generator_fn is None:
                    raise RuntimeError("No generator available for generate block")
                used_gen_blocks = True
                used_checkpoint_ids.add("kora2_bronze_v2")
                clip = generator_fn(blk, int(cur_prog["seed"]))
                return clip, cp_k2["rights_policy"], "kora2_bronze_v2"
            if load_clip_fn is not None:
                clip = load_clip_fn(cand)
            elif root is not None:
                clip = _load_item_human_clip(root, cand["source_relpath"])
            else:
                raise RuntimeError("No clip loader or store_root provided")
            # Trim clip gently if far longer than phase max duration
            max_f = int(round(max(1.5, blk["duration_s"][1] * 1.35) * 30.0))
            clip = _trim_human_clip(clip, max_f)
            return clip, cand["rights_policy"], None

        # Stage 3: Purpose-aware rights-filtered fallback ladder (F0 -> F5)
        assembled_human: dict[str, Any] | None = None
        chosen_path: dict[str, Any] | None = None
        chosen_policies: list[dict[str, Any]] = []
        chosen_ckpts: list[dict[str, Any]] = []
        used_operator_trace: list[str] = []
        failed_reason = ""
        banned_edges: set[tuple[str, str]] = set()

        for path_idx, path in enumerate(paths[:max(2, b_cfg["max_candidates"] * 2)]):
            try:
                nodes_data = [_materialize_node(c, blk) for c, blk in zip(path["candidates"], blocks)]
            except PermissionError as exc:
                failed_reason = str(exc)
                events.append({"event": "GOAL_CONFLICT", "detail": str(exc)})
                break
            except Exception as exc:
                failed_reason = f"materialize_error:{exc}"
                events.append({"event": "MATERIALIZE_FAILED", "path_idx": path_idx, "detail": str(exc)})
                continue

            cur_clip, cur_pol, cur_ckpt = nodes_data[0]
            path_policies = [cur_pol]
            path_ckpts = [rp.resolve_checkpoint_policy(cur_ckpt)] if cur_ckpt else []
            path_ops: list[str] = []
            path_seams_ok = True

            for si in range(1, len(nodes_data)):
                nxt_raw, nxt_pol, nxt_ckpt = nodes_data[si]
                path_policies.append(nxt_pol)
                if nxt_ckpt:
                    path_ckpts.append(rp.resolve_checkpoint_policy(nxt_ckpt))
                nxt_aligned = _se2_align_clip_b_to_a(cur_clip, nxt_raw)
                sfeat = msf.extract_seam_features_arrays(cur_clip, nxt_aligned, fps=30.0)
                sc = msc.score_seam_features(sfeat, enforce_caps=True)
                left_cut = len(cur_clip["native_transl"])
                seam_ok = False
                best_joined = None
                best_op = ""
                best_cont = None
                best_tr_frames = 0

                # F0: direct concat if already ultra-close
                if sfeat["pose_geodesic_gap_rad"] < 0.15 and sfeat["foot_pos_gap_m"] < 0.08 and sfeat["speed_gap_mps"] < 0.25:
                    keys = sorted(set(cur_clip.keys()) & set(nxt_aligned.keys()))
                    try:
                        cat = {}
                        for k in keys:
                            va, vb = cur_clip[k], nxt_aligned[k]
                            if isinstance(va, np.ndarray) and va.ndim >= 1 and va.shape[0] == left_cut and vb.shape[1:] == va.shape[1:]:
                                cat[k] = np.concatenate([va, vb], axis=0)
                            else:
                                cat[k] = va
                        cont = _check_seam_continuity(cat, left_cut, left_cut + 1)
                        if cont["passed"]:
                            best_joined, best_op, best_cont, seam_ok = cat, "se2_align", cont, True
                    except Exception:
                        pass

                # M4.0 Gated MotionBricks: ALWAYS try F0 se2_align -> F1 cubic_splice first!
                # F2 MotionBricks ONLY when (a) cubic_splice failed continuity AND
                # (b) both clips carry authentic `smpl_poses` (unless allow_kp_motionbricks=True) AND
                # (c) rights allow `motionbricks_soma_n1` for `intended_use`.
                both_have_smpl = ("smpl_poses" in cur_clip and "smpl_poses" in nxt_aligned)
                if not seam_ok:
                    try:
                        j_cub, _rep = join_clips_cubic(cur_clip, nxt_aligned, 18)
                        cont = _check_seam_continuity(j_cub, left_cut, left_cut + 18)
                        if cont["passed"]:
                            best_joined, best_op, best_cont, seam_ok, best_tr_frames = j_cub, "cubic_splice", cont, True, 18
                        elif best_joined is None:
                            best_joined, best_op, best_cont, best_tr_frames = j_cub, "cubic_splice_best", cont, 18
                    except Exception as exc:
                        events.append({"event": "CUBIC_SPLICE_ERR", "seam": si, "detail": str(exc)})

                if not seam_ok and mb_ok:
                    if not (both_have_smpl or allow_kp_motionbricks):
                        events.append({"event": "OPERATOR_SKIPPED_NO_SMPL_POSES", "operator": "motionbricks_soma_n1", "seam": si})
                    else:
                        mb_allowed, mb_cp = _rights_allow_operator(path_policies, "motionbricks_soma_n1", purpose)
                        if mb_allowed:
                            best_mb = None
                            for tf in (12, 20, 30):
                                try:
                                    j_mb, rep_mb = motionbricks_fn(cur_clip, nxt_aligned, tf)
                                    cont_mb = _check_seam_continuity(j_mb, left_cut, left_cut + tf)
                                    score_mb = (0 if cont_mb["passed"] else 1, cont_mb["root_step_max_m"], cont_mb["rot_step_max_deg"])
                                    if best_mb is None or score_mb < best_mb[0]:
                                        best_mb = (score_mb, j_mb, cont_mb, tf, rep_mb)
                                except Exception:
                                    continue
                            if best_mb is not None:
                                _, j_mb, cont_mb, tf, _ = best_mb
                                used_checkpoint_ids.add("motionbricks_soma_n1")
                                if cont_mb["passed"] or best_joined is None:
                                    best_joined, best_op, best_cont, best_tr_frames = j_mb, f"motionbricks_{tf}f", cont_mb, tf
                                    if cont_mb["passed"]:
                                        seam_ok = True
                                        path_ckpts.append(mb_cp)
                        else:
                            events.append({"event": "OPERATOR_SKIPPED_RIGHTS", "operator": "motionbricks_soma_n1", "purpose": purpose})

                seam_rec = {
                    "program_id": cur_prog["program_id"],
                    "path_idx": path_idx,
                    "seam_idx": si,
                    "from_item": f"{path['candidates'][si - 1]['collection_id']}:{path['candidates'][si - 1]['item_id']}",
                    "to_item": f"{path['candidates'][si]['collection_id']}:{path['candidates'][si]['item_id']}",
                    "operator": best_op,
                    "transition_frames": best_tr_frames,
                    "features": sfeat,
                    "cost": sc["cost"],
                    "continuity": best_cont,
                    "passed": seam_ok,
                }
                seam_trace.append(seam_rec)
                msc.log_seam_telemetry(root, seam_rec, executed=True)

                if best_joined is None:
                    path_seams_ok = False
                    banned_edges.add((seam_rec["from_item"], seam_rec["to_item"]))
                    break
                cur_clip = best_joined
                path_ops.append(best_op)
                if not seam_ok:
                    path_seams_ok = False
                    banned_edges.add((seam_rec["from_item"], seam_rec["to_item"]))

            if path_seams_ok or assembled_human is None:
                assembled_human = cur_clip
                chosen_path = path
                chosen_policies = path_policies
                chosen_ckpts = path_ckpts
                used_operator_trace = path_ops
                if path_seams_ok:
                    break

        # F5: Full generation fallback if retrieval/stitch failed and Kora-2 allowed & available
        if (assembled_human is None or (len(used_operator_trace) and any("best" in o for o in used_operator_trace))) and (not force_disable_kora_fallback) and generator_fn is not None:
            ok_f5, cp_k2 = _rights_allow_operator([rp.resolve_checkpoint_policy("kora2_bronze_v2")["rights_policy"]], "kora2_bronze_v2", purpose)
            if ok_f5:
                try:
                    full_blk = {"block_id": "full_f5", "kind": "generate", "query": cur_prog.get("text") or "", "duration_s": [cur_prog["duration_s"], cur_prog["duration_s"]]}
                    assembled_human = generator_fn(full_blk, int(cur_prog["seed"]))
                    chosen_policies = [cp_k2["rights_policy"]]
                    chosen_ckpts = [cp_k2]
                    used_operator_trace = ["f5_kora2_full_fallback"]
                    used_checkpoint_ids.add("kora2_bronze_v2")
                except Exception as exc:
                    events.append({"event": "F5_FALLBACK_FAILED", "detail": str(exc)})

        if assembled_human is None:
            return {"status": "INFEASIBLE", "reason": failed_reason or "fallbacks_exhausted", "events": events}

        # Stage 4: Compute rights_meet + Human L1 + Single-pass EIDO retarget + Verdict v2.1 + Repair v2.1
        rights_meet = rp.meet_rights_policies(chosen_policies, checkpoint_policies=chosen_ckpts)
        rights_ok, rights_reason = rp.allows_action(rights_meet, "derive", purpose)
        if not rights_ok:
            return {"status": "REJECTED", "reason": f"rights_denied:{rights_reason}", "rights_meet": rights_meet, "events": events}

        h_kp = np.asarray(assembled_human["native_keypoints3d"], dtype=np.float64)
        h_tr = np.asarray(assembled_human["native_transl"], dtype=np.float64)
        h_fps = float(assembled_human.get("fps", 30.0))
        h_bytes = serialize_human_npz(assembled_human)
        h_sha = hashlib.sha256(h_bytes).hexdigest()
        h_verdict = mv.verify_human_arrays(h_kp, h_tr, h_fps, h_sha, max_level="L1", text=cur_prog["text"])
        src_stance = derive_human_source_stance_mask(assembled_human)

        robot_results: dict[str, Any] = {}
        all_robots_ok = True
        if not skip_robot_eval:
            for r_id in target_robots:
                if retarget_fn is not None:
                    rt = retarget_fn(assembled_human, r_id)
                else:
                    rt = eido_retarget_human(assembled_human, r_id, job_id=f"{cur_prog['program_id']}_{r_id}")
                q_raw = np.asarray(rt["qpos"], dtype=np.float64)
                r_fps = float(rt.get("fps", h_fps))
                r_jn = list(rt.get("joint_names") or [])
                v_pre = mv.verify_robot_arrays(q_raw, r_fps, r_id, "", joint_names=r_jn or None, max_level="L2", source_stance_mask=src_stance)
                rep = None
                q_final = q_raw
                v_final = v_pre
                if v_pre["status"] != "PASS":
                    rep = mr.repair_robot_trajectory(
                        q_raw, q_raw, r_fps, r_id,
                        joint_names=r_jn or None,
                        max_level="L2",
                        source_stance_mask=src_stance,
                    )
                    if rep["outcome"] == "ACCEPTED" and rep["candidate_npz_bytes"] is not None:
                        from motion_digest import _load_robot_npz_bytes
                        q_final, _, _, _ = _load_robot_npz_bytes(rep["candidate_npz_bytes"])
                        v_final = rep["candidate_verdict"]
                if v_final["status"] != "PASS":
                    all_robots_ok = False
                robot_results[r_id] = {
                    "robot": r_id,
                    "pre_verdict": v_pre,
                    "verdict": v_final,
                    "repair_outcome": rep["outcome"] if rep else "NOOP",
                    "repair_reason": rep["reason"] if rep else "already_pass",
                    "fidelity": rep["fidelity"] if rep else None,
                    "qpos_pre": q_raw,
                    "qpos_final": q_final,
                    "fps": r_fps,
                    "joint_names": r_jn,
                    "engine_version": rt.get("engine_version", ""),
                    "eido_checkpoint_sha256": rt.get("eido_checkpoint_sha256", ""),
                }

        # Optional transactional multi-parent lineage commit (+ atomic program_executions HEAD insert!)
        human_rev_id = None
        robot_rev_ids: dict[str, int] = {}
        exec_head_info: dict[str, Any] | None = None
        if commit_lineage and root is not None:
            db_path = root / "review" / "reviews.sqlite3"
            db_path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(db_path, timeout=30)) as db:
                db.row_factory = sqlite3.Row
                ar.setup(db)
                ar.enable_pragmas(db)
                h_sha_w, h_rel_w = ar.write_cas_blob(root, h_bytes, ext=".npz")
                db.execute("BEGIN IMMEDIATE")
                try:
                    parent_pairs: list[tuple[int, str]] = []
                    if chosen_path:
                        for pi, c in enumerate(chosen_path["candidates"]):
                            if c.get("kind") == "generate":
                                continue
                            orig_r = ar.ensure_origin_revision(
                                db, root,
                                artifact_id=f"public:{c['collection_id']}:{c['item_id']}:source",
                                kind="human",
                                blob_bytes=b"ref:" + c.get("source_sha256", "").encode("utf-8"),
                                rights_policy=c["rights_policy"],
                            )
                            parent_pairs.append((int(orig_r["id"]), f"segment_{pi}"))
                    op_k = "compose" if len({pid for pid, _ in parent_pairs}) >= 2 else "generate"
                    h_rev = ar.create_derived_anchor_revision(
                        db, root,
                        artifact_id=f"program:{cur_prog['program_id']}:human",
                        kind="human",
                        blob_bytes=h_bytes,
                        op_kind=op_k,
                        parents=parent_pairs,
                        fps=h_fps,
                        n_frames=len(h_kp),
                        op_params={"program_hash": cur_prog["program_hash"], "operators": used_operator_trace},
                        origin_rights_policy=chosen_policies[0] if not parent_pairs and chosen_policies else None,
                        checkpoint_policies=chosen_ckpts,
                        verdict=h_verdict,
                    )
                    human_rev_id = int(h_rev["id"])
                    robots_manifest_e: dict[str, Any] = {}
                    for r_id, rres in robot_results.items():
                        r_ckpt = rp.resolve_checkpoint_policy(f"eido_{r_id}")
                        r_blob_pre = _serialize_robot_npz(rres["qpos_pre"], rres["fps"], rres["joint_names"], {"robot": r_id})
                        r_pre_sha, r_pre_rel = ar.write_cas_blob(root, r_blob_pre, ext=".npz")
                        r_anc = ar.create_derived_anchor_revision(
                            db, root,
                            artifact_id=f"program:{cur_prog['program_id']}:{r_id}",
                            kind="retarget",
                            blob_bytes=r_blob_pre,
                            op_kind="retarget",
                            parents=[(human_rev_id, "human_source")],
                            robot=r_id,
                            fps=rres["fps"],
                            n_frames=len(rres["qpos_pre"]),
                            checkpoint_policies=[r_ckpt],
                            verdict=rres["pre_verdict"],
                        )
                        final_id = int(r_anc["id"])
                        r_fin_sha, r_fin_rel = r_pre_sha, r_pre_rel
                        if rres["repair_outcome"] == "ACCEPTED":
                            r_blob_fin = _serialize_robot_npz(rres["qpos_final"], rres["fps"], rres["joint_names"], {"robot": r_id, "repair_version": mr.REPAIR_VERSION})
                            r_fin_sha, r_fin_rel = ar.write_cas_blob(root, r_blob_fin, ext=".npz")
                            r_rep = ar.commit_revision_cas(
                                db, root,
                                artifact_id=f"program:{cur_prog['program_id']}:{r_id}",
                                kind="retarget",
                                blob_bytes=r_blob_fin,
                                base_id=final_id,
                                expected_head_id=final_id,
                                expected_generation=int(r_anc["generation"]),
                                robot=r_id,
                                fps=rres["fps"],
                                n_frames=len(rres["qpos_final"]),
                                op_kind="motion_repair",
                                op_params={"repair_version": mr.REPAIR_VERSION},
                                verdict=rres["verdict"],
                            )
                            final_id = int(r_rep["id"])
                        robot_rev_ids[r_id] = final_id
                        robots_manifest_e[r_id] = {
                            "revision_id": final_id,
                            "eido_blob_relpath": r_pre_rel,
                            "final_blob_relpath": r_fin_rel,
                            "final_blob_sha256": r_fin_sha,
                            "canonical_qpos_sha256": hashlib.sha256(np.ascontiguousarray(rres["qpos_final"], dtype=np.float64).tobytes()).hexdigest(),
                            "eido_checkpoint_sha256": str(rres.get("eido_checkpoint_sha256") or ""),
                            "joint_names": list(rres["joint_names"]),
                            "verdict": rres["verdict"],
                            "fidelity": rres.get("fidelity"),
                            "repair_outcome": rres["repair_outcome"],
                        }

                    # Build canonical block spans from program & frame_count
                    T_tot = int(len(h_kp))
                    prog_blocks = list(cur_prog.get("blocks") or [])
                    n_blk = max(1, len(prog_blocks))
                    blk_spans: list[dict[str, Any]] = []
                    cursor = 0
                    for bi, blk in enumerate(prog_blocks):
                        end_f = T_tot if bi == n_blk - 1 else min(T_tot, max(cursor + 1, int(round(T_tot * (bi + 1) / n_blk))))
                        blk_pol = rights_meet
                        src_ref = {"collection_id": "generated", "item_id": str(blk.get("block_id") or f"b{bi+1}"), "trim": [cursor, end_f]}
                        if chosen_path and bi < len(chosen_path.get("candidates") or []):
                            cand_b = chosen_path["candidates"][bi]
                            if cand_b.get("collection_id") and cand_b.get("item_id"):
                                src_ref = {"collection_id": str(cand_b["collection_id"]), "item_id": str(cand_b["item_id"]), "trim": [cursor, end_f]}
                            if isinstance(cand_b.get("rights_policy"), dict):
                                blk_pol = cand_b["rights_policy"]
                        blk_spans.append({
                            "block_id": str(blk.get("block_id") or f"b{bi+1}"),
                            "spec_hash": hashlib.sha256(json.dumps(blk, sort_keys=True).encode()).hexdigest(),
                            "kind": str(blk.get("kind") or "retrieve"),
                            "action": str(blk.get("action") or "generic"),
                            "frame_range": [cursor, end_f],
                            "time_offset": cursor,
                            "source_ref": src_ref,
                            "local_segment_blob": {"relpath": h_rel_w, "sha256": h_sha_w},
                            "anchor_se2": {"dx": 0.0, "dz": 0.0, "dyaw_rad": 0.0},
                            "rights_policy": blk_pol,
                        })
                        cursor = end_f

                    seams_e = [
                        {
                            "seam_id": f"s{si+1}",
                            "from_block": blk_spans[si]["block_id"],
                            "to_block": blk_spans[si+1]["block_id"],
                            "method": str((seam_trace[si].get("method") if si < len(seam_trace) else None) or "cubic_splice"),
                            "frame_range": [max(0, blk_spans[si]["frame_range"][1] - 6), min(T_tot, blk_spans[si]["frame_range"][1] + 6)],
                        }
                        for si in range(max(0, len(blk_spans) - 1))
                    ]
                    _pid_str = cur_prog["program_id"]
                    exec_id = f"exec_{hashlib.sha256(f'{_pid_str}:{h_sha_w}:{time.time_ns()}'.encode()).hexdigest()[:16]}"
                    digest_e = {
                        "schema": "motion-digest/v1",
                        "summary": str(cur_prog.get("text") or ""),
                        "frame_count": T_tot,
                        "fps": float(h_fps),
                        "phases": [
                            {
                                "block_id": b["block_id"],
                                "action": b["action"],
                                "label": b["action"],
                                "kind": b["kind"],
                                "start_frame": b["frame_range"][0],
                                "end_frame": b["frame_range"][1],
                                "locked": False,
                            }
                            for b in blk_spans
                        ],
                        "seams": [{"seam_id": sm["seam_id"], "start_frame": sm["frame_range"][0], "end_frame": sm["frame_range"][1], "method": sm["method"]} for sm in seams_e],
                        "changed_ranges": [],
                        "locked_ranges": [],
                        "violations": [],
                    }
                    manifest_e: dict[str, Any] = {
                        "schema": "motion-execution/v1",
                        "execution_id": exec_id,
                        "program_id": cur_prog["program_id"],
                        "revision_id": human_rev_id,
                        "parent_revision_id": None,
                        "generation": 1,
                        "program_hash": cur_prog["program_hash"],
                        "timebase": {"num": int(round(h_fps)), "den": 1},
                        "frame_count": T_tot,
                        "intended_use": purpose,
                        "target_robots": list(target_robots),
                        "versions": {
                            "compiler": "motion-compiler-v1",
                            "executor": EXECUTOR_VERSION,
                            "verdict": mv.VERDICT_VERSION,
                            "repair": mr.REPAIR_VERSION,
                        },
                        "program_spec": cur_prog,
                        "blocks": blk_spans,
                        "seams": seams_e,
                        "human": {
                            "revision_id": human_rev_id,
                            "blob_relpath": h_rel_w,
                            "blob_sha256": h_sha_w,
                            "canonical_samples_sha256": hashlib.sha256(
                                np.ascontiguousarray(h_kp, dtype=np.float32).tobytes()
                                + np.ascontiguousarray(h_tr, dtype=np.float32).tobytes()
                            ).hexdigest(),
                            "verdict": h_verdict,
                        },
                        "robots": robots_manifest_e,
                        "rights_meet": rights_meet,
                        "reused_blocks": [],
                        "recompiled_blocks": [b["block_id"] for b in blk_spans],
                        "digest": digest_e,
                    }
                    saved_exec = ar.commit_program_execution_cas(
                        db,
                        program_id=cur_prog["program_id"],
                        new_execution_id=exec_id,
                        new_revision_id=human_rev_id,
                        new_manifest=manifest_e,
                        base_revision_id=None,
                        expected_generation=0,
                        owner=str(owner or ""),
                    )
                    exec_head_info = {
                        "program_id": saved_exec["program_id"],
                        "execution_id": saved_exec["execution_id"],
                        "revision_id": saved_exec["revision_id"],
                        "generation": saved_exec["generation"],
                        "digest": saved_exec["manifest"]["digest"],
                    }
                    db.commit()
                except Exception:
                    if db.in_transaction:
                        db.rollback()
                    raise

        status = "ACCEPTED" if (h_verdict["status"] == "PASS" and all_robots_ok) else "REJECTED"
        out_dict = {
            "status": status,
            "program": cur_prog,
            "operators": used_operator_trace,
            "used_checkpoints": sorted(used_checkpoint_ids),
            "human_motion": assembled_human,
            "human_sha256": h_sha,
            "human_verdict": h_verdict,
            "human_revision_id": human_rev_id,
            "robot_results": robot_results,
            "robot_revisions": robot_rev_ids,
            "rights_meet": rights_meet,
            "seam_trace": seam_trace,
            "events": events,
            "chosen_path": chosen_path,
        }
        if exec_head_info is not None:
            out_dict["program_id"] = exec_head_info["program_id"]
            out_dict["execution_id"] = exec_head_info["execution_id"]
            out_dict["revision_id"] = exec_head_info["revision_id"]
            out_dict["generation"] = exec_head_info["generation"]
            out_dict["digest"] = exec_head_info["digest"]
        return out_dict

    # Main execution loop with F6 event-triggered LLM wakeup (bounded <=3 calls, <=8,000 tokens)
    cur_program = program
    last_res: dict[str, Any] = {}
    for attempt in range(b_cfg["max_llm_calls"] + 1):
        p_hash = cur_program["program_hash"]
        if p_hash in seen_hashes:
            events.append({"event": "ABORT_REPEATED_PROGRAM_HASH", "program_hash": p_hash})
            break
        seen_hashes.add(p_hash)
        last_res = _run_once(cur_program)
        if last_res["status"] in ("ACCEPTED", "DRY_RUN"):
            break
        # Determine deterministic F6 trigger event
        trigger_event = "FALLBACKS_EXHAUSTED"
        if any(e.get("event") == "GOAL_CONFLICT" for e in last_res.get("events") or []):
            trigger_event = "GOAL_CONFLICT"
        elif any(e.get("event") == "RETRIEVE_EMPTY_TO_GENERATE" for e in last_res.get("events") or []):
            trigger_event = "SEMANTIC_MISMATCH"

        if attempt >= b_cfg["max_llm_calls"]:
            break
        if not cur_program.get("allow_hosted_llm"):
            events.append({"event": trigger_event, "action": "NEEDS_HOSTED_LLM_CONSENT"})
            last_res["status"] = "NEEDS_HOSTED_LLM_CONSENT"
            last_res["trigger_event"] = trigger_event
            break
        if llm_usage["tokens"] >= b_cfg["max_llm_tokens"]:
            events.append({"event": "LLM_TOKEN_BUDGET_EXHAUSTED", "tokens": llm_usage["tokens"]})
            break

        fn_llm = llm_patch_fn or (lambda p, ev, det, ci, rem: _call_hosted_llm_patch(p, ev, det, call_idx=ci, remaining_tokens=rem))
        patch, meta_l = fn_llm(cur_program, trigger_event, str(last_res.get("reason") or last_res["status"]), attempt, b_cfg["max_llm_tokens"] - llm_usage["tokens"])
        llm_usage["calls"] += 1
        llm_usage["tokens"] += int(meta_l.get("tokens") or 0)
        if meta_l.get("model"):
            llm_usage["models"].append(meta_l["model"])
        if not patch:
            events.append({"event": "LLM_PATCH_EMPTY", "meta": meta_l})
            break
        try:
            cur_program = mp_ir.apply_program_patch(cur_program, patch)
            llm_usage["patches"].append(patch)
            events.append({"event": "LLM_PATCH_APPLIED", "op": patch.get("op"), "program_hash": cur_program["program_hash"]})
        except Exception as exc:
            events.append({"event": "LLM_PATCH_REJECTED", "detail": str(exc), "patch": patch})
            break

    last_res["executor_version"] = EXECUTOR_VERSION
    last_res["llm_usage"] = llm_usage
    last_res["events"] = events
    last_res["elapsed_s"] = round(time.perf_counter() - t_start, 3)
    return last_res
