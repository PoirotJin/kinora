"""Kinematic, segment, semantic-handle, and boundary MotionDigest (P0-A.1).

Produces structured, deterministic, JSON-serializable digests for:
- Human farm motions (`motion_id`)
- Human public collection items (`collection_id` + `item_id`, Y-up 22/52 joints)
- Robot public retargets (`collection_id` + `item_id` + `robot`, Z-up MuJoCo FK)
- Robot retarget jobs (`job_id`, Z-up MuJoCo FK)
- Pure numpy arrays (`digest_human_arrays`, `digest_robot_arrays`)
"""
from __future__ import annotations

from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np

DIGEST_VERSION = "motion-digest-v2"
SEGMENT_LABELS = ("stand", "walk", "run", "turn", "crouch", "sit", "reach", "gesture", "jump")


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _merge_intervals(mask: np.ndarray, fps: float, merge_gap: int = 4, min_frames: int = 1) -> list[dict[str, Any]]:
    ids = np.flatnonzero(mask)
    if len(ids) == 0:
        return []
    out = []
    start = prev = int(ids[0])
    for f in ids[1:]:
        fi = int(f)
        if fi <= prev + merge_gap:
            prev = fi
        else:
            if (prev + 1 - start) >= min_frames:
                out.append({
                    "start_frame": start,
                    "end_frame": prev + 1,
                    "start_s": round(start / fps, 3),
                    "end_s": round((prev + 1) / fps, 3),
                })
            start = prev = fi
    if (prev + 1 - start) >= min_frames:
        out.append({
            "start_frame": start,
            "end_frame": prev + 1,
            "start_s": round(start / fps, 3),
            "end_s": round((prev + 1) / fps, 3),
        })
    return out


def _support_state(left_c: bool, right_c: bool) -> str:
    if left_c and right_c:
        return "double"
    if left_c:
        return "left"
    if right_c:
        return "right"
    return "airborne"


def _unwrap_heading_deg(yaw_rad: np.ndarray) -> np.ndarray:
    if len(yaw_rad) == 0:
        return np.zeros(0, dtype=np.float64)
    return np.degrees(np.unwrap(yaw_rad))


def _compute_smooth_speed(pos_horiz: np.ndarray, fps: float) -> np.ndarray:
    t = len(pos_horiz)
    if t < 2:
        return np.zeros(t, dtype=np.float64)
    vel = np.diff(pos_horiz, axis=0) * fps
    spd = np.linalg.norm(vel, axis=1)
    # Pad to length T
    out = np.empty(t, dtype=np.float64)
    out[:-1] = spd
    out[-1] = spd[-1]
    if t >= 5:
        k = np.array([0.2, 0.2, 0.2, 0.2, 0.2], dtype=np.float64)
        out = np.convolve(np.pad(out, 2, mode="edge"), k, mode="valid")
    return out


def _classify_segments(
    *,
    fps: float,
    root_speed: np.ndarray,
    yaw_rate_dps: np.ndarray,
    pelvis_h: np.ndarray,
    stand_h: float,
    left_c: np.ndarray,
    right_c: np.ndarray,
    left_hand_rel_spd: np.ndarray,
    right_hand_rel_spd: np.ndarray,
    left_hand_dist: np.ndarray,
    right_hand_dist: np.ndarray,
    thigh_horiz_ratio: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    t = len(root_speed)
    if t == 0:
        return []
    labels = []
    hand_spd = np.maximum(left_hand_rel_spd, right_hand_rel_spd)
    hand_dist = np.maximum(left_hand_dist, right_hand_dist)
    ref_h = max(stand_h, 0.35)
    for i in range(t):
        air = (not bool(left_c[i])) and (not bool(right_c[i]))
        h_ratio = float(pelvis_h[i] / ref_h)
        spd = float(root_speed[i])
        yr = abs(float(yaw_rate_dps[i]))
        hs = float(hand_spd[i])
        hd = float(hand_dist[i])
        thr = float(thigh_horiz_ratio[i]) if thigh_horiz_ratio is not None else 0.0
        if air and i > 0 and i < t - 1 and spd > 0.25:
            lbl = "jump"
        elif h_ratio < 0.72 and spd < 0.45 and thr > 0.55:
            lbl = "sit"
        elif h_ratio < 0.80 and spd < 0.80:
            lbl = "crouch"
        elif spd >= 1.8:
            lbl = "run"
        elif spd >= 0.32:
            lbl = "walk"
        elif yr >= 35.0:
            lbl = "turn"
        elif hd >= 0.55 * ref_h and hs >= 0.35:
            lbl = "reach"
        elif hs >= 0.45:
            lbl = "gesture"
        else:
            lbl = "stand"
        labels.append(lbl)

    # Smooth isolated 1-2 frame flickers
    if t >= 5:
        smoothed = list(labels)
        for i in range(1, t - 1):
            if labels[i - 1] == labels[i + 1] and labels[i] != labels[i - 1]:
                smoothed[i] = labels[i - 1]
        labels = smoothed

    # Run-length encode into half-open [start_frame, end_frame)
    segs: list[dict[str, Any]] = []
    start = 0
    for i in range(1, t + 1):
        if i == t or labels[i] != labels[start]:
            seg_lbl = labels[start]
            segs.append({
                "label": seg_lbl,
                "start_frame": start,
                "end_frame": i,
                "start_s": round(start / fps, 3),
                "end_s": round(i / fps, 3),
                "mean_speed_mps": round(float(np.mean(root_speed[start:i])), 4),
            })
            start = i
    # Merge adjacent identical segments
    merged: list[dict[str, Any]] = []
    for s in segs:
        if merged and merged[-1]["label"] == s["label"]:
            a = merged[-1]["start_frame"]
            b = s["end_frame"]
            merged[-1]["end_frame"] = b
            merged[-1]["end_s"] = round(b / fps, 3)
            merged[-1]["mean_speed_mps"] = round(float(np.mean(root_speed[a:b])), 4)
        else:
            merged.append(s)
    return merged


def _build_semantic_handles(
    *,
    fps: float,
    motion_sha256: str,
    root_speed: np.ndarray,
    left_c: np.ndarray,
    right_c: np.ndarray,
    left_hand_rel_spd: np.ndarray,
    right_hand_rel_spd: np.ndarray,
    segments: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    t = len(root_speed)
    handles: dict[str, dict[str, Any]] = {}

    def _make(status: str, start: int | None, end: int | None, note: str = "", candidates: list[list[int]] | None = None):
        h: dict[str, Any] = {
            "status": status,
            "bound_motion_sha256": motion_sha256,
            "start_frame": start,
            "end_frame": end,
            "start_s": round(start / fps, 3) if start is not None else None,
            "end_s": round(end / fps, 3) if end is not None else None,
        }
        if note:
            h["note"] = note
        if candidates:
            h["candidates"] = candidates
        return h

    def _from_mask(mask: np.ndarray, label_note: str):
        spans = _merge_intervals(mask, fps, merge_gap=4, min_frames=2)
        if not spans:
            return _make("MISSING", None, None, f"no {label_note} interval detected")
        if len(spans) == 1:
            return _make("RESOLVED", spans[0]["start_frame"], spans[0]["end_frame"], label_note)
        cands = [[s["start_frame"], s["end_frame"]] for s in spans[:6]]
        best = max(spans, key=lambda s: s["end_frame"] - s["start_frame"])
        return _make("AMBIGUOUS", best["start_frame"], best["end_frame"], f"{len(spans)} {label_note} intervals", cands)

    def _from_segment(seg_label: str):
        matches = [s for s in segments if s["label"] == seg_label and (s["end_frame"] - s["start_frame"]) >= 2]
        if not matches:
            return _make("MISSING", None, None, f"no {seg_label} segment")
        if len(matches) == 1:
            return _make("RESOLVED", matches[0]["start_frame"], matches[0]["end_frame"], seg_label)
        cands = [[s["start_frame"], s["end_frame"]] for s in matches[:6]]
        best = max(matches, key=lambda s: s["end_frame"] - s["start_frame"])
        return _make("AMBIGUOUS", best["start_frame"], best["end_frame"], f"{len(matches)} {seg_label} segments", cands)

    handles["clip_start"] = _make("RESOLVED", 0, min(1, t), "first frame")
    handles["clip_end"] = _make("RESOLVED", max(0, t - 1), t, "last frame")
    handles["left_stance"] = _from_mask(left_c, "left foot stance")
    handles["right_stance"] = _from_mask(right_c, "right foot stance")
    handles["double_support"] = _from_mask(left_c & right_c, "double support")
    handles["airborne"] = _from_mask((~left_c) & (~right_c), "airborne phase")

    # Peak hand activity handle
    hand_spd = np.maximum(left_hand_rel_spd, right_hand_rel_spd)
    if t >= 3 and float(np.max(hand_spd)) >= 0.4:
        thr = max(0.35, 0.5 * float(np.max(hand_spd)))
        handles["hand_gesture"] = _from_mask(hand_spd >= thr, "hand gesture peak")
    else:
        handles["hand_gesture"] = _make("MISSING", None, None, "no significant hand motion")

    for lbl in ("walk", "run", "turn", "crouch", "sit", "reach", "jump"):
        handles[f"phase_{lbl}"] = _from_segment(lbl)

    return handles


def rebind_handle(digest: dict[str, Any], handle_name: str, current_motion_sha256: str) -> dict[str, Any]:
    """Check whether a handle in `digest` is still valid for `current_motion_sha256`.

    If the motion SHA changed, returns a copy marked `status="STALE"` without mutating the input.
    """
    handles = digest.get("semantic_handles") or {}
    if handle_name not in handles:
        return {
            "handle": handle_name,
            "status": "MISSING",
            "bound_motion_sha256": None,
            "current_motion_sha256": current_motion_sha256,
            "start_frame": None,
            "end_frame": None,
            "note": "handle not present in digest",
        }
    h = dict(handles[handle_name])
    h["handle"] = handle_name
    h["current_motion_sha256"] = current_motion_sha256
    bound = str(h.get("bound_motion_sha256") or "")
    cur = str(current_motion_sha256 or "")
    if h.get("status") != "MISSING" and (not bound or not cur or bound != cur):
        h["previous_status"] = h.get("status")
        h["status"] = "STALE"
        h["note"] = f"motion_sha256 changed ({bound[:12]} -> {cur[:12]})"
    return h


def _compute_loopability(
    pelvis_h_start: float,
    pelvis_h_end: float,
    start_speed: float,
    end_speed: float,
    start_support: str,
    end_support: str,
    yaw_delta_deg: float,
    pose_delta_norm: float,
) -> float:
    h_pen = min(1.0, abs(pelvis_h_end - pelvis_h_start) / 0.25)
    v_pen = min(1.0, abs(end_speed - start_speed) / 1.5)
    sup_pen = 0.0 if start_support == end_support else (0.25 if ("double" in (start_support, end_support) and "airborne" not in (start_support, end_support)) else 0.6)
    yaw_wrap = abs(((yaw_delta_deg + 180.0) % 360.0) - 180.0)
    y_pen = min(1.0, yaw_wrap / 90.0)
    p_pen = min(1.0, pose_delta_norm / 0.35)
    score = 1.0 - (0.22 * h_pen + 0.22 * v_pen + 0.16 * sup_pen + 0.15 * y_pen + 0.25 * p_pen)
    return round(float(max(0.0, min(1.0, score))), 4)


def _compact_boundary(
    *,
    fps: float,
    pelvis_h: np.ndarray,
    root_speed: np.ndarray,
    yaw_deg: np.ndarray,
    left_c: np.ndarray,
    right_c: np.ndarray,
    pose_start: np.ndarray,
    pose_end: np.ndarray,
    skate_mps: float,
    p95_skate_mps: float | None = None,
    min_floor_m: float,
) -> dict[str, Any]:
    start_sup = _support_state(bool(left_c[0]), bool(right_c[0]))
    end_sup = _support_state(bool(left_c[-1]), bool(right_c[-1]))
    s_spd = float(root_speed[0])
    e_spd = float(root_speed[-1])
    m_spd = float(np.mean(root_speed))
    s_yaw = float(yaw_deg[0]) if len(yaw_deg) else 0.0
    e_yaw = float(yaw_deg[-1]) if len(yaw_deg) else 0.0
    y_delta = e_yaw - s_yaw
    h_start = float(pelvis_h[0])
    h_end = float(pelvis_h[-1])
    h_min = float(np.min(pelvis_h))
    pose_delta = float(np.linalg.norm(pose_end - pose_start) / max(math.sqrt(max(1, pose_start.size / 3.0)), 1.0))
    loop_score = _compute_loopability(h_start, h_end, s_spd, e_spd, start_sup, end_sup, y_delta, pose_delta)
    p95_val = float(skate_mps if p95_skate_mps is None else p95_skate_mps)
    return {
        "start_support": start_sup,
        "end_support": end_sup,
        "start_speed_mps": round(s_spd, 4),
        "end_speed_mps": round(e_spd, 4),
        "mean_speed_mps": round(m_spd, 4),
        "start_heading_deg": round(s_yaw, 2),
        "end_heading_deg": round(e_yaw, 2),
        "yaw_delta_deg": round(y_delta, 2),
        "pelvis_height_start_m": round(h_start, 4),
        "pelvis_height_end_m": round(h_end, 4),
        "pelvis_height_min_m": round(h_min, 4),
        "loopability_score": loop_score,
        "p95_skate_mps": round(p95_val, 4),
        "max_skate_mps": round(float(skate_mps), 4),
        "min_floor_m": round(float(min_floor_m), 4),
    }


def digest_human_arrays(
    keypoints3d: np.ndarray,
    transl: np.ndarray | None,
    fps: float,
    motion_sha256: str = "",
    *,
    source_kind: str = "human",
    ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute a MotionDigest from human Y-up SMPL/SMPL-H arrays `(T, 22|52, 3)` and `(T, 3)`."""
    kp = np.asarray(keypoints3d, dtype=np.float64)
    fps = float(fps)
    if kp.ndim != 3 or kp.shape[1] < 22 or kp.shape[2] != 3 or len(kp) < 1:
        raise ValueError(f"无效的人体关键点数组形状: {kp.shape}")
    if not np.isfinite(fps) or not 1.0 <= fps <= 240.0:
        raise ValueError(f"无效的帧率: {fps}")
    t = len(kp)
    if transl is None:
        tr = kp[:, 0, :].copy()
    else:
        tr = np.asarray(transl, dtype=np.float64)
        if tr.shape != (t, 3):
            raise ValueError(f"transl 形状与关键点不匹配: {tr.shape} vs ({t}, 3)")

    finite_mask = np.isfinite(kp[:, :22, :]).all(axis=(1, 2)) & np.isfinite(tr).all(axis=1)
    issues: list[dict[str, Any]] = []
    if not finite_mask.all():
        bad = ~finite_mask
        issues.append({
            "kind": "bone_length_or_nan",
            "severity": "error",
            "value": int(bad.sum()),
            "intervals": _merge_intervals(bad, fps),
            "note": "non-finite joint or root coordinates",
        })
        # Replace non-finite values with nearest finite or 0 to keep digest generation total
        kp = np.nan_to_num(kp, nan=0.0, posinf=0.0, neginf=0.0)
        tr = np.nan_to_num(tr, nan=0.0, posinf=0.0, neginf=0.0)

    # Canonical world coordinates (Y-up meters)
    world = kp[:, :22, :] - kp[:, :1, :] + tr[:, None, :]
    pelvis = world[:, 0, :]
    pelvis_h = pelvis[:, 1]
    l_hip, r_hip = world[:, 1, :], world[:, 2, :]
    l_knee, r_knee = world[:, 4, :], world[:, 5, :]
    l_ankle, r_ankle = world[:, 7, :], world[:, 8, :]
    l_toe, r_toe = world[:, 10, :], world[:, 11, :]
    l_wrist, r_wrist = world[:, 20, :], world[:, 21, :]

    # Floor estimate (5th percentile of lowest foot point, clamped close to 0 if near ground)
    foot_y = np.stack([l_ankle[:, 1], r_ankle[:, 1], l_toe[:, 1], r_toe[:, 1]], axis=1)
    frame_min_y = foot_y.min(axis=1)
    floor_est = float(np.percentile(frame_min_y, 5)) if t >= 5 else float(np.min(frame_min_y))
    min_floor_m = float(np.min(frame_min_y))

    # Bone length stability check (thigh + shin)
    l_shin = np.linalg.norm(l_knee - l_ankle, axis=1)
    r_shin = np.linalg.norm(r_knee - r_ankle, axis=1)
    l_med = float(np.median(l_shin)) if t else 0.0
    r_med = float(np.median(r_shin)) if t else 0.0
    if l_med > 1e-4 and r_med > 1e-4:
        bone_dev = np.maximum(np.abs(l_shin - l_med) / l_med, np.abs(r_shin - r_med) / r_med)
        bad_bone = bone_dev > 0.25
        if bad_bone.any():
            issues.append({
                "kind": "bone_length_or_nan",
                "severity": "warning",
                "value": round(float(bone_dev.max()), 4),
                "intervals": _merge_intervals(bad_bone, fps),
                "note": "shin bone length variation > 25%",
            })

    # Root horizontal velocity & heading (Y-up -> horizontal XZ)
    root_horiz = pelvis[:, [0, 2]]
    root_speed = _compute_smooth_speed(root_horiz, fps)
    if t >= 2:
        raw_root_spd = np.linalg.norm(np.diff(root_horiz, axis=0), axis=1) * fps
        spike_mask = np.zeros(t, dtype=bool)
        spike_mask[1:] = raw_root_spd > 6.5
        if spike_mask.any():
            issues.append({
                "kind": "root_velocity_spike",
                "severity": "error",
                "value": round(float(raw_root_spd.max()), 4),
                "intervals": _merge_intervals(spike_mask, fps),
                "note": "horizontal root speed > 6.5 m/s",
            })

    # Forward direction from hip lateral vector cross up (Y-up: lateral = r_hip - l_hip, fwd = cross(lat, [0,1,0]) or cross([0,1,0], lat))
    lat = r_hip - l_hip
    fwd_x = -lat[:, 2]
    fwd_z = lat[:, 0]
    yaw_rad = np.arctan2(fwd_x, fwd_z)
    yaw_deg = _unwrap_heading_deg(yaw_rad)
    yaw_rate_dps = np.zeros(t, dtype=np.float64)
    if t >= 2:
        yaw_rate_dps[:-1] = np.diff(yaw_deg) * fps
        yaw_rate_dps[-1] = yaw_rate_dps[-2]

    # Foot contacts & skate
    contact_thr = max(floor_est + 0.06, 0.0) if abs(floor_est) < 0.2 else (floor_est + 0.06)
    l_min_y = np.minimum(l_ankle[:, 1], l_toe[:, 1])
    r_min_y = np.minimum(r_ankle[:, 1], r_toe[:, 1])
    l_spd = _compute_smooth_speed(l_ankle[:, [0, 2]], fps)
    r_spd = _compute_smooth_speed(r_ankle[:, [0, 2]], fps)
    l_c = (l_min_y <= contact_thr + 0.025)
    r_c = (r_min_y <= contact_thr + 0.025)
    if t >= 2:
        l_vy = np.abs(np.diff(l_min_y, prepend=l_min_y[0])) * fps
        r_vy = np.abs(np.diff(r_min_y, prepend=r_min_y[0])) * fps
        l_c = l_c & (l_vy < 0.65)
        r_c = r_c & (r_vy < 0.65)

    skate_vals = []
    skate_mask = np.zeros(t, dtype=bool)
    if t >= 2:
        l_raw = np.linalg.norm(np.diff(l_ankle[:, [0, 2]], axis=0), axis=1) * fps
        r_raw = np.linalg.norm(np.diff(r_ankle[:, [0, 2]], axis=0), axis=1) * fps
        l_cm = l_c[:-1] & l_c[1:]
        r_cm = r_c[:-1] & r_c[1:]
        if l_cm.any():
            skate_vals.append(l_raw[l_cm])
            skate_mask[1:] |= l_cm & (l_raw > 0.25)
        if r_cm.any():
            skate_vals.append(r_raw[r_cm])
            skate_mask[1:] |= r_cm & (r_raw > 0.25)
    all_skate = np.concatenate(skate_vals) if skate_vals else np.zeros(0, dtype=np.float64)
    p95_skate_mps = float(np.percentile(all_skate, 95)) if len(all_skate) else 0.0
    max_skate_mps = float(all_skate.max()) if len(all_skate) else 0.0
    if skate_mask.any():
        issues.append({
            "kind": "foot_skate",
            "severity": "warning" if p95_skate_mps < 0.45 else "error",
            "value": round(max_skate_mps, 4),
            "intervals": _merge_intervals(skate_mask, fps),
            "note": "stance foot horizontal speed > 0.25 m/s",
        })

    # Floor penetration relative to y=0
    pen_mask = frame_min_y < -0.04
    if pen_mask.any():
        issues.append({
            "kind": "floor_penetration",
            "severity": "error",
            "value": round(float(-frame_min_y.min()), 4),
            "intervals": _merge_intervals(pen_mask, fps),
            "note": "foot joints below y=-0.04m",
        })

    # Relative hand speeds & reach distance
    l_hand_rel = l_wrist - pelvis
    r_hand_rel = r_wrist - pelvis
    l_hand_spd = _compute_smooth_speed(l_hand_rel, fps)
    r_hand_spd = _compute_smooth_speed(r_hand_rel, fps)
    l_hand_dist = np.linalg.norm(l_hand_rel, axis=1)
    r_hand_dist = np.linalg.norm(r_hand_rel, axis=1)

    # Thigh horizontality ratio to distinguish sit vs crouch
    l_thigh_v = l_knee - l_hip
    r_thigh_v = r_knee - r_hip
    l_th_len = np.maximum(np.linalg.norm(l_thigh_v, axis=1), 1e-6)
    r_th_len = np.maximum(np.linalg.norm(r_thigh_v, axis=1), 1e-6)
    thigh_hr = 0.5 * (
        np.linalg.norm(l_thigh_v[:, [0, 2]], axis=1) / l_th_len
        + np.linalg.norm(r_thigh_v[:, [0, 2]], axis=1) / r_th_len
    )

    stand_h = float(np.percentile(pelvis_h, 90)) if t >= 5 else float(np.max(pelvis_h))
    segments = _classify_segments(
        fps=fps,
        root_speed=root_speed,
        yaw_rate_dps=yaw_rate_dps,
        pelvis_h=pelvis_h,
        stand_h=stand_h,
        left_c=l_c,
        right_c=r_c,
        left_hand_rel_spd=l_hand_spd,
        right_hand_rel_spd=r_hand_spd,
        left_hand_dist=l_hand_dist,
        right_hand_dist=r_hand_dist,
        thigh_horiz_ratio=thigh_hr,
    )
    handles = _build_semantic_handles(
        fps=fps,
        motion_sha256=motion_sha256,
        root_speed=root_speed,
        left_c=l_c,
        right_c=r_c,
        left_hand_rel_spd=l_hand_spd,
        right_hand_rel_spd=r_hand_spd,
        segments=segments,
    )
    local_start = world[0] - pelvis[0:1]
    local_end = world[-1] - pelvis[-1:]
    boundary = _compact_boundary(
        fps=fps,
        pelvis_h=pelvis_h,
        root_speed=root_speed,
        yaw_deg=yaw_deg,
        left_c=l_c,
        right_c=r_c,
        pose_start=local_start,
        pose_end=local_end,
        skate_mps=max_skate_mps,
        p95_skate_mps=p95_skate_mps,
        min_floor_m=min_floor_m,
    )
    return {
        "digest_version": DIGEST_VERSION,
        "source_kind": source_kind,
        "ref": ref or {},
        "motion_sha256": motion_sha256,
        "coordinates": "Y-up meters",
        "frames": int(t),
        "fps": round(fps, 4),
        "duration_s": round(t / fps, 4),
        "joint_count": int(kp.shape[1]),
        "segments": segments,
        "dominant_phase": max(segments, key=lambda s: s["end_frame"] - s["start_frame"])["label"] if segments else "stand",
        "semantic_handles": handles,
        "kinematic_issues": issues,
        "boundary": boundary,
    }


def _find_body(model, candidates: tuple[str, ...]) -> int | None:
    import mujoco
    names = {model.body(i).name: i for i in range(1, model.nbody)}
    for c in candidates:
        if c in names:
            return names[c]
    for name, idx in names.items():
        low = name.casefold()
        if any(c.casefold() in low for c in candidates):
            return idx
    return None


def digest_robot_arrays(
    qpos: np.ndarray,
    fps: float,
    robot: str,
    motion_sha256: str = "",
    *,
    model=None,
    source_kind: str = "robot",
    ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute a MotionDigest from robot Z-up MuJoCo `qpos (T, nq)` trajectory."""
    import mujoco
    from scipy.spatial.transform import Rotation

    q = np.asarray(qpos, dtype=np.float64)
    fps = float(fps)
    if q.ndim != 2 or q.shape[1] < 7 or len(q) < 1:
        raise ValueError(f"无效的机器人轨迹形状: {q.shape}")
    if not np.isfinite(fps) or not 1.0 <= fps <= 240.0:
        raise ValueError(f"无效的帧率: {fps}")

    if model is None:
        from retarget_robots import model_path
        model = mujoco.MjModel.from_xml_path(str(model_path(robot)))
    if q.shape[1] != model.nq:
        raise ValueError(f"qpos 维度 {q.shape[1]} 与模型 nq={model.nq} 不匹配")

    t = len(q)
    finite_mask = np.isfinite(q).all(axis=1)
    issues: list[dict[str, Any]] = []
    if not finite_mask.all():
        bad = ~finite_mask
        issues.append({
            "kind": "bone_length_or_nan",
            "severity": "error",
            "value": int(bad.sum()),
            "intervals": _merge_intervals(bad, fps),
            "note": "non-finite qpos values",
        })
        q = np.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)
        q[:, 3] = np.where(np.linalg.norm(q[:, 3:7], axis=1) < 1e-6, 1.0, q[:, 3])

    l_foot_bid = _find_body(model, ("left_leg_ankle_roll_link", "left_ankle_roll_link", "left_foot", "left_ankle"))
    r_foot_bid = _find_body(model, ("right_leg_ankle_roll_link", "right_ankle_roll_link", "right_foot", "right_ankle"))
    l_hand_bid = _find_body(model, ("left_wrist_yaw_link", "left_hand_link_o", "left_rubber_hand_link", "left_hand", "left_wrist"))
    r_hand_bid = _find_body(model, ("right_wrist_yaw_link", "right_hand_link_o", "right_rubber_hand_link", "right_hand", "right_wrist"))
    from motion_verdict import detect_stance_hysteresis, sole_geom_indices
    left_soles, right_soles = sole_geom_indices(model, robot)
    foot_geoms = left_soles + right_soles
    from retarget_quality import bottom as geom_bottom

    data = mujoco.MjData(model)
    pelvis_pos = q[:, :3].copy()
    l_foot_pos = np.zeros((t, 3), dtype=np.float64)
    r_foot_pos = np.zeros((t, 3), dtype=np.float64)
    l_hand_pos = np.zeros((t, 3), dtype=np.float64)
    r_hand_pos = np.zeros((t, 3), dtype=np.float64)
    l_low = np.full(t, np.nan, dtype=np.float64)
    r_low = np.full(t, np.nan, dtype=np.float64)

    for i in range(t):
        data.qpos[:] = q[i]
        mujoco.mj_forward(model, data)
        if l_foot_bid is not None:
            l_foot_pos[i] = data.xpos[l_foot_bid]
        if r_foot_bid is not None:
            r_foot_pos[i] = data.xpos[r_foot_bid]
        if l_hand_bid is not None:
            l_hand_pos[i] = data.xpos[l_hand_bid]
        if r_hand_bid is not None:
            r_hand_pos[i] = data.xpos[r_hand_bid]
        ll, rl = [], []
        for g in left_soles:
            v = geom_bottom(model, data, g)
            if v is not None:
                ll.append(v)
        for g in right_soles:
            v = geom_bottom(model, data, g)
            if v is not None:
                rl.append(v)
        if ll:
            l_low[i] = min(ll)
        elif l_foot_bid is not None:
            l_low[i] = float(data.xpos[l_foot_bid, 2])
        if rl:
            r_low[i] = min(rl)
        elif r_foot_bid is not None:
            r_low[i] = float(data.xpos[r_foot_bid, 2])

    pelvis_h = pelvis_pos[:, 2]
    root_horiz = pelvis_pos[:, :2]
    root_speed = _compute_smooth_speed(root_horiz, fps)
    if t >= 2:
        raw_root_spd = np.linalg.norm(np.diff(root_horiz, axis=0), axis=1) * fps
        spike_mask = np.zeros(t, dtype=bool)
        spike_mask[1:] = raw_root_spd > 6.5
        if spike_mask.any():
            issues.append({
                "kind": "root_velocity_spike",
                "severity": "error",
                "value": round(float(raw_root_spd.max()), 4),
                "intervals": _merge_intervals(spike_mask, fps),
                "note": "horizontal root speed > 6.5 m/s",
            })

    # Normalize quaternions safely for heading extraction
    quats = q[:, 3:7].copy()
    norms = np.linalg.norm(quats, axis=1, keepdims=True)
    quats = np.where(norms > 1e-6, quats / np.maximum(norms, 1e-6), np.array([[1.0, 0.0, 0.0, 0.0]]))
    rot_mats = Rotation.from_quat(quats, scalar_first=True).as_matrix()
    fwd = rot_mats[:, :, 0]  # Robot +X forward in Z-up frame
    yaw_rad = np.arctan2(fwd[:, 1], fwd[:, 0])
    yaw_deg = _unwrap_heading_deg(yaw_rad)
    yaw_rate_dps = np.zeros(t, dtype=np.float64)
    if t >= 2:
        yaw_rate_dps[:-1] = np.diff(yaw_deg) * fps
        yaw_rate_dps[-1] = yaw_rate_dps[-2]

    l_low = np.nan_to_num(l_low, nan=0.0)
    r_low = np.nan_to_num(r_low, nan=0.0)
    frame_min_z = np.minimum(l_low, r_low)
    min_floor_m = float(np.min(frame_min_z))
    l_c = detect_stance_hysteresis(l_low, fps)
    r_c = detect_stance_hysteresis(r_low, fps)

    skate_vals = []
    skate_mask = np.zeros(t, dtype=bool)
    if t >= 2:
        l_raw = np.linalg.norm(np.diff(l_foot_pos[:, :2], axis=0), axis=1) * fps
        r_raw = np.linalg.norm(np.diff(r_foot_pos[:, :2], axis=0), axis=1) * fps
        l_cm = l_c[:-1] & l_c[1:]
        r_cm = r_c[:-1] & r_c[1:]
        if l_cm.any():
            skate_vals.append(l_raw[l_cm])
            skate_mask[1:] |= l_cm & (l_raw > 0.35)
        if r_cm.any():
            skate_vals.append(r_raw[r_cm])
            skate_mask[1:] |= r_cm & (r_raw > 0.35)
    all_skate = np.concatenate(skate_vals) if skate_vals else np.zeros(0, dtype=np.float64)
    p95_skate_mps = float(np.percentile(all_skate, 95)) if len(all_skate) else 0.0
    max_skate_mps = float(all_skate.max()) if len(all_skate) else 0.0
    if skate_mask.any():
        issues.append({
            "kind": "foot_skate",
            "severity": "warning" if p95_skate_mps < 0.5 else "error",
            "value": round(max_skate_mps, 4),
            "intervals": _merge_intervals(skate_mask, fps),
            "note": "stance foot horizontal slide > 0.35 m/s",
        })

    pen_mask = frame_min_z < -0.03
    if pen_mask.any():
        issues.append({
            "kind": "floor_penetration",
            "severity": "error",
            "value": round(float(-frame_min_z.min()), 4),
            "intervals": _merge_intervals(pen_mask, fps),
            "note": "foot surface below z=-0.03m",
        })

    l_hand_rel = l_hand_pos - pelvis_pos
    r_hand_rel = r_hand_pos - pelvis_pos
    l_hand_spd = _compute_smooth_speed(l_hand_rel, fps)
    r_hand_spd = _compute_smooth_speed(r_hand_rel, fps)
    l_hand_dist = np.linalg.norm(l_hand_rel, axis=1)
    r_hand_dist = np.linalg.norm(r_hand_rel, axis=1)

    stand_h = float(np.percentile(pelvis_h, 90)) if t >= 5 else float(np.max(pelvis_h))
    segments = _classify_segments(
        fps=fps,
        root_speed=root_speed,
        yaw_rate_dps=yaw_rate_dps,
        pelvis_h=pelvis_h,
        stand_h=stand_h,
        left_c=l_c,
        right_c=r_c,
        left_hand_rel_spd=l_hand_spd,
        right_hand_rel_spd=r_hand_spd,
        left_hand_dist=l_hand_dist,
        right_hand_dist=r_hand_dist,
    )
    handles = _build_semantic_handles(
        fps=fps,
        motion_sha256=motion_sha256,
        root_speed=root_speed,
        left_c=l_c,
        right_c=r_c,
        left_hand_rel_spd=l_hand_spd,
        right_hand_rel_spd=r_hand_spd,
        segments=segments,
    )
    pose_start = q[0, 7:]
    pose_end = q[-1, 7:]
    boundary = _compact_boundary(
        fps=fps,
        pelvis_h=pelvis_h,
        root_speed=root_speed,
        yaw_deg=yaw_deg,
        left_c=l_c,
        right_c=r_c,
        pose_start=pose_start,
        pose_end=pose_end,
        skate_mps=max_skate_mps,
        p95_skate_mps=p95_skate_mps,
        min_floor_m=min_floor_m,
    )
    return {
        "digest_version": DIGEST_VERSION,
        "source_kind": source_kind,
        "robot": robot,
        "ref": ref or {},
        "motion_sha256": motion_sha256,
        "coordinates": "Z-up meters (MuJoCo FK)",
        "frames": int(t),
        "fps": round(fps, 4),
        "duration_s": round(t / fps, 4),
        "joint_count": int(model.njnt - 1),
        "segments": segments,
        "dominant_phase": max(segments, key=lambda s: s["end_frame"] - s["start_frame"])["label"] if segments else "stand",
        "semantic_handles": handles,
        "kinematic_issues": issues,
        "boundary": boundary,
    }


def _load_human_npz_bytes(raw: bytes) -> tuple[np.ndarray, np.ndarray | None, float]:
    import io
    with np.load(io.BytesIO(raw), allow_pickle=False) as d:
        if "native_keypoints3d" in d:
            kp = np.asarray(d["native_keypoints3d"], dtype=np.float64)
        elif "keypoints3d" in d:
            kp = np.asarray(d["keypoints3d"], dtype=np.float64)
        elif "joints" in d:
            kp = np.asarray(d["joints"], dtype=np.float64)
        else:
            raise ValueError("源 NPZ 缺少关键点数组")
        if "native_transl" in d:
            tr = np.asarray(d["native_transl"], dtype=np.float64)
        elif "transl" in d:
            tr = np.asarray(d["transl"], dtype=np.float64)
        else:
            tr = None
        fps = float(np.asarray(d.get("fps", 30.0)).reshape(-1)[0])
    return kp, tr, fps


def _load_robot_npz_bytes(raw: bytes) -> tuple[np.ndarray, float, list[str], dict[str, Any]]:
    import io
    with np.load(io.BytesIO(raw), allow_pickle=False) as d:
        if "qpos" not in d:
            raise ValueError("机器人 NPZ 缺少 qpos 数组")
        qpos = np.asarray(d["qpos"], dtype=np.float64)
        fps = float(np.asarray(d.get("fps", 30.0)).reshape(-1)[0])
        jnames = [str(x) for x in d["joint_names"].tolist()] if "joint_names" in d else []
        meta: dict[str, Any] = {}
        if "metadata" in d:
            try:
                raw_m = d["metadata"].item() if d["metadata"].ndim == 0 else d["metadata"][0]
                if isinstance(raw_m, (bytes, np.bytes_)):
                    raw_m = raw_m.decode("utf-8")
                parsed = json.loads(str(raw_m))
                if isinstance(parsed, dict):
                    meta = parsed
            except (ValueError, TypeError):
                meta = {}
    return qpos, fps, jnames, meta


def compute_digest(store, retarget, user, query: dict[str, list[str]]) -> dict[str, Any]:
    """Unified HTTP/Gadget entrypoint for motion digest resolution."""
    def _first(key: str) -> str:
        val = query.get(key, [""])
        return (val[0] if isinstance(val, list) else str(val)).strip()

    motion_id = _first("motion_id") or _first("id")
    cid = _first("collection_id")
    item_id = _first("item_id")
    robot = _first("robot")
    job_id = _first("job_id")
    intended_use = _first("intended_use")

    if job_id:
        job = retarget.get(job_id, user)
        path = retarget.result(job_id, user, "result.npz")
        raw = path.read_bytes()
        qpos, fps, _, _ = _load_robot_npz_bytes(raw)
        return digest_robot_arrays(
            qpos,
            fps,
            job["robot"],
            _sha256_bytes(raw),
            source_kind="retarget_job",
            ref={"job_id": job_id, "motion_id": job.get("motion_id"), "robot": job["robot"]},
        )

    if cid and item_id:
        import public_collections as pc
        if robot:
            col, rt = pc._get_retarget_row(store, cid, item_id, robot, user, intended_use=intended_use)
            raw = pc._read_retarget_bytes(store, retarget, rt)
            qpos, fps, _, _ = _load_robot_npz_bytes(raw)
            out = digest_robot_arrays(
                qpos,
                fps,
                robot,
                rt.get("result_sha256") or _sha256_bytes(raw),
                source_kind="public_retarget",
                ref={"collection_id": cid, "item_id": item_id, "robot": robot},
            )
            out["rights_policy"] = pc.resolve_policy_for_row(col)
            return out
        col, item = pc._get_item_row(store, cid, item_id, user, intended_use=intended_use)
        raw = pc._read_source_bytes(store, item, user)
        kp, tr, fps = _load_human_npz_bytes(raw)
        out = digest_human_arrays(
            kp,
            tr,
            fps,
            item.get("source_sha256") or _sha256_bytes(raw),
            source_kind="public_item",
            ref={"collection_id": cid, "item_id": item_id},
        )
        out["rights_policy"] = pc.resolve_policy_for_row(col)
        return out

    if motion_id:
        from gadget_library import source_npz
        raw = source_npz(store, motion_id, user)
        kp, tr, fps = _load_human_npz_bytes(raw)
        return digest_human_arrays(
            kp,
            tr,
            fps,
            _sha256_bytes(raw),
            source_kind="farm_motion",
            ref={"motion_id": motion_id},
        )

    raise ValueError("必须提供 motion_id、job_id 或 collection_id + item_id")
