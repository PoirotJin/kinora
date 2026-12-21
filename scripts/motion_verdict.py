"""Honest, level-tagged L0-L4 MotionQualityReport verifier (kinora-verdict-v2).

Reuses real geometric/physics validators:
- Human L1: `g2h.body_quality.analyze` + floor/skate/continuity/bone checks
- Robot L2: `model.jnt_range`, `retarget_clearance.validate` (`libccd`), `retarget_quality.bottom`,
  sole-only hysteresis stance detection, two-sided `robot_ground_float`, anti-evasion empty-contact gate,
  `robot_diagnostics.temporal`, foot-contact horizontal slide, wrist-neutral (23-DoF only)
- Robot L3: `robot_dynamics.builtin_profile` + `robot_dynamics.evaluate` (`unitree_g1_23dof` only)
- L4: `hardware_certification` is ALWAYS `"UNSUPPORTED"`
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

VERDICT_VERSION = "kinora-verdict-v2.1"
VALID_MAX_LEVELS = frozenset(("L0", "L1", "L2", "L3", "L4"))
VALID_STATUSES = frozenset(("PASS", "CONFLICT", "UNCONVERGED", "UNSUPPORTED", "NOT_EVALUATED"))
_LEVEL_ORDER = {"L0": 0, "L1": 1, "L2": 2, "L3": 3, "L4": 4}

# Explicit bottom sole collision geom allowlist (excludes upper ankle_pitch_link,
# ankle_roll_link meshes, and ankle_intermediate_1_link spheres).
SOLE_GEOM_ALLOWLIST: dict[str, tuple[str, ...]] = {
    "casbot02_23dof": (
        "left_ankle_roll_sphere_1_link",
        "left_ankle_roll_sphere_2_link",
        "left_ankle_roll_sphere_3_link",
        "left_ankle_roll_sphere_4_link",
        "left_ankle_roll_sphere_5_link",
        "right_ankle_roll_sphere_1_link",
        "right_ankle_roll_sphere_2_link",
        "right_ankle_roll_sphere_3_link",
        "right_ankle_roll_sphere_4_link",
        "right_ankle_roll_sphere_5_link",
    ),
    "casbot02_27dof": (
        "left_ankle_roll_sphere_1_link",
        "left_ankle_roll_sphere_2_link",
        "left_ankle_roll_sphere_3_link",
        "left_ankle_roll_sphere_4_link",
        "left_ankle_roll_sphere_5_link",
        "right_ankle_roll_sphere_1_link",
        "right_ankle_roll_sphere_2_link",
        "right_ankle_roll_sphere_3_link",
        "right_ankle_roll_sphere_4_link",
        "right_ankle_roll_sphere_5_link",
    ),
    "unitree_g1_23dof": (
        "left_ankle_roll_sphere_1_link",
        "left_ankle_roll_sphere_2_link",
        "left_ankle_roll_sphere_3_link",
        "left_ankle_roll_sphere_4_link",
        "left_ankle_roll_sphere_5_link",
        "right_ankle_roll_sphere_1_link",
        "right_ankle_roll_sphere_2_link",
        "right_ankle_roll_sphere_3_link",
        "right_ankle_roll_sphere_4_link",
        "right_ankle_roll_sphere_5_link",
    ),
}

# Canonical threshold configuration hashed into VERDICT_CONFIG_SHA256
VERDICT_CONFIG: dict[str, Any] = {
    "verdict_version": VERDICT_VERSION,
    "min_export_clearance_m": 0.005,
    "ground_penetration_limit_m": 0.03,
    "joint_limit_tol_rad": 0.02,
    "wrist_neutral_tol_rad": 1e-5,
    "root_quat_norm_tol": 0.01,
    "stance_enter_h_m": 0.015,
    "stance_enter_vz_mps": 0.15,
    "stance_exit_h_m": 0.025,
    "stance_exit_vz_mps": 0.25,
    "stance_min_run_s": 0.08,
    "foot_slide_mean_limit_mps": 0.35,
    "ground_float_source_h_m": 0.035,
    "ground_float_source_dur_s": 0.15,
    "ground_float_no_contact_dur_s": 0.25,
    "ground_float_rolling_window_s": 1.0,
    "ground_float_rolling_max_s": 0.30,
    "ground_float_clip_anchor_p10_m": 0.010,
    "ground_float_near_support_h_m": 0.022,
    "ground_float_near_support_min_s": 0.06,
    "ground_float_near_support_cap_ratio": 0.25,
    "ground_float_nonfoot_h_m": 0.022,
    "ground_float_nonfoot_vz_mps": 0.15,
    "ground_float_nonfoot_min_s": 0.10,
    "ground_float_flight_max_span_s": 0.90,
    "ground_float_flight_core_min_s": 0.20,
    "ground_float_flight_core_max_s": 0.70,
    "ground_float_flight_core_min_frames": 6,
    "ground_float_flight_erode_s": 0.033,
    "ground_float_flight_max_margin_s": 0.15,
    "ground_float_flight_a_min_mps2": -12.5,
    "ground_float_flight_a_max_mps2": -7.0,
    "ground_float_flight_rms_grav_max_m": 0.020,
    "ground_float_flight_apex_prom_m": 0.030,
    "ground_float_flight_v_end_mps": 0.25,
    "ground_float_flight_takeoff_max_accel_mps2": 35.0,
    "ground_float_gravity_az_mps2": -9.81,
    "human_floor_pen_limit_m": 0.04,
    "human_root_step_limit_m": 0.35,
    "human_bone_dev_limit": 0.25,
}
VERDICT_CONFIG_SHA256: str = hashlib.sha256(
    json.dumps(VERDICT_CONFIG, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()

_BUNDLE_SHA_CACHE: dict[str, str] = {}
_FILE_REF_RE = re.compile(r'file\s*=\s*"([^"]+)"')


def _frames_to_intervals(frame_indices: list[int] | np.ndarray, merge_gap: int = 4) -> list[list[int]]:
    if len(frame_indices) == 0:
        return []
    uniq = sorted({int(f) for f in frame_indices})
    out: list[list[int]] = []
    start = prev = uniq[0]
    for f in uniq[1:]:
        if f <= prev + 1 + merge_gap:
            prev = f
        else:
            out.append([start, prev + 1])
            start = prev = f
    out.append([start, prev + 1])
    return out


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _model_sha256(robot: str) -> str:
    from retarget_robots import model_path
    return hashlib.sha256(model_path(robot).read_bytes()).hexdigest()


def compute_robot_bundle_sha256(robot: str) -> str:
    """Hash MJCF XML + all referenced mesh/STL/asset files in the robot bundle (cached)."""
    if robot in _BUNDLE_SHA_CACHE:
        return _BUNDLE_SHA_CACHE[robot]
    from retarget_robots import model_path
    mp = model_path(robot).resolve()
    base_dir = mp.parent
    h = hashlib.sha256()
    seen: set[Path] = set()
    queue: list[Path] = [mp]
    referenced: list[Path] = []
    while queue:
        cur = queue.pop(0)
        if cur in seen or not cur.is_file():
            continue
        seen.add(cur)
        referenced.append(cur)
        if cur.suffix.lower() in (".xml", ".mjcf"):
            try:
                text = cur.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for m in _FILE_REF_RE.finditer(text):
                rel = m.group(1).strip()
                if not rel:
                    continue
                cand = (cur.parent / rel).resolve()
                if not cand.is_file():
                    cand = (base_dir / "meshes" / rel).resolve()
                if cand.is_file() and cand not in seen:
                    queue.append(cand)
    # Sort canonically by path relative to base_dir
    for p in sorted(referenced, key=lambda x: str(x)):
        try:
            rel_label = str(p.relative_to(base_dir))
        except ValueError:
            rel_label = p.name
        h.update(rel_label.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    digest = h.hexdigest()
    _BUNDLE_SHA_CACHE[robot] = digest
    return digest


def _is_23dof_robot(robot: str) -> bool:
    return robot in ("casbot02_23dof", "unitree_g1_23dof")


def sole_geom_indices(model, robot: str) -> tuple[list[int], list[int]]:
    """Return `(left_sole_geoms, right_sole_geoms)` using explicit allowlist with safe fallback.

    Excludes upper `ankle_pitch_link`, `ankle_roll_link` meshes, and `ankle_intermediate_1_link`.
    """
    allow = set(SOLE_GEOM_ALLOWLIST.get(robot, ()))
    left: list[int] = []
    right: list[int] = []
    for g in range(model.ngeom):
        if not model.geom_bodyid[g]:
            continue
        if not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        gname = model.geom(g).name or ""
        bname = model.body(int(model.geom_bodyid[g])).name or ""
        if allow:
            if gname in allow or bname in allow:
                low = (gname + " " + bname).casefold()
                if "left" in low:
                    left.append(g)
                elif "right" in low:
                    right.append(g)
    if left or right:
        return left, right

    # Fallback for custom/synthetic models: include sole/sphere/toe/foot geoms, excluding pitch/intermediate
    for g in range(model.ngeom):
        if not model.geom_bodyid[g]:
            continue
        if not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        gname = (model.geom(g).name or "").casefold()
        bname = (model.body(int(model.geom_bodyid[g])).name or "").casefold()
        combined = f"{gname} {bname}"
        if "intermediate" in combined or "ankle_pitch" in combined:
            continue
        if any(k in combined for k in ("ankle_roll_sphere", "sole", "toe", "foot")):
            if "left" in combined:
                left.append(g)
            elif "right" in combined:
                right.append(g)
    return left, right


def detect_stance_hysteresis(
    heights: np.ndarray,
    fps: float,
    *,
    enter_h: float = 0.015,
    enter_vz: float = 0.15,
    exit_h: float = 0.025,
    exit_vz: float = 0.25,
    min_run_s: float = 0.08,
) -> np.ndarray:
    """Hysteresis stance detector for a single foot height series `(T,)`.

    - Enter stance: `h < enter_h AND |vz| < enter_vz`
    - Exit stance: `h > exit_h OR |vz| > exit_vz`
    - Drop stance runs shorter than `max(2, round(min_run_s * fps))` frames.
    """
    h = np.asarray(heights, dtype=np.float64)
    n = len(h)
    if n == 0:
        return np.zeros(0, dtype=bool)
    if n < 2:
        return np.isfinite(h) & (h < enter_h)
    vz = np.zeros(n, dtype=np.float64)
    vz[1:] = np.abs(np.diff(h)) * float(fps)
    vz[0] = vz[1]

    raw = np.zeros(n, dtype=bool)
    in_stance = False
    for i in range(n):
        hi = h[i]
        vzi = vz[i]
        if not np.isfinite(hi) or not np.isfinite(vzi):
            in_stance = False
            continue
        if not in_stance:
            if hi < enter_h and vzi < enter_vz:
                in_stance = True
        else:
            if hi > exit_h or vzi > exit_vz:
                in_stance = False
        raw[i] = in_stance

    min_run = max(2, int(round(min_run_s * float(fps))))
    if n < min_run:
        # Very short clips still require >= 2 consecutive frames
        min_run = 2
    out = np.zeros(n, dtype=bool)
    i = 0
    while i < n:
        if raw[i]:
            j = i
            while j < n and raw[j]:
                j += 1
            if (j - i) >= min_run:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


def _nonfoot_support_geoms(model) -> list[int]:
    """Allowlisted knee/pelvis/hand collision geoms for valid non-foot support detection."""
    allow_kw = ("knee", "pelvis", "hand", "wrist")
    exclude_kw = ("ankle", "foot", "toe", "sole", "sphere")
    out: list[int] = []
    for g in range(model.ngeom):
        if not model.geom_bodyid[g]:
            continue
        if not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        gname = (model.geom(g).name or "").casefold()
        bname = (model.body(int(model.geom_bodyid[g])).name or "").casefold()
        combined = f"{gname} {bname}"
        if any(ex in combined for ex in exclude_kw):
            continue
        if any(kw in combined for kw in allow_kw):
            out.append(g)
    return out


def _filter_min_runs(mask: np.ndarray, min_frames: int) -> np.ndarray:
    n = len(mask)
    if n == 0 or min_frames <= 1:
        return np.asarray(mask, dtype=bool).copy()
    out = np.zeros(n, dtype=bool)
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if (j - i) >= min_frames:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


def _verify_flight_gap(
    s: int,
    e: int,
    com_z: np.ndarray,
    min_sole_h: np.ndarray,
    strict_stance: np.ndarray,
    fps_f: float,
    src_sup: np.ndarray | None,
) -> tuple[bool, dict[str, Any]]:
    """Self-contained CoM parabolic trajectory check for a candidate airborne gap `[s, e)`."""
    n_frames = len(com_z)
    info: dict[str, Any] = {"span": [int(s), int(e)], "accepted": False}
    # Must be bracketed by strict_stance on BOTH sides (allowing <= 0.15s adjacent near_support landing/takeoff transition;
    # clip edges & whole-clip airborne remain strictly False).
    if s <= 0 or e >= n_frames:
        info["reason"] = "unbracketed"
        return False, info
    bracket_tol = max(2, int(round(0.15 * fps_f)))
    left_ok = False
    for k in range(s - 1, max(-1, s - 1 - bracket_tol), -1):
        if strict_stance[k]:
            left_ok = True
            break
        if not (np.isfinite(min_sole_h[k]) and min_sole_h[k] <= 0.022):
            break
    right_ok = False
    for k in range(e, min(n_frames, e + bracket_tol)):
        if strict_stance[k]:
            right_ok = True
            break
        if not (np.isfinite(min_sole_h[k]) and min_sole_h[k] <= 0.022):
            break
    if not (left_ok and right_ok):
        info["reason"] = "unbracketed"
        return False, info

    span_s = (e - s) / fps_f
    if span_s > 0.90:
        info["reason"] = f"span_too_long:{span_s:.3f}"
        return False, info

    # Find largest contiguous high-clearance run (min_sole_h > 0.025) inside [s, e)
    high = np.isfinite(min_sole_h[s:e]) & (min_sole_h[s:e] > 0.025)
    best_a = best_b = 0
    i = 0
    m = len(high)
    while i < m:
        if high[i]:
            j = i
            while j < m and high[j]:
                j += 1
            if (j - i) > (best_b - best_a):
                best_a, best_b = i, j
            i = j
        else:
            i += 1
    if best_b <= best_a:
        info["reason"] = "no_high_clearance_core"
        return False, info

    cs0, cs1 = s + best_a, s + best_b
    erode_f = max(1, int(round(0.033 * fps_f)))
    c0 = cs0 + erode_f
    c1 = cs1 - erode_f
    if c1 - c0 < 6:
        info["reason"] = f"core_too_few_frames:{c1 - c0}"
        return False, info

    margin_l_s = (c0 - s) / fps_f
    margin_r_s = (e - c1) / fps_f
    if margin_l_s > 0.15 or margin_r_s > 0.15:
        info["reason"] = f"margin_too_wide:{margin_l_s:.3f},{margin_r_s:.3f}"
        return False, info

    core_dur = (c1 - c0) / fps_f
    if not (0.20 <= core_dur <= 0.70):
        info["reason"] = f"core_dur_out_of_range:{core_dur:.3f}"
        return False, info

    # Source tightening: veto verified_flight if source is grounded for >= 50% of core
    if src_sup is not None and float(np.mean(src_sup[c0:c1])) >= 0.50:
        info["reason"] = "source_grounded_veto"
        return False, info

    z_core = com_z[c0:c1]
    if not np.isfinite(z_core).all():
        info["reason"] = "non_finite_com"
        return False, info

    t = np.arange(c1 - c0, dtype=np.float64) / fps_f
    # Free quadratic fit: z(t) = 0.5 * a * t^2 + v0 * t + z0
    coeffs = np.polyfit(t, z_core, 2)
    a_com = float(2.0 * coeffs[0])
    v0 = float(coeffs[1])
    v1 = float(a_com * t[-1] + v0)
    z_fit_free = np.polyval(coeffs, t)
    rms_free = float(np.sqrt(np.mean((z_core - z_fit_free) ** 2)))
    rms_free_lim = min(0.015, max(0.010, 0.05 * 9.81 * (core_dur ** 2) / 8.0))

    if not (-12.5 <= a_com <= -7.0):
        info["reason"] = f"a_com_out_of_range:{a_com:.2f}"
        return False, info
    if rms_free > rms_free_lim:
        info["reason"] = f"rms_free_too_high:{rms_free:.4f}>{rms_free_lim:.4f}"
        return False, info

    # Gravity-constrained fit (a = -9.81)
    y_grav = z_core + 0.5 * 9.81 * (t ** 2)
    g_coeffs = np.polyfit(t, y_grav, 1)
    z_fit_grav = g_coeffs[0] * t + g_coeffs[1] - 0.5 * 9.81 * (t ** 2)
    rms_grav = float(np.sqrt(np.mean((z_core - z_fit_grav) ** 2)))
    if rms_grav > 0.020:
        info["reason"] = f"rms_grav_too_high:{rms_grav:.4f}"
        return False, info

    # Interior apex prominence >= 0.030 m above both core endpoints
    apex_prom = float(np.max(z_core[1:-1]) - max(z_core[0], z_core[-1]))
    if apex_prom < 0.030:
        info["reason"] = f"apex_prom_too_low:{apex_prom:.4f}"
        return False, info

    # Upward velocity at core start (>= +0.25) and downward at core end (<= -0.25)
    if v0 < 0.25 or v1 > -0.25:
        info["reason"] = f"endpoint_vel:{v0:.2f},{v1:.2f}"
        return False, info

    # Takeoff plausibility: max upward CoM accel in 0.30s before core (including seam into core) <= 35.0 m/s^2
    pre_f = max(2, int(round(0.30 * fps_f)))
    if n_frames >= 3:
        com_az = np.diff(com_z, n=2) * (fps_f * fps_f)
        a_lo = max(0, c0 - pre_f)
        a_hi = min(len(com_az), max(a_lo + 1, c0 + 1))
        max_up_az = float(np.nanmax(com_az[a_lo:a_hi])) if a_hi > a_lo else 0.0
        if not np.isfinite(max_up_az) or max_up_az > 35.0:
            info["reason"] = f"takeoff_accel_implausible:{max_up_az:.2f}"
            return False, info
    else:
        max_up_az = 0.0

    info.update({
        "accepted": True,
        "core": [int(c0), int(c1)],
        "core_dur_s": round(core_dur, 4),
        "a_com_mps2": round(a_com, 3),
        "rms_free_m": round(rms_free, 5),
        "rms_grav_m": round(rms_grav, 5),
        "apex_prom_m": round(apex_prom, 4),
        "v0_mps": round(v0, 3),
        "v1_mps": round(v1, 3),
        "max_takeoff_accel_mps2": round(max_up_az, 3),
    })
    return True, info


def _eval_ground_float_v21(
    *,
    l_sole_h: np.ndarray,
    r_sole_h: np.ndarray,
    left_soles: list[int],
    right_soles: list[int],
    l_stance: np.ndarray,
    r_stance: np.ndarray,
    com_z: np.ndarray,
    nonfoot_h: np.ndarray,
    fps_f: float,
    source_stance_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Unified kinora-verdict-v2.1 ground-float evaluator (shared by verifier & repair)."""
    n_frames = len(com_z)
    strict_stance = l_stance | r_stance
    if left_soles and right_soles:
        min_sole_h = np.fmin(l_sole_h, r_sole_h)
    elif left_soles:
        min_sole_h = l_sole_h
    else:
        min_sole_h = r_sole_h

    # Vertical foot speed for clip_anchored low-speed filter
    def _abs_vz(arr: np.ndarray) -> np.ndarray:
        if len(arr) < 2:
            return np.zeros(len(arr), dtype=np.float64)
        vz = np.full(len(arr), np.inf, dtype=np.float64)
        diffs = np.abs(np.diff(arr)) * fps_f
        vz[1:] = diffs
        vz[0] = diffs[0]
        return vz

    lvz = _abs_vz(l_sole_h) if left_soles else np.full(n_frames, np.inf, dtype=np.float64)
    rvz = _abs_vz(r_sole_h) if right_soles else np.full(n_frames, np.inf, dtype=np.float64)
    min_fvz = np.fmin(lvz, rvz)
    finite_sole = np.isfinite(min_sole_h)
    low_spd_mask = finite_sole & np.isfinite(min_fvz) & (min_fvz < 0.25)
    anchor_vals = min_sole_h[low_spd_mask] if low_spd_mask.any() else min_sole_h[finite_sole]
    anchor_p10 = float(np.percentile(anchor_vals, 10)) if len(anchor_vals) else float("inf")
    clip_anchored = bool(np.isfinite(anchor_p10) and anchor_p10 <= 0.010)

    # Near-support signal (no vz gate, >= 60ms persistence, only if clip_anchored, capped <= 25%)
    near_min_f = max(2, int(round(0.06 * fps_f)))
    near_raw = _filter_min_runs(clip_anchored & finite_sole & (min_sole_h <= 0.022), near_min_f)
    near_only_ratio = float(np.mean(near_raw & ~strict_stance)) if n_frames else 0.0
    warnings: list[str] = []
    near_cap_exceeded = near_only_ratio > 0.25
    if near_cap_exceeded:
        near_support = np.zeros(n_frames, dtype=bool)
        warnings.append("near_support_cap_exceeded")
    else:
        near_support = near_raw
        if near_only_ratio > 0.0:
            warnings.append("low_support_soft")

    # Valid non-foot support (knee/pelvis/hand <= 0.022m, |vz| < 0.15 m/s, >= 0.10s)
    nf_vz = _abs_vz(nonfoot_h)
    nf_min_f = max(2, int(round(0.10 * fps_f)))
    valid_nonfoot = _filter_min_runs(np.isfinite(nonfoot_h) & (nonfoot_h <= 0.022) & np.isfinite(nf_vz) & (nf_vz < 0.15), nf_min_f)
    nonfoot_ratio = float(np.mean(valid_nonfoot)) if n_frames else 0.0

    # Parse optional source stance mask (strictly tightening only)
    src_sup: np.ndarray | None = None
    if source_stance_mask is not None:
        sm = np.asarray(source_stance_mask, dtype=bool)
        if sm.ndim == 2 and sm.shape == (n_frames, 2):
            src_sup = sm[:, 0] | sm[:, 1]
        elif sm.ndim == 1 and len(sm) == n_frames:
            src_sup = sm

    evidence_level = "source_checked" if src_sup is not None else "self_contained"

    # Verified ballistic flight gaps on ~(strict_stance | near_support | valid_nonfoot)
    pre_supported = strict_stance | near_support | valid_nonfoot
    pre_gap = ~pre_supported
    verified_flight = np.zeros(n_frames, dtype=bool)
    flight_spans: list[dict[str, Any]] = []
    i = 0
    while i < n_frames:
        if pre_gap[i]:
            j = i
            while j < n_frames and pre_gap[j]:
                j += 1
            ok_f, finfo = _verify_flight_gap(i, j, com_z, min_sole_h, strict_stance, fps_f, src_sup)
            if ok_f:
                verified_flight[i:j] = True
                flight_spans.append(finfo)
            i = j
        else:
            i += 1

    # Residual unsupported frames
    residual = ~(strict_stance | near_support | valid_nonfoot | verified_flight)
    float_bad_frames: set[int] = set()
    float_reasons: list[str] = []

    # (a) Source-stance-mask comparison (strictly tightening)
    if src_sup is not None:
        min_src_frames = max(2, int(round(0.15 * fps_f)))
        cond_a = src_sup & finite_sole & (min_sole_h > 0.035)
        i = 0
        while i < n_frames:
            if cond_a[i]:
                j = i
                while j < n_frames and cond_a[j]:
                    j += 1
                if (j - i) > min_src_frames:
                    float_bad_frames.update(range(i, j))
                    if "source_stance_hover" not in float_reasons:
                        float_reasons.append("source_stance_hover")
                i = j
            else:
                i += 1

    # (b) Contiguous residual run > 0.25s
    min_nc_frames = max(2, int(round(0.25 * fps_f)))
    longest_run_f = 0
    i = 0
    while i < n_frames:
        if residual[i]:
            j = i
            while j < n_frames and residual[j]:
                j += 1
            run_len = j - i
            longest_run_f = max(longest_run_f, run_len)
            if run_len > min_nc_frames:
                float_bad_frames.update(range(i, j))
                if "non_ballistic_hover" not in float_reasons:
                    float_reasons.append("non_ballistic_hover")
            i = j
        else:
            i += 1
    longest_run_s = longest_run_f / fps_f

    # (c) 1s sliding-window split-hover anti-evasion gate (> 0.30s residual inside any 1.0s window)
    win_f = max(1, int(round(1.0 * fps_f)))
    max_roll_f = 0
    if n_frames > 0:
        res_i = residual.astype(np.int32)
        cs = np.concatenate(([0], np.cumsum(res_i)))
        if n_frames <= win_f:
            max_roll_f = int(cs[-1])
            if max_roll_f / fps_f > 0.30:
                float_bad_frames.update(np.flatnonzero(residual).tolist())
                if "split_hover_window" not in float_reasons:
                    float_reasons.append("split_hover_window")
        else:
            win_sums = cs[win_f:] - cs[:-win_f]
            max_roll_f = int(win_sums.max())
            bad_win_starts = np.flatnonzero(win_sums / fps_f > 0.30)
            if len(bad_win_starts):
                if "split_hover_window" not in float_reasons:
                    float_reasons.append("split_hover_window")
                for ws in bad_win_starts:
                    sub = np.flatnonzero(residual[ws:ws + win_f])
                    float_bad_frames.update((ws + sub).tolist())
    max_roll_s = max_roll_f / fps_f

    # (d) Entire-clip empty strict stance gate (never waived by near_support or flight)
    entire_clip_empty_contact = not strict_stance.any()
    if entire_clip_empty_contact:
        float_bad_frames.update(range(n_frames))
        if "empty_contact_hover" not in float_reasons:
            float_reasons.append("empty_contact_hover")

    if near_cap_exceeded and float_bad_frames and "near_support_cap_exceeded" not in float_reasons:
        float_reasons.append("near_support_cap_exceeded")

    return {
        "passed": len(float_bad_frames) == 0,
        "bad_frames": sorted(float_bad_frames),
        "reasons": float_reasons,
        "warnings": warnings,
        "evidence_level": evidence_level,
        "clip_anchored": clip_anchored,
        "anchor_p10_m": round(anchor_p10, 6) if np.isfinite(anchor_p10) else None,
        "near_support_only_ratio": round(near_only_ratio, 6),
        "nonfoot_support_ratio": round(nonfoot_ratio, 6),
        "longest_residual_run_s": round(longest_run_s, 4),
        "max_rolling_residual_1s_s": round(max_roll_s, 4),
        "verified_flight_spans": flight_spans,
        "strict_stance": strict_stance,
        "near_support": near_support,
        "valid_nonfoot": valid_nonfoot,
        "verified_flight": verified_flight,
        "residual": residual,
        "min_sole_h": min_sole_h,
    }


def _extract_event_frames(events: list[dict[str, Any]], kinds: set[str] | None = None) -> list[int]:
    frames: list[int] = []
    for e in events:
        if kinds is not None and e.get("kind") not in kinds:
            continue
        sf = e.get("frame")
        ef = e.get("end_frame")
        if sf is None:
            continue
        sf_i = int(sf)
        ef_i = int(ef) if ef is not None else (sf_i + 1)
        frames.extend(range(sf_i, max(sf_i + 1, ef_i)))
    return frames


def _build_check_intervals(per_check_frames: dict[str, list[int]]) -> tuple[dict[str, list[list[int]]], list[int]]:
    check_intervals: dict[str, list[list[int]]] = {}
    all_bad: set[int] = set()
    for name, frames in per_check_frames.items():
        if frames:
            uniq = sorted({int(f) for f in frames if int(f) >= 0})
            if uniq:
                check_intervals[name] = _frames_to_intervals(uniq, merge_gap=0)
                all_bad.update(uniq)
    return check_intervals, sorted(all_bad)


def from_kinora_state_report(report: Any, *, ref: dict[str, Any] | None = None, motion_sha256: str = "") -> dict[str, Any]:
    """Adapt a `kinora_state.certifier.verifier.VerificationReport` (or dict) into `kinora-verdict-v2`."""
    raw = report.to_dict() if hasattr(report, "to_dict") else dict(report)
    status = str(raw.get("status") or "UNCONVERGED").upper()
    if status not in VALID_STATUSES:
        status = "UNCONVERGED"
    raw_intervals = raw.get("violating_intervals") or []
    flat_frames: list[int] = []
    for iv in raw_intervals:
        if isinstance(iv, (list, tuple)) and len(iv) == 2:
            flat_frames.extend(range(int(iv[0]), max(int(iv[0]) + 1, int(iv[1]))))
    uniq_frames = sorted(set(flat_frames))
    merged_intervals = _frames_to_intervals(uniq_frames, merge_gap=4)
    exact_intervals = _frames_to_intervals(uniq_frames, merge_gap=0)
    metrics = {k: (round(float(v), 6) if isinstance(v, (int, float)) else v) for k, v in (raw.get("metrics") or {}).items()}
    return {
        "verdict_version": VERDICT_VERSION,
        "verdict_config_sha256": VERDICT_CONFIG_SHA256,
        "status": status,
        "validation_level": "L1",
        "achieved_level": "L1",
        "requested_level": "L1",
        "max_requested_level": "L1",
        "highest_passed_level": "L1" if status == "PASS" else None,
        "source_kind": "kinora_state_human",
        "ref": ref or {},
        "motion_sha256": motion_sha256,
        "metrics": metrics,
        "coverage": {
            "schema_finite": "CHECKED",
            "human_ground_penetration": "CHECKED",
            "human_self_collision_proxy": "CHECKED",
            "human_foot_skate": "CHECKED",
            "human_temporal_continuity": "CHECKED",
            "robot_joint_limits": "NOT_EVALUATED",
            "robot_surface_collision": "NOT_EVALUATED",
            "robot_ground_surface": "NOT_EVALUATED",
            "robot_ground_float": "NOT_EVALUATED",
            "robot_dynamics": "NOT_EVALUATED",
            "hardware_certification": "UNSUPPORTED",
        },
        "checks": {},
        "conflict_reasons": list(raw.get("conflict_reasons") or []),
        "unconverged_reasons": list(raw.get("unconverged_reasons") or []),
        "check_intervals": {"kinora_state": exact_intervals} if exact_intervals else {},
        "violating_frame_count": len(uniq_frames),
        "violating_intervals_exact": exact_intervals,
        "violating_intervals": merged_intervals,
        "scope_note": str(raw.get("scope_note") or "Adapted from kinora_state VerificationReport; human L1 only, not hardware certification."),
    }


def verify_human_arrays(
    keypoints3d: np.ndarray,
    transl: np.ndarray | None,
    fps: float,
    motion_sha256: str = "",
    *,
    max_level: str = "L1",
    text: str = "",
    topic: str = "",
    ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify human Y-up SMPL/SMPL-H trajectory (L0 schema/finite + L1 capsule/floor/skate/continuity)."""
    requested_level = (max_level or "L1").upper()
    if requested_level not in VALID_MAX_LEVELS:
        raise ValueError(f"无效的 max_level: {requested_level}")

    coverage: dict[str, str] = {
        "schema_finite": "CHECKED",
        "human_ground_penetration": "NOT_EVALUATED",
        "human_self_collision_proxy": "NOT_EVALUATED",
        "human_foot_skate": "NOT_EVALUATED",
        "human_temporal_continuity": "NOT_EVALUATED",
        "human_bone_stability": "NOT_EVALUATED",
        "robot_joint_limits": "UNSUPPORTED",
        "robot_surface_collision": "UNSUPPORTED",
        "robot_ground_surface": "UNSUPPORTED",
        "robot_ground_float": "UNSUPPORTED",
        "robot_dynamics": "UNSUPPORTED",
        "hardware_certification": "UNSUPPORTED",
    }
    checks: dict[str, bool | None] = {}
    metrics: dict[str, Any] = {}
    conflict_reasons: list[str] = []
    unconverged_reasons: list[str] = []
    per_check_frames: dict[str, list[int]] = {}

    kp = np.asarray(keypoints3d, dtype=np.float64)
    fps_f = float(fps)
    if kp.ndim != 3 or kp.shape[1] < 22 or kp.shape[2] != 3 or len(kp) < 2:
        conflict_reasons.append(f"invalid_human_keypoints_shape:{kp.shape}")
        return _finalize(
            status="CONFLICT",
            achieved_level="L0",
            requested_level=requested_level,
            highest_passed_level=None,
            source_kind="human",
            ref=ref,
            motion_sha256=motion_sha256,
            metrics=metrics,
            coverage=coverage,
            checks={"schema_finite": False},
            conflict_reasons=conflict_reasons,
            unconverged_reasons=unconverged_reasons,
            per_check_frames=per_check_frames,
            scope_note="Human L0 schema check failed.",
        )
    if transl is None:
        tr = kp[:, 0, :].copy()
    else:
        tr = np.asarray(transl, dtype=np.float64)
        if tr.shape != (len(kp), 3):
            conflict_reasons.append(f"transl_shape_mismatch:{tr.shape}")
            return _finalize(
                status="CONFLICT",
                achieved_level="L0",
                requested_level=requested_level,
                highest_passed_level=None,
                source_kind="human",
                ref=ref,
                motion_sha256=motion_sha256,
                metrics=metrics,
                coverage=coverage,
                checks={"schema_finite": False},
                conflict_reasons=conflict_reasons,
                unconverged_reasons=unconverged_reasons,
                per_check_frames=per_check_frames,
                scope_note="Human L0 translation shape mismatch.",
            )
    if not np.isfinite(fps_f) or not 1.0 <= fps_f <= 240.0:
        conflict_reasons.append(f"invalid_fps:{fps_f}")
        checks["schema_finite"] = False
    elif not np.isfinite(kp[:, :22, :]).all() or not np.isfinite(tr).all():
        nonfin = np.flatnonzero(~(np.isfinite(kp[:, :22, :]).all(axis=(1, 2)) & np.isfinite(tr).all(axis=1)))
        per_check_frames["schema_finite"] = nonfin.tolist()
        conflict_reasons.append("non_finite_coordinates")
        checks["schema_finite"] = False
    else:
        checks["schema_finite"] = True

    if checks["schema_finite"] is False or requested_level == "L0":
        ok0 = checks["schema_finite"] is True
        return _finalize(
            status="CONFLICT" if not ok0 else "PASS",
            achieved_level="L0",
            requested_level=requested_level,
            highest_passed_level="L0" if ok0 else None,
            source_kind="human",
            ref=ref,
            motion_sha256=motion_sha256,
            metrics={"frames": int(len(kp)), "fps": round(fps_f, 4)},
            coverage=coverage,
            checks=checks,
            conflict_reasons=conflict_reasons,
            unconverged_reasons=unconverged_reasons,
            per_check_frames=per_check_frames,
            scope_note="Human L0 schema/finiteness check only; L1 geometry not evaluated.",
        )

    # L1 checks: reuse g2h.body_quality.analyze + floor, bone, continuity
    from g2h.body_quality import analyze as body_analyze

    world = kp[:, :22, :] - kp[:, :1, :] + tr[:, None, :]
    metrics["frames"] = int(len(kp))
    metrics["fps"] = round(fps_f, 4)

    bq_ok = False
    try:
        bq = body_analyze({
            "motion": {"native_keypoints3d": kp[:min(len(kp), 3600)], "native_transl": tr[:min(len(kp), 3600)], "fps": fps_f},
            "text": text,
            "topic": topic,
        })
        bq_checks = bq.get("checks") or {}
        if bq_checks.get("self_collision_proxy") is not None:
            coverage["human_self_collision_proxy"] = "CHECKED"
            checks["human_self_collision_proxy"] = bool(bq_checks["self_collision_proxy"])
            if not checks["human_self_collision_proxy"]:
                unconverged_reasons.append("human_self_collision_proxy")
                per_check_frames["human_self_collision_proxy"] = [int(f) for f in (bq.get("issue_frames", {}).get("self_collision_proxy", []))]
        if bq_checks.get("stance_slide") is not None:
            coverage["human_foot_skate"] = "CHECKED"
            checks["human_foot_skate"] = bool(bq_checks["stance_slide"])
            metrics["slide_distance_proxy_m"] = round(float((bq.get("metrics") or {}).get("slide_distance_proxy_m") or 0.0), 4)
            if not checks["human_foot_skate"]:
                unconverged_reasons.append("human_foot_skate")
                per_check_frames["human_foot_skate"] = [int(f) for f in (bq.get("issue_frames", {}).get("stance_slide", []))]
        metrics["body_quality_flags"] = list(bq.get("flags") or [])
        bq_ok = True
    except Exception as exc:
        unconverged_reasons.append(f"body_quality_error:{type(exc).__name__}")

    # Floor penetration check (relative to y=0)
    foot_y = np.stack([world[:, 7, 1], world[:, 8, 1], world[:, 10, 1], world[:, 11, 1]], axis=1)
    min_y = float(foot_y.min())
    floor_pen = max(0.0, -min_y)
    metrics["min_foot_y_m"] = round(min_y, 4)
    metrics["max_floor_penetration_m"] = round(floor_pen, 4)
    coverage["human_ground_penetration"] = "CHECKED"
    pen_frames = np.flatnonzero(foot_y.min(axis=1) < -0.04)
    checks["human_ground_penetration"] = len(pen_frames) == 0
    if not checks["human_ground_penetration"]:
        unconverged_reasons.append("human_ground_penetration")
        per_check_frames["human_ground_penetration"] = pen_frames.tolist()

    # Temporal continuity (root step)
    root_step = np.linalg.norm(np.diff(world[:, 0, :], axis=0), axis=1)
    root_spd = root_step * fps_f
    max_step = float(root_step.max(initial=0.0))
    metrics["max_root_step_m"] = round(max_step, 4)
    metrics["max_root_speed_mps"] = round(float(root_spd.max(initial=0.0)), 4)
    coverage["human_temporal_continuity"] = "CHECKED"
    jump_frames = np.flatnonzero(root_step > 0.35) + 1
    checks["human_temporal_continuity"] = len(jump_frames) == 0
    if not checks["human_temporal_continuity"]:
        unconverged_reasons.append("human_temporal_continuity")
        per_check_frames["human_temporal_continuity"] = jump_frames.tolist()

    # Bone length stability (left/right shin)
    l_shin = np.linalg.norm(world[:, 4] - world[:, 7], axis=1)
    r_shin = np.linalg.norm(world[:, 5] - world[:, 8], axis=1)
    l_med = float(np.median(l_shin))
    r_med = float(np.median(r_shin))
    if l_med > 1e-4 and r_med > 1e-4:
        bone_dev = np.maximum(np.abs(l_shin - l_med) / l_med, np.abs(r_shin - r_med) / r_med)
        max_dev = float(bone_dev.max())
        metrics["max_bone_length_dev_ratio"] = round(max_dev, 4)
        coverage["human_bone_stability"] = "CHECKED"
        bone_frames = np.flatnonzero(bone_dev > 0.25)
        checks["human_bone_stability"] = len(bone_frames) == 0
        if not checks["human_bone_stability"]:
            unconverged_reasons.append("human_bone_stability")
            per_check_frames["human_bone_stability"] = bone_frames.tolist()

    required_ok = all(checks.get(k) is True for k in ("schema_finite", "human_ground_penetration", "human_temporal_continuity"))
    optional_failed = any(v is False for v in checks.values())
    l1_passed = required_ok and not optional_failed and bq_ok
    highest_passed = "L1" if l1_passed else ("L0" if checks.get("schema_finite") is True else None)

    if requested_level in ("L2", "L3", "L4"):
        # Honest refusal: never silently claim L2/L3/L4 PASS for human targets
        status = "UNSUPPORTED"
        scope_note = (
            f"Human target cannot satisfy requested_level={requested_level}; "
            "L1 checks completed honestly, robot geometry/dynamics/hardware are UNSUPPORTED."
        )
    else:
        status = "PASS" if l1_passed else "UNCONVERGED"
        scope_note = (
            "Human L1 capsule self-collision proxy, floor penetration, stance skate, bone stability, "
            "and temporal continuity. Not robot geometry or hardware certification."
        )

    return _finalize(
        status=status,
        achieved_level="L1",
        requested_level=requested_level,
        highest_passed_level=highest_passed,
        source_kind="human",
        ref=ref,
        motion_sha256=motion_sha256,
        metrics=metrics,
        coverage=coverage,
        checks=checks,
        conflict_reasons=conflict_reasons,
        unconverged_reasons=unconverged_reasons,
        per_check_frames=per_check_frames,
        scope_note=scope_note,
    )


def verify_robot_arrays(
    qpos: np.ndarray,
    fps: float,
    robot: str,
    motion_sha256: str = "",
    *,
    joint_names: list[str] | None = None,
    declared_robot_sha256: str | None = None,
    max_level: str = "L2",
    model=None,
    expected_model_sha256: str | None = None,
    robot_bundle_sha256: str | None = None,
    collision_body_pairs: list[tuple[str, str]] | None = None,
    dynamics_profile: dict[str, Any] | None = None,
    source_stance_mask: np.ndarray | None = None,
    ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify robot Z-up MuJoCo trajectory across L0 (contract), L2 (kinematics/libccd), and optional L3 (dynamics)."""
    import mujoco
    from retarget_clearance import MIN_EXPORT_CLEARANCE_M, validate as clearance_validate
    from retarget_quality import bottom as geom_bottom, collision_pairs as default_collision_pairs
    from robot_diagnostics import temporal as temporal_check

    requested_level = (max_level or "L2").upper()
    if requested_level not in VALID_MAX_LEVELS:
        raise ValueError(f"无效的 max_level: {requested_level}")

    is_23dof = _is_23dof_robot(robot)
    coverage: dict[str, str] = {
        "contract_robot_sha256": "NOT_EVALUATED",
        "contract_joint_order": "NOT_EVALUATED",
        "schema_finite": "CHECKED",
        "root_quaternion": "NOT_EVALUATED",
        "joint_limits": "NOT_EVALUATED",
        "surface_collision": "NOT_EVALUATED",
        "ground_surface": "NOT_EVALUATED",
        "robot_ground_float": "NOT_EVALUATED",
        "temporal_continuity": "NOT_EVALUATED",
        "foot_slide_proxy": "NOT_EVALUATED",
        "wrist_neutral": "NOT_EVALUATED" if is_23dof else "UNSUPPORTED",
        "dynamics": "NOT_EVALUATED" if robot == "unitree_g1_23dof" else "UNSUPPORTED",
        "hardware_certification": "UNSUPPORTED",
    }
    checks: dict[str, bool | None] = {}
    metrics: dict[str, Any] = {}
    conflict_reasons: list[str] = []
    unconverged_reasons: list[str] = []
    per_check_frames: dict[str, list[int]] = {}

    if model is None:
        from retarget_robots import model_path
        mp = model_path(robot)
        model = mujoco.MjModel.from_xml_path(str(mp))
        actual_sha = hashlib.sha256(mp.read_bytes()).hexdigest()
        bundle_sha = robot_bundle_sha256 or compute_robot_bundle_sha256(robot)
    else:
        actual_sha = expected_model_sha256 or ""
        bundle_sha = robot_bundle_sha256 or ""
        if not bundle_sha:
            try:
                bundle_sha = compute_robot_bundle_sha256(robot)
            except Exception:
                bundle_sha = actual_sha

    expected_joints = [model.joint(j).name for j in range(1, model.njnt)]
    metrics["robot"] = robot
    metrics["expected_robot_sha256"] = actual_sha or None
    metrics["robot_bundle_sha256"] = bundle_sha or None

    # L0 contract validation: robot_sha256 & joint_names order
    if declared_robot_sha256 and actual_sha:
        coverage["contract_robot_sha256"] = "CHECKED"
        if declared_robot_sha256.strip().lower() != actual_sha.strip().lower():
            conflict_reasons.append(f"robot_sha256_mismatch:{declared_robot_sha256[:12]}!={actual_sha[:12]}")
            checks["contract_robot_sha256"] = False
        else:
            checks["contract_robot_sha256"] = True
    if joint_names is not None and len(joint_names) > 0:
        coverage["contract_joint_order"] = "CHECKED"
        if list(joint_names) != expected_joints:
            conflict_reasons.append("joint_names_order_mismatch")
            checks["contract_joint_order"] = False
        else:
            checks["contract_joint_order"] = True

    q = np.asarray(qpos, dtype=np.float64)
    fps_f = float(fps)
    if q.ndim != 2 or q.shape[1] != model.nq or len(q) < 2:
        conflict_reasons.append(f"invalid_qpos_shape:{q.shape}_expected_nq_{model.nq}")
        checks["schema_finite"] = False
    elif not np.isfinite(fps_f) or not 1.0 <= fps_f <= 240.0:
        conflict_reasons.append(f"invalid_fps:{fps_f}")
        checks["schema_finite"] = False
    elif not np.isfinite(q).all():
        nonfin = np.flatnonzero(~np.isfinite(q).all(axis=1))
        per_check_frames["schema_finite"] = nonfin.tolist()
        conflict_reasons.append("non_finite_qpos")
        checks["schema_finite"] = False
    else:
        checks["schema_finite"] = True

    if conflict_reasons:
        return _finalize(
            status="CONFLICT",
            achieved_level="L0",
            requested_level=requested_level,
            highest_passed_level=None,
            source_kind="robot",
            ref=ref,
            motion_sha256=motion_sha256,
            robot_bundle_sha256=bundle_sha,
            metrics=metrics,
            coverage=coverage,
            checks=checks,
            conflict_reasons=conflict_reasons,
            unconverged_reasons=unconverged_reasons,
            per_check_frames=per_check_frames,
            scope_note="L0 contract or schema mismatch; higher-level checks aborted.",
        )

    metrics["frames"] = int(len(q))
    metrics["fps"] = round(fps_f, 4)

    if requested_level in ("L0", "L1"):
        return _finalize(
            status="NOT_EVALUATED" if requested_level == "L1" else "PASS",
            achieved_level="L0",
            requested_level=requested_level,
            highest_passed_level="L0",
            source_kind="robot",
            ref=ref,
            motion_sha256=motion_sha256,
            robot_bundle_sha256=bundle_sha,
            metrics=metrics,
            coverage=coverage,
            checks=checks,
            conflict_reasons=conflict_reasons,
            unconverged_reasons=unconverged_reasons,
            per_check_frames=per_check_frames,
            scope_note="Robot L0 contract/schema check only; L2 kinematics & collision not evaluated.",
        )

    # L2 checks
    # 1. Root quaternion norm
    qnorm_err = np.abs(np.linalg.norm(q[:, 3:7], axis=1) - 1.0)
    coverage["root_quaternion"] = "CHECKED"
    qbad = np.flatnonzero(qnorm_err >= 0.01)
    checks["root_quaternion"] = len(qbad) == 0
    metrics["max_root_quat_norm_err"] = round(float(qnorm_err.max()), 6)
    if not checks["root_quaternion"]:
        unconverged_reasons.append("root_quaternion_norm")
        per_check_frames["root_quaternion"] = qbad.tolist()

    # 2. Joint limits & wrist neutral (23-DoF only)
    max_viol = 0.0
    min_margin = float("inf")
    wrist_err = 0.0
    has_wrist = False
    jlimit_frames: set[int] = set()
    wrist_frames: set[int] = set()
    for j in range(1, model.njnt):
        if model.jnt_type[j] not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            continue
        adr = int(model.jnt_qposadr[j])
        qj = q[:, adr]
        lo, hi = float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1])
        if model.jnt_limited[j]:
            v = float(max(np.max(lo - qj), np.max(qj - hi)))
            margin = float(min(np.min(qj - lo), np.min(hi - qj)))
            max_viol = max(max_viol, v)
            min_margin = min(min_margin, margin)
            jf = np.flatnonzero((qj < lo - 0.02) | (qj > hi + 0.02))
            if len(jf):
                jlimit_frames.update(jf.tolist())
        jname = model.joint(j).name
        if is_23dof and "wrist" in jname.casefold():
            has_wrist = True
            target0 = float(np.clip(0.0, lo, hi)) if model.jnt_limited[j] else 0.0
            diff = np.abs(qj - target0)
            wrist_err = max(wrist_err, float(diff.max()))
            wf = np.flatnonzero(diff > 1e-5)
            if len(wf):
                wrist_frames.update(wf.tolist())

    coverage["joint_limits"] = "CHECKED"
    checks["joint_limits"] = max_viol <= 0.02
    metrics["max_joint_violation_rad"] = round(max_viol, 6)
    metrics["min_joint_margin_rad"] = round(min_margin if np.isfinite(min_margin) else 0.0, 6)
    if not checks["joint_limits"]:
        unconverged_reasons.append("joint_limits")
        per_check_frames["joint_limits"] = sorted(jlimit_frames)

    if is_23dof:
        if has_wrist:
            coverage["wrist_neutral"] = "CHECKED"
            checks["wrist_neutral"] = wrist_err <= 1e-5
            metrics["wrist_error_rad"] = round(wrist_err, 6)
            if not checks["wrist_neutral"]:
                unconverged_reasons.append("wrist_neutral")
                per_check_frames["wrist_neutral"] = sorted(wrist_frames)
        else:
            coverage["wrist_neutral"] = "NOT_EVALUATED"
            checks["wrist_neutral"] = None
    else:
        coverage["wrist_neutral"] = "UNSUPPORTED"
        checks["wrist_neutral"] = None

    # 3. Surface self-collision (libccd) — full failed_frame_indices
    pairs = collision_body_pairs
    if pairs is None:
        try:
            pairs = default_collision_pairs(model, robot)
        except ValueError:
            pairs = None
    if pairs:
        try:
            clr = clearance_validate(model, q, pairs, minimum=MIN_EXPORT_CLEARANCE_M)
            coverage["surface_collision"] = "CHECKED"
            checks["surface_collision"] = bool(clr["passed"])
            min_clr = float((clr.get("worst") or {}).get("distance_m", 1.0))
            metrics["min_clearance_m"] = round(min_clr, 6)
            metrics["max_collision_penetration_m"] = round(max(0.0, -min_clr), 6)
            metrics["collision_failed_frames"] = int(clr.get("failed_frames", 0))
            metrics["collision_checked_pairs"] = int(clr.get("checked_body_pairs", 0))
            if not checks["surface_collision"]:
                unconverged_reasons.append("surface_collision")
                failed_idx = clr.get("failed_frame_indices")
                if failed_idx is None:
                    failed_idx = [int(e["frame"]) for e in (clr.get("examples") or [])]
                per_check_frames["surface_collision"] = [int(f) for f in failed_idx]
        except Exception as exc:
            coverage["surface_collision"] = "NOT_EVALUATED"
            checks["surface_collision"] = None
            unconverged_reasons.append(f"collision_eval_error:{type(exc).__name__}")
    else:
        coverage["surface_collision"] = "UNSUPPORTED"
        checks["surface_collision"] = None

    # 4. Ground surface penetration (all collision geoms) + sole-only hysteresis stance & foot slide & ground_float (v2.1)
    geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] and (model.geom_contype[g] or model.geom_conaffinity[g])]
    left_soles, right_soles = sole_geom_indices(model, robot)
    sole_geoms = left_soles + right_soles
    nonfoot_geoms = _nonfoot_support_geoms(model)
    root_sub_id = 1 if model.nbody > 1 else 0

    data = mujoco.MjData(model)
    n_frames = len(q)
    minimum_z = 0.0
    complete_ground = bool(geoms)
    ground_bad_frames: list[int] = []
    l_sole_h = np.full(n_frames, np.nan, dtype=np.float64)
    r_sole_h = np.full(n_frames, np.nan, dtype=np.float64)
    nonfoot_h = np.full(n_frames, np.nan, dtype=np.float64)
    com_z = np.full(n_frames, np.nan, dtype=np.float64)
    l_sole_xy = np.zeros((n_frames, 2), dtype=np.float64)
    r_sole_xy = np.zeros((n_frames, 2), dtype=np.float64)
    # Per-geom heights/positions for accurate per-sphere stance slide
    sole_h_mat = np.full((n_frames, len(sole_geoms)), np.nan, dtype=np.float64)
    sole_xy_mat = np.zeros((n_frames, len(sole_geoms), 2), dtype=np.float64)

    for frame, pose in enumerate(q):
        data.qpos[:] = pose
        mujoco.mj_forward(model, data)
        com_z[frame] = float(data.subtree_com[root_sub_id][2])
        lows = {g: geom_bottom(model, data, g) for g in geoms}
        complete_ground = complete_ground and all(v is not None for v in lows.values())
        finite_lows = [v for v in lows.values() if v is not None]
        if finite_lows:
            fmin = min(finite_lows)
            minimum_z = min(minimum_z, fmin)
            if fmin < -0.03:
                ground_bad_frames.append(frame)
        if nonfoot_geoms:
            nf_vals = [lows[g] for g in nonfoot_geoms if lows.get(g) is not None]
            if nf_vals:
                nonfoot_h[frame] = min(nf_vals)
        if left_soles:
            lh = [lows[g] for g in left_soles if lows.get(g) is not None]
            if lh:
                l_sole_h[frame] = min(lh)
                # Use lowest sphere XY as active contact point
                best_g = min((g for g in left_soles if lows.get(g) is not None), key=lambda g: lows[g])
                l_sole_xy[frame] = data.geom_xpos[best_g, :2]
        if right_soles:
            rh = [lows[g] for g in right_soles if lows.get(g) is not None]
            if rh:
                r_sole_h[frame] = min(rh)
                best_g = min((g for g in right_soles if lows.get(g) is not None), key=lambda g: lows[g])
                r_sole_xy[frame] = data.geom_xpos[best_g, :2]
        for gi, g in enumerate(sole_geoms):
            v = lows.get(g)
            sole_h_mat[frame, gi] = v if v is not None else float("nan")
            sole_xy_mat[frame, gi] = data.geom_xpos[g, :2]

    if complete_ground:
        coverage["ground_surface"] = "CHECKED"
        checks["ground_surface"] = minimum_z >= -0.03
        metrics["max_ground_penetration_m"] = round(max(0.0, -minimum_z), 6)
        if not checks["ground_surface"]:
            unconverged_reasons.append("ground_surface")
            per_check_frames["ground_surface"] = ground_bad_frames
    else:
        coverage["ground_surface"] = "NOT_EVALUATED"
        checks["ground_surface"] = None

    # Hysteresis stance detection per side (strict_stance UNCHANGED for foot_slide_proxy & fidelity_contract)
    has_soles = bool(left_soles or right_soles)
    contact_coverage_ratio: float | None = None
    if has_soles:
        l_stance = detect_stance_hysteresis(l_sole_h, fps_f) if left_soles else np.zeros(n_frames, dtype=bool)
        r_stance = detect_stance_hysteresis(r_sole_h, fps_f) if right_soles else np.zeros(n_frames, dtype=bool)
        any_stance = l_stance | r_stance
        contact_coverage_ratio = float(any_stance.mean())
        metrics["contact_coverage_ratio"] = round(contact_coverage_ratio, 6)

        # Measure foot slide across strict hysteresis stance frames for each sole geom
        slide_vals: list[np.ndarray] = []
        slide_bad_frames: set[int] = set()
        for gi, g in enumerate(sole_geoms):
            side_stance = l_stance if g in left_soles else r_stance
            # Active geom contact: side is in hysteresis stance AND this geom is near the floor
            gh = sole_h_mat[:, gi]
            gm = side_stance & np.isfinite(gh) & (gh < 0.025)
            pair_m = gm[:-1] & gm[1:]
            if pair_m.any():
                spd = np.linalg.norm(np.diff(sole_xy_mat[:, gi, :], axis=0), axis=1) * fps_f
                slide_vals.append(spd[pair_m])
                sf = np.flatnonzero(pair_m & (spd > 0.35))
                if len(sf):
                    slide_bad_frames.update((sf + 1).tolist())

        # v2.1 multi-signal ground-float gate (strict_stance | near_support | valid_nonfoot | verified_flight)
        gf = _eval_ground_float_v21(
            l_sole_h=l_sole_h,
            r_sole_h=r_sole_h,
            left_soles=left_soles,
            right_soles=right_soles,
            l_stance=l_stance,
            r_stance=r_stance,
            com_z=com_z,
            nonfoot_h=nonfoot_h,
            fps_f=fps_f,
            source_stance_mask=source_stance_mask,
        )
        min_sole_h = gf["min_sole_h"]
        coverage["robot_ground_float"] = "CHECKED"
        checks["robot_ground_float"] = bool(gf["passed"])
        metrics["max_sole_height_m"] = round(float(np.nanmax(min_sole_h)) if np.isfinite(min_sole_h).any() else 0.0, 6)
        metrics["min_sole_height_m"] = round(float(np.nanmin(min_sole_h)) if np.isfinite(min_sole_h).any() else 0.0, 6)
        metrics["ground_float_reasons"] = list(gf["reasons"])
        metrics["ground_float_evidence_level"] = gf["evidence_level"]
        metrics["clip_anchored"] = bool(gf["clip_anchored"])
        metrics["anchor_p10_m"] = gf["anchor_p10_m"]
        metrics["near_support_only_ratio"] = gf["near_support_only_ratio"]
        metrics["nonfoot_support_ratio"] = gf["nonfoot_support_ratio"]
        metrics["longest_residual_run_s"] = gf["longest_residual_run_s"]
        metrics["max_rolling_residual_1s_s"] = gf["max_rolling_residual_1s_s"]
        metrics["verified_flight_count"] = len(gf["verified_flight_spans"])
        if gf["verified_flight_spans"]:
            metrics["verified_flight_spans"] = gf["verified_flight_spans"]
        if gf["warnings"]:
            metrics["warnings"] = list(dict.fromkeys(list(metrics.get("warnings") or []) + gf["warnings"]))
        if not checks["robot_ground_float"]:
            unconverged_reasons.append("robot_ground_float")
            per_check_frames["robot_ground_float"] = gf["bad_frames"]

        # Foot slide proxy result
        if slide_vals:
            all_slide = np.concatenate(slide_vals)
            slide_mean = float(all_slide.mean())
            slide_p95 = float(np.percentile(all_slide, 95))
            slide_max = float(all_slide.max())
            coverage["foot_slide_proxy"] = "CHECKED"
            checks["foot_slide_proxy"] = slide_mean <= 0.35
            metrics["contact_slide_proxy_mps"] = round(slide_mean, 6)
            metrics["contact_slide_p95_mps"] = round(slide_p95, 6)
            metrics["contact_slide_max_mps"] = round(slide_max, 6)
            if not checks["foot_slide_proxy"]:
                unconverged_reasons.append("foot_slide_proxy")
                per_check_frames["foot_slide_proxy"] = sorted(slide_bad_frames)
        else:
            coverage["foot_slide_proxy"] = "NOT_EVALUATED"
            checks["foot_slide_proxy"] = None
            metrics["contact_slide_proxy_mps"] = None
            metrics["contact_slide_p95_mps"] = None
            metrics["contact_slide_max_mps"] = None
    else:
        coverage["foot_slide_proxy"] = "UNSUPPORTED"
        checks["foot_slide_proxy"] = None
        coverage["robot_ground_float"] = "UNSUPPORTED"
        checks["robot_ground_float"] = None
        metrics["contact_coverage_ratio"] = None

    # 5. Temporal continuity
    timing = temporal_check(model, q, fps_f)
    coverage["temporal_continuity"] = "CHECKED"
    checks["temporal_continuity"] = bool(timing["passed"])
    metrics["root_step_max_m"] = round(float(timing["root_step_max_m"]), 6)
    metrics["root_acceleration_max_m_s2"] = round(float(timing["root_acceleration_max_m_s2"]), 4)
    if not checks["temporal_continuity"]:
        unconverged_reasons.append("temporal_continuity")
        per_check_frames["temporal_continuity"] = _extract_event_frames(timing.get("events") or [])

    achieved_level = "L2"

    # Optional L3 dynamics (only when requested AND supported)
    if requested_level in ("L3", "L4"):
        if robot == "unitree_g1_23dof" or dynamics_profile is not None:
            from robot_dynamics import builtin_profile, evaluate as dyn_evaluate
            try:
                prof = dynamics_profile if dynamics_profile is not None else builtin_profile(robot)
                dyn = dyn_evaluate(model, q, fps_f, prof)
                if dyn.get("status") == "unverified":
                    coverage["dynamics"] = "NOT_EVALUATED"
                    checks["dynamics"] = None
                    unconverged_reasons.append("dynamics_unverified:" + str(dyn.get("reason") or ""))
                else:
                    coverage["dynamics"] = "CHECKED"
                    checks["dynamics"] = bool(dyn["passed"])
                    achieved_level = "L3"
                    dyn_m = dyn.get("metrics") or {}
                    metrics["dynamics_root_force_ratio"] = round(float(dyn_m.get("root_force_ratio", 0.0)), 6)
                    metrics["dynamics_actuator_utilization"] = round(float(dyn_m.get("actuator_utilization", 0.0)), 6)
                    metrics["dynamics_replay_steps"] = int(dyn.get("replay_steps", 0))
                    if not checks["dynamics"]:
                        unconverged_reasons.append("dynamics")
                        per_check_frames["dynamics"] = _extract_event_frames(dyn.get("events") or [])
            except Exception as exc:
                coverage["dynamics"] = "NOT_EVALUATED"
                checks["dynamics"] = None
                unconverged_reasons.append(f"dynamics_error:{type(exc).__name__}")
        else:
            coverage["dynamics"] = "UNSUPPORTED"
            checks["dynamics"] = None
    else:
        coverage["dynamics"] = "NOT_EVALUATED" if (robot == "unitree_g1_23dof" or dynamics_profile is not None) else "UNSUPPORTED"
        checks["dynamics"] = None

    # Determine honest overall status & highest_passed_level
    required_l2 = ("schema_finite", "root_quaternion", "joint_limits", "surface_collision", "ground_surface", "temporal_continuity")
    l2_ok = (
        all(checks.get(k) is True for k in required_l2)
        and checks.get("foot_slide_proxy") is not False
        and checks.get("robot_ground_float") is not False
    )
    if is_23dof and checks.get("wrist_neutral") is False:
        l2_ok = False
    l3_ok = (checks.get("dynamics") is True) if (requested_level in ("L3", "L4") and achieved_level == "L3") else False

    if l3_ok:
        highest_passed_level: str | None = "L3"
    elif l2_ok:
        highest_passed_level = "L2"
    elif checks.get("schema_finite") is True:
        highest_passed_level = "L0"
    else:
        highest_passed_level = None

    if requested_level in ("L3", "L4") and checks.get("dynamics") is None and l2_ok:
        status = "UNSUPPORTED" if coverage["dynamics"] == "UNSUPPORTED" else "NOT_EVALUATED"
    elif requested_level == "L4" and l3_ok:
        status = "UNSUPPORTED"
    elif l2_ok and (requested_level == "L2" or l3_ok):
        if any(checks.get(k) is None for k in required_l2):
            status = "NOT_EVALUATED"
        else:
            status = "PASS"
    else:
        status = "UNCONVERGED"

    return _finalize(
        status=status,
        achieved_level=achieved_level,
        requested_level=requested_level,
        highest_passed_level=highest_passed_level,
        source_kind="robot",
        ref=ref,
        motion_sha256=motion_sha256,
        robot_bundle_sha256=bundle_sha,
        metrics=metrics,
        coverage=coverage,
        checks=checks,
        conflict_reasons=conflict_reasons,
        unconverged_reasons=unconverged_reasons,
        per_check_frames=per_check_frames,
        scope_note="Selected-surface MuJoCo libccd kinematics with sole-only hysteresis stance & ground-float gate (L2), optional model-conditioned dynamics replay (L3 for G1). Hardware certification (L4) is UNSUPPORTED.",
    )


def _finalize(
    *,
    status: str,
    achieved_level: str,
    requested_level: str,
    highest_passed_level: str | None,
    source_kind: str,
    ref: dict[str, Any] | None,
    motion_sha256: str,
    metrics: dict[str, Any],
    coverage: dict[str, str],
    checks: dict[str, bool | None],
    conflict_reasons: list[str],
    unconverged_reasons: list[str],
    per_check_frames: dict[str, list[int]],
    scope_note: str,
    robot_bundle_sha256: str = "",
) -> dict[str, Any]:
    check_intervals, all_bad_frames = _build_check_intervals(per_check_frames)
    exact_intervals = _frames_to_intervals(all_bad_frames, merge_gap=0)
    merged_intervals = _frames_to_intervals(all_bad_frames, merge_gap=4)
    return {
        "verdict_version": VERDICT_VERSION,
        "verdict_config_sha256": VERDICT_CONFIG_SHA256,
        "status": status,
        "validation_level": achieved_level,
        "achieved_level": achieved_level,
        "requested_level": requested_level,
        "max_requested_level": requested_level,
        "highest_passed_level": highest_passed_level,
        "source_kind": source_kind,
        "ref": ref or {},
        "motion_sha256": motion_sha256,
        **({"robot_bundle_sha256": robot_bundle_sha256} if robot_bundle_sha256 else {}),
        "metrics": metrics,
        "coverage": coverage,
        "checks": checks,
        "conflict_reasons": list(dict.fromkeys(conflict_reasons)),
        "unconverged_reasons": list(dict.fromkeys(unconverged_reasons)),
        "check_intervals": check_intervals,
        "violating_frame_count": len(all_bad_frames),
        "violating_intervals_exact": exact_intervals,
        "violating_intervals": merged_intervals,
        "scope_note": scope_note,
    }


def compute_verdict(store, retarget, user, query: dict[str, list[str]]) -> dict[str, Any]:
    """Unified HTTP/Gadget entrypoint for motion verdict verification."""
    def _first(key: str) -> str:
        val = query.get(key, [""])
        return (val[0] if isinstance(val, list) else str(val)).strip()

    motion_id = _first("motion_id") or _first("id")
    cid = _first("collection_id")
    item_id = _first("item_id")
    robot = _first("robot")
    job_id = _first("job_id")
    intended_use = _first("intended_use")
    raw_max_level = _first("max_level")
    if raw_max_level:
        max_level = raw_max_level.upper()
    else:
        max_level = "L2" if (robot or job_id) else "L1"
    if max_level not in VALID_MAX_LEVELS:
        raise ValueError(f"无效的 max_level: {max_level}")

    from motion_digest import _load_human_npz_bytes, _load_robot_npz_bytes

    if job_id:
        job = retarget.get(job_id, user)
        path = retarget.result(job_id, user, "result.npz")
        raw = path.read_bytes()
        qpos, fps, jnames, meta = _load_robot_npz_bytes(raw)
        return verify_robot_arrays(
            qpos,
            fps,
            job["robot"],
            _sha256_bytes(raw),
            joint_names=jnames or None,
            declared_robot_sha256=meta.get("robot_sha256"),
            max_level=max_level,
            ref={"job_id": job_id, "motion_id": job.get("motion_id"), "robot": job["robot"]},
        )

    if cid and item_id:
        import public_collections as pc
        if robot:
            col, rt = pc._get_retarget_row(store, cid, item_id, robot, user, intended_use=intended_use)
            raw = pc._read_retarget_bytes(store, retarget, rt)
            qpos, fps, jnames, meta = _load_robot_npz_bytes(raw)
            out = verify_robot_arrays(
                qpos,
                fps,
                robot,
                rt.get("result_sha256") or _sha256_bytes(raw),
                joint_names=jnames or None,
                declared_robot_sha256=meta.get("robot_sha256") or rt.get("robot_sha256") or None,
                max_level=max_level,
                ref={"collection_id": cid, "item_id": item_id, "robot": robot},
            )
            out["rights_policy"] = pc.resolve_policy_for_row(col)
            out["provenance"] = pc.format_provenance(rt)
            return out
        col, item = pc._get_item_row(store, cid, item_id, user, intended_use=intended_use)
        raw = pc._read_source_bytes(store, item, user)
        kp, tr, fps = _load_human_npz_bytes(raw)
        out = verify_human_arrays(
            kp,
            tr,
            fps,
            item.get("source_sha256") or _sha256_bytes(raw),
            max_level=max_level,
            text=item.get("title") or "",
            topic=item.get("category") or "",
            ref={"collection_id": cid, "item_id": item_id},
        )
        out["rights_policy"] = pc.resolve_policy_for_row(col)
        return out

    if motion_id:
        from gadget_library import detail, source_npz
        info = detail(store, motion_id, user)
        raw = source_npz(store, motion_id, user)
        kp, tr, fps = _load_human_npz_bytes(raw)
        return verify_human_arrays(
            kp,
            tr,
            fps,
            _sha256_bytes(raw),
            max_level=max_level,
            text=info.get("text") or "",
            topic=info.get("topic") or "",
            ref={"motion_id": motion_id},
        )

    raise ValueError("必须提供 motion_id、job_id 或 collection_id + item_id")
