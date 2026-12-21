"""Normalized seam cost model with hard caps, semantic floor, and JSONL telemetry (M3.1).

Cost formula:
  C_seam = 0.25*C_support + 0.20*C_vel + 0.15*C_foot + 0.15*C_pose
         + 0.10*C_yawrate + 0.10*C_height + 0.05*C_dur
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import random
import threading
import time
from typing import Any

SEAM_COST_VERSION = "seam-cost-v1"
SEMANTIC_SCORE_FLOOR = 0.12

SEAM_WEIGHTS: dict[str, float] = {
    "support": 0.25,
    "vel": 0.20,
    "foot": 0.15,
    "pose": 0.15,
    "yawrate": 0.10,
    "height": 0.10,
    "dur": 0.05,
}

# Hard per-feature caps preventing high semantic score from buying a teleport seam
HARD_SEAM_CAPS: dict[str, float] = {
    "facing_rel_vel_gap_mps": 2.2,
    "speed_gap_mps": 2.2,
    "pelvis_height_gap_m": 0.45,
    "pose_geodesic_gap_rad": 1.65,
    "yaw_rate_gap_dps": 180.0,
    "foot_pos_gap_m": 0.85,
}

# Normalization scales (mapping raw feature -> [0, 1+])
_NORM_SCALES = {
    "vel": 1.2,
    "foot": 0.45,
    "pose": 1.0,
    "yawrate": 90.0,
    "height": 0.25,
    "dur": 2.0,
}

_TELEMETRY_LOCK = threading.Lock()


def score_seam_features(
    features: dict[str, Any],
    *,
    enforce_caps: bool = True,
) -> dict[str, Any]:
    """Compute normalized `C_seam`, per-component breakdown, and hard-cap violations."""
    violations: list[str] = []
    if enforce_caps:
        for k, cap in HARD_SEAM_CAPS.items():
            val = float(features.get(k) or 0.0)
            if val > cap:
                violations.append(f"{k}:{val:.3f}>{cap:.3f}")

    c_support = float(features.get("support_mismatch") or 0.0)
    vel_raw = max(
        float(features.get("facing_rel_vel_gap_mps") or 0.0),
        float(features.get("speed_gap_mps") or 0.0),
    )
    c_vel = min(2.0, vel_raw / _NORM_SCALES["vel"])
    c_foot = min(2.0, float(features.get("foot_pos_gap_m") or 0.0) / _NORM_SCALES["foot"])
    c_pose = min(2.0, float(features.get("pose_geodesic_gap_rad") or 0.0) / _NORM_SCALES["pose"])
    c_yawrate = min(2.0, float(features.get("yaw_rate_gap_dps") or 0.0) / _NORM_SCALES["yawrate"])
    c_height = min(2.0, float(features.get("pelvis_height_gap_m") or 0.0) / _NORM_SCALES["height"])
    c_dur = min(2.0, float(features.get("duration_slack_s") or 0.0) / _NORM_SCALES["dur"])

    total = (
        SEAM_WEIGHTS["support"] * c_support
        + SEAM_WEIGHTS["vel"] * c_vel
        + SEAM_WEIGHTS["foot"] * c_foot
        + SEAM_WEIGHTS["pose"] * c_pose
        + SEAM_WEIGHTS["yawrate"] * c_yawrate
        + SEAM_WEIGHTS["height"] * c_height
        + SEAM_WEIGHTS["dur"] * c_dur
    )
    if violations:
        total += 10.0 * len(violations)

    return {
        "seam_cost_version": SEAM_COST_VERSION,
        "cost": round(float(total), 5),
        "feasible": len(violations) == 0,
        "cap_violations": violations,
        "components": {
            "support": round(c_support, 4),
            "vel": round(c_vel, 4),
            "foot": round(c_foot, 4),
            "pose": round(c_pose, 4),
            "yawrate": round(c_yawrate, 4),
            "height": round(c_height, 4),
            "dur": round(c_dur, 4),
        },
    }


def log_seam_telemetry(
    store_root: Path | str | None,
    record: dict[str, Any],
    *,
    executed: bool,
    alt_sample_prob: float = 0.20,
    rng: random.Random | None = None,
) -> bool:
    """Append JSONL seam record (100% executed seams + 20% random alternative seams)."""
    if store_root is None:
        return False
    if not executed:
        r = rng.random() if rng is not None else random.random()
        if r >= alt_sample_prob:
            return False
    path = Path(store_root).resolve() / "review" / "seam_telemetry.jsonl"
    entry = {
        "ts": round(time.time(), 3),
        "version": SEAM_COST_VERSION,
        "executed": bool(executed),
        **record,
    }
    line = json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _TELEMETRY_LOCK:
            with open(path, "a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
        return True
    except OSError:
        return False
