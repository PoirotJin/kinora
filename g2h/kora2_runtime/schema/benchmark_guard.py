"""Benchmark zero-leakage and license-tier audit guards for motion_foundation_v2.

Compatible with Eido's locked AMASS held-out collections and manifest SHA/path lists,
plus Kinora's commercial-clean isolation guard.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

from g2h.kora2_runtime.schema.foundation_v2 import LicenseTier, WorldStateEpisode


# Held-out AMASS evaluation collections locked in eido/scripts/build_amass_1k_stratified.py
LOCKED_AMASS_EVAL_COLLECTIONS: frozenset[str] = frozenset(
    {
        "ACCAD",
        "BMLmovi",
        "BioMotionLab_NTroje",
        "CMU",
        "Eyes_Japan_Dataset",
        "KIT",
        "MPI_HDM05",
    }
)


def load_locked_eval_ids(manifest_paths: Sequence[str | Path]) -> tuple[set[str], set[str]]:
    """Collect locked motion_ids and raw_paths from existing benchmark manifests."""
    locked_motion_ids: set[str] = set()
    locked_raw_paths: set[str] = set()
    for p in manifest_paths:
        path = Path(p)
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        for key in ("semqa_2k_text_ids", "retarget_1k_text_ids"):
            for tid in payload.get(key, []):
                locked_motion_ids.add(str(tid))
        for clip in payload.get("clips", []):
            if isinstance(clip, dict):
                if clip.get("motion_id"):
                    locked_motion_ids.add(str(clip["motion_id"]))
                if clip.get("raw_path"):
                    locked_raw_paths.add(str(clip["raw_path"]))
    return locked_motion_ids, locked_raw_paths


def assert_no_benchmark_leakage(
    episodes: Iterable[WorldStateEpisode],
    *,
    locked_motion_ids: set[str] | None = None,
    locked_raw_paths: set[str] | None = None,
    enforce_amass_collection_split: bool = True,
) -> None:
    """Fail-closed guard preventing held-out benchmark clips from entering training."""
    l_ids = locked_motion_ids or set()
    l_paths = locked_raw_paths or set()
    leaks: list[str] = []
    for ep in episodes:
        if ep.episode_id in l_ids or (ep.source_id and ep.source_id in l_ids):
            leaks.append(f"id:{ep.episode_id}")
        raw_path = str(ep.metadata.get("raw_path", ""))
        if raw_path and raw_path in l_paths:
            leaks.append(f"path:{raw_path}")
        if enforce_amass_collection_split:
            studio = str(ep.metadata.get("studio", ep.metadata.get("collection", "")))
            if studio in LOCKED_AMASS_EVAL_COLLECTIONS:
                leaks.append(f"amass_heldout_collection:{studio}:{ep.episode_id}")
    if leaks:
        raise RuntimeError(
            f"Benchmark leakage detected ({len(leaks)} items; first 5: {leaks[:5]})"
        )


def assert_license_tier_allowed(
    episodes: Iterable[WorldStateEpisode],
    *,
    allowed_tiers: set[LicenseTier],
) -> None:
    """Enforce commercial-clean vs academic-research isolation at dataset load time."""
    violations: list[str] = []
    for ep in episodes:
        if ep.license_tier not in allowed_tiers:
            violations.append(f"{ep.episode_id}({ep.license_tier})")
        if "tier_commercial_clean" in allowed_tiers and len(allowed_tiers) == 1:
            if ep.metadata.get("commercial_training_allowed") is False:
                violations.append(f"{ep.episode_id}(commercial_training_allowed=False)")
            lic = str(ep.metadata.get("license", ""))
            if "NC" in lic.upper():
                violations.append(f"{ep.episode_id}(license={lic})")
    if violations:
        raise RuntimeError(
            f"License tier violation ({len(violations)} items; first 5: {violations[:5]})"
        )
