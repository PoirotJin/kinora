"""Canonical MotionProgram IR & typed patch validator (motion-program-v1).

Deterministic compilation `compile_intent_to_program(intent)` builds the macro-block graph
without any LLM calls. Typed IR patches (from optional F6 LLM event wakeup) may ONLY rewrite
block queries, split/merge/substitute blocks, or relax SOFT constraints — they are strictly
forbidden from altering rights, verifier thresholds, `allow_hosted_llm`, or HARD constraints.
"""
from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

import motion_intent as mi

PROGRAM_VERSION = "motion-program-v1"
VALID_BLOCK_KINDS = frozenset(("retrieve", "generate", "bridge", "hold"))
DEFAULT_BUDGET: dict[str, Any] = {
    "max_llm_calls": 3,
    "max_llm_tokens": 8000,
    "max_candidates": 2,
    "max_gpu_s": 120.0,
}
DEFAULT_FALLBACK_CHAIN: tuple[str, ...] = (
    "se2_align",
    "cubic_splice",
    "motionbricks_inbetween",
    "next_candidate",
    "insert_step",
    "inpaint_seam",
    "llm_event_wakeup",
)
VALID_PATCH_OPS = frozenset((
    "rewrite_query",
    "substitute_block_kind",
    "split_block",
    "merge_blocks",
    "relax_soft_constraint",
))


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_program_hash(program: dict[str, Any]) -> str:
    core = {
        "program_version": program.get("program_version", PROGRAM_VERSION),
        "intent_sha256": program.get("intent_sha256", ""),
        "target_robots": list(program.get("target_robots") or []),
        "intended_use": str(program.get("intended_use") or "research"),
        "fps": int(program.get("fps") or 30),
        "blocks": program.get("blocks") or [],
        "seams": program.get("seams") or [],
        "constraints": program.get("constraints") or [],
    }
    return hashlib.sha256(_canonical_json(core).encode("utf-8")).hexdigest()


def validate_budget(budget: dict[str, Any] | None) -> dict[str, Any]:
    b = dict(DEFAULT_BUDGET)
    if isinstance(budget, dict):
        if "max_llm_calls" in budget:
            b["max_llm_calls"] = max(0, min(3, int(budget["max_llm_calls"])))
        if "max_llm_tokens" in budget:
            b["max_llm_tokens"] = max(0, min(8000, int(budget["max_llm_tokens"])))
        if "max_candidates" in budget:
            b["max_candidates"] = max(1, min(8, int(budget["max_candidates"])))
        if "max_gpu_s" in budget:
            b["max_gpu_s"] = max(5.0, min(600.0, float(budget["max_gpu_s"])))
    return b


def validate_program(program: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(program, dict):
        raise ValueError("program must be a dict")
    if str(program.get("program_version") or PROGRAM_VERSION) != PROGRAM_VERSION:
        raise ValueError(f"Unsupported program_version: {program.get('program_version')}")
    blocks_in = program.get("blocks") or []
    if not isinstance(blocks_in, list) or not blocks_in:
        raise ValueError("program.blocks must be a non-empty list")
    blocks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for i, blk in enumerate(blocks_in):
        if not isinstance(blk, dict):
            raise ValueError(f"block[{i}] must be a dict")
        bid = str(blk.get("block_id") or f"b{i + 1}").strip()
        if bid in seen_ids:
            raise ValueError(f"Duplicate block_id: {bid}")
        seen_ids.add(bid)
        kind = str(blk.get("kind") or "retrieve").strip().lower()
        if kind not in VALID_BLOCK_KINDS:
            raise ValueError(f"Invalid block kind: {kind}")
        dr = blk.get("duration_s") or [1.5, 3.5]
        if isinstance(dr, (int, float)):
            dr = [round(float(dr) * 0.7, 2), round(float(dr) * 1.3, 2)]
        blocks.append({
            "block_id": bid,
            "kind": kind,
            "phase_id": str(blk.get("phase_id") or bid),
            "action": str(blk.get("action") or "generic"),
            "query": str(blk.get("query") or "").strip(),
            "raw_query": str(blk.get("raw_query") or blk.get("query") or "").strip(),
            "duration_s": [round(float(dr[0]), 3), round(float(dr[1]), 3)],
            "pre": dict(blk.get("pre") or {"support": "double"}),
            "post": dict(blk.get("post") or {"support": "double"}),
            "symbolic_handles": dict(blk.get("symbolic_handles") or {}),
            "fallback_chain": list(blk.get("fallback_chain") or DEFAULT_FALLBACK_CHAIN),
        })

    seams: list[dict[str, Any]] = []
    for i in range(len(blocks) - 1):
        seams.append({
            "seam_id": f"s{i + 1}",
            "from_block": blocks[i]["block_id"],
            "to_block": blocks[i + 1]["block_id"],
            "preferred_frames": 20,
            "sweep_frames": [12, 20, 30],
        })

    out = {
        "program_version": PROGRAM_VERSION,
        "program_id": str(program.get("program_id") or ""),
        "intent_sha256": str(program.get("intent_sha256") or ""),
        "text": str(program.get("text") or "").strip(),
        "language": str(program.get("language") or "auto"),
        "duration_s": round(float(program.get("duration_s") or 8.0), 4),
        "seed": int(program.get("seed") if program.get("seed") is not None else 42),
        "target_robots": list(program.get("target_robots") or ["casbot02_27dof"]),
        "intended_use": str(program.get("intended_use") or "research").strip().lower(),
        "allow_hosted_llm": bool(program.get("allow_hosted_llm", False)),
        "fps": int(program.get("fps") or 30),
        "budget": validate_budget(program.get("budget")),
        "blocks": blocks,
        "seams": seams,
        "constraints": list(program.get("constraints") or []),
        "scene": dict(program.get("scene") or {"static_boxes": []}),
    }
    if program.get("english_text"):
        out["english_text"] = str(program["english_text"]).strip()
    out["program_hash"] = compute_program_hash(out)
    if not out["program_id"]:
        out["program_id"] = f"mp_{out['program_hash'][:12]}"
    return out


def compile_intent_to_program(
    intent_or_text: dict[str, Any] | str,
    *,
    budget: dict[str, Any] | None = None,
    intended_use: str | None = None,
    target_robots: list[str] | None = None,
    allow_hosted_llm: bool | None = None,
    duration_s: float = 8.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministically compile a MotionIntent (or raw text) into a MotionProgram v1 graph."""
    if isinstance(intent_or_text, str):
        intent = mi.parse_text_to_intent(
            intent_or_text,
            duration_s=duration_s,
            seed=seed,
            target_robots=target_robots,
            intended_use=intended_use or "research",
            allow_hosted_llm=bool(allow_hosted_llm),
        )
    else:
        intent = mi.validate_intent(intent_or_text)
        if intended_use is not None:
            intent["intended_use"] = intended_use
        if target_robots is not None:
            intent["target_robots"] = list(target_robots)
        if allow_hosted_llm is not None:
            intent["allow_hosted_llm"] = bool(allow_hosted_llm)
        intent["intent_sha256"] = mi.compute_intent_sha256(intent)

    phases = intent.get("phases") or []
    blocks: list[dict[str, Any]] = []
    if not phases:
        # Unparsed single-shot fallback block marked for generation
        blocks.append({
            "block_id": "b1",
            "kind": "generate",
            "phase_id": "p1",
            "action": "generic",
            "query": intent.get("english_text") or intent["text"],
            "raw_query": intent["text"],
            "duration_s": [round(max(1.0, intent["duration_s"] * 0.8), 2), round(intent["duration_s"] * 1.2, 2)],
            "pre": {"support": "double"},
            "post": {"support": "double"},
            "symbolic_handles": {},
            "fallback_chain": list(DEFAULT_FALLBACK_CHAIN),
        })
    else:
        for i, p in enumerate(phases):
            # Blocks with static boxes go directly to generate (Kora-2 native scene control)
            has_box = bool((intent.get("scene") or {}).get("static_boxes"))
            kind = "generate" if has_box else "retrieve"
            blocks.append({
                "block_id": f"b{i + 1}",
                "kind": kind,
                "phase_id": p["id"],
                "action": p.get("action") or "generic",
                "query": p.get("text") or intent["text"],
                "raw_query": p.get("raw_text") or p.get("text") or intent["text"],
                "duration_s": list(p["duration_s"]),
                "pre": {"support": p.get("pre_support") or "double"},
                "post": {"support": p.get("post_support") or "double"},
                "symbolic_handles": dict(p.get("params") or {}),
                "fallback_chain": list(DEFAULT_FALLBACK_CHAIN),
            })

    prog = {
        "program_version": PROGRAM_VERSION,
        "intent_sha256": intent["intent_sha256"],
        "text": intent["text"],
        "language": intent["language"],
        "duration_s": intent["duration_s"],
        "seed": intent["seed"],
        "target_robots": intent["target_robots"],
        "intended_use": intent["intended_use"],
        "allow_hosted_llm": intent["allow_hosted_llm"],
        "fps": 30,
        "budget": validate_budget(budget),
        "blocks": blocks,
        "constraints": list(intent.get("constraints") or []),
        "scene": dict(intent.get("scene") or {"static_boxes": []}),
    }
    if intent.get("english_text"):
        prog["english_text"] = intent["english_text"]
    return validate_program(prog)


def apply_program_patch(program: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Apply a single typed IR patch; strictly forbids modifying rights, verifier, LLM flag, or HARD constraints."""
    if not isinstance(patch, dict):
        raise ValueError("patch must be a dict")
    op = str(patch.get("op") or "").strip().lower()
    if op not in VALID_PATCH_OPS:
        raise ValueError(f"Forbidden or unknown patch op: {op}")
    # Block forbidden top-level keys even if smuggled inside patch payload
    for forbidden in ("intended_use", "rights_policy", "verifier_thresholds", "allow_hosted_llm", "budget"):
        if forbidden in patch:
            raise ValueError(f"Patch is forbidden from modifying {forbidden}")

    cand = copy.deepcopy(program)
    blocks = cand["blocks"]

    if op == "rewrite_query":
        bid = str(patch.get("block_id") or "")
        new_q = str(patch.get("query") or "").strip()
        if not new_q:
            raise ValueError("rewrite_query requires non-empty query")
        found = False
        for b in blocks:
            if b["block_id"] == bid:
                b["query"] = new_q[:400]
                if "kind" in patch and patch["kind"] in ("retrieve", "generate"):
                    b["kind"] = patch["kind"]
                found = True
                break
        if not found:
            raise ValueError(f"Unknown block_id: {bid}")

    elif op == "substitute_block_kind":
        bid = str(patch.get("block_id") or "")
        new_kind = str(patch.get("kind") or "").strip().lower()
        if new_kind not in VALID_BLOCK_KINDS:
            raise ValueError(f"Invalid block kind: {new_kind}")
        found = False
        for b in blocks:
            if b["block_id"] == bid:
                b["kind"] = new_kind
                if patch.get("query"):
                    b["query"] = str(patch["query"]).strip()[:400]
                found = True
                break
        if not found:
            raise ValueError(f"Unknown block_id: {bid}")

    elif op == "split_block":
        bid = str(patch.get("block_id") or "")
        parts = patch.get("parts") or []
        if not isinstance(parts, list) or len(parts) < 2 or len(parts) > 3:
            raise ValueError("split_block requires 2..3 parts")
        idx = next((i for i, b in enumerate(blocks) if b["block_id"] == bid), -1)
        if idx < 0:
            raise ValueError(f"Unknown block_id: {bid}")
        orig = blocks[idx]
        new_blks = []
        for pi, pinfo in enumerate(parts):
            new_blks.append({
                "block_id": f"{bid}_{pi + 1}",
                "kind": str(pinfo.get("kind") or "retrieve") if pinfo.get("kind") in VALID_BLOCK_KINDS else "retrieve",
                "phase_id": str(pinfo.get("phase_id") or f"{orig['phase_id']}_{pi + 1}"),
                "action": str(pinfo.get("action") or orig.get("action") or "generic"),
                "query": str(pinfo.get("query") or orig["query"]).strip()[:400],
                "raw_query": str(pinfo.get("query") or orig["raw_query"]).strip()[:400],
                "duration_s": list(pinfo.get("duration_s") or orig["duration_s"]),
                "pre": dict(orig["pre"]),
                "post": dict(orig["post"]),
                "symbolic_handles": dict(pinfo.get("symbolic_handles") or {}),
                "fallback_chain": list(orig.get("fallback_chain") or DEFAULT_FALLBACK_CHAIN),
            })
        blocks[idx:idx + 1] = new_blks

    elif op == "merge_blocks":
        ids = list(patch.get("block_ids") or [])
        if len(ids) != 2:
            raise ValueError("merge_blocks requires exactly 2 adjacent block_ids")
        i0 = next((i for i, b in enumerate(blocks) if b["block_id"] == ids[0]), -1)
        if i0 < 0 or i0 + 1 >= len(blocks) or blocks[i0 + 1]["block_id"] != ids[1]:
            raise ValueError("merge_blocks block_ids must be adjacent")
        b0, b1 = blocks[i0], blocks[i0 + 1]
        merged = {
            "block_id": f"{b0['block_id']}m",
            "kind": str(patch.get("kind") or "generate") if patch.get("kind") in ("retrieve", "generate") else "generate",
            "phase_id": b0["phase_id"],
            "action": b0["action"],
            "query": str(patch.get("query") or f"{b0['query']}, then {b1['query']}").strip()[:400],
            "raw_query": f"{b0['raw_query']} then {b1['raw_query']}",
            "duration_s": [round(b0["duration_s"][0] + b1["duration_s"][0], 2), round(b0["duration_s"][1] + b1["duration_s"][1], 2)],
            "pre": dict(b0["pre"]),
            "post": dict(b1["post"]),
            "symbolic_handles": dict(b0.get("symbolic_handles") or {}),
            "fallback_chain": list(DEFAULT_FALLBACK_CHAIN),
        }
        blocks[i0:i0 + 2] = [merged]

    elif op == "relax_soft_constraint":
        cid = str(patch.get("constraint_id") or "")
        new_tol = float(patch.get("tolerance") or 0.0)
        found = False
        for c in cand["constraints"]:
            if c["id"] == cid:
                if c.get("priority") == "hard":
                    raise ValueError(f"Patch is forbidden from relaxing HARD constraint {cid}")
                c["tolerance"] = max(float(c.get("tolerance") or 0.15), new_tol)
                found = True
                break
        if not found:
            raise ValueError(f"Unknown constraint_id: {cid}")

    return validate_program(cand)


def select_capability_lane(
    program: dict[str, Any],
    *,
    retrieval_residual_m: float | None = None,
    retrieval_heading_err_deg: float | None = None,
    kora2_available: bool = True,
) -> dict[str, Any]:
    """Capability-aware lane router driven purely by typed program features (never stratum/lang/IDs).

    Priority 0: Commercial rights filter (exclude Kora-2, MotionBricks, AMASS).
    Priority 1: Static boxes or spatial/heading residuals exceeding (0.25m, 15deg) -> Kora2 first.
    Priority 2: Otherwise -> retrieval+DP first (with bounded cascade fallback).
    """
    purpose = str(program.get("intended_use") or "research").strip().lower()
    is_commercial = (purpose == "commercial")
    scene_boxes = list((program.get("scene") or {}).get("static_boxes") or [])
    constraints = list(program.get("constraints") or [])
    blocks = list(program.get("blocks") or [])

    has_spatial_pin = any(
        bool(b.get("symbolic_handles", {}).get("waypoint_xz_m"))
        or bool(b.get("symbolic_handles", {}).get("heading_deg") is not None)
        for b in blocks
    ) or any(
        str(c.get("kind") or "").lower() in ("root_waypoint", "waypoint", "heading", "spatial_pin")
        for c in constraints
    )
    has_residual = (
        (retrieval_residual_m is not None and float(retrieval_residual_m) > 0.25)
        or (retrieval_heading_err_deg is not None and abs(float(retrieval_heading_err_deg)) > 15.0)
    )

    if is_commercial:
        if scene_boxes:
            return {
                "primary_lane": "NONE",
                "fallback_lane": None,
                "status": "INFEASIBLE_UNDER_RIGHTS",
                "reason": "static_boxes require generative scene control, which is excluded under commercial rights",
                "condition_coverage": {
                    "static_boxes": "UNSUPPORTED_UNDER_RIGHTS",
                    "spatial_pin": "UNSUPPORTED_UNDER_RIGHTS" if has_spatial_pin else "NOT_REQUESTED",
                    "kora2": "EXCLUDED_COMMERCIAL",
                    "motionbricks": "EXCLUDED_COMMERCIAL",
                    "amass": "EXCLUDED_COMMERCIAL",
                },
            }
        return {
            "primary_lane": "RETRIEVAL_DP",
            "fallback_lane": None,
            "status": "OK",
            "reason": "commercial_rights_retrieval_only",
            "condition_coverage": {
                "static_boxes": "NOT_REQUESTED",
                "spatial_pin": "APPROXIMATE_RETRIEVAL" if has_spatial_pin else "NOT_REQUESTED",
                "kora2": "EXCLUDED_COMMERCIAL",
                "motionbricks": "EXCLUDED_COMMERCIAL",
                "amass": "EXCLUDED_COMMERCIAL",
            },
        }

    if (scene_boxes or has_spatial_pin) and (scene_boxes or has_residual or any(b.get("kind") == "generate" for b in blocks)):
        if kora2_available:
            return {
                "primary_lane": "KORA2",
                "fallback_lane": "RETRIEVAL_DP" if not scene_boxes else None,
                "status": "OK",
                "reason": "static_boxes" if scene_boxes else "spatial_pin_residual",
                "condition_coverage": {
                    "static_boxes": "NATIVE_KORA2" if scene_boxes else "NOT_REQUESTED",
                    "spatial_pin": "KORA2_SPATIAL_HINT" if has_spatial_pin else "NOT_REQUESTED",
                    "kora2": "AVAILABLE",
                    "motionbricks": "GATED_SMPL_POSES_ONLY",
                },
            }
    return {
        "primary_lane": "RETRIEVAL_DP",
        "fallback_lane": "KORA2" if kora2_available else None,
        "status": "OK",
        "reason": "default_retrieval_dp_with_cascade",
        "condition_coverage": {
            "static_boxes": "NOT_REQUESTED",
            "spatial_pin": "RETRIEVAL_CHECKED" if has_spatial_pin else "NOT_REQUESTED",
            "kora2": "FALLBACK_AVAILABLE" if kora2_available else "UNAVAILABLE",
            "motionbricks": "GATED_SMPL_POSES_ONLY",
        },
    }
