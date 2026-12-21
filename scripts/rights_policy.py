"""Collection-level rights policy, G1 intended-use gate, and 4-tuple provenance hashing."""
from __future__ import annotations

import hashlib
import json
from typing import Any

POLICY_VERSION = "rights-policy-v2"

VALID_LICENSE_FAMILIES = frozenset((
    "permissive",
    "academic_noncommercial",
    "research_only",
    "proprietary_internal",
    "rights_conflict",
    "unknown",
))

VALID_MODEL_TRAINING = frozenset(("allowed", "research_only", "prohibited", "unknown"))
VALID_REDISTRIBUTION = frozenset(("allowed", "restricted", "prohibited", "unknown"))
VALID_INTENDED_USES = frozenset(("", "research", "commercial", "training"))
VALID_ACTIONS = frozenset(("discover", "preview", "download", "derive", "train", "deploy"))
VALID_PURPOSES = frozenset(("research", "commercial"))
VALID_PROPAGATION_STATES = frozenset(("INHERIT", "NONE", "UNKNOWN"))

# Lattice ordering: DENY < UNKNOWN < ALLOW
PERM_DENY = 0
PERM_UNKNOWN = 1
PERM_ALLOW = 2
_PERM_NAME = {PERM_DENY: "DENY", PERM_UNKNOWN: "UNKNOWN", PERM_ALLOW: "ALLOW"}

# Canonical action x purpose permission matrix semantics:
# Values describe the policy field(s) checked for each (action, purpose).
ACTION_PURPOSE_MATRIX: dict[tuple[str, str], dict[str, Any]] = {
    ("discover", "research"): {"requires_family": True},
    ("discover", "commercial"): {"requires_family": True},
    ("preview", "research"): {"requires_family": True},
    ("preview", "commercial"): {"requires_commercial": True},
    ("download", "research"): {"requires_family": True, "check_redistribution": False},
    ("download", "commercial"): {"requires_commercial": True},
    ("derive", "research"): {"requires_family": True, "requires_splice": True},
    ("derive", "commercial"): {"requires_commercial": True, "requires_splice": True},
    ("train", "research"): {"requires_family": True, "training_allowed_for": ("allowed", "research_only")},
    ("train", "commercial"): {"requires_commercial": True, "training_allowed_for": ("allowed",)},
    ("deploy", "research"): {"requires_family": True, "training_allowed_for": ("allowed", "research_only")},
    ("deploy", "commercial"): {"requires_commercial": True, "training_allowed_for": ("allowed",)},
}

# Mutually contradictory obligation pairs -> rights_conflict (all actions denied)
_CONFLICTING_OBLIGATION_PAIRS: tuple[tuple[str, str], ...] = (
    ("non_commercial", "commercial_only"),
    ("no_redistribution", "public_redistribution_required"),
    ("no_derivatives", "share_alike_required"),
    ("exclusive_internal", "attribution_public"),
)

PERMISSIVE_SPDX = frozenset((
    "CC0-1.0",
    "MIT",
    "Apache-2.0",
    "BSD-3-Clause",
    "CC-BY-4.0",
))

_PERMISSIVE_SPDX_LOOKUP = {s.casefold(): s for s in PERMISSIVE_SPDX}


def _policy(
    *,
    license_id: str,
    license_family: str,
    commercial_use: bool,
    derivative_splice: bool,
    model_training: str,
    redistribution: str,
    obligations: list[str],
    allowed_intended_uses: list[str] | None = None,
    source_rule: str = "registry",
    notes: str = "",
) -> dict[str, Any]:
    if allowed_intended_uses is None:
        uses = []
        if license_family in ("permissive", "academic_noncommercial", "research_only", "proprietary_internal"):
            uses.append("research")
        if commercial_use is True:
            uses.append("commercial")
        if model_training == "allowed":
            uses.append("training")
        allowed_intended_uses = uses
    return {
        "policy_version": POLICY_VERSION,
        "license_id": str(license_id),
        "license_family": str(license_family),
        "commercial_use": bool(commercial_use),
        "derivative_splice": bool(derivative_splice),
        "model_training": str(model_training),
        "redistribution": str(redistribution),
        "obligations": list(obligations),
        "allowed_intended_uses": list(allowed_intended_uses),
        "source_rule": str(source_rule),
        **({"notes": str(notes)} if notes else {}),
    }


_AMASS_IDS = (
    "amass_accad",
    "amass_cmu",
    "amass_kit",
    "amass_mpi_hdm05",
    "amass_dancedb",
    "amass_eyes_japan",
    "amass_biomotionlab",
    "amass_bmlmovi",
    "amass_sfu",
    "amass_transitions",
)

COLLECTION_RIGHTS_POLICIES: dict[str, dict[str, Any]] = {
    cid: _policy(
        license_id="amass-academic",
        license_family="academic_noncommercial",
        commercial_use=False,
        derivative_splice=True,
        model_training="research_only",
        redistribution="restricted",
        obligations=["attribution", "non_commercial", "amass_eula"],
        allowed_intended_uses=["research"],
    )
    for cid in _AMASS_IDS
}

COLLECTION_RIGHTS_POLICIES.update({
    "lafan1": _policy(
        license_id="ubisoft-la-forge-academic",
        license_family="academic_noncommercial",
        commercial_use=False,
        derivative_splice=True,
        model_training="research_only",
        redistribution="restricted",
        obligations=["attribution", "non_commercial", "ubisoft_la_forge_license"],
        allowed_intended_uses=["research"],
    ),
    "omomo": _policy(
        license_id="omomo-academic",
        license_family="academic_noncommercial",
        commercial_use=False,
        derivative_splice=True,
        model_training="research_only",
        redistribution="restricted",
        obligations=["attribution", "non_commercial", "omomo_license"],
        allowed_intended_uses=["research"],
    ),
    "noitom_mocap10": _policy(
        license_id="noitom-research",
        license_family="research_only",
        commercial_use=False,
        derivative_splice=True,
        model_training="research_only",
        redistribution="prohibited",
        obligations=["attribution", "non_commercial", "no_redistribution"],
        allowed_intended_uses=["research"],
    ),
    "beat2": _policy(
        license_id="beat2-academic",
        license_family="academic_noncommercial",
        commercial_use=False,
        derivative_splice=True,
        model_training="research_only",
        redistribution="restricted",
        obligations=["attribution", "non_commercial", "beat2_license"],
        allowed_intended_uses=["research"],
    ),
    "trumans": _policy(
        license_id="trumans-academic",
        license_family="academic_noncommercial",
        commercial_use=False,
        derivative_splice=True,
        model_training="research_only",
        redistribution="restricted",
        obligations=["attribution", "non_commercial", "trumans_license"],
        allowed_intended_uses=["research"],
    ),
    "bandai": _policy(
        license_id="bandai-research",
        license_family="research_only",
        commercial_use=False,
        derivative_splice=True,
        model_training="research_only",
        redistribution="restricted",
        obligations=["attribution", "non_commercial", "bandai_research_license"],
        allowed_intended_uses=["research"],
    ),
})


def _checkpoint_policy(
    checkpoint_id: str,
    *,
    license_id: str,
    license_family: str,
    commercial_use: bool,
    derivative_splice: bool,
    model_training: str,
    redistribution: str,
    obligations: list[str],
    propagates_output_restriction: str = "INHERIT",
    notes: str = "",
) -> dict[str, Any]:
    return {
        "checkpoint_id": str(checkpoint_id),
        "propagates_output_restriction": str(propagates_output_restriction),
        "rights_policy": _policy(
            license_id=license_id,
            license_family=license_family,
            commercial_use=commercial_use,
            derivative_splice=derivative_splice,
            model_training=model_training,
            redistribution=redistribution,
            obligations=obligations,
            source_rule="checkpoint_registry",
            notes=notes,
        ),
    }


# Live checkpoint output-restriction registry (3-state INHERIT | NONE | UNKNOWN;
# unreviewed commercial waivers stay fail-closed with INHERIT + commercial_use=False).
CHECKPOINT_RIGHTS_POLICIES: dict[str, dict[str, Any]] = {
    "motionbricks_soma_n1": _checkpoint_policy(
        "motionbricks_soma_n1",
        license_id="motionbricks-soma-n1-research",
        license_family="research_only",
        commercial_use=False,
        derivative_splice=True,
        model_training="research_only",
        redistribution="restricted",
        obligations=["attribution", "non_commercial", "motionbricks_research_terms"],
        propagates_output_restriction="INHERIT",
        notes="MotionBricks SOMA N1 neural in-betweening daemon; research derivations allowed, commercial use unreviewed/fail-closed.",
    ),
    "kora2_bronze_v2": _checkpoint_policy(
        "kora2_bronze_v2",
        license_id="kora2-bronze-v2-internal-research",
        license_family="research_only",
        commercial_use=False,
        derivative_splice=True,
        model_training="research_only",
        redistribution="restricted",
        obligations=["attribution", "non_commercial", "checkpoint_commercial_review_pending"],
        propagates_output_restriction="INHERIT",
        notes="Kora-2-Bronze-v2-Preview JointFlowDiT; research derivations allowed, commercial waiver pending review.",
    ),
    "kimodo_soma_rp_v1.2": _checkpoint_policy(
        "kimodo_soma_rp_v1.2",
        license_id="kimodo-soma-rp-v1.2-research",
        license_family="research_only",
        commercial_use=False,
        derivative_splice=True,
        model_training="research_only",
        redistribution="restricted",
        obligations=["attribution", "non_commercial", "kimodo_license"],
        propagates_output_restriction="INHERIT",
        notes="Kimodo-SOMA-RP-v1.2; research derivations allowed, commercial waiver pending review.",
    ),
    "eido_casbot02_27dof": _checkpoint_policy(
        "eido_casbot02_27dof",
        license_id="eido-casbot02-27dof-internal-research",
        license_family="research_only",
        commercial_use=False,
        derivative_splice=True,
        model_training="research_only",
        redistribution="restricted",
        obligations=["attribution", "non_commercial", "eido_internal_research"],
        propagates_output_restriction="INHERIT",
        notes="EIDO 27-DoF CASBOT02 retargeting checkpoint.",
    ),
    "eido_casbot02_23dof": _checkpoint_policy(
        "eido_casbot02_23dof",
        license_id="eido-casbot02-23dof-internal-research",
        license_family="research_only",
        commercial_use=False,
        derivative_splice=True,
        model_training="research_only",
        redistribution="restricted",
        obligations=["attribution", "non_commercial", "eido_internal_research"],
        propagates_output_restriction="INHERIT",
        notes="EIDO 23-DoF CASBOT02 retargeting engine.",
    ),
    "eido_unitree_g1_23dof": _checkpoint_policy(
        "eido_unitree_g1_23dof",
        license_id="eido-unitree-g1-23dof-internal-research",
        license_family="research_only",
        commercial_use=False,
        derivative_splice=True,
        model_training="research_only",
        redistribution="restricted",
        obligations=["attribution", "non_commercial", "eido_internal_research"],
        propagates_output_restriction="INHERIT",
        notes="EIDO 23-DoF Unitree G1 retargeting engine.",
    ),
}


def resolve_checkpoint_policy(checkpoint_id: str) -> dict[str, Any]:
    """Return a validated checkpoint policy copy; unknown IDs fail closed."""
    cid = str(checkpoint_id or "").strip()
    raw = CHECKPOINT_RIGHTS_POLICIES.get(cid)
    if raw is None:
        return {
            "checkpoint_id": cid or "unknown",
            "propagates_output_restriction": "UNKNOWN",
            "rights_policy": unknown_policy(f"unregistered_checkpoint:{cid or 'empty'}"),
        }
    copy = dict(raw)
    rp_sub = dict(raw["rights_policy"])
    rp_sub["obligations"] = list(rp_sub["obligations"])
    rp_sub["allowed_intended_uses"] = list(rp_sub["allowed_intended_uses"])
    copy["rights_policy"] = rp_sub
    return validate_checkpoint_policy(copy)


def validate_rights_policy(obj: Any) -> dict[str, Any]:
    """Validate and normalize an explicit rights_policy dict; raises ValueError if invalid."""
    if not isinstance(obj, dict):
        raise ValueError("rights_policy 必须为对象")
    license_id = str(obj.get("license_id") or "").strip()
    if not license_id or len(license_id) > 120:
        raise ValueError("rights_policy.license_id 须为 1–120 个字符")
    family = str(obj.get("license_family") or "").strip()
    if family not in VALID_LICENSE_FAMILIES:
        raise ValueError(f"无效的 rights_policy.license_family: {family}")
    commercial = obj.get("commercial_use")
    if type(commercial) is not bool:
        raise ValueError("rights_policy.commercial_use 必须为布尔值")
    splice = obj.get("derivative_splice", False)
    if type(splice) is not bool:
        raise ValueError("rights_policy.derivative_splice 必须为布尔值")
    training = str(obj.get("model_training") or "unknown").strip()
    if training not in VALID_MODEL_TRAINING:
        raise ValueError(f"无效的 rights_policy.model_training: {training}")
    redistribution = str(obj.get("redistribution") or "prohibited").strip()
    if redistribution not in VALID_REDISTRIBUTION:
        raise ValueError(f"无效的 rights_policy.redistribution: {redistribution}")
    obligations = obj.get("obligations", [])
    if not isinstance(obligations, list) or len(obligations) > 20 or any(
        not isinstance(o, str) or not o.strip() or len(o) > 64 for o in obligations
    ):
        raise ValueError("rights_policy.obligations 须为最多 20 个字符串")
    notes = str(obj.get("notes") or "").strip()[:500]
    raw_uses = obj.get("allowed_intended_uses")
    if raw_uses is not None:
        if not isinstance(raw_uses, list) or any(u not in ("research", "commercial", "training") for u in raw_uses):
            raise ValueError("无效的 rights_policy.allowed_intended_uses")
        uses = list(dict.fromkeys(raw_uses))
        # Reject contradictory allowed_intended_uses declarations
        if "commercial" in uses and commercial is not True:
            raise ValueError("rights_policy.allowed_intended_uses 含 commercial 但 commercial_use!=True")
        if "training" in uses and training != "allowed":
            raise ValueError(f"rights_policy.allowed_intended_uses 含 training 但 model_training={training}")
        if "research" in uses and family in ("unknown", "rights_conflict"):
            raise ValueError(f"rights_policy.allowed_intended_uses 含 research 但 license_family={family}")
    else:
        uses = None
    norm_obligations = sorted({o.strip() for o in obligations})
    ob_set = set(norm_obligations)
    if family == "rights_conflict" or any(a in ob_set and b in ob_set for a, b in _CONFLICTING_OBLIGATION_PAIRS):
        raise ValueError("rights_policy.obligations 存在互斥条款 (rights_conflict)")
    return _policy(
        license_id=license_id,
        license_family=family,
        commercial_use=commercial,
        derivative_splice=splice,
        model_training=training,
        redistribution=redistribution,
        obligations=norm_obligations,
        allowed_intended_uses=uses,
        source_rule="explicit_column",
        notes=notes,
    )


def unknown_policy(reason: str = "missing_or_unrecognized_license") -> dict[str, Any]:
    """Fail-closed policy for unknown or unparseable collection licenses."""
    return _policy(
        license_id="unknown",
        license_family="unknown",
        commercial_use=False,
        derivative_splice=False,
        model_training="unknown",
        redistribution="prohibited",
        obligations=["manual_rights_review"],
        allowed_intended_uses=[],
        source_rule="fail_closed_default",
        notes=reason,
    )


def resolve_collection_policy(collection_row: dict[str, Any] | Any) -> dict[str, Any]:
    """Resolve effective rights policy with strict precedence:

    1. Valid `rights_policy_json` column on collection row
    2. `COLLECTION_RIGHTS_POLICIES[collection_id]`
    3. Unambiguous permissive SPDX string (`CC0-1.0`, `MIT`, `Apache-2.0`, `BSD-3-Clause`, `CC-BY-4.0`)
    4. Fail-closed `unknown`
    """
    if collection_row is None:
        return unknown_policy("missing_collection_row")
    row = dict(collection_row) if not isinstance(collection_row, dict) else collection_row

    # 1. Explicit rights_policy_json column
    raw_json = row.get("rights_policy_json")
    if isinstance(raw_json, str) and raw_json.strip():
        try:
            parsed = json.loads(raw_json)
            return validate_rights_policy(parsed)
        except (ValueError, TypeError):
            # Corrupt explicit override fails closed rather than silently upgrading permissions
            return unknown_policy("invalid_rights_policy_json")

    # 2. Built-in registry
    cid = str(row.get("id") or "").strip()
    if cid in COLLECTION_RIGHTS_POLICIES:
        pol = dict(COLLECTION_RIGHTS_POLICIES[cid])
        pol["obligations"] = list(pol["obligations"])
        pol["allowed_intended_uses"] = list(pol["allowed_intended_uses"])
        return pol

    # 3. Unambiguous permissive SPDX license string
    lic = str(row.get("license") or "").strip()
    spdx = _PERMISSIVE_SPDX_LOOKUP.get(lic.casefold())
    if spdx is not None:
        obligations = ["attribution"] if spdx in ("MIT", "Apache-2.0", "BSD-3-Clause", "CC-BY-4.0") else []
        return _policy(
            license_id=spdx,
            license_family="permissive",
            commercial_use=True,
            derivative_splice=True,
            model_training="allowed",
            redistribution="allowed",
            obligations=obligations,
            allowed_intended_uses=["research", "commercial", "training"],
            source_rule="spdx_permissive",
        )

    # 4. Fail-closed default
    return unknown_policy(f"unrecognized_license:{lic}" if lic else "missing_license")


def normalize_intended_use(intended_use: str | None) -> str:
    val = (intended_use or "").strip().casefold()
    if val not in VALID_INTENDED_USES:
        raise ValueError("不支持的 intended_use 参数")
    return val


def _eval_action_perm(policy: dict[str, Any], action: str, purpose: str) -> tuple[int, str]:
    """Evaluate a `(action, purpose)` pair on the lattice `DENY(0) < UNKNOWN(1) < ALLOW(2)`."""
    if not isinstance(policy, dict) or not policy:
        return PERM_UNKNOWN, "missing_policy (fail-closed)"
    family = str(policy.get("license_family") or "unknown").strip()
    lid = str(policy.get("license_id") or "unknown").strip()
    if family == "rights_conflict":
        return PERM_DENY, f"license_id={lid} is in rights_conflict (all actions denied)"
    rule = ACTION_PURPOSE_MATRIX[(action, purpose)]
    known_families = ("permissive", "academic_noncommercial", "research_only", "proprietary_internal")
    if family not in known_families:
        return PERM_UNKNOWN, f"license_family={family} ({lid}) is unknown (fail-closed)"

    perm = PERM_ALLOW
    reasons: list[str] = []

    if rule.get("requires_commercial"):
        comm = policy.get("commercial_use")
        if comm is False:
            perm = min(perm, PERM_DENY)
            reasons.append(f"license_id={lid} ({family}) does not permit commercial use")
        elif comm is not True:
            perm = min(perm, PERM_UNKNOWN)
            reasons.append(f"license_id={lid} ({family}) has unknown commercial_use")

    if rule.get("requires_splice"):
        sp = policy.get("derivative_splice")
        if sp is False:
            perm = min(perm, PERM_DENY)
            reasons.append(f"license_id={lid} ({family}) does not permit derivative_splice")
        elif sp is not True:
            perm = min(perm, PERM_UNKNOWN)
            reasons.append(f"license_id={lid} ({family}) has unknown derivative_splice")

    allowed_mt = rule.get("training_allowed_for")
    if allowed_mt is not None:
        mt = str(policy.get("model_training") or "unknown").strip()
        if mt == "prohibited":
            perm = min(perm, PERM_DENY)
            reasons.append(f"license_id={lid} ({family}) has model_training=prohibited")
        elif mt == "unknown":
            perm = min(perm, PERM_UNKNOWN)
            reasons.append(f"license_id={lid} ({family}) has model_training=unknown")
        elif mt not in allowed_mt:
            perm = min(perm, PERM_DENY)
            reasons.append(f"license_id={lid} ({family}) has model_training={mt}, not allowed for {action}/{purpose}")

    if action == "discover" and purpose == "commercial":
        # Discovery metadata is permitted for known families unless explicitly rights_conflict
        return PERM_ALLOW, ""

    return perm, "; ".join(reasons)


def allows_action(policy: dict[str, Any], action: str, purpose: str = "research") -> tuple[bool, str]:
    """Return `(allowed, reason)` for `(action, purpose)` under `policy` using lattice `DENY < UNKNOWN < ALLOW`.

    Only `ALLOW` returns `True`; `DENY` and `UNKNOWN` fail closed (`False`).
    """
    act = (action or "").strip().casefold()
    pur = (purpose or "").strip().casefold()
    if act not in VALID_ACTIONS:
        raise ValueError(f"不支持的 action 参数: {action}")
    if pur not in VALID_PURPOSES:
        raise ValueError(f"不支持的 purpose 参数: {purpose}")
    perm, reason = _eval_action_perm(policy, act, pur)
    return (perm == PERM_ALLOW, "" if perm == PERM_ALLOW else reason)


def allows_intended_use(policy: dict[str, Any], intended_use: str | None) -> tuple[bool, str]:
    """Return `(allowed, reason)` for the requested `intended_use` under `policy`."""
    use = normalize_intended_use(intended_use)
    if use == "":
        return True, ""
    if use == "research":
        return allows_action(policy, "download", "research")
    if use == "commercial":
        return allows_action(policy, "download", "commercial")
    if use == "training":
        # Preserve M1 contract: `intended_use=training` checks unrestricted `model_training == "allowed"`
        family = str(policy.get("license_family") or "unknown")
        lid = str(policy.get("license_id") or "unknown")
        if family == "rights_conflict":
            return False, f"license_id={lid} is in rights_conflict (all actions denied)"
        mt = policy.get("model_training")
        ok = mt == "allowed" and family in ("permissive", "academic_noncommercial", "research_only", "proprietary_internal")
        return (True, "") if ok else (False, f"license_id={lid} ({family}) has model_training={mt}, not allowed")
    raise ValueError("不支持的 intended_use 参数")


def validate_checkpoint_policy(ckpt_policy: dict[str, Any]) -> dict[str, Any]:
    """Validate a checkpoint output-restriction declaration.

    3-state `propagates_output_restriction`:
      - `INHERIT`: checkpoint rights policy meets into derived outputs
      - `UNKNOWN`: fails closed as `INHERIT`
      - `NONE`: requires non-empty `waiver_basis`, `reviewer`, and `reviewed_at`
    """
    if not isinstance(ckpt_policy, dict):
        raise ValueError("checkpoint_policy 必须为对象")
    state = str(ckpt_policy.get("propagates_output_restriction") or "UNKNOWN").strip().upper()
    if state not in VALID_PROPAGATION_STATES:
        raise ValueError(f"无效的 propagates_output_restriction: {state}")
    out = dict(ckpt_policy)
    out["propagates_output_restriction"] = state
    if state == "NONE":
        for req in ("waiver_basis", "reviewer", "reviewed_at"):
            val = str(ckpt_policy.get(req) or "").strip()
            if not val:
                raise ValueError(f"propagates_output_restriction=NONE 需要非空的 {req}")
            out[req] = val
    return out


def _conflict_policy(reason: str, obligations: list[str] | None = None) -> dict[str, Any]:
    return {
        "policy_version": POLICY_VERSION,
        "license_id": "rights_conflict",
        "license_family": "rights_conflict",
        "commercial_use": False,
        "derivative_splice": False,
        "model_training": "prohibited",
        "redistribution": "prohibited",
        "obligations": sorted(set(obligations or [])),
        "allowed_intended_uses": [],
        "source_rule": "rights_meet_conflict",
        "notes": reason,
    }


def _mt_lattice_min(values: list[str]) -> str:
    # Strictest training policy: prohibited < unknown < research_only < allowed
    order = {"prohibited": 0, "unknown": 1, "research_only": 2, "allowed": 3}
    inv = {v: k for k, v in order.items()}
    return inv[min(order.get(v, 1) for v in values)]


def _redist_lattice_min(values: list[str]) -> str:
    order = {"prohibited": 0, "unknown": 1, "restricted": 2, "allowed": 3}
    inv = {v: k for k, v in order.items()}
    return inv[min(order.get(v, 1) for v in values)]


def _family_lattice_min(values: list[str]) -> str:
    order = {
        "rights_conflict": 0,
        "unknown": 1,
        "proprietary_internal": 2,
        "research_only": 3,
        "academic_noncommercial": 4,
        "permissive": 5,
    }
    inv = {v: k for k, v in order.items()}
    return inv[min(order.get(v, 1) for v in values)]


def meet_rights_policies(
    policies: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    *,
    checkpoint_policies: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
) -> dict[str, Any]:
    """Compute lattice meet across parent artifact policies and checkpoint policies.

    - Empty or missing parent fails closed to `unknown`.
    - Permissions take lattice `min` (`DENY < UNKNOWN < ALLOW`).
    - Obligations take sorted union; conflicting obligations yield `license_family="rights_conflict"`.
    - Checkpoint `propagates_output_restriction`: `UNKNOWN` fails closed as `INHERIT`;
      `NONE` requires non-empty `waiver_basis`, `reviewer`, `reviewed_at`.
    """
    effective: list[dict[str, Any]] = []
    waived_checkpoints: list[str] = []

    if not policies:
        return unknown_policy("missing_parent_rights")

    for p in policies:
        if not isinstance(p, dict) or not p:
            effective.append(unknown_policy("missing_parent_policy_entry"))
        else:
            effective.append(p)

    for cp in (checkpoint_policies or ()):
        if not isinstance(cp, dict):
            effective.append(unknown_policy("invalid_checkpoint_policy"))
            continue
        raw_state = str(cp.get("propagates_output_restriction") or "UNKNOWN").strip().upper()
        if raw_state == "NONE":
            wb = str(cp.get("waiver_basis") or "").strip()
            rv = str(cp.get("reviewer") or "").strip()
            ra = str(cp.get("reviewed_at") or "").strip()
            if wb and rv and ra:
                waived_checkpoints.append(str(cp.get("checkpoint_id") or cp.get("license_id") or "checkpoint"))
                continue
            # Missing waiver metadata fails closed to INHERIT
            sub = cp.get("rights_policy") if isinstance(cp.get("rights_policy"), dict) else cp
            effective.append(sub if sub else unknown_policy("incomplete_checkpoint_waiver"))
        else:
            # INHERIT or UNKNOWN (or invalid) fails closed as INHERIT
            sub = cp.get("rights_policy") if isinstance(cp.get("rights_policy"), dict) else cp
            if not isinstance(sub, dict) or not sub.get("license_family"):
                effective.append(unknown_policy("checkpoint_restriction_unknown"))
            else:
                effective.append(sub)

    families = [str(p.get("license_family") or "unknown").strip() for p in effective]
    obs: set[str] = set()
    for p in effective:
        for o in (p.get("obligations") or ()):
            if isinstance(o, str) and o.strip():
                obs.add(o.strip())
    sorted_obs = sorted(obs)

    if "rights_conflict" in families or any(a in obs and b in obs for a, b in _CONFLICTING_OBLIGATION_PAIRS):
        return _conflict_policy("conflicting_parent_obligations_or_rights", sorted_obs)

    fam_min = _family_lattice_min(families)
    comm_min = all(p.get("commercial_use") is True for p in effective)
    splice_min = all(p.get("derivative_splice") is True for p in effective)
    mt_min = _mt_lattice_min([str(p.get("model_training") or "unknown").strip() for p in effective])
    redist_min = _redist_lattice_min([str(p.get("redistribution") or "unknown").strip() for p in effective])

    if fam_min == "unknown":
        return unknown_policy("meet_contains_unknown_parent")

    uses: list[str] = []
    if fam_min in ("permissive", "academic_noncommercial", "research_only", "proprietary_internal"):
        uses.append("research")
    if comm_min:
        uses.append("commercial")
    if mt_min == "allowed":
        uses.append("training")

    lids = sorted({str(p.get("license_id") or "unknown") for p in effective})
    license_id = lids[0] if len(lids) == 1 else f"meet({'+'.join(lids[:4])})"
    notes = f"meet_of_{len(effective)}_policies"
    if waived_checkpoints:
        notes += f";waived={','.join(waived_checkpoints[:4])}"

    return _policy(
        license_id=license_id,
        license_family=fam_min,
        commercial_use=comm_min,
        derivative_splice=splice_min,
        model_training=mt_min,
        redistribution=redist_min,
        obligations=sorted_obs,
        allowed_intended_uses=uses,
        source_rule="rights_meet",
        notes=notes,
    )


def compute_provenance_key_hash(
    source_sha256: str | None,
    robot_sha256: str | None,
    eido_checkpoint_sha256: str | None,
    verifier_version: str | None,
) -> str:
    """Compute canonical SHA-256 hash over the 4-tuple provenance key."""
    payload = json.dumps(
        {
            "source_sha256": (source_sha256 or "").strip().lower(),
            "robot_sha256": (robot_sha256 or "").strip().lower(),
            "eido_checkpoint_sha256": (eido_checkpoint_sha256 or "").strip().lower(),
            "verifier_version": (verifier_version or "").strip(),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
