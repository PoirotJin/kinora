"""Deterministic bilingual MotionIntent schema & rule-based parser (motion-intent-v1).

When `allow_hosted_llm=False` (default), zero external LLM calls are made; ambiguous or
unparseable segments are reported honestly in `unresolved[]`.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

INTENT_VERSION = "motion-intent-v1"
VALID_LANGUAGES = frozenset(("zh", "en", "auto"))
VALID_INTENDED_USES = frozenset(("research", "commercial"))
VALID_CONSTRAINT_KINDS = frozenset(("root_waypoint", "heading", "keyframe", "static_box", "contact"))
VALID_PRIORITIES = frozenset(("hard", "soft"))

# Canonical connector split patterns (ordered longest-first to avoid partial matches)
_CONNECTOR_RE = re.compile(
    r"(?:然后|接着|随后|再接着|之后|并(?:且)?|最后|"
    r"\band\s+then\b|\bfollowed\s+by\b|\bafter\s+that\b|\bthen\b|\bnext\b|\bfinally\b|\band\s+finally\b|"
    r"[;；]|->|→)",
    re.IGNORECASE,
)

# Canonical action lexicon: (action, keywords, default_pre_support, default_post_support, dur_range_s)
_ACTION_LEXICON: tuple[tuple[str, tuple[str, ...], str, str, tuple[float, float]], ...] = (
    ("jump", ("跳跃", "跳起", "跳一下", "原地跳", "纵跳", "跳", "jump", "leap", "hop", "vault"), "double", "double", (1.2, 2.5)),
    ("crouch", ("蹲下", "下蹲", "深蹲", "半蹲", "蹲", "crouch", "squat", "kneel", "duck"), "double", "double", (1.5, 3.0)),
    ("sit", ("坐下", "落座", "就座", "坐", "sit down", "sit", "seated"), "double", "double", (1.8, 3.5)),
    ("bow", ("鞠躬", "弯腰致意", "行礼", "俯身", "bow", "curtsy"), "double", "double", (1.5, 3.0)),
    ("wave", ("挥手", "招手", "打招呼", "挥挥手", "wave hand", "wave", "greet", "hello"), "double", "double", (1.5, 3.2)),
    ("kick", ("踢腿", "前踢", "侧踢", "踢", "kick", "roundhouse"), "double", "double", (1.2, 2.5)),
    ("turn", ("原地转身", "转身", "向左转", "向右转", "左转", "右转", "转弯", "回头", "转体", "转", "turn around", "turn left", "turn right", "turn", "rotate", "pivot", "spin"), "double", "double", (1.2, 2.8)),
    ("run", ("奔跑", "跑步", "快跑", "慢跑", "跑", "jog", "run", "sprint"), "single", "single", (2.0, 4.0)),
    ("walk", ("向前走", "往前走", "走过去", "散步", "行走", "走路", "步行", "迈步", "前走", "退后走", "走", "walk forward", "walk back", "walk", "march", "stroll", "step forward", "step"), "double", "double", (2.0, 3.8)),
    ("dance", ("跳舞", "舞蹈", "舞动", "摇摆", "dance", "groovy", "sway"), "double", "double", (2.5, 4.5)),
    ("gesture", ("比划", "示意", "鼓掌", "举手", "抬手", "伸手", "叉腰", "拍手", "clap", "raise hand", "point", "reach", "gesture", "cheer", "salute"), "double", "double", (1.5, 3.0)),
    ("stop", ("停下", "停止", "停步", "停住", "立定", "stop", "halt", "freeze"), "double", "double", (0.8, 1.8)),
    ("stand", ("站立", "站稳", "站好", "站住", "起身", "站起", "保持站立", "站", "stand up", "stand still", "stand", "idle", "wait", "rise"), "double", "double", (1.0, 2.5)),
)

# Chinese -> English canonical short query text for retrieval/generation parity
_ACTION_EN_QUERY: dict[str, str] = {
    "walk": "walk forward steadily",
    "run": "jog forward steadily",
    "turn": "turn in place",
    "crouch": "crouch down smoothly",
    "sit": "sit down smoothly",
    "jump": "jump up and land cleanly",
    "wave": "wave hand in greeting",
    "bow": "bow forward respectfully",
    "kick": "kick forward with one leg",
    "dance": "perform a simple rhythmic dance",
    "gesture": "perform an upper body hand gesture",
    "stop": "stop and settle to standing",
    "stand": "stand still balanced",
}

_TURN_DEG_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:度|deg(?:rees?)?|°)", re.IGNORECASE)
_DIST_M_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:米|meters?|m\b)", re.IGNORECASE)
_DUR_S_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:秒|sec(?:onds?)?|s\b)", re.IGNORECASE)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def detect_language(text: str) -> str:
    return "zh" if _CJK_RE.search(text or "") else "en"


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_intent_sha256(intent: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hash over semantic & constraint fields (ignoring transient metadata)."""
    core = {
        "intent_version": intent.get("intent_version", INTENT_VERSION),
        "text": str(intent.get("text") or "").strip(),
        "language": str(intent.get("language") or "auto"),
        "duration_s": round(float(intent.get("duration_s") or 0.0), 4),
        "seed": int(intent.get("seed") or 0),
        "target_robots": list(intent.get("target_robots") or []),
        "intended_use": str(intent.get("intended_use") or "research"),
        "allow_hosted_llm": bool(intent.get("allow_hosted_llm", False)),
        "phases": intent.get("phases") or [],
        "constraints": intent.get("constraints") or [],
        "scene": intent.get("scene") or {"static_boxes": []},
    }
    return hashlib.sha256(_canonical_json(core).encode("utf-8")).hexdigest()


def _match_action(clause: str) -> tuple[str, str, str, tuple[float, float]] | None:
    low = clause.casefold()
    # Special compound phrases
    if "backward" in low or "倒退" in clause or "后退" in clause:
        return "walk", "double", "double", (1.8, 3.2)
    if "站起来" in clause or "起身" in clause or "stand up" in low:
        return "stand", "double", "double", (1.0, 2.2)
    if "原地转" in clause or "turn around" in low or "180" in clause:
        return "turn", "double", "double", (1.2, 2.6)
    for action, keywords, pre_s, post_s, d_rng in _ACTION_LEXICON:
        for kw in keywords:
            if _CJK_RE.search(kw):
                if kw in clause:
                    return action, pre_s, post_s, d_rng
            else:
                if re.search(rf"\b{re.escape(kw)}\b", low):
                    return action, pre_s, post_s, d_rng
    return None


def _extract_turn_angle(clause: str) -> float | None:
    low = clause.casefold()
    m = _TURN_DEG_RE.search(clause)
    sign = 1.0
    if any(k in clause for k in ("左转", "向左")) or "left" in low:
        sign = 1.0
    elif any(k in clause for k in ("右转", "向右")) or "right" in low:
        sign = -1.0
    if m:
        return sign * float(m.group(1))
    if "转身" in clause or "转回来" in clause or "turn around" in low or "about face" in low:
        return 180.0
    if any(k in clause for k in ("左转", "向左转")) or "turn left" in low:
        return 90.0
    if any(k in clause for k in ("右转", "向右转")) or "turn right" in low:
        return -90.0
    return None


def _extract_subclauses(text: str) -> list[str]:
    """Split multi-stage text cleanly into ordered action clauses."""
    raw = str(text or "").strip()
    if not raw:
        return []
    # Also split on Chinese/English commas only when both sides look like distinct action clauses
    parts = [p.strip(" ，,。.!！?？") for p in _CONNECTOR_RE.split(raw)]
    out: list[str] = []
    for part in parts:
        if not part:
            continue
        # Sub-split comma-separated clauses if >= 2 pieces match known actions
        sub = [s.strip() for s in re.split(r"[,，]", part) if s.strip()]
        if len(sub) >= 2 and sum(1 for s in sub if _match_action(s) is not None) >= 2:
            out.extend(sub)
        else:
            out.append(part)
    return out


def validate_intent(intent: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a MotionIntent dict; raises ValueError on invalid fields."""
    if not isinstance(intent, dict):
        raise ValueError("intent must be a dict")
    ver = str(intent.get("intent_version") or INTENT_VERSION)
    if ver != INTENT_VERSION:
        raise ValueError(f"Unsupported intent_version: {ver}")
    text = str(intent.get("text") or "").strip()
    if not text or len(text) > 4000:
        raise ValueError("intent.text must be 1..4000 chars")
    lang = str(intent.get("language") or "auto").strip().lower()
    if lang not in VALID_LANGUAGES:
        raise ValueError(f"Invalid intent.language: {lang}")
    dur = float(intent.get("duration_s") or 8.0)
    if not 1.0 <= dur <= 120.0:
        raise ValueError(f"intent.duration_s must be in [1.0, 120.0], got {dur}")
    seed = int(intent.get("seed") if intent.get("seed") is not None else 42)
    if not 0 <= seed < 2**32:
        raise ValueError(f"Invalid intent.seed: {seed}")
    robots_raw = intent.get("target_robots") or ["casbot02_27dof"]
    if not isinstance(robots_raw, (list, tuple)) or not robots_raw:
        raise ValueError("intent.target_robots must be a non-empty list")
    target_robots = [str(r).strip() for r in robots_raw if str(r).strip()]
    if not target_robots:
        raise ValueError("intent.target_robots must contain valid robot IDs")
    intended_use = str(intent.get("intended_use") or "research").strip().lower()
    if intended_use not in VALID_INTENDED_USES:
        raise ValueError(f"Invalid intent.intended_use: {intended_use}")
    allow_llm = bool(intent.get("allow_hosted_llm", False))

    phases_in = intent.get("phases") or []
    if not isinstance(phases_in, list):
        raise ValueError("intent.phases must be a list")
    phases: list[dict[str, Any]] = []
    phase_ids: set[str] = set()
    for i, p in enumerate(phases_in):
        if not isinstance(p, dict):
            raise ValueError(f"phase[{i}] must be a dict")
        pid = str(p.get("id") or f"p{i + 1}").strip()
        if pid in phase_ids:
            raise ValueError(f"Duplicate phase id: {pid}")
        phase_ids.add(pid)
        act = str(p.get("action") or "generic").strip().lower()
        dr = p.get("duration_s") or [1.5, 3.5]
        if not isinstance(dr, (list, tuple)) or len(dr) != 2:
            raise ValueError(f"phase[{pid}].duration_s must be [min_s, max_s]")
        dmin, dmax = float(dr[0]), float(dr[1])
        if dmin <= 0 or dmax < dmin:
            raise ValueError(f"phase[{pid}].duration_s invalid: {dr}")
        phases.append({
            "id": pid,
            "action": act,
            "text": str(p.get("text") or _ACTION_EN_QUERY.get(act, text)).strip(),
            "raw_text": str(p.get("raw_text") or p.get("text") or "").strip(),
            "duration_s": [round(dmin, 3), round(dmax, 3)],
            "pre_support": str(p.get("pre_support") or "double"),
            "post_support": str(p.get("post_support") or "double"),
            **({"params": dict(p["params"])} if isinstance(p.get("params"), dict) and p["params"] else {}),
        })

    constraints_in = intent.get("constraints") or []
    if not isinstance(constraints_in, list):
        raise ValueError("intent.constraints must be a list")
    constraints: list[dict[str, Any]] = []
    for i, c in enumerate(constraints_in):
        if not isinstance(c, dict):
            raise ValueError(f"constraint[{i}] must be a dict")
        kind = str(c.get("kind") or "").strip().lower()
        if kind not in VALID_CONSTRAINT_KINDS:
            raise ValueError(f"Invalid constraint kind: {kind}")
        prio = str(c.get("priority") or "soft").strip().lower()
        if prio not in VALID_PRIORITIES:
            raise ValueError(f"Invalid constraint priority: {prio}")
        constraints.append({
            "id": str(c.get("id") or f"c{i + 1}").strip(),
            "kind": kind,
            "phase_id": str(c.get("phase_id") or (phases[0]["id"] if phases else "")),
            "priority": prio,
            "tolerance": float(c.get("tolerance") if c.get("tolerance") is not None else 0.15),
            "payload": dict(c.get("payload") or {}),
        })

    scene_in = intent.get("scene") if isinstance(intent.get("scene"), dict) else {}
    static_boxes = list(scene_in.get("static_boxes") or [])
    unresolved = [str(u) for u in (intent.get("unresolved") or []) if str(u).strip()]

    out = {
        "intent_version": INTENT_VERSION,
        "text": text,
        "language": lang,
        "duration_s": round(dur, 4),
        "seed": seed,
        "target_robots": target_robots,
        "intended_use": intended_use,
        "allow_hosted_llm": allow_llm,
        "phases": phases,
        "constraints": constraints,
        "scene": {"static_boxes": static_boxes},
        "unresolved": unresolved,
    }
    if intent.get("english_text"):
        out["english_text"] = str(intent["english_text"]).strip()
    out["intent_sha256"] = compute_intent_sha256(out)
    return out


def parse_text_to_intent(
    text: str,
    *,
    duration_s: float = 8.0,
    seed: int = 42,
    language: str = "auto",
    target_robots: list[str] | None = None,
    intended_use: str = "research",
    allow_hosted_llm: bool = False,
    constraints: list[dict[str, Any]] | None = None,
    static_boxes: list[dict[str, Any]] | None = None,
    english_text: str | None = None,
) -> dict[str, Any]:
    """Deterministic bilingual rule/regex parser converting text -> canonical MotionIntent.

    Makes ZERO external API / LLM calls regardless of `allow_hosted_llm`.
    """
    raw = str(text or "").strip()
    if not raw:
        raise ValueError("text must be non-empty")
    lang = detect_language(raw) if language == "auto" else language
    clauses = _extract_subclauses(raw)

    phases: list[dict[str, Any]] = []
    out_constraints: list[dict[str, Any]] = list(constraints or [])
    unresolved: list[str] = []

    for idx, clause in enumerate(clauses):
        match = _match_action(clause)
        if match is None:
            unresolved.append(f"unparsed_clause:{clause}")
            continue
        action, pre_s, post_s, d_rng = match
        pid = f"p{len(phases) + 1}"
        params: dict[str, Any] = {}

        dur_m = _DUR_S_RE.search(clause)
        if dur_m:
            req_d = max(0.8, min(15.0, float(dur_m.group(1))))
            d_rng = (round(max(0.6, req_d * 0.8), 2), round(req_d * 1.25, 2))
            params["requested_duration_s"] = req_d

        dist_m = _DIST_M_RE.search(clause)
        if dist_m and action in ("walk", "run"):
            dist_val = float(dist_m.group(1))
            params["distance_m"] = dist_val
            out_constraints.append({
                "id": f"c_wp_{pid}",
                "kind": "root_waypoint",
                "phase_id": pid,
                "priority": "soft",
                "tolerance": max(0.25, 0.20 * dist_val),
                "payload": {"distance_m": dist_val},
            })

        if action == "turn":
            ang = _extract_turn_angle(clause)
            if ang is not None:
                params["turn_deg"] = float(ang)
                out_constraints.append({
                    "id": f"c_hdg_{pid}",
                    "kind": "heading",
                    "phase_id": pid,
                    "priority": "soft",
                    "tolerance": 25.0,
                    "payload": {"target_delta_deg": float(ang)},
                })

        if action == "walk" and ("backward" in clause.casefold() or "后退" in clause or "倒退" in clause):
            params["direction"] = "backward"
            en_q = "walk backward steadily"
        elif action == "turn" and "turn_deg" in params:
            ang = params["turn_deg"]
            if abs(abs(ang) - 180.0) < 10.0:
                en_q = "turn around 180 degrees"
            elif ang > 0:
                en_q = f"turn left {int(round(abs(ang)))} degrees"
            else:
                en_q = f"turn right {int(round(abs(ang)))} degrees"
        else:
            en_q = _ACTION_EN_QUERY.get(action, clause)

        phases.append({
            "id": pid,
            "action": action,
            "text": en_q,
            "raw_text": clause,
            "duration_s": [d_rng[0], d_rng[1]],
            "pre_support": pre_s,
            "post_support": post_s,
            **({"params": params} if params else {}),
        })

    # Add static_box constraints automatically if scene boxes provided
    for bi, box in enumerate(static_boxes or []):
        out_constraints.append({
            "id": f"c_box_{bi + 1}",
            "kind": "static_box",
            "phase_id": phases[0]["id"] if phases else "",
            "priority": "hard",
            "tolerance": 0.05,
            "payload": dict(box),
        })

    # Re-scale default phase duration hints proportionally to target duration_s when no explicit durations given
    if phases and not any("requested_duration_s" in (p.get("params") or {}) for p in phases):
        mids = [0.5 * (p["duration_s"][0] + p["duration_s"][1]) for p in phases]
        total_mid = sum(mids)
        if total_mid > 0:
            scale = max(0.5, min(2.0, float(duration_s) / total_mid))
            for p, mid in zip(phases, mids):
                nm = max(0.8, round(mid * scale, 2))
                p["duration_s"] = [round(max(0.6, nm * 0.7), 2), round(nm * 1.35, 2)]

    intent = {
        "intent_version": INTENT_VERSION,
        "text": raw,
        "language": lang,
        "duration_s": float(duration_s),
        "seed": int(seed),
        "target_robots": list(target_robots or ["casbot02_27dof"]),
        "intended_use": str(intended_use or "research").strip().lower(),
        "allow_hosted_llm": bool(allow_hosted_llm),
        "phases": phases,
        "constraints": out_constraints,
        "scene": {"static_boxes": list(static_boxes or [])},
        "unresolved": unresolved,
    }
    if english_text:
        intent["english_text"] = str(english_text).strip()
    return validate_intent(intent)
