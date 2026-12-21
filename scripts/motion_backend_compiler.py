"""Backend-agnostic MotionBackendCompiler & adapters (motion-compiler-v1).

Maps canonical `MotionIntent` into backend-specific payloads with honest per-constraint
`condition_coverage`:
  `NATIVE_CONTROL | PROMPT_ONLY+POST_VERIFY | POST_OPTIMIZE | POST_VERIFY | UNSUPPORTED`

Hard rules:
- Any `priority="hard"` constraint resolving to `UNSUPPORTED` fails compilation explicitly.
- Any `priority="hard"` constraint resolving to `PROMPT_ONLY` attaches `POST_VERIFY`.
- `Kora3Adapter` stays an explicit unavailable placeholder until `ckpts/kora3/ready.json` passes.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import hashlib
import json
from pathlib import Path
from typing import Any

import motion_intent as mi
import rights_policy as rp

COMPILER_VERSION = "motion-compiler-v1"
DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class MotionBackendAdapter(ABC):
    backend_id: str = ""
    model_id: str = ""
    checkpoint_policy_id: str = ""

    @abstractmethod
    def readiness(self, project_root: Path) -> dict[str, Any]:
        """Return `{available: bool, reason: str, model: str}`."""

    @abstractmethod
    def capabilities(self) -> dict[str, str]:
        """Return capability -> coverage status."""

    @abstractmethod
    def build_payload(self, intent: dict[str, Any]) -> dict[str, Any]:
        """Build backend-native generation payload from canonical MotionIntent."""

    def checkpoint_policies(self) -> list[dict[str, Any]]:
        if not self.checkpoint_policy_id:
            return []
        return [rp.resolve_checkpoint_policy(self.checkpoint_policy_id)]


class Kora2Adapter(MotionBackendAdapter):
    backend_id = "kora2"
    model_id = "Kora-2-Bronze-v2-Preview"
    checkpoint_policy_id = "kora2_bronze_v2"

    def readiness(self, project_root: Path) -> dict[str, Any]:
        try:
            from g2h.generation_backend import kora2_readiness
            return dict(kora2_readiness(project_root))
        except Exception as exc:
            return {"available": False, "reason": str(exc), "model": self.model_id}

    def capabilities(self) -> dict[str, str]:
        return {
            "chinese_text": "NATIVE_CONTROL",
            "english_text": "NATIVE_CONTROL",
            "waypoints": "NATIVE_CONTROL",
            "heading": "POST_VERIFY",
            "static_boxes": "NATIVE_CONTROL",
            "keyframes": "NATIVE_CONTROL",
            "multi_phase": "PROMPT_ONLY+POST_VERIFY",
            "long_streaming": "NATIVE_CONTROL",
            "foot_contacts": "POST_OPTIMIZE",
            "human_interaction": "NATIVE_CONTROL",
            "seam_inpaint": "NATIVE_CONTROL",
            "robot_l2": "POST_VERIFY",
        }

    def build_payload(self, intent: dict[str, Any]) -> dict[str, Any]:
        from g2h.generation_backend import KORA2_RECIPE
        phases = intent.get("phases") or []
        constraints = intent.get("constraints") or []
        static_boxes = (intent.get("scene") or {}).get("static_boxes") or []

        waypoints: list[dict[str, Any]] = []
        keyframes: list[dict[str, Any]] = []
        for c in constraints:
            kind = c.get("kind")
            pl = c.get("payload") or {}
            if kind == "root_waypoint" and "xz_m" in pl:
                waypoints.append({
                    "frame_frac": float(pl.get("frame_frac", 1.0)),
                    "xz_m": [float(pl["xz_m"][0]), float(pl["xz_m"][1])],
                    "heading_deg": float(pl.get("heading_deg", 0.0)),
                })
            elif kind == "keyframe":
                keyframes.append(dict(pl))

        prompt = intent["text"]
        if len(phases) >= 2 and intent.get("language") == "en":
            prompt = ", then ".join(p.get("text") or p.get("raw_text") or "" for p in phases if (p.get("text") or p.get("raw_text")))

        payload: dict[str, Any] = {
            "model": self.model_id,
            "text": prompt,
            "duration_s": float(intent["duration_s"]),
            "seed": int(intent["seed"]),
            "inference_seed": int(intent["seed"]),
            "recipe": dict(KORA2_RECIPE),
            "scene": {
                "static_boxes": list(static_boxes),
                "waypoints": waypoints,
                "keyframes": keyframes,
            } if (static_boxes or waypoints or keyframes) else None,
        }
        return payload


class KimodoAdapter(MotionBackendAdapter):
    backend_id = "kimodo"
    model_id = "Kimodo-SOMA-RP-v1.2"
    checkpoint_policy_id = "kimodo_soma_rp_v1.2"

    def readiness(self, project_root: Path) -> dict[str, Any]:
        try:
            from g2h.generation_backend import kimodo_readiness, kimodo_edit_readiness
            r = dict(kimodo_readiness(project_root))
            r["edit_available"] = bool(kimodo_edit_readiness(project_root))
            return r
        except Exception as exc:
            return {"available": False, "reason": str(exc), "model": self.model_id, "edit_available": False}

    def capabilities(self) -> dict[str, str]:
        return {
            "chinese_text": "UNSUPPORTED",
            "english_text": "NATIVE_CONTROL",
            "waypoints": "POST_VERIFY",
            "heading": "POST_VERIFY",
            "static_boxes": "UNSUPPORTED",
            "keyframes": "POST_VERIFY",
            "multi_phase": "NATIVE_CONTROL",
            "long_streaming": "NATIVE_CONTROL",
            "foot_contacts": "POST_VERIFY",
            "human_interaction": "NATIVE_CONTROL",
            "seam_inpaint": "NATIVE_CONTROL",
            "robot_l2": "POST_VERIFY",
        }

    def build_payload(self, intent: dict[str, Any]) -> dict[str, Any]:
        phases = intent.get("phases") or []
        total_frames = max(30, int(round(float(intent["duration_s"]) * 30.0)))
        en_text = str(intent.get("english_text") or intent["text"]).strip()
        segments: list[dict[str, Any]] = []
        if phases:
            mids = [0.5 * (float(p["duration_s"][0]) + float(p["duration_s"][1])) for p in phases]
            tot = max(sum(mids), 1e-6)
            cur = 0
            for idx, (p, m) in enumerate(zip(phases, mids)):
                if idx == len(phases) - 1:
                    end_f = total_frames
                else:
                    end_f = min(total_frames - (len(phases) - 1 - idx) * 15, cur + max(15, int(round(total_frames * (m / tot)))))
                segments.append({
                    "prompt": str(p.get("text") or en_text),
                    "start_frame": cur,
                    "end_frame": end_f,
                })
                cur = end_f
        return {
            "model": self.model_id,
            "text": en_text,
            "duration_s": float(intent["duration_s"]),
            "seed": int(intent["seed"]),
            "inference_seed": int(intent["seed"]),
            "segments": segments,
        }


class Kora3Adapter(MotionBackendAdapter):
    """Explicit placeholder adapter until `ckpts/kora3/ready.json` + conformance probe passes."""
    backend_id = "kora3"
    model_id = "Kora-3-Placeholder"
    checkpoint_policy_id = "kora3_unreleased"

    def readiness(self, project_root: Path) -> dict[str, Any]:
        ready_p = Path(project_root) / "ckpts" / "kora3" / "ready.json"
        if not ready_p.is_file():
            return {"available": False, "reason": "Kora 3 checkpoint not installed (missing ckpts/kora3/ready.json)", "model": self.model_id}
        try:
            data = json.loads(ready_p.read_text(encoding="utf-8"))
            if data.get("conformance_probe_passed") is True and data.get("smoke_test_passed") is True:
                return {"available": True, "reason": "", "model": str(data.get("model") or self.model_id)}
        except (OSError, ValueError):
            pass
        return {"available": False, "reason": "Kora 3 ready.json failed conformance validation", "model": self.model_id}

    def capabilities(self) -> dict[str, str]:
        return {
            "chinese_text": "UNSUPPORTED",
            "english_text": "UNSUPPORTED",
            "waypoints": "UNSUPPORTED",
            "heading": "UNSUPPORTED",
            "static_boxes": "UNSUPPORTED",
            "keyframes": "UNSUPPORTED",
            "multi_phase": "UNSUPPORTED",
            "long_streaming": "UNSUPPORTED",
            "foot_contacts": "UNSUPPORTED",
            "human_interaction": "UNSUPPORTED",
            "seam_inpaint": "UNSUPPORTED",
            "robot_l2": "UNSUPPORTED",
        }

    def build_payload(self, intent: dict[str, Any]) -> dict[str, Any]:
        _ = intent
        raise RuntimeError("Kora3Adapter is unavailable until conformance probe passes")


ADAPTER_REGISTRY: dict[str, MotionBackendAdapter] = {
    "kora2": Kora2Adapter(),
    "kimodo": KimodoAdapter(),
    "kora3": Kora3Adapter(),
}

_CONSTRAINT_CAP_MAP = {
    "root_waypoint": "waypoints",
    "heading": "heading",
    "keyframe": "keyframes",
    "static_box": "static_boxes",
    "contact": "foot_contacts",
}


def _select_backend(intent: dict[str, Any], backend: str, project_root: Path) -> MotionBackendAdapter:
    req = (backend or "auto").strip().lower()
    if req in ADAPTER_REGISTRY:
        return ADAPTER_REGISTRY[req]
    if req != "auto":
        raise ValueError(f"Unsupported backend: {backend}")

    lang = intent.get("language") or mi.detect_language(intent.get("text") or "")
    has_zh = (lang == "zh") or (mi.detect_language(intent.get("text") or "") == "zh")
    has_boxes = bool((intent.get("scene") or {}).get("static_boxes"))
    has_wps = any(c.get("kind") == "root_waypoint" for c in (intent.get("constraints") or []))
    has_multi = len(intent.get("phases") or []) >= 2
    has_en_equiv = bool(intent.get("english_text"))

    kora2 = ADAPTER_REGISTRY["kora2"]
    kimodo = ADAPTER_REGISTRY["kimodo"]
    k2_ok = bool(kora2.readiness(project_root).get("available"))
    km_ok = bool(kimodo.readiness(project_root).get("available"))

    if has_zh and not has_en_equiv:
        return kora2
    if has_boxes or has_wps:
        return kora2 if k2_ok or not km_ok else kimodo
    if has_multi and not has_zh and km_ok and not k2_ok:
        return kimodo
    return kora2 if k2_ok else (kimodo if km_ok else kora2)


def compile_motion_intent(
    intent_or_text: dict[str, Any] | str,
    *,
    backend: str = "auto",
    project_root: Path | str | None = None,
    allow_hosted_llm: bool | None = None,
    intended_use: str | None = None,
    target_robots: list[str] | None = None,
    duration_s: float = 8.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Compile a canonical MotionIntent (or raw text) into a backend-specific CompiledPlan."""
    root = Path(project_root).resolve() if project_root else DEFAULT_PROJECT_ROOT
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
        if allow_hosted_llm is not None:
            intent["allow_hosted_llm"] = bool(allow_hosted_llm)
        if intended_use is not None:
            intent["intended_use"] = intended_use
        if target_robots is not None:
            intent["target_robots"] = list(target_robots)
        intent["intent_sha256"] = mi.compute_intent_sha256(intent)

    adapter = _select_backend(intent, backend, root)
    caps = adapter.capabilities()
    ready = adapter.readiness(root)
    has_zh = (intent.get("language") == "zh") or (mi.detect_language(intent["text"]) == "zh")
    has_en_equiv = bool(intent.get("english_text"))

    condition_coverage: dict[str, str] = {}
    unsupported_hard: list[str] = []
    post_verify_items: list[str] = []

    # Language coverage
    if has_zh and not has_en_equiv:
        cov_lang = caps.get("chinese_text", "UNSUPPORTED")
        if cov_lang == "UNSUPPORTED" and not intent.get("allow_hosted_llm"):
            unsupported_hard.append("language:chinese_text")
        condition_coverage["language:chinese_text"] = cov_lang
    else:
        condition_coverage["language:english_text"] = caps.get("english_text", "UNSUPPORTED")

    # Multi-phase coverage
    if len(intent.get("phases") or []) >= 2:
        mp_cov = caps.get("multi_phase", "UNSUPPORTED")
        condition_coverage["multi_phase"] = mp_cov
        if "POST_VERIFY" in mp_cov:
            post_verify_items.append("multi_phase")

    # Robot L2 verification coverage
    condition_coverage["robot_l2"] = caps.get("robot_l2", "POST_VERIFY")
    post_verify_items.append("robot_l2")

    # Per-constraint coverage
    for c in intent.get("constraints") or []:
        cid = c["id"]
        ckind = c["kind"]
        prio = c.get("priority", "soft")
        cap_key = _CONSTRAINT_CAP_MAP.get(ckind, "")
        cov = caps.get(cap_key, "UNSUPPORTED")
        if cov == "PROMPT_ONLY":
            cov = "PROMPT_ONLY+POST_VERIFY"
        condition_coverage[f"constraint:{cid}:{ckind}"] = cov
        if "POST_VERIFY" in cov:
            post_verify_items.append(f"constraint:{cid}:{ckind}")
        if prio == "hard" and cov == "UNSUPPORTED":
            unsupported_hard.append(f"constraint:{cid}:{ckind}")

    ckpt_pols = adapter.checkpoint_policies()
    rights_sub = [cp["rights_policy"] for cp in ckpt_pols if isinstance(cp.get("rights_policy"), dict)]
    rights_meet = rp.meet_rights_policies(rights_sub) if rights_sub else rp.unknown_policy("no_checkpoint_policy")
    purpose = str(intent.get("intended_use") or "research")
    rights_ok, rights_reason = rp.allows_action(rights_meet, "derive", purpose)

    ok = len(unsupported_hard) == 0 and rights_ok
    payload: dict[str, Any] | None = None
    compile_error = ""
    if unsupported_hard:
        compile_error = f"unsupported_hard_constraints:{','.join(unsupported_hard)}"
    elif not rights_ok:
        compile_error = f"rights_denied_for_{purpose}:{rights_reason}"
    else:
        try:
            payload = adapter.build_payload(intent)
        except Exception as exc:
            ok = False
            compile_error = f"payload_build_error:{exc}"

    plan_core = {
        "compiler_version": COMPILER_VERSION,
        "intent_sha256": intent["intent_sha256"],
        "selected_backend": adapter.backend_id,
        "model_id": adapter.model_id,
        "condition_coverage": condition_coverage,
        "unsupported_hard_constraints": unsupported_hard,
        "backend_payload": payload,
        "intended_use": purpose,
    }
    plan_sha = hashlib.sha256(_canonical_json(plan_core).encode("utf-8")).hexdigest()

    return {
        "compiler_version": COMPILER_VERSION,
        "ok": ok,
        "error": compile_error,
        "intent": intent,
        "intent_sha256": intent["intent_sha256"],
        "selected_backend": adapter.backend_id,
        "model_id": adapter.model_id,
        "backend_available": bool(ready.get("available")),
        "backend_readiness": ready,
        "condition_coverage": condition_coverage,
        "post_verify_required": list(dict.fromkeys(post_verify_items)),
        "unsupported_hard_constraints": unsupported_hard,
        "checkpoint_policies": ckpt_pols,
        "rights_meet": rights_meet,
        "rights_allowed": rights_ok,
        "rights_reason": rights_reason,
        "backend_payload": payload,
        "plan_sha256": plan_sha,
    }
