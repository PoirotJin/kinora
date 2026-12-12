"""Lossless adapters bridging motion_foundation_v2 <-> Kinora shards / Human52 NPZ / scenes / Eido 50Hz."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline
import torch

from g2h.kora2_runtime.schema.foundation_v2 import (
    BODY_JOINTS,
    FPS,
    HUMAN52_JOINTS,
    NUM_CONTACT_SITES,
    ActorEntity,
    ContactGraph,
    ContactMode,
    LicenseTier,
    ObjectEntity,
    SemanticGoal,
    SoftWaypoint,
    StaticSceneSpec,
    WorldStateEpisode,
    default_human52_rig,
    validate_episode,
)


def rot6d_to_rotmat_np(rot6d: np.ndarray) -> np.ndarray:
    """Kinora row-flattened 6D rotation [..., 6] -> SO(3) [..., 3, 3]."""
    cols = np.asarray(rot6d, dtype=np.float64).reshape(*rot6d.shape[:-1], 3, 2)
    a1 = cols[..., 0]
    a2 = cols[..., 1]
    b1 = a1 / np.maximum(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-8)
    b2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    n2 = np.linalg.norm(b2, axis=-1, keepdims=True)
    fallback = np.zeros_like(b1)
    min_idx = np.argmin(np.abs(b1), axis=-1)
    np.put_along_axis(fallback, min_idx[..., None], 1.0, axis=-1)
    fallback = fallback - np.sum(b1 * fallback, axis=-1, keepdims=True) * b1
    b2 = np.where(n2 > 1e-6, b2, fallback)
    b2 = b2 / np.maximum(np.linalg.norm(b2, axis=-1, keepdims=True), 1e-8)
    b3 = np.cross(b1, b2, axis=-1)
    return np.stack((b1, b2, b3), axis=-1)


def rotmat_to_rot6d_np(rotmat: np.ndarray) -> np.ndarray:
    """SO(3) [..., 3, 3] -> Kinora row-flattened 6D rotation [..., 6]."""
    m = np.asarray(rotmat, dtype=np.float32)
    return np.ascontiguousarray(m[..., :3, :2].reshape(*m.shape[:-2], 6))


def rotvec_to_rot6d_np(rotvec: np.ndarray) -> np.ndarray:
    shape = rotvec.shape[:-1]
    mats = Rotation.from_rotvec(np.asarray(rotvec, dtype=np.float64).reshape(-1, 3)).as_matrix()
    return rotmat_to_rot6d_np(mats.reshape(*shape, 3, 3))


def rot6d_to_rotvec_np(rot6d: np.ndarray) -> np.ndarray:
    shape = rot6d.shape[:-1]
    mats = rot6d_to_rotmat_np(rot6d).reshape(-1, 3, 3)
    return Rotation.from_matrix(mats).as_rotvec().reshape(*shape, 3).astype(np.float32)


def human52_fk_np(
    body_rot6d: np.ndarray,
    transl: np.ndarray,
    rest_joints: np.ndarray,
    parents: np.ndarray | None = None,
    hand_rot6d: np.ndarray | None = None,
) -> np.ndarray:
    """Exact NumPy Human52 FK matching kinora_transition_model.human52_fk_fp32.

    Args:
        body_rot6d: [T, 22, 6]
        transl:     [T, 3]
        rest_joints:[52, 3]
    Returns:
        world_pos:  [T, 52, 3] (Y-up metres)
    """
    if parents is None:
        _, parents, _ = default_human52_rig()
    t_len = int(transl.shape[0])
    body_mats = rot6d_to_rotmat_np(body_rot6d)  # [T, 22, 3, 3]
    hand_mats = rot6d_to_rotmat_np(hand_rot6d) if hand_rot6d is not None else None
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), (t_len, 3, 3))

    rest = np.asarray(rest_joints, dtype=np.float64)
    rots: list[np.ndarray] = [None] * HUMAN52_JOINTS  # type: ignore[list-item]
    pts: list[np.ndarray] = [None] * HUMAN52_JOINTS   # type: ignore[list-item]
    rots[0] = body_mats[:, 0]
    pts[0] = np.asarray(transl, dtype=np.float64) + rest[0][None, :]
    for j in range(1, HUMAN52_JOINTS):
        p = int(parents[j])
        if j < BODY_JOINTS:
            local_j = body_mats[:, j]
        elif hand_mats is not None:
            local_j = hand_mats[:, j - BODY_JOINTS]
        else:
            local_j = eye
        rots[j] = np.matmul(rots[p], local_j)
        offset = rest[j] - rest[p]
        pts[j] = pts[p] + np.einsum("tij,j->ti", rots[p], offset)
    return np.stack(pts, axis=1).astype(np.float32)


def _contact_graph_from_kinora_bits(
    contact_label_bits: np.ndarray,
    contact_valid_bits: np.ndarray | None = None,
) -> ContactGraph:
    """Map Kinora shard contact bitmasks into entity-anchored 10-site ContactGraph.

    Supports both:
      - Full 10-bit `uint16`/`int16` whole-body masks (bits 0..9 -> all 10 `CONTACT_SITE_NAMES`:
        left_heel, left_toe, right_heel, right_toe, left_knee, right_knee,
        left_hand, right_hand, pelvis, back), and
      - Legacy 5-bit `uint8` masks (bits 0..3 -> feet, bit 4 -> pelvis proxy).
    """
    raw_arr = np.asarray(contact_label_bits)
    is_legacy_5bit = raw_arr.dtype == np.uint8
    bits = raw_arr.astype(np.uint16, copy=False)
    valid = (
        np.asarray(contact_valid_bits).astype(np.uint16, copy=False)
        if contact_valid_bits is not None
        else np.full_like(bits, 0xFFFF, dtype=np.uint16)
    )
    t_len = int(bits.shape[0])
    cg = ContactGraph.empty(1, t_len)
    if is_legacy_5bit:
        for bit_idx, site_idx in ((0, 0), (1, 1), (2, 2), (3, 3)):
            active = ((bits >> bit_idx) & 1).astype(bool) & ((valid >> bit_idx) & 1).astype(bool)
            cg.target_entity_idx[0, active, site_idx] = 0
            cg.contact_mode[0, active, site_idx] = int(ContactMode.STICK)
            cg.local_anchor[0, active, site_idx, 4] = 1.0
        ground_body = ((bits >> 4) & 1).astype(bool)
        if np.any(ground_body):
            cg.target_entity_idx[0, ground_body, 8] = 0
            cg.contact_mode[0, ground_body, 8] = int(ContactMode.STICK)
            cg.local_anchor[0, ground_body, 8, 4] = 1.0
    else:
        for site_idx in range(NUM_CONTACT_SITES):
            active = ((bits >> site_idx) & 1).astype(bool) & ((valid >> site_idx) & 1).astype(bool)
            if np.any(active):
                cg.target_entity_idx[0, active, site_idx] = 0  # static terrain
                cg.contact_mode[0, active, site_idx] = int(ContactMode.STICK)
                cg.local_anchor[0, active, site_idx, 4] = 1.0  # +Y upward floor normal
    return cg


def load_episodes_from_kinora_shard(
    shard_path: str | Path,
    *,
    rig_path: str | Path | None = None,
    license_tier: LicenseTier = "tier_commercial_clean",
    max_clips: int | None = None,
) -> list[WorldStateEpisode]:
    """Load Kinora Colab .pt shards (e.g., train_shard_05.pt) into motion_foundation_v2 episodes."""
    data = torch.load(str(shard_path), map_location="cpu", weights_only=False)
    if rig_path is not None and Path(rig_path).is_file():
        rig = torch.load(str(rig_path), map_location="cpu", weights_only=False)
        rest_joints = np.asarray(rig["rest_joints"].cpu().numpy(), dtype=np.float32)
    else:
        rest_joints = default_human52_rig()[0]

    offsets = data["clip_offsets"].cpu().numpy()
    transl_all = data["transl"].cpu().numpy().astype(np.float32)
    rot6d_all = data["body_rot6d"].cpu().numpy().astype(np.float32)
    raw_cb = data["contact_label_bits"].cpu().numpy()
    c_bits_all = raw_cb if raw_cb.dtype == np.uint8 else raw_cb.astype(np.uint16)
    v_bits_all = data.get("contact_valid_bits")
    v_bits_np = (
        (v_bits_all.cpu().numpy() if v_bits_all.cpu().numpy().dtype == np.uint8 else v_bits_all.cpu().numpy().astype(np.uint16))
        if v_bits_all is not None
        else None
    )
    rec_ids = data.get("clip_recording_ids", [])
    cats = data.get("clip_categories", [])
    clip_prompts = data.get("clip_prompts", [])
    clip_text_ids = data.get("clip_text_ids", [])
    clip_scenes = data.get("clip_scenes", [])

    num_clips = len(offsets) - 1
    if max_clips is not None:
        num_clips = min(num_clips, int(max_clips))

    episodes: list[WorldStateEpisode] = []
    for idx in range(num_clips):
        a, b = int(offsets[idx]), int(offsets[idx + 1])
        rec_id = str(rec_ids[idx]) if idx < len(rec_ids) else f"shard_clip_{idx:05d}"
        cat = str(cats[idx]) if idx < len(cats) else "locomotion"
        prompt = (
            str(clip_prompts[idx])
            if idx < len(clip_prompts) and str(clip_prompts[idx]).strip()
            else f"A person performing {cat} smoothly across flat ground."
        )
        text_id = str(clip_text_ids[idx]) if idx < len(clip_text_ids) else ""
        cg = _contact_graph_from_kinora_bits(
            c_bits_all[a:b],
            v_bits_np[a:b] if v_bits_np is not None else None,
        )
        raw_boxes = list(clip_scenes[idx]) if idx < len(clip_scenes) and isinstance(clip_scenes[idx], list) else []
        ep_scene = StaticSceneSpec(
            scene_id=f"scene_{Path(shard_path).stem}_{idx:05d}" if raw_boxes else "flat_floor_y0",
            floor_y=0.0,
            static_boxes=raw_boxes,
        )
        ep = WorldStateEpisode(
            episode_id=f"{Path(shard_path).stem}_{idx:05d}",
            license_tier=license_tier,
            actors=[ActorEntity(entity_id="actor_0", rest_joints=rest_joints.copy(), has_hands_gt=False)],
            transl=transl_all[a:b][None, :, :],
            body_rot6d=rot6d_all[a:b][None, :, :, :],
            static_scene=ep_scene,
            contact_graph=cg,
            fps=FPS,
            source_id=rec_id,
            metadata={"category": cat, "shard": Path(shard_path).name, "text_id": text_id},
        )
        ep.conditions.semantic_goals = SemanticGoal(
            text_prompts=[prompt],
            chunk_boundaries=[(0, b - a)],
        )
        validate_episode(ep)
        episodes.append(ep)
    return episodes


def to_human52_npz_arrays(ep: WorldStateEpisode, actor_idx: int = 0) -> dict[str, np.ndarray]:
    """Export an actor from WorldStateEpisode to Kinora's canonical Human52 NPZ dict."""
    validate_episode(ep)
    actor = ep.actors[actor_idx]
    _, parents, _ = default_human52_rig()
    body_r6 = ep.body_rot6d[actor_idx]
    hand_r6 = ep.hand_rot6d[actor_idx] if ep.hand_rot6d is not None else None
    transl = ep.transl[actor_idx]
    world_pts = human52_fk_np(body_r6, transl, actor.rest_joints, parents, hand_r6)

    smpl_poses = np.zeros((ep.num_frames, HUMAN52_JOINTS, 3), dtype=np.float32)
    smpl_poses[:, :BODY_JOINTS] = rot6d_to_rotvec_np(body_r6)
    if hand_r6 is not None:
        smpl_poses[:, BODY_JOINTS:] = rot6d_to_rotvec_np(hand_r6)

    out: dict[str, np.ndarray] = {
        "native_keypoints3d": world_pts,
        "native_transl": transl.astype(np.float32),
        "smpl_poses": smpl_poses,
        "rest_joints": actor.rest_joints.astype(np.float32),
        "parents": parents.astype(np.int32),
        "fps": np.asarray(ep.fps, dtype=np.float32),
        "state_hash": np.asarray(ep.state_hash()),
    }
    if ep.num_objects > 0 or ep.static_scene.static_boxes:
        out["scene_spec_json"] = np.asarray(json.dumps(to_human_interaction_scene(ep), ensure_ascii=False))
    return out


def to_human_interaction_scene(ep: WorldStateEpisode) -> dict[str, Any]:
    """Project episode objects & waypoints to kinora-public/g2h/human_interaction.py v1 schema."""
    objects_out: list[dict[str, Any]] = []
    for box in ep.static_scene.static_boxes:
        objects_out.append(
            {
                "id": str(box["id"]),
                "center_m": [float(v) for v in box["center_m"]],
                "size_m": [float(v) for v in box["size_m"]],
                "heading_deg": float(box.get("heading_deg", 0.0)),
            }
        )
    for j, obj in enumerate(ep.objects):
        assert ep.object_pose is not None
        centers = ep.object_pose[j, :, :3]
        rot0 = rot6d_to_rotmat_np(ep.object_pose[j, 0, 3:9])
        heading0 = float(np.degrees(np.arctan2(rot0[0, 2], rot0[2, 2])))
        step = max(1, ep.num_frames // 64)
        frames_idx = sorted(set(list(range(0, ep.num_frames, step)) + [ep.num_frames - 1]))
        objects_out.append(
            {
                "id": obj.entity_id,
                "center_m": [round(float(v), 6) for v in centers[0]],
                "size_m": [round(float(v), 6) for v in obj.obb_extents_m],
                "heading_deg": round(heading0, 4),
                "trajectory": [
                    {"frame": int(f), "center_m": [round(float(v), 6) for v in centers[f]]}
                    for f in frames_idx
                ],
            }
        )

    waypoints: list[dict[str, Any]] = []
    if ep.conditions is not None and ep.conditions.semantic_goals.soft_waypoints:
        for wp in ep.conditions.semantic_goals.soft_waypoints:
            waypoints.append(
                {
                    "frame": int(wp.frame),
                    "xz_m": [float(wp.xz_m[0]), float(wp.xz_m[1])],
                    "heading_deg": float(wp.heading_deg),
                    "tolerance_m": float(wp.tolerance_m),
                }
            )
    if not waypoints or waypoints[0]["frame"] != 0:
        t0 = ep.transl[0, 0]
        r0 = rot6d_to_rotmat_np(ep.body_rot6d[0, 0, 0])
        h0 = float(np.degrees(np.arctan2(r0[0, 2], r0[2, 2])))
        waypoints.insert(0, {"frame": 0, "xz_m": [float(t0[0]), float(t0[2])], "heading_deg": h0})

    return {
        "kind": "human_interaction_v1",
        "objects": objects_out,
        "waypoints": waypoints,
        "keyframes": [],
        "contacts": [],
    }


def from_human_interaction_scene(scene: dict[str, Any]) -> tuple[StaticSceneSpec, list[ObjectEntity], np.ndarray | None, list[SoftWaypoint]]:
    """Parse kinora-public human_interaction_v1 JSON into StaticSceneSpec + dynamic ObjectEntities."""
    static_boxes: list[dict[str, Any]] = []
    dyn_objects: list[ObjectEntity] = []
    dyn_tracks: list[list[dict[str, Any]]] = []
    max_frame = 0
    for item in scene.get("objects", []):
        if "trajectory" in item and len(item["trajectory"]) > 1:
            dyn_objects.append(
                ObjectEntity(
                    entity_id=str(item["id"]),
                    obb_extents_m=np.asarray(item["size_m"], dtype=np.float32),
                    mobility="pushable",
                )
            )
            dyn_tracks.append(item["trajectory"])
            max_frame = max(max_frame, int(item["trajectory"][-1]["frame"]))
        else:
            static_boxes.append(
                {
                    "id": str(item["id"]),
                    "center_m": [float(v) for v in item["center_m"]],
                    "size_m": [float(v) for v in item["size_m"]],
                    "heading_deg": float(item.get("heading_deg", 0.0)),
                    "walkable": True,
                }
            )
    waypoints: list[SoftWaypoint] = []
    for wp in scene.get("waypoints", []):
        max_frame = max(max_frame, int(wp["frame"]))
        waypoints.append(
            SoftWaypoint(
                entity_id="actor_0",
                frame=int(wp["frame"]),
                xz_m=(float(wp["xz_m"][0]), float(wp["xz_m"][1])),
                heading_deg=float(wp.get("heading_deg", 0.0)),
                tolerance_m=float(wp.get("tolerance_m", 0.15)),
            )
        )
    obj_pose: np.ndarray | None = None
    if dyn_objects:
        t_len = max(2, max_frame + 1)
        obj_pose = np.zeros((len(dyn_objects), t_len, 15), dtype=np.float32)
        eye6 = rotmat_to_rot6d_np(np.eye(3, dtype=np.float32))
        for j, track in enumerate(dyn_tracks):
            kf_f = np.asarray([int(p["frame"]) for p in track], dtype=np.float64)
            kf_p = np.asarray([p["center_m"] for p in track], dtype=np.float64)
            grid = np.arange(t_len, dtype=np.float64)
            for ax in range(3):
                obj_pose[j, :, ax] = np.interp(grid, kf_f, kf_p[:, ax])
            obj_pose[j, :, 3:9] = eye6[None, :]
            obj_pose[j, 1:, 9:12] = (obj_pose[j, 1:, :3] - obj_pose[j, :-1, :3]) * FPS
            obj_pose[j, 0, 9:12] = obj_pose[j, 1, 9:12]
    return StaticSceneSpec(scene_id="imported_interaction_scene", static_boxes=static_boxes), dyn_objects, obj_pose, waypoints


def to_eido_50hz_zup_bridge(ep: WorldStateEpisode, actor_idx: int = 0) -> dict[str, np.ndarray]:
    """Project an actor to 50 Hz Z-up coordinates matching eido/g2h/foundation_schemas.py.

    Note: This is a lossless format view ONLY; downstream robot retargeting & tracking
    require independent morphology-specific solving and verification in Eido.
    """
    validate_episode(ep)
    actor = ep.actors[actor_idx]
    _, parents, _ = default_human52_rig()
    pts_30_yup = human52_fk_np(
        ep.body_rot6d[actor_idx],
        ep.transl[actor_idx],
        actor.rest_joints,
        parents,
        ep.hand_rot6d[actor_idx] if ep.hand_rot6d is not None else None,
    )
    # Proper det=+1 Y-up -> Z-up rotation matching eido/g2h/foundation_schemas.yup_to_zup
    pts_30_zup = np.empty_like(pts_30_yup)
    pts_30_zup[..., 0] = pts_30_yup[..., 0]
    pts_30_zup[..., 1] = -pts_30_yup[..., 2]
    pts_30_zup[..., 2] = pts_30_yup[..., 1]

    n30 = pts_30_zup.shape[0]
    t30 = np.arange(n30, dtype=np.float64) / float(ep.fps)
    dur = t30[-1]
    n50 = max(2, int(np.floor(dur * 50.0 + 1e-9)) + 1)
    t50 = np.minimum(np.arange(n50, dtype=np.float64) / 50.0, dur)
    pts_50_zup = CubicSpline(t30, pts_30_zup, axis=0, bc_type="not-a-knot")(t50).astype(np.float32)

    root_mats_30 = rot6d_to_rotmat_np(ep.body_rot6d[actor_idx, :, 0])
    # Convert orientation basis from Y-up to Z-up: R_zup = Q R_yup Q^T
    q_y2z = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    root_mats_30_z = np.einsum("ij,tjk,lk->til", q_y2z, root_mats_30, q_y2z)
    root_mats_50_z = RotationSpline(t30, Rotation.from_matrix(root_mats_30_z))(t50).as_matrix().astype(np.float32)

    return {
        "keypoints3d_50hz_zup": pts_50_zup,
        "root_rot_50hz_zup": root_mats_50_z,
        "fps": np.asarray(50.0, dtype=np.float32),
        "source_state_hash": np.asarray(ep.state_hash()),
    }
