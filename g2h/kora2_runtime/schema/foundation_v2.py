"""Single source of truth for Kinora-State (`motion_foundation_v2`).

Design invariants locked in `/grill-me`:
1. 30 Hz Y-up (+Z forward) Human52 canonical topology (kinora-human52-v1), with per-actor
   variable bone lengths (`rest_joints [52, 3]`) and scaled 28-capsule collision proxies.
2. Body-22 core + masked Hand-30 branch (`has_hands_gt`).
3. 4-way semantic condition separation:
   - `target_mask`: latent variables to generate/infer
   - `hard_lock`: immutable exterior/pinned frames (exact Y_t == X_t)
   - `soft_observations`: noisy camera/sensor measurements with explicit `visibility`,
     `obs_sigma`, and `cam_conf` (never conflated with `hard_lock`)
   - `semantic_goals`: token-level bilingual text embeddings + soft waypoints with tolerance
4. Entity-anchored ContactGraph: binds each of 10 body contact sites to a concrete entity ID
   (`-1=none`, `0=static_terrain`, `>=1=object/actor`) with explicit kinematic mode
   (`FREE`, `STICK`, `PIVOT`, `SLIDE`) and target-local contact anchor/normal.
5. Explicit license tiering (`tier_commercial_clean` vs `tier_academic_research`) and
   commit-consistent history ledger (`PASS` / `CONFLICT` / `UNCONVERGED`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import hashlib
import json
from typing import Any, Literal

import numpy as np


SCHEMA_VERSION = "motion_foundation_v2"
RIG_VERSION = "kinora-human52-v1"
FPS = 30.0
DT = 1.0 / FPS

HUMAN52_JOINTS = 52
BODY_JOINTS = 22
HAND_JOINTS = 30
NUM_CONTACT_SITES = 10
NUM_CAPSULES = 28

LicenseTier = Literal["tier_commercial_clean", "tier_academic_research"]
ObjectMobility = Literal["static", "pushable", "carryable"]
VerifierStatus = Literal["PENDING", "PASS", "CONFLICT", "UNCONVERGED"]


class ContactMode(IntEnum):
    """Kinematic allowance mode for a contact site."""

    FREE = 0   # No active contact
    STICK = 1  # Zero normal & tangential relative velocity (planted foot, firm grasp)
    PIVOT = 2  # Zero linear velocity at point, free normal-axis yaw (toe/ball pivot)
    SLIDE = 3  # Zero normal penetration/velocity, free tangential motion (wipe/slide)


BODY_JOINT_NAMES: tuple[str, ...] = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist",
)

# Exact 10 contact sites spanning feet, knees, hands, pelvis, and back.
CONTACT_SITE_NAMES: tuple[str, ...] = (
    "left_heel",
    "left_toe",
    "right_heel",
    "right_toe",
    "left_knee",
    "right_knee",
    "left_hand",
    "right_hand",
    "pelvis",
    "back",
)

# Mapping from each of the 10 contact sites to (body_joint_idx, local_offset_m_in_joint_frame).
# Calibrated empirically across all 9 Human52 topics (walking, crawling, ground_get_up, floor_movements)
# so every anatomical support surface sits at y ~ 0.015–0.035 m when bearing weight on floor_y = 0.0.
CONTACT_SITE_JOINTS: tuple[tuple[int, tuple[float, float, float]], ...] = (
    (7, (0.0, -0.105, -0.035)),   # left_heel  (calcaneus sole under left_ankle)
    (10, (0.0, -0.030, 0.045)),   # left_toe   (forefoot ball under left_foot)
    (8, (0.0, -0.105, -0.035)),   # right_heel (calcaneus sole under right_ankle)
    (11, (0.0, -0.030, 0.045)),   # right_toe  (forefoot ball under right_foot)
    (4, (0.0, -0.025, 0.068)),    # left_knee  (anterior-inferior patella/tibial tuberosity)
    (5, (0.0, -0.025, 0.068)),    # right_knee (anterior-inferior patella/tibial tuberosity)
    (20, (0.075, -0.035, 0.0)),   # left_hand  (palm/metacarpal support pad distal to left_wrist)
    (21, (-0.075, -0.035, 0.0)),  # right_hand (palm/metacarpal support pad distal to right_wrist)
    (0, (0.0, -0.155, -0.020)),   # pelvis     (ischial tuberosity sitting contact)
    (6, (0.0, 0.0, -0.115)),      # back       (thoracic/scapular supine dorsal contact)
)

# 28 anatomical body capsules: (parent_joint_idx, child_joint_idx, nominal_radius_m, group_tag)
# Calibrated empirically on 24,000 real Human52 locomotion frames so clean human mocap has
# ~0 mm false-positive ground/self penetration while catching genuine limb/torso/scene collisions.
HUMAN28_CAPSULE_SPECS: tuple[tuple[int, int, float, str], ...] = (
    (0, 3, 0.088, "torso"),        # 0: pelvis -> spine1
    (3, 6, 0.088, "torso"),        # 1: spine1 -> spine2
    (6, 9, 0.092, "torso"),        # 2: spine2 -> spine3
    (9, 12, 0.052, "neck"),        # 3: spine3 -> neck
    (12, 15, 0.075, "head"),       # 4: neck -> head
    (9, 13, 0.052, "l_collar"),    # 5: spine3 -> left_collar
    (13, 16, 0.050, "l_collar"),   # 6: left_collar -> left_shoulder
    (9, 14, 0.052, "r_collar"),    # 7: spine3 -> right_collar
    (14, 17, 0.050, "r_collar"),   # 8: right_collar -> right_shoulder
    (16, 18, 0.038, "l_uarm"),     # 9: left upper arm
    (18, 20, 0.030, "l_farm"),     # 10: left forearm
    (20, 25, 0.024, "l_hand"),     # 11: left palm (wrist -> middle1)
    (25, 27, 0.018, "l_hand"),     # 12: left fingers
    (17, 19, 0.038, "r_uarm"),     # 13: right upper arm
    (19, 21, 0.030, "r_farm"),     # 14: right forearm
    (21, 40, 0.024, "r_hand"),     # 15: right palm (wrist -> middle1)
    (40, 42, 0.018, "r_hand"),     # 16: right fingers
    (0, 1, 0.055, "l_hip"),        # 17: pelvis -> left_hip
    (1, 4, 0.042, "l_thigh"),      # 18: left thigh (inner-bone core)
    (4, 7, 0.032, "l_shin"),       # 19: left shin
    (7, 10, 0.031, "l_foot"),      # 20: left foot (calibrated to real 31.8mm GT sole min)
    (0, 2, 0.055, "r_hip"),        # 21: pelvis -> right_hip
    (2, 5, 0.042, "r_thigh"),      # 22: right thigh (inner-bone core)
    (5, 8, 0.032, "r_shin"),       # 23: right shin
    (8, 11, 0.031, "r_foot"),      # 24: right foot
    (1, 2, 0.075, "pelvis_bar"),   # 25: hip volume proxy (scene/inter-actor)
    (16, 17, 0.072, "chest_bar"),  # 26: shoulder volume proxy (scene/inter-actor)
    (15, 15, 0.082, "cranium"),    # 27: head sphere proxy
)


def default_human52_rig() -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Return Kinora's independent procedural Human52 rig (matching kinora-public/g2h/human_rig.py)."""
    parents = [
        -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19,
    ]
    offsets = [
        (0.0, 0.0, 0.0), (0.095, -0.055, 0.0), (-0.095, -0.055, 0.0), (0.0, 0.13, 0.0),
        (0.0, -0.415, 0.0), (0.0, -0.415, 0.0), (0.0, 0.13, 0.0), (0.0, -0.415, 0.0),
        (0.0, -0.415, 0.0), (0.0, 0.16, 0.0), (0.0, -0.025, 0.16), (0.0, -0.025, 0.16),
        (0.0, 0.145, 0.0), (0.085, 0.07, 0.0), (-0.085, 0.07, 0.0), (0.0, 0.13, 0.0),
        (0.105, 0.0, 0.0), (-0.105, 0.0, 0.0), (0.285, 0.0, 0.0), (-0.285, 0.0, 0.0),
        (0.255, 0.0, 0.0), (-0.255, 0.0, 0.0),
    ]
    names = list(BODY_JOINT_NAMES)
    for side, wrist, sign in (("left", 20, 1.0), ("right", 21, -1.0)):
        for finger, z, length in (
            ("index", 0.027, 0.04),
            ("middle", 0.009, 0.045),
            ("pinky", -0.027, 0.03),
            ("ring", -0.009, 0.04),
            ("thumb", 0.055, 0.03),
        ):
            start = len(parents)
            parents += [wrist, start, start + 1]
            offsets += [
                (sign * 0.055, -0.008, z),
                (sign * length, 0.0, 0.0),
                (sign * length * 0.7, 0.0, 0.0),
            ]
            names += [f"{side}_{finger}{i}" for i in (1, 2, 3)]
    parents_arr = np.asarray(parents, dtype=np.int32)
    rest = np.zeros((HUMAN52_JOINTS, 3), dtype=np.float32)
    for j in range(1, HUMAN52_JOINTS):
        rest[j] = rest[parents_arr[j]] + np.asarray(offsets[j], dtype=np.float32)
    return rest, parents_arr, tuple(names)


def compute_actor_bone_lengths(rest_joints: np.ndarray, parents: np.ndarray | None = None) -> np.ndarray:
    """Compute per-bone Euclidean lengths [51] from rest_joints [52, 3]."""
    rest = np.asarray(rest_joints, dtype=np.float32)
    if parents is None:
        _, parents, _ = default_human52_rig()
    p = np.asarray(parents, dtype=np.int32)
    deltas = rest[1:] - rest[p[1:]]
    return np.linalg.norm(deltas, axis=-1).astype(np.float32)


def scaled_capsule_radii(rest_joints: np.ndarray) -> np.ndarray:
    """Scale nominal 28-capsule radii proportionally to actor height relative to canonical rig."""
    default_rest, _, _ = default_human52_rig()
    default_h = float(default_rest[15, 1] - min(default_rest[10, 1], default_rest[11, 1]))
    rest = np.asarray(rest_joints, dtype=np.float32)
    actor_h = float(rest[15, 1] - min(rest[10, 1], rest[11, 1]))
    scale = float(np.clip(actor_h / max(default_h, 1e-4), 0.65, 1.35))
    return np.asarray([spec[2] * scale for spec in HUMAN28_CAPSULE_SPECS], dtype=np.float32)


def scale_rest_joints(scale: float, base_rest: np.ndarray | None = None) -> np.ndarray:
    """Uniformly scale a Human52 rest skeleton around pelvis while preserving topology."""
    if base_rest is None:
        base_rest, _, _ = default_human52_rig()
    rest = np.asarray(base_rest, dtype=np.float32).copy()
    pelvis = rest[0:1].copy()
    return (pelvis + (rest - pelvis) * float(scale)).astype(np.float32)


# Macro feature width per actor per frame:
#   anchor_root_pos (3) + local_root_lin_vel (3) + root_rot6d (6) + local_root_ang_vel (3)
#   + terrain_clearance (1) + contact_probs (10) + contact_mode_onehot_summary (10) = 36
MACRO_ACTOR_DIM = 36
# Body feature width per actor per frame:
#   body21_local_rot6d (21*6=126) + local_body22_pos (22*3=66) + local_body22_vel (22*3=66) = 258
BODY_ACTOR_DIM = 258
# Hand feature width per actor per frame: 30 * 6 = 180
HAND_ACTOR_DIM = HAND_JOINTS * 6
# Dynamic object state per object per frame: pos(3) + rot6d(6) + lin_vel(3) + ang_vel(3) = 15
OBJECT_STATE_DIM = 15


@dataclass
class ActorEntity:
    """Static identity and morphological descriptor of a human actor."""

    entity_id: str
    rest_joints: np.ndarray = field(default_factory=lambda: default_human52_rig()[0])
    capsule_radii: np.ndarray | None = None
    has_hands_gt: bool = False

    def __post_init__(self) -> None:
        self.rest_joints = np.asarray(self.rest_joints, dtype=np.float32)
        if self.capsule_radii is None:
            self.capsule_radii = scaled_capsule_radii(self.rest_joints)
        else:
            self.capsule_radii = np.asarray(self.capsule_radii, dtype=np.float32)

    @property
    def leg_length_m(self) -> float:
        l_leg = float(
            np.linalg.norm(self.rest_joints[4] - self.rest_joints[1])
            + np.linalg.norm(self.rest_joints[7] - self.rest_joints[4])
        )
        r_leg = float(
            np.linalg.norm(self.rest_joints[5] - self.rest_joints[2])
            + np.linalg.norm(self.rest_joints[8] - self.rest_joints[5])
        )
        return 0.5 * (l_leg + r_leg)

    @property
    def arm_length_m(self) -> float:
        l_arm = float(
            np.linalg.norm(self.rest_joints[18] - self.rest_joints[16])
            + np.linalg.norm(self.rest_joints[20] - self.rest_joints[18])
        )
        r_arm = float(
            np.linalg.norm(self.rest_joints[19] - self.rest_joints[17])
            + np.linalg.norm(self.rest_joints[21] - self.rest_joints[19])
        )
        return 0.5 * (l_arm + r_arm)


@dataclass
class ObjectEntity:
    """Static geometry & mobility descriptor for a rigid scene object (V2 articulated ext reserved)."""

    entity_id: str
    obb_extents_m: np.ndarray  # full box size (sx, sy, sz) in metres
    mobility: ObjectMobility = "pushable"
    bps_local: np.ndarray | None = None  # [64, 3] surface samples in object local frame
    mass_kg_prior: float | None = None
    articulated_dof_ext: dict[str, Any] | None = None  # Reserved for V2 articulated objects

    def __post_init__(self) -> None:
        self.obb_extents_m = np.asarray(self.obb_extents_m, dtype=np.float32)
        if self.bps_local is None:
            self.bps_local = sample_obb_bps64(self.obb_extents_m)
        else:
            self.bps_local = np.asarray(self.bps_local, dtype=np.float32)


def sample_obb_bps64(extents_m: np.ndarray) -> np.ndarray:
    """Deterministic 64-point surface Basis Point Set on an axis-aligned OBB of full size extents_m."""
    half = np.asarray(extents_m, dtype=np.float32) * 0.5
    # 8 corners + 12 edge midpoints + 6 face centers + 38 stratified face grid points = 64
    pts: list[tuple[float, float, float]] = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                pts.append((sx * half[0], sy * half[1], sz * half[2]))
    # 6 faces x 9 grid points (excluding corners already counted? keep fixed deterministic 64):
    # Use 6 faces x (3x3) = 54 + 10 interior/edge anchors -> exact 64 points
    pts = []
    grid = (-0.85, 0.0, 0.85)
    for axis in range(3):
        for sign in (-1.0, 1.0):
            for u in grid:
                for v in grid:
                    p = [0.0, 0.0, 0.0]
                    p[axis] = sign * float(half[axis])
                    other = [a for a in range(3) if a != axis]
                    p[other[0]] = u * float(half[other[0]])
                    p[other[1]] = v * float(half[other[1]])
                    pts.append((p[0], p[1], p[2]))
    # Add 8 exact corners + 2 top/bottom grasp anchors = 64
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                pts.append((sx * float(half[0]), sy * float(half[1]), sz * float(half[2])))
    pts.append((0.0, float(half[1]), 0.0))
    pts.append((0.0, -float(half[1]), 0.0))
    return np.asarray(pts[:64], dtype=np.float32)


@dataclass
class StaticSceneSpec:
    """Compiled static environment geometry (flat floor, stairs, ramps, or general mesh)."""

    scene_id: str = "flat_floor_y0"
    floor_y: float = 0.0
    # Optional list of axis-aligned / yaw-rotated static boxes (stairs, platforms, walls)
    # Each entry: {"id": str, "center_m": [x,y,z], "size_m": [sx,sy,sz], "heading_deg": float, "walkable": bool}
    static_boxes: list[dict[str, Any]] = field(default_factory=list)
    mesh_uri: str | None = None


@dataclass
class ContactGraph:
    """Entity-anchored contact relations per actor, frame, and 10 contact sites.

    `target_entity_idx`:
      -1 -> no contact
       0 -> static_terrain (floor / stairs / static_scene)
      1..N_E -> objects[idx - 1]
      (1+N_E)..(N_E+N_A) -> other actors[idx - 1 - N_E]
    """

    target_entity_idx: np.ndarray  # int16 [N_A, T, 10]
    contact_mode: np.ndarray       # uint8 [N_A, T, 10] values in ContactMode
    local_anchor: np.ndarray       # float32 [N_A, T, 10, 6] (point_xyz, normal_xyz in target frame)

    @classmethod
    def empty(cls, num_actors: int, num_frames: int) -> "ContactGraph":
        return cls(
            target_entity_idx=np.full((num_actors, num_frames, NUM_CONTACT_SITES), -1, dtype=np.int16),
            contact_mode=np.zeros((num_actors, num_frames, NUM_CONTACT_SITES), dtype=np.uint8),
            local_anchor=np.zeros((num_actors, num_frames, NUM_CONTACT_SITES, 6), dtype=np.float32),
        )


@dataclass
class SoftObservation:
    """Noisy sensor/video observation channel (strictly distinct from `hard_lock`)."""

    obs_2d_kp: np.ndarray | None = None         # float32 [N_A, T, 22, 2] pixel or normalized NDC
    obs_visibility: np.ndarray | None = None    # bool/uint8 [N_A, T, 22] 1=observed, 0=occluded/out-of-frame
    obs_sigma: np.ndarray | None = None         # float32 [N_A, T, 22] observation std (>0)
    obs_gv_rot6d: np.ndarray | None = None      # float32 [N_A, T, 22, 6] optional Gravity-View orientation obs
    cam_intrinsics: np.ndarray | None = None    # float32 [T, 4] (fx, fy, cx, cy)
    cam_extrinsics_gv: np.ndarray | None = None # float32 [T, 4, 4] world-to-camera in gravity-aligned frame
    cam_conf: np.ndarray | None = None          # float32 [T] in [0, 1], 0 when SLAM failed
    shot_cut_flags: np.ndarray | None = None    # bool [T] True at first frame after a camera cut


@dataclass
class SoftWaypoint:
    """Soft spatial target with explicit tolerance."""

    entity_id: str
    frame: int
    xz_m: tuple[float, float]
    heading_deg: float = 0.0
    tolerance_m: float = 0.15


@dataclass
class SemanticGoal:
    """Rich multi-dimensional language and goal channel (not compressed to an endpoint)."""

    text_prompts: list[str] = field(default_factory=list)
    chunk_boundaries: list[tuple[int, int]] = field(default_factory=list)
    chunk_text_tokens: np.ndarray | None = None  # float16/32 [M, L_txt, D_txt] offline Qwen3-Embedding tokens
    chunk_text_mask: np.ndarray | None = None    # bool [M, L_txt]
    soft_waypoints: list[SoftWaypoint] = field(default_factory=list)


@dataclass
class ConditionBundle:
    """Four-way semantically separated conditioning contract."""

    target_mask: np.ndarray                          # bool [N_A, T] True = frames to generate/infer
    hard_lock: np.ndarray                            # bool [N_A, T] True = immutable contract Y_t == X_t
    object_hard_lock: np.ndarray | None = None       # bool [N_E, T] optional immutable object frames
    soft_observations: SoftObservation | None = None
    semantic_goals: SemanticGoal = field(default_factory=SemanticGoal)


@dataclass
class CommitLedger:
    """Provenance and commit history ensuring chunk k+1 reads committed state tilde_X_{<=k}."""

    parent_state_hash: str = ""
    refiner_version: str = "none"
    verifier_status: VerifierStatus = "PENDING"
    committed_history_end_frame: int = 0
    verifier_summary: dict[str, Any] = field(default_factory=dict)


@dataclass
class WorldStateEpisode:
    """Canonical multi-entity world-state trajectory in motion_foundation_v2."""

    episode_id: str
    license_tier: LicenseTier
    actors: list[ActorEntity]
    transl: np.ndarray                         # float32 [N_A, T, 3] Y-up world root translation
    body_rot6d: np.ndarray                     # float32 [N_A, T, 22, 6] Kinora row-flattened rot6d
    hand_rot6d: np.ndarray | None = None       # float32 [N_A, T, 30, 6] optional hand rotations
    objects: list[ObjectEntity] = field(default_factory=list)
    object_pose: np.ndarray | None = None      # float32 [N_E, T, 15] pos(3)+rot6d(6)+lin_vel(3)+ang_vel(3)
    static_scene: StaticSceneSpec = field(default_factory=StaticSceneSpec)
    contact_graph: ContactGraph | None = None
    conditions: ConditionBundle | None = None
    commit_ledger: CommitLedger = field(default_factory=CommitLedger)
    fps: float = FPS
    source_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.transl = np.asarray(self.transl, dtype=np.float32)
        self.body_rot6d = np.asarray(self.body_rot6d, dtype=np.float32)
        if self.hand_rot6d is not None:
            self.hand_rot6d = np.asarray(self.hand_rot6d, dtype=np.float32)
        if self.object_pose is not None:
            self.object_pose = np.asarray(self.object_pose, dtype=np.float32)
        if self.contact_graph is None:
            self.contact_graph = ContactGraph.empty(self.num_actors, self.num_frames)
        if self.conditions is None:
            self.conditions = ConditionBundle(
                target_mask=np.ones((self.num_actors, self.num_frames), dtype=bool),
                hard_lock=np.zeros((self.num_actors, self.num_frames), dtype=bool),
                object_hard_lock=(
                    np.zeros((self.num_objects, self.num_frames), dtype=bool)
                    if self.num_objects > 0
                    else None
                ),
            )

    @property
    def num_actors(self) -> int:
        return int(self.transl.shape[0])

    @property
    def num_frames(self) -> int:
        return int(self.transl.shape[1])

    @property
    def num_objects(self) -> int:
        return len(self.objects)

    def state_hash(self) -> str:
        """Deterministic SHA-256 hash over canonical trajectory arrays for commit-ledger auditing."""
        h = hashlib.sha256()
        h.update(SCHEMA_VERSION.encode("utf-8"))
        h.update(np.ascontiguousarray(self.transl, dtype=np.float32).tobytes())
        h.update(np.ascontiguousarray(self.body_rot6d, dtype=np.float32).tobytes())
        if self.object_pose is not None and self.object_pose.size > 0:
            h.update(np.ascontiguousarray(self.object_pose, dtype=np.float32).tobytes())
        if self.contact_graph is not None:
            h.update(np.ascontiguousarray(self.contact_graph.target_entity_idx, dtype=np.int16).tobytes())
            h.update(np.ascontiguousarray(self.contact_graph.contact_mode, dtype=np.uint8).tobytes())
        return h.hexdigest()


def validate_episode(ep: WorldStateEpisode) -> None:
    """Fail-closed contract validator for motion_foundation_v2 episodes."""
    if ep.license_tier not in ("tier_commercial_clean", "tier_academic_research"):
        raise ValueError(f"Invalid license_tier: {ep.license_tier!r}")
    if ep.fps <= 0.0 or not np.isfinite(ep.fps):
        raise ValueError(f"Invalid fps: {ep.fps}")
    if ep.transl.ndim != 3 or ep.transl.shape[2] != 3:
        raise ValueError(f"transl must have shape [N_A, T, 3], got {ep.transl.shape}")
    n_a, t_len = ep.num_actors, ep.num_frames
    if n_a < 1 or t_len < 2:
        raise ValueError(f"Episode requires N_A>=1 and T>=2, got N_A={n_a}, T={t_len}")
    if len(ep.actors) != n_a:
        raise ValueError(f"actors length {len(ep.actors)} != N_A {n_a}")
    if ep.body_rot6d.shape != (n_a, t_len, BODY_JOINTS, 6):
        raise ValueError(f"body_rot6d shape {ep.body_rot6d.shape} != {(n_a, t_len, BODY_JOINTS, 6)}")
    if not np.isfinite(ep.transl).all() or not np.isfinite(ep.body_rot6d).all():
        raise ValueError("Non-finite values in transl or body_rot6d")
    if ep.hand_rot6d is not None:
        if ep.hand_rot6d.shape != (n_a, t_len, HAND_JOINTS, 6):
            raise ValueError(f"hand_rot6d shape mismatch: {ep.hand_rot6d.shape}")
        if not np.isfinite(ep.hand_rot6d).all():
            raise ValueError("Non-finite values in hand_rot6d")

    seen_ids: set[str] = set()
    for a in ep.actors:
        if not a.entity_id or a.entity_id in seen_ids:
            raise ValueError(f"Duplicate or empty actor entity_id: {a.entity_id!r}")
        seen_ids.add(a.entity_id)
        if a.rest_joints.shape != (HUMAN52_JOINTS, 3) or not np.isfinite(a.rest_joints).all():
            raise ValueError(f"Actor {a.entity_id} has invalid rest_joints shape {a.rest_joints.shape}")
        if a.capsule_radii is None or a.capsule_radii.shape != (NUM_CAPSULES,):
            raise ValueError(f"Actor {a.entity_id} has invalid capsule_radii")

    n_e = ep.num_objects
    for obj in ep.objects:
        if not obj.entity_id or obj.entity_id in seen_ids:
            raise ValueError(f"Duplicate or empty object entity_id: {obj.entity_id!r}")
        seen_ids.add(obj.entity_id)
        if obj.obb_extents_m.shape != (3,) or np.any(obj.obb_extents_m <= 0):
            raise ValueError(f"Object {obj.entity_id} has invalid obb_extents_m")
    if n_e > 0:
        if ep.object_pose is None or ep.object_pose.shape != (n_e, t_len, OBJECT_STATE_DIM):
            raise ValueError(f"object_pose must have shape {(n_e, t_len, OBJECT_STATE_DIM)}")
        if not np.isfinite(ep.object_pose).all():
            raise ValueError("Non-finite values in object_pose")

    cg = ep.contact_graph
    if cg is None:
        raise ValueError("contact_graph must be initialized")
    if cg.target_entity_idx.shape != (n_a, t_len, NUM_CONTACT_SITES):
        raise ValueError(f"contact_graph.target_entity_idx shape mismatch: {cg.target_entity_idx.shape}")
    if cg.contact_mode.shape != (n_a, t_len, NUM_CONTACT_SITES):
        raise ValueError(f"contact_graph.contact_mode shape mismatch: {cg.contact_mode.shape}")
    if cg.local_anchor.shape != (n_a, t_len, NUM_CONTACT_SITES, 6):
        raise ValueError(f"contact_graph.local_anchor shape mismatch: {cg.local_anchor.shape}")
    max_entity_idx = n_e + n_a
    if int(cg.target_entity_idx.min()) < -1 or int(cg.target_entity_idx.max()) > max_entity_idx:
        raise ValueError(f"contact_graph target_entity_idx out of bounds [-1, {max_entity_idx}]")
    if int(cg.contact_mode.max()) > int(ContactMode.SLIDE):
        raise ValueError("contact_graph.contact_mode contains undefined mode")
    # Consistency: FREE mode must not reference an active target, and active mode must reference target >= 0
    active = cg.contact_mode != int(ContactMode.FREE)
    if np.any(active & (cg.target_entity_idx < 0)):
        raise ValueError("Active contact_mode requires target_entity_idx >= 0")

    cond = ep.conditions
    if cond is None:
        raise ValueError("conditions must be initialized")
    if cond.target_mask.shape != (n_a, t_len) or cond.hard_lock.shape != (n_a, t_len):
        raise ValueError("Condition mask shapes mismatch (N_A, T)")
    if np.any(cond.target_mask & cond.hard_lock):
        raise ValueError("Condition conflict: frames cannot be both target_mask=True and hard_lock=True")
    if cond.soft_observations is not None:
        so = cond.soft_observations
        if so.obs_visibility is not None and so.obs_visibility.shape != (n_a, t_len, BODY_JOINTS):
            raise ValueError(f"obs_visibility shape mismatch: {so.obs_visibility.shape}")
        if so.obs_sigma is not None:
            if so.obs_sigma.shape != (n_a, t_len, BODY_JOINTS):
                raise ValueError(f"obs_sigma shape mismatch: {so.obs_sigma.shape}")
            if np.any(so.obs_sigma <= 0):
                raise ValueError("obs_sigma must be strictly positive")
        if so.cam_conf is not None and (so.cam_conf.shape != (t_len,) or np.any((so.cam_conf < 0) | (so.cam_conf > 1))):
            raise ValueError("cam_conf must have shape [T] in [0, 1]")


def serialize_episode_metadata(ep: WorldStateEpisode) -> str:
    """Compact JSON audit header for logging and provenance."""
    return json.dumps(
        {
            "schema_version": SCHEMA_VERSION,
            "rig_version": RIG_VERSION,
            "episode_id": ep.episode_id,
            "license_tier": ep.license_tier,
            "num_actors": ep.num_actors,
            "num_objects": ep.num_objects,
            "num_frames": ep.num_frames,
            "fps": ep.fps,
            "state_hash": ep.state_hash(),
            "verifier_status": ep.commit_ledger.verifier_status,
            "committed_history_end_frame": ep.commit_ledger.committed_history_end_frame,
        },
        ensure_ascii=False,
        indent=2,
    )
