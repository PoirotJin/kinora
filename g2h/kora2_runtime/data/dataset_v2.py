"""Unified StateSequence v2 PyTorch Dataset & feature extraction for Milestone 0/1 training.

Handles:
1. Anchor-SE(2) window canonicalization (horizontal XY=0, yaw=0, gravity-aligned +Y preserved).
2. Exact extraction of Macro (25D), Body (192D), Morphology (153D), Ego-Env (272D), and
   Soft Video Observation (67D) tensors.
3. Mixed training regime sampling:
   - streaming_causal (prefix locked with optional noise-augmented history)
   - bidirectional_evidence (two-sided prefix + suffix hard_lock for editing/splicing)
   - video_partial_obs (online synthetic orbiting/close-up/shot-cut observations)
4. License-tier and benchmark zero-leakage enforcement on load.
"""

from __future__ import annotations

from copy import deepcopy
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from g2h.kora2_runtime.data.text_cache import DiskTextBank, encode_texts_deterministic_tokens
from g2h.kora2_runtime.geometry.human_kinematics import (
    _DEFAULT_PARENTS_NP,
    canonicalize_se2_window_torch,
    compute_contact_sites_torch,
    human52_fk_torch,
    rot6d_to_matrix_fp32,
)
from g2h.kora2_runtime.geometry.scene_compiler import CompiledScene
from g2h.kora2_runtime.models.camera_aug import synthesize_partial_video_observations
from g2h.kora2_runtime.models.macro_flow import MACRO_STATE_DIM, MORPH_DIM
from g2h.kora2_runtime.schema.benchmark_guard import assert_license_tier_allowed, assert_no_benchmark_leakage
from g2h.kora2_runtime.schema.foundation_v2 import (
    BODY_JOINTS,
    FPS,
    ContactGraph,
    ContactMode,
    LicenseTier,
    SoftObservation,
    WorldStateEpisode,
)


def extract_morph_feature(rest_joints: np.ndarray) -> np.ndarray:
    """Relative parent-child rest offsets [51, 3] flattened to 153D morphology descriptor."""
    rest = np.asarray(rest_joints, dtype=np.float32)
    rel = rest[1:] - rest[_DEFAULT_PARENTS_NP[1:]]
    return rel.reshape(MORPH_DIM).astype(np.float32)


def pack_soft_obs_feature(
    soft_obs: SoftObservation | None,
    n_a: int,
    t_len: int,
    img_w: float = 1280.0,
    img_h: float = 720.0,
) -> np.ndarray:
    """Encode SoftObservation into [N_A, T, 67] = 22*(u_norm, v_norm, precision_vis) + cam_conf."""
    out = np.zeros((n_a, t_len, BODY_JOINTS * 3 + 1), dtype=np.float32)
    if soft_obs is None or soft_obs.obs_2d_kp is None:
        return out
    vis = (
        soft_obs.obs_visibility.astype(np.float32)
        if soft_obs.obs_visibility is not None
        else np.ones((n_a, t_len, BODY_JOINTS), dtype=np.float32)
    )
    sigma = (
        np.maximum(soft_obs.obs_sigma.astype(np.float32), 1.0)
        if soft_obs.obs_sigma is not None
        else np.full((n_a, t_len, BODY_JOINTS), 5.0, dtype=np.float32)
    )
    # Normalize 2D pixels to [-1, 1], zeroed when invisible
    u = ((soft_obs.obs_2d_kp[..., 0] / img_w) * 2.0 - 1.0) * vis
    v = ((soft_obs.obs_2d_kp[..., 1] / img_h) * 2.0 - 1.0) * vis
    prec = np.clip((5.0 / sigma) * vis, 0.0, 2.0)
    per_j = np.stack((u, v, prec), axis=-1).reshape(n_a, t_len, BODY_JOINTS * 3)
    out[..., : BODY_JOINTS * 3] = per_j
    if soft_obs.cam_conf is not None:
        out[..., -1] = soft_obs.cam_conf[None, :]
    else:
        out[..., -1] = 1.0
    return out


def extract_macro_and_body_targets(
    transl: Tensor,
    body_rot6d: Tensor,
    rest_joints: Tensor,
    contact_mode: Tensor | None = None,
    fps: float = FPS,
) -> tuple[Tensor, Tensor]:
    """Build exact canonical Macro [B, N_A, T, 25] and Body [B, N_A, T, 192] tensors from transl & body_rot6d."""
    b, n_a, t_len, _ = transl.shape
    tr = transl.float()
    r6 = body_rot6d.float()
    root_r6 = r6[..., 0, :]  # [B, N_A, T, 6]
    root_mats = rot6d_to_matrix_fp32(root_r6)  # [B, N_A, T, 3, 3]

    # World linear velocity transformed into pelvis frame
    lin_vel_w = torch.zeros_like(tr)
    lin_vel_w[:, :, 1:] = (tr[:, :, 1:] - tr[:, :, :-1]) * fps
    lin_vel_w[:, :, 0] = lin_vel_w[:, :, 1]
    lin_vel_local = torch.einsum("bntji,bntj->bnti", root_mats, lin_vel_w)

    # Approximate root angular velocity via skew part of R_{t-1}^T R_t
    ang_vel = torch.zeros_like(tr)
    if t_len >= 2:
        d_r = torch.matmul(root_mats[:, :, :-1].transpose(-1, -2), root_mats[:, :, 1:])
        wx = 0.5 * (d_r[..., 2, 1] - d_r[..., 1, 2]) * fps
        wy = 0.5 * (d_r[..., 0, 2] - d_r[..., 2, 0]) * fps
        wz = 0.5 * (d_r[..., 1, 0] - d_r[..., 0, 1]) * fps
        ang_vel[:, :, 1:] = torch.stack((wx, wy, wz), dim=-1)
        ang_vel[:, :, 0] = ang_vel[:, :, 1]

    world_pos_all, global_rots_all = human52_fk_torch(r6, tr, rest_joints, return_global_rots=True)

    if contact_mode is not None:
        c_probs = (contact_mode != int(ContactMode.FREE)).float()
    else:
        # Infer physical 10-site contact states directly from kinematics when contact_mode is omitted
        sites = compute_contact_sites_torch(world_pos_all, global_rots_all, rest_joints)  # [B, N_A, T, 10, 3]
        s_vel = torch.zeros_like(sites)
        if t_len >= 2:
            s_vel[:, :, 1:] = (sites[:, :, 1:] - sites[:, :, :-1]) * float(fps)
            s_vel[:, :, 0] = s_vel[:, :, 1]
        s_spd = torch.linalg.norm(s_vel, dim=-1)
        c_probs = ((sites[..., 1] <= 0.088) & (s_spd <= 0.085)).float()

    macro = torch.cat((tr, lin_vel_local, root_r6, ang_vel, c_probs), dim=-1)  # [B, N_A, T, 25]

    # Body-21 local rot6d (126) + pelvis-local 22-joint 3D positions (66) = 192
    # Note: local_pos[..., 0, :] (channels 126:129) is identically 0.0 for ground-truth pose extraction,
    # and serves in Stage-2 BodyFlowDiT as a bounded co-articulated pelvis micro-residual (+/-12 cm).
    world_pos = world_pos_all[..., :BODY_JOINTS, :]  # [B, N_A, T, 22, 3]
    pelvis = world_pos[..., 0:1, :]
    local_pos = torch.einsum("bntji,bntkj->bntki", root_mats, world_pos - pelvis)
    body_r6_flat = r6[..., 1:BODY_JOINTS, :].reshape(b, n_a, t_len, (BODY_JOINTS - 1) * 6)
    body = torch.cat((body_r6_flat, local_pos.reshape(b, n_a, t_len, BODY_JOINTS * 3)), dim=-1)
    return macro, body


ROOT_DELTA_MAX_M = 0.12
ROOT_DELTA_LATENT_DIV = 1.2


def decode_body_root_delta(body: Tensor) -> Tensor:
    """Decode bounded co-articulated pelvis micro-residual [..., T, 3] (meters) from body[..., 126:129]."""
    c0 = (BODY_JOINTS - 1) * 6
    raw = body[..., c0 : c0 + 3].float()
    return ROOT_DELTA_MAX_M * torch.tanh(raw / ROOT_DELTA_LATENT_DIV)


def encode_body_root_delta(delta_transl_m: Tensor) -> Tensor:
    """Invert `decode_body_root_delta` for target pelvis adjustments within +/-10.8 cm."""
    lim = ROOT_DELTA_MAX_M * 0.90
    clamped = torch.clamp(delta_transl_m.float(), -lim, lim)
    return ROOT_DELTA_LATENT_DIV * torch.atanh(clamped / ROOT_DELTA_MAX_M)


def decode_macro_and_body_to_pose(macro: Tensor, body: Tensor) -> tuple[Tensor, Tensor]:
    """Decode Macro [..., T, 25] + Body [..., T, 192] back to (transl [..., T, 3], body_rot6d [..., T, 22, 6])."""
    delta_tr = decode_body_root_delta(body).to(macro.dtype)
    transl = macro[..., :3] + delta_tr
    root_r6 = macro[..., 6:12].unsqueeze(-2)  # [..., T, 1, 6]
    body21_r6 = body[..., : (BODY_JOINTS - 1) * 6].reshape(*body.shape[:-1], BODY_JOINTS - 1, 6)
    body_rot6d = torch.cat((root_r6, body21_r6), dim=-2)
    return transl, body_rot6d


def decode_macro_contact_graph(
    macro: Tensor,
    *,
    base_contact_graph: ContactGraph | None = None,
    hard_lock: Tensor | np.ndarray | None = None,
    prob_thresh: float = 0.5,
    debounce: bool = True,
) -> ContactGraph:
    """Decode Stage-1 Macro contact channels [..., 15:25] into an entity-anchored ContactGraph.

    - Byte-exact preservation of `base_contact_graph` on all `hard_lock` frames.
    - On unlocked (`~hard_lock`) frames, thresholds `macro[..., 15:25]` (trained purely by
      Stage-1 MacroFlowDiT before Stage-2 BodyFlowDiT runs) into static-terrain `STICK` vs `FREE`,
      with optional 1-frame gap/spike debounce to prevent isolated single-frame contact flicker.
    """
    m_np = macro.detach().cpu().float().numpy()
    if m_np.ndim == 4:
        m_np = m_np[0]  # [N_A, T, 25]
    n_a, t_len, _ = m_np.shape
    c_probs = m_np[..., 15:25]  # [N_A, T, 10]

    if base_contact_graph is not None:
        cg = deepcopy(base_contact_graph)
    else:
        cg = ContactGraph.empty(n_a, t_len)

    if hard_lock is None:
        lock_np = np.zeros((n_a, t_len), dtype=bool)
    elif isinstance(hard_lock, Tensor):
        lk = hard_lock.detach().cpu().bool().numpy()
        lock_np = lk[0] if lk.ndim == 3 else lk
    else:
        lk = np.asarray(hard_lock, dtype=bool)
        lock_np = lk[0] if lk.ndim == 3 else lk

    active = c_probs >= float(prob_thresh)  # [N_A, T, 10]
    # Keep locked frames anchored to base_contact_graph active state so seam continuity is respected
    if bool(lock_np.any()):
        base_act = cg.contact_mode != int(ContactMode.FREE)
        active = np.where(lock_np[..., None], base_act, active)

    if debounce and t_len >= 3:
        # 1) Fill 1-frame dropouts (1, 0, 1 -> 1, 1, 1) on unlocked frames
        fill = active.copy()
        mid_free = ~lock_np[:, 1:-1]
        gap = active[:, :-2, :] & (~active[:, 1:-1, :]) & active[:, 2:, :] & mid_free[..., None]
        fill[:, 1:-1, :] = fill[:, 1:-1, :] | gap
        # 2) Drop isolated 1-frame spikes (0, 1, 0 -> 0, 0, 0) on unlocked frames
        clean = fill.copy()
        spike = (~fill[:, :-2, :]) & fill[:, 1:-1, :] & (~fill[:, 2:, :]) & mid_free[..., None]
        clean[:, 1:-1, :] = clean[:, 1:-1, :] & (~spike)
        # Edge frames 0 and T-1 if unlocked
        for edge_f, nbr_f in ((0, 1), (t_len - 1, t_len - 2)):
            edge_free = ~lock_np[:, edge_f]
            iso_edge = clean[:, edge_f, :] & (~clean[:, nbr_f, :]) & edge_free[..., None]
            clean[:, edge_f, :] = clean[:, edge_f, :] & (~iso_edge)
        active = clean

    free_mask = ~lock_np
    if bool(free_mask.any()):
        cg.target_entity_idx[free_mask] = -1
        cg.contact_mode[free_mask] = int(ContactMode.FREE)
        cg.local_anchor[free_mask] = 0.0
        act_free = active & free_mask[..., None]
        cg.target_entity_idx[act_free] = 0
        cg.contact_mode[act_free] = int(ContactMode.STICK)
        cg.local_anchor[act_free, 4] = 1.0  # +Y upward floor normal

    return cg


class MotionStateWindowDataset(Dataset):
    """Windowed single-actor / multi-entity dataset with anchor-SE(2) canonicalization & hybrid masks."""

    def __init__(
        self,
        episodes: list[WorldStateEpisode],
        *,
        window_len: int = 120,
        chunk_size: int = 30,
        text_dim: int = 256,
        max_text_tokens: int = 24,
        text_bank: DiskTextBank | None = None,
        allowed_tiers: set[LicenseTier] | None = None,
        locked_motion_ids: set[str] | None = None,
        locked_raw_paths: set[str] | None = None,
        p_video_obs: float = 0.15,
        seed: int = 42,
    ) -> None:
        if allowed_tiers is not None:
            assert_license_tier_allowed(episodes, allowed_tiers=allowed_tiers)
        assert_no_benchmark_leakage(
            episodes,
            locked_motion_ids=locked_motion_ids,
            locked_raw_paths=locked_raw_paths,
        )
        self.episodes = [ep for ep in episodes if ep.num_frames >= window_len]
        if not self.episodes:
            raise ValueError(f"No episodes have at least window_len={window_len} frames")
        self.window_len = int(window_len)
        self.chunk_size = int(chunk_size)
        self.text_bank = text_bank
        self.text_dim = int(text_bank.dim if text_bank is not None else text_dim)
        self.max_text_tokens = int(text_bank.max_tokens if text_bank is not None else max_text_tokens)
        self.p_video_obs = float(p_video_obs)
        self.rng = np.random.default_rng(seed)

        # Precompute deterministic token-level text embeddings once only when no DiskTextBank is attached
        self.prompts = [
            (ep.conditions.semantic_goals.text_prompts[0] if ep.conditions and ep.conditions.semantic_goals.text_prompts else "A person moves naturally.")
            for ep in self.episodes
        ]
        if self.text_bank is None:
            self.text_tokens, self.text_masks = encode_texts_deterministic_tokens(
                self.prompts, max_tokens=self.max_text_tokens, dim=self.text_dim
            )
        else:
            self.text_tokens, self.text_masks = None, None

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        ep = self.episodes[idx]
        t_total = ep.num_frames
        start = int(self.rng.integers(0, t_total - self.window_len + 1)) if t_total > self.window_len else 0
        end = start + self.window_len

        # Use actor 0 for uniform single-actor mini-batching (multi-actor uses dedicated collate/eval)
        tr = torch.as_tensor(ep.transl[0:1, start:end], dtype=torch.float32).unsqueeze(0)        # [1, 1, T, 3]
        r6 = torch.as_tensor(ep.body_rot6d[0:1, start:end], dtype=torch.float32).unsqueeze(0)    # [1, 1, T, 22, 6]
        rest = torch.as_tensor(ep.actors[0].rest_joints, dtype=torch.float32).view(1, 1, 52, 3)
        c_mode = (
            torch.as_tensor(ep.contact_graph.contact_mode[0:1, start:end], dtype=torch.long).unsqueeze(0)
            if ep.contact_graph is not None
            else torch.zeros((1, 1, self.window_len, 10), dtype=torch.long)
        )

        # Anchor-SE(2) canonicalization
        canon = canonicalize_se2_window_torch(tr, r6)
        tr_c = canon["transl"]
        r6_c = canon["body_rot6d"]
        macro, body = extract_macro_and_body_targets(tr_c, r6_c, rest, contact_mode=c_mode, fps=ep.fps)

        # Compile static scene ego env features in world frame (strictly SE(2)-invariant & exact for static_boxes!)
        scene = CompiledScene(ep.static_scene, ep.objects, device="cpu")
        env_feat = scene.extract_ego_env_features_torch(tr, r6[..., 0, :], grid_n=8)  # [1, 1, T, 272]

        # Optional on-the-fly synthetic complex-camera / partial-body soft observations
        if self.p_video_obs > 0.0 and float(self.rng.random()) < self.p_video_obs:
            cam_mode = str(self.rng.choice(["orbit_upper_closeup", "handheld_shot_cuts", "orbit_full"]))
            soft_obs = synthesize_partial_video_observations(
                r6_c[0], tr_c[0], rest[0], mode=cam_mode, seed=int(self.rng.integers(0, 1_000_000))
            )
            obs_feat = torch.as_tensor(pack_soft_obs_feature(soft_obs, 1, self.window_len), dtype=torch.float32)
        else:
            obs_feat = torch.zeros((1, self.window_len, BODY_JOINTS * 3 + 1), dtype=torch.float32)

        morph = torch.as_tensor(extract_morph_feature(ep.actors[0].rest_joints), dtype=torch.float32).unsqueeze(0)  # [1, 153]

        if self.text_bank is not None:
            txt_tok, txt_mask = self.text_bank.lookup(
                str(ep.metadata.get("text_id", "")),
                fallback_prompt=self.prompts[idx],
            )
        else:
            assert self.text_tokens is not None and self.text_masks is not None
            txt_tok = torch.as_tensor(self.text_tokens[idx], dtype=torch.float32)
            txt_mask = torch.as_tensor(self.text_masks[idx], dtype=torch.bool)

        return {
            "macro": macro[0],                  # [1, T, 25]
            "body": body[0],                    # [1, T, 192]
            "transl": tr_c[0],                  # [1, T, 3]
            "body_rot6d": r6_c[0],              # [1, T, 22, 6]
            "rest_joints": rest[0],             # [1, 52, 3]
            "capsule_radii": torch.as_tensor(ep.actors[0].capsule_radii, dtype=torch.float32).unsqueeze(0),
            "contact_mode": c_mode[0],          # [1, T, 10]
            "morph_feat": morph,                # [1, 153]
            "env_feat": env_feat[0],            # [1, T, 272]
            "obs_feat": obs_feat,               # [1, T, 67]
            "text_tokens": txt_tok,             # [L, D]
            "text_mask": txt_mask,              # [L]
        }
