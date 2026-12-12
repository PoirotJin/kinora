"""Single-Stage Joint G-SBFM DiT (`JointFlowDiT`) — "One Operator, One Network, Zero Cascade".

Unifies root locomotion, full-body 22-joint articulation, 10-site physical contact states,
optional Hand-30 branch, and world-frame 3D scene awareness inside ONE Rectified Flow DiT
governed by a single Generalized Sobolev-Barrier operator H_FF = A_FF + Lambda_obs.

Key Architectural Principles:
1. Minimal Exact 145D Flow State (ZERO redundant channels -> zero H_FF / KKT contradiction):
      transl(3) + root_rot6d(6) + body21_rot6d(126) + contacts(10) = 145D.
   Geometric 3D cues are supplied at the input via `no_grad` FK(x_tau) local positions +
   50% Self-Conditioning FK(x0_hat_sc) world positions & velocities, keeping the state minimal.
2. In-Bridge Coarse-to-Fine SNR Hierarchy (replacing the 2-stage cascade mathematically):
      s_transl = 2.0 (H^2/H^3), s_root = 1.5 (H^1+H^2), s_body = 1.0 (H^1+H^2), s_contact = 1.0 (H^0 white).
   Because SNR_g(tau) ~ s_g (1-tau)/tau, root translation naturally resolves ~0.15 tau earlier
   than limb articulation inside the SAME ODE.
3. World-Frame 3D Scene Box Tokens + Explicit `SCENE_UNKNOWN` vs `SCENE_EMPTY` learnable tokens
   (eliminates exposure bias during obstacle rerouting and prevents source-style leakage).
4. Upgraded 9-Way AdaLN-Single Backbone: tau-gated text cross-attention, 2-layer bidirectional
   Qwen3-4B Token Refiner, and Pooled Qwen3 global AdaLN conditioning.
5. Single-ODE Coarse-to-Fine KKT Projection on x0_hat with noise-preserving recombination
   (0.75->0.45 root clearance with inflated radius; 0.45->0.25 whole-body V1+V2+V4;
    0.25->0.0 full 4-constraint V1..V4 with hysteresis contact decoding; tau=0 polish + MFCQ).
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor, nn

from g2h.kora2_runtime.geometry.human_kinematics import (
    _fp32_autocast_disabled,
    compute_contact_sites_torch,
    human52_fk_torch,
    matrix_to_rot6d_fp32,
    rot6d_to_matrix_fp32,
)
from g2h.kora2_runtime.models.body_flow import MaskedHandHead
from g2h.kora2_runtime.models.hybrid_dit import AttentionMode, HybridSTDiTBackbone, RMSNorm
from g2h.kora2_runtime.models.macro_flow import MORPH_DIM, OBJECT_MACRO_DIM
from g2h.kora2_runtime.models.sobolev_bridge import (
    GSBFM_KINEMATIC_STIFFNESS,
    JOINT_GSBFM_CHANNEL_GROUPS,
    SobolevBridge,
    precision_to_rho,
)
from g2h.kora2_runtime.schema.foundation_v2 import BODY_JOINTS, FPS, NUM_CONTACT_SITES, ContactGraph, ContactMode, StaticSceneSpec


# Exact 145D minimal physical joint state layout:
SLICE_TRANSL = slice(0, 3)       # 3D root translation (m)
SLICE_ROOT_ROT = slice(3, 9)     # 6D root rotation
SLICE_BODY_ROT = slice(9, 135)   # 21 * 6 = 126D local body joint rotations
SLICE_CONTACT = slice(135, 145)  # 10 contact site states in [-1, +1]
JOINT_STATE_DIM = 145

# Scene status codes (for explicit UNKNOWN vs EMPTY vs BOXES distinction):
SCENE_STATUS_UNKNOWN = 0
SCENE_STATUS_EMPTY = 1
SCENE_STATUS_BOXES = 2
MAX_SCENE_BOXES = 64
SCENE_BOX_RAW_DIM = 9  # [cx, cy, cz, sx, sy, sz, sin(yaw), cos(yaw), walkable]


def safe_rot6d_for_fk(rot6d: Tensor, eps: float = 1e-3) -> Tensor:
    """Smoothly guard noisy 6D rotations against collinearity/zero-norm blowup before FK.

    On clean unit orthogonal 6D vectors this is accurate to ~5e-7; on degenerate high-tau
    predictions it bounds Gram-Schmidt backward gradients by O(1/eps) instead of 1e8.
    """
    with _fp32_autocast_disabled(rot6d.device):
        cols = rot6d.float().reshape(*rot6d.shape[:-1], 3, 2)
        a1 = cols[..., 0]
        a2 = cols[..., 1]
        n1 = torch.sqrt(torch.sum(a1 * a1, dim=-1, keepdim=True) + eps * eps)
        b1 = a1 / n1
        a2_orth = a2 - torch.sum(b1 * a2, dim=-1, keepdim=True) * b1
        n2 = torch.sqrt(torch.sum(a2_orth * a2_orth, dim=-1, keepdim=True) + eps * eps)
        b2 = a2_orth / n2
        out = torch.stack((b1, b2), dim=-1).reshape_as(rot6d.float())
        return out.to(rot6d.dtype)


@dataclass(frozen=True)
class JointNormConfig:
    """Per-group normalization and SNR-shift signal scales for 145D JointFlowDiT."""

    transl_xz_scale: float = 0.60
    transl_y_mean: float = 0.95
    transl_y_scale: float = 0.30
    s_transl: float = 2.0
    s_root: float = 1.5
    s_body: float = 1.0
    s_contact: float = 1.0

    def encode(self, transl: Tensor, body_rot6d: Tensor, contact_probs: Tensor) -> Tensor:
        """Encode physical (transl [...,T,3], body_rot6d [...,T,22,6], contact_probs [...,T,10] in [0,1])
        into SNR-scaled normalized 145D flow state."""
        tr = transl.float()
        tx = (tr[..., 0:1] / self.transl_xz_scale) * self.s_transl
        ty = ((tr[..., 1:2] - self.transl_y_mean) / self.transl_y_scale) * self.s_transl
        tz = (tr[..., 2:3] / self.transl_xz_scale) * self.s_transl
        r6 = body_rot6d.float()
        root_r6 = r6[..., 0, :] * self.s_root
        body_r6 = r6[..., 1:BODY_JOINTS, :].reshape(*tr.shape[:-1], (BODY_JOINTS - 1) * 6) * self.s_body
        cp = (contact_probs.float() * 2.0 - 1.0) * self.s_contact
        return torch.cat((tx, ty, tz, root_r6, body_r6, cp), dim=-1).to(transl.dtype)

    def decode(self, x_norm: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Exact analytical inverse: 145D flow state -> (transl [...,T,3], body_rot6d [...,T,22,6], contact_probs [...,T,10])."""
        x = x_norm.float()
        tx = (x[..., 0:1] / self.s_transl) * self.transl_xz_scale
        ty = (x[..., 1:2] / self.s_transl) * self.transl_y_scale + self.transl_y_mean
        tz = (x[..., 2:3] / self.s_transl) * self.transl_xz_scale
        transl = torch.cat((tx, ty, tz), dim=-1)
        root_r6 = (x[..., SLICE_ROOT_ROT] / self.s_root).unsqueeze(-2)
        body_r6 = (x[..., SLICE_BODY_ROT] / self.s_body).reshape(*x.shape[:-1], BODY_JOINTS - 1, 6)
        body_rot6d = torch.cat((root_r6, body_r6), dim=-2)
        contact_probs = 0.5 * (x[..., SLICE_CONTACT] / self.s_contact + 1.0)
        return transl.to(x_norm.dtype), body_rot6d.to(x_norm.dtype), contact_probs.to(x_norm.dtype)

    def group_scales(self) -> dict[str, float]:
        return {
            "transl": float(self.s_transl),
            "root": float(self.s_root),
            "body": float(self.s_body),
            "contact": float(self.s_contact),
        }


def pack_static_boxes_tensor(
    boxes_list: list[list[dict[str, Any]]],
    scene_status: list[int] | Tensor,
    *,
    max_boxes: int = MAX_SCENE_BOXES,
    device: torch.device | str = "cpu",
) -> tuple[Tensor, Tensor, Tensor]:
    """Pack per-batch list of static_boxes dicts into fixed tensors for WorldSceneBoxEncoder.

    Returns:
      boxes_feat:  float32 [B, K, 9] = [cx, cy, cz, sx, sy, sz, sin(yaw), cos(yaw), walkable]
      boxes_mask:  bool    [B, K]    (True = valid real box)
      status_t:    long    [B]       (0=UNKNOWN, 1=EMPTY, 2=BOXES)
    """
    bsz = len(boxes_list)
    feat = np.zeros((bsz, max_boxes, SCENE_BOX_RAW_DIM), dtype=np.float32)
    mask = np.zeros((bsz, max_boxes), dtype=bool)
    status_arr = (
        scene_status.detach().cpu().numpy().astype(np.int64)
        if isinstance(scene_status, Tensor)
        else np.asarray(scene_status, dtype=np.int64)
    )
    for bi, bl in enumerate(boxes_list):
        if int(status_arr[bi]) != SCENE_STATUS_BOXES or not bl:
            continue
        for ki, item in enumerate(bl[:max_boxes]):
            c = item["center_m"]
            s = item["size_m"]
            rad = math.radians(float(item.get("heading_deg", 0.0)))
            w = 1.0 if bool(item.get("walkable", True)) else 0.0
            feat[bi, ki] = [
                float(c[0]), float(c[1]), float(c[2]),
                float(s[0]), float(s[1]), float(s[2]),
                math.sin(rad), math.cos(rad), w,
            ]
            mask[bi, ki] = True
    dev = torch.device(device)
    return (
        torch.from_numpy(feat).to(dev),
        torch.from_numpy(mask).to(dev),
        torch.from_numpy(status_arr).to(dev),
    )


def decode_hysteresis_contact_graph(
    contact_probs: Tensor,
    *,
    base_contact_graph: ContactGraph | None = None,
    hard_lock: Tensor | np.ndarray | None = None,
    hi_thresh: float = 0.60,
    lo_thresh: float = 0.40,
    min_duration: int = 3,
) -> ContactGraph:
    """Decode continuous contact probabilities [B?, N_A, T, 10] with hysteresis + min-duration filter."""
    cp = contact_probs.detach().cpu().float().numpy()
    if cp.ndim == 4:
        cp = cp[0]  # [N_A, T, 10]
    n_a, t_len, n_s = cp.shape
    cg = deepcopy(base_contact_graph) if base_contact_graph is not None else ContactGraph.empty(n_a, t_len)
    if hard_lock is None:
        lock_np = np.zeros((n_a, t_len), dtype=bool)
    elif isinstance(hard_lock, Tensor):
        lk = hard_lock.detach().cpu().bool().numpy()
        lock_np = lk[0] if lk.ndim == 3 else lk
    else:
        lk = np.asarray(hard_lock, dtype=bool)
        lock_np = lk[0] if lk.ndim == 3 else lk

    active = np.zeros((n_a, t_len, n_s), dtype=bool)
    for a in range(n_a):
        for s in range(n_s):
            state = bool(cp[a, 0, s] >= 0.5)
            for t in range(t_len):
                p = float(cp[a, t, s])
                if not state and p >= hi_thresh:
                    state = True
                elif state and p <= lo_thresh:
                    state = False
                active[a, t, s] = state
            # Suppress isolated active runs shorter than min_duration on unlocked spans
            if min_duration > 1:
                t = 0
                while t < t_len:
                    if active[a, t, s]:
                        t_end = t
                        while t_end < t_len and active[a, t_end, s]:
                            t_end += 1
                        if (t_end - t) < min_duration and not bool(lock_np[a, t:t_end].any()):
                            active[a, t:t_end, s] = False
                        t = t_end
                    else:
                        t += 1

    if bool(lock_np.any()):
        base_act = cg.contact_mode != int(ContactMode.FREE)
        active = np.where(lock_np[..., None], base_act, active)

    free_mask = ~lock_np
    if bool(free_mask.any()):
        cg.target_entity_idx[free_mask] = -1
        cg.contact_mode[free_mask] = int(ContactMode.FREE)
        cg.local_anchor[free_mask] = 0.0
        act_free = active & free_mask[..., None]
        cg.target_entity_idx[act_free] = 0
        cg.contact_mode[act_free] = int(ContactMode.STICK)
        cg.local_anchor[act_free, 4] = 1.0
    return cg


class WorldSceneBoxEncoder(nn.Module):
    """Trajectory-invariant World-Frame 3D Scene Box Tokenizer with explicit UNKNOWN vs EMPTY tokens."""

    def __init__(self, d_model: int, num_freqs: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_freqs = num_freqs
        freqs = (2.0 ** torch.arange(num_freqs, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)
        # raw 9D + 6 geometric coords * 2 (sin/cos) * num_freqs
        in_dim = SCENE_BOX_RAW_DIM + 6 * 2 * num_freqs
        self.box_mlp = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            RMSNorm(d_model),
        )
        # Distinct learnable tokens so UNKNOWN (AMASS/LAFAN1) is NEVER conflated with EMPTY floor!
        self.unknown_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.empty_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

    def forward(
        self,
        boxes_feat: Tensor | None,
        boxes_mask: Tensor | None,
        scene_status: Tensor | None,
        *,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor]:
        """Return (scene_tokens [B, K_out, D], scene_mask [B, K_out] bool)."""
        if scene_status is None:
            tok = self.unknown_token.expand(batch_size, 1, -1).to(device=device, dtype=dtype)
            msk = torch.ones((batch_size, 1), device=device, dtype=torch.bool)
            return tok, msk

        st = scene_status.to(device=device, dtype=torch.long)  # [B]
        unk = self.unknown_token.expand(batch_size, 1, -1).to(device=device, dtype=dtype)
        emp = self.empty_token.expand(batch_size, 1, -1).to(device=device, dtype=dtype)
        # Slot 0 is always the status token (UNKNOWN for status 0, EMPTY for status 1 or 2)
        is_unk = (st == SCENE_STATUS_UNKNOWN).view(batch_size, 1, 1)
        slot0 = torch.where(is_unk, unk, emp)
        mask0 = torch.ones((batch_size, 1), device=device, dtype=torch.bool)

        if boxes_feat is None or boxes_mask is None or boxes_feat.shape[1] == 0:
            return slot0, mask0

        bf = boxes_feat.to(device=device, dtype=torch.float32)  # [B, K, 9]
        geom = bf[..., :6]  # [B, K, 6]
        angles = geom.unsqueeze(-1) * self.freqs.to(device).view(1, 1, 1, -1)  # [B, K, 6, F]
        fourier = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1).flatten(-2)  # [B, K, 12*F]
        box_emb = self.box_mlp(torch.cat((bf, fourier), dim=-1).to(dtype))  # [B, K, D]

        is_boxes = (st == SCENE_STATUS_BOXES).view(batch_size, 1)
        bmask = boxes_mask.to(device=device, dtype=torch.bool) & is_boxes  # [B, K]
        # Concatenate status slot0 + valid real 3D boxes -> [B, 1+K, D]
        out_tok = torch.cat((slot0, box_emb), dim=1)
        out_msk = torch.cat((mask0, bmask), dim=1)
        return out_tok, out_msk


@dataclass(frozen=True)
class JointFlowConfig:
    d_model: int = 640
    num_layers: int = 11
    num_heads: int = 10
    d_ff: int = 1792
    cross_entity_every: int = 4
    scene_cross_every: int = 2
    text_refiner_layers: int = 2
    text_in_dim: int = 2560
    env_in_dim: int = 272
    obs_in_dim: int = 67
    chunk_size: int = 30
    hand_d_model: int = 256
    hand_layers: int = 2
    pred_mode: Literal["x0", "v", "rf_edm"] = "x0"
    norm: JointNormConfig = JointNormConfig()
    # Kora 2 Bronze v2 upgrades (all default to v1 values for 100% backward compatibility)
    rf_edm_sigma_n: float = 0.50
    sobolev_white_mix: float = 0.0
    text_gate_init: float = 0.0
    text_in_layernorm: bool = False
    text_refiner_dropout: float = 0.0
    use_learned_null_text: bool = False

    @classmethod
    def sanity_40m(cls, text_in_dim: int = 2560) -> "JointFlowConfig":
        """~40M preset for Stage 1 single-batch overfit sanity check (~10 min)."""
        return cls(
            d_model=512,
            num_layers=7,
            num_heads=8,
            d_ff=1408,
            cross_entity_every=4,
            scene_cross_every=2,
            text_refiner_layers=1,
            text_in_dim=text_in_dim,
            hand_d_model=192,
            hand_layers=2,
        )

    @classmethod
    def clay_94m(cls, text_in_dim: int = 2560) -> "JointFlowConfig":
        """~94M preset for Stage 2 5k-step full HQ-v4 validation & single-vs-two-stage ablation."""
        return cls(
            d_model=640,
            num_layers=11,
            num_heads=10,
            d_ff=1792,
            cross_entity_every=4,
            scene_cross_every=2,
            text_refiner_layers=2,
            text_in_dim=text_in_dim,
            hand_d_model=256,
            hand_layers=2,
        )

    @classmethod
    def bronze_420m(cls, text_in_dim: int = 2560) -> "JointFlowConfig":
        """~420M production flagship preset for Single-Stage Kora 2 Bronze."""
        return cls(
            d_model=1024,
            num_layers=19,
            num_heads=16,
            d_ff=2816,
            cross_entity_every=5,
            scene_cross_every=2,
            text_refiner_layers=2,
            text_in_dim=text_in_dim,
            hand_d_model=384,
            hand_layers=3,
        )

    @classmethod
    def bronze_420m_v2(cls, text_in_dim: int = 2560) -> "JointFlowConfig":
        """~424M Kora 2 Bronze v2 (RF-EDM per-channel sigma_d + HF white-floor Sobolev + non-zero text gate + LN + learned null)."""
        return cls(
            d_model=1024,
            num_layers=19,
            num_heads=16,
            d_ff=2816,
            cross_entity_every=5,
            scene_cross_every=2,
            text_refiner_layers=2,
            text_in_dim=text_in_dim,
            hand_d_model=384,
            hand_layers=3,
            pred_mode="rf_edm",
            rf_edm_sigma_n=0.50,
            sobolev_white_mix=0.20,
            text_gate_init=0.05,
            text_in_layernorm=True,
            text_refiner_dropout=0.10,
            use_learned_null_text=True,
        )


class JointFlowDiT(nn.Module):
    """Single-Stage Joint G-SBFM Flow Matching DiT predicting full 145D human state velocity."""

    def __init__(self, cfg: JointFlowConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or JointFlowConfig.clay_94m()
        self.norm_cfg = self.cfg.norm
        d = self.cfg.d_model

        # 1. Grouped input projections (prevents 3D transl from being drowned by 126D rot6d!)
        self.in_transl = nn.Linear(3, d)
        self.in_root = nn.Linear(6, d)
        self.in_body = nn.Linear((BODY_JOINTS - 1) * 6, d)
        self.in_contact = nn.Linear(NUM_CONTACT_SITES, d)

        # 2. Geometric FK input conditioning (no_grad local_pos22 from x_tau -> 66D)
        self.in_fk_cur = nn.Linear(BODY_JOINTS * 3, d)
        # 3. Self-Conditioning geometric input (no_grad world_pos22 + vel22 from x0_hat_sc -> 132D + 1 flag)
        self.in_sc_geom = nn.Linear(BODY_JOINTS * 6 + 1, d)

        # 4. Conditioning channels: [rho, 1-rho] + ego_env(272) + soft_obs(67)
        self.in_cond = nn.Linear(2 + self.cfg.env_in_dim + self.cfg.obs_in_dim, d)
        self.actor_morph_proj = nn.Linear(MORPH_DIM, d)
        self.actor_type_emb = nn.Parameter(torch.randn(1, 1, 1, d) * 0.02)

        # Optional dynamic object context tokens (keeps multi-entity HOI compatibility)
        self.object_in = nn.Linear(OBJECT_MACRO_DIM + 2 + 3 + 64 * 3, d)
        self.object_type_emb = nn.Parameter(torch.randn(1, 1, 1, d) * 0.02)

        # 5. World-Frame 3D Scene Box Encoder (trajectory-invariant + UNKNOWN/EMPTY tokens)
        self.scene_encoder = WorldSceneBoxEncoder(d_model=d, num_freqs=4)

        # 6. Upgraded Hybrid ST-DiT Backbone (9-way AdaLN + Text Refiner + Pooled Qwen3 + Scene Cross-Attn)
        self.backbone = HybridSTDiTBackbone(
            d_model=d,
            num_layers=self.cfg.num_layers,
            num_heads=self.cfg.num_heads,
            d_ff=self.cfg.d_ff,
            cross_entity_every=self.cfg.cross_entity_every,
            text_in_dim=self.cfg.text_in_dim,
            gated_cross_attn=True,
            text_refiner_layers=self.cfg.text_refiner_layers,
            use_pooled_text_cond=True,
            scene_cross_every=self.cfg.scene_cross_every,
            text_gate_init=self.cfg.text_gate_init,
            text_in_layernorm=self.cfg.text_in_layernorm,
            text_refiner_dropout=self.cfg.text_refiner_dropout,
            use_learned_null_text=self.cfg.use_learned_null_text,
        )
        # Per-channel data mean & std buffers for RF-EDM preconditioning (stored in checkpoint state_dict)
        self.register_buffer("rf_edm_mu_d", torch.zeros(JOINT_STATE_DIM, dtype=torch.float32))
        self.register_buffer("rf_edm_sigma_d", torch.ones(JOINT_STATE_DIM, dtype=torch.float32))

        # 7. Grouped zero-init output velocity heads (clean residual step-1 dynamics)
        self.head_transl = nn.Linear(d, 3)
        self.head_root = nn.Linear(d, 6)
        self.head_body = nn.Linear(d, (BODY_JOINTS - 1) * 6)
        self.head_contact = nn.Linear(d, NUM_CONTACT_SITES)
        for h in (self.head_transl, self.head_root, self.head_body, self.head_contact):
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)

        self.object_head = nn.Linear(d, OBJECT_MACRO_DIM)
        nn.init.zeros_(self.object_head.weight)
        nn.init.zeros_(self.object_head.bias)

        # 8. Optional lightweight MaskedHandHead (zero compute when predict_hands=False)
        self.hand_head = MaskedHandHead(
            in_dim=d + NUM_CONTACT_SITES,
            d_hand=self.cfg.hand_d_model,
            num_layers=self.cfg.hand_layers,
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def set_rf_edm_stats(
        self,
        mu_d: Tensor,
        sigma_d: Tensor,
        min_std: float = 0.05,
        max_std: float = 5.0,
    ) -> None:
        """Set per-channel data mean [145] and std [145] for zero-mean unit-variance RF-EDM preconditioning."""
        md = mu_d.detach().float().reshape(JOINT_STATE_DIM)
        sd = sigma_d.detach().float().reshape(JOINT_STATE_DIM).clamp(min=float(min_std), max=float(max_std))
        self.rf_edm_mu_d.copy_(md.to(self.rf_edm_mu_d.device))
        self.rf_edm_sigma_d.copy_(sd.to(self.rf_edm_sigma_d.device))

    def set_rf_edm_sigma_d(self, sigma_d: Tensor, min_std: float = 0.05, max_std: float = 5.0) -> None:
        """Set per-channel data standard deviation vector [145] for RF-EDM preconditioning."""
        sd = sigma_d.detach().float().reshape(JOINT_STATE_DIM).clamp(min=float(min_std), max=float(max_std))
        self.rf_edm_sigma_d.copy_(sd.to(self.rf_edm_sigma_d.device))

    def rf_edm_prior_mean(
        self,
        mu_b: Tensor,
        hard_lock: Tensor,
        obs_precision: Tensor | None = None,
    ) -> Tensor:
        """Apply dataset mean `rf_edm_mu_d` on channels/samples where SobolevBridge has no anchor (returns 0).

        - On zero-lock T2M samples (no hard_lock & no obs_precision): replaces mu_b=0 with `rf_edm_mu_d`
          (neutral pose mean instead of degenerate all-zero 6D rotation!), eliminating 36x target-mean spike.
        - On contact channels (H^0 white stiffness): uses `rf_edm_mu_d[SLICE_CONTACT]` on free frames.
        - On locked frames: preserves exact `mu_b == clean_ref` bit-for-bit!
        """
        mu_out = mu_b.float().clone()
        mu_d = self.rf_edm_mu_d.float().view(1, 1, 1, JOINT_STATE_DIM)
        lk = hard_lock.bool()  # [B, N, T]
        has_lk = lk.any(dim=-1, keepdim=True)  # [B, N, 1]
        if obs_precision is not None:
            has_obs = (obs_precision.float() > 1e-8).any(dim=-1, keepdim=True)
            has_anchor = has_lk | has_obs
        else:
            has_anchor = has_lk
        # Zero-anchor trajectories use full dataset mean mu_d
        mu_out = torch.where(has_anchor.unsqueeze(-1), mu_out, mu_d.expand_as(mu_out))
        # Contact channels use H^0 white stiffness (conditional_mean=0 on free frames) -> center at mu_d on free frames
        free_c = ~lk
        if obs_precision is not None:
            free_c = free_c & (obs_precision.float() <= 1e-8)
        mu_c = torch.where(
            free_c.unsqueeze(-1),
            mu_d[..., SLICE_CONTACT].expand_as(mu_out[..., SLICE_CONTACT]),
            mu_out[..., SLICE_CONTACT],
        )
        mu_out[..., SLICE_CONTACT] = mu_c
        return mu_out

    def rf_edm_coeffs(
        self,
        tau: Tensor,
        *,
        sigma_n: float | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Compute exact FP32 residual-coordinate RF-EDM coefficients for path y_tau = (1-tau)*y_0 + tau*n.

        Returns (c_skip, c_out, c_vy, c_vF, c_target_y0, c_target_n) each broadcastable to [B, N, T, 145]:
          x0_hat = mu_b + c_skip * (x_tau - mu_b) + c_out * (g_seam * F_theta)
          v_hat  = c_vy * (x_tau - mu_b) - c_vF * (g_seam * F_theta)         (ZERO 1/tau singularity!)
          F*     = c_target_y0 * (x_0 - mu_b) - c_target_n * n               (exact Var[F*] == 1.0!)
        """
        with _fp32_autocast_disabled(tau.device):
            t = tau.float().unsqueeze(-1)  # [B, N, T, 1]
            om = 1.0 - t
            sd = self.rf_edm_sigma_d.float().clamp_min(1e-2).view(1, 1, 1, JOINT_STATE_DIM)
            sn = float(self.cfg.rf_edm_sigma_n if sigma_n is None else sigma_n)
            sd2 = sd * sd
            sn2 = sn * sn
            d2 = (om * om) * sd2 + (t * t) * sn2
            d = torch.sqrt(d2.clamp_min(1e-12))
            c_skip = (om * sd2) / d2.clamp_min(1e-12)
            c_out = (t * sd * sn) / d
            c_vy = (t * sn2 - om * sd2) / d2.clamp_min(1e-12)
            c_vF = (sd * sn) / d
            c_target_y0 = (t * sn) / (sd * d)
            c_target_n = (om * sd) / (sn * d)
            return c_skip, c_out, c_vy, c_vF, c_target_y0, c_target_n

    def rf_edm_target(
        self,
        x0: Tensor,
        mu_b: Tensor,
        eps_n: Tensor,
        tau: Tensor,
        *,
        sigma_n: float | None = None,
    ) -> Tensor:
        """Exact unit-variance regression target F* in FP32 for `pred_mode == 'rf_edm'`."""
        with _fp32_autocast_disabled(x0.device):
            _, _, _, _, c_ty0, c_tn = self.rf_edm_coeffs(tau, sigma_n=sigma_n)
            return c_ty0 * (x0.float() - mu_b.float()) - c_tn * eps_n.float()

    def rf_edm_reconstruct(
        self,
        x_tau: Tensor,
        mu_b: Tensor,
        g_seam: Tensor,
        raw_out: Tensor,
        tau: Tensor,
        hard_lock: Tensor,
        clean_ref: Tensor,
        *,
        sigma_n: float | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Analytically reconstruct FP32 (x0_hat, v_hat, x1_hat) from F_theta without any 1/tau division."""
        with _fp32_autocast_disabled(x_tau.device):
            c_skip, c_out, c_vy, c_vF, _, _ = self.rf_edm_coeffs(tau, sigma_n=sigma_n)
            y_tau = x_tau.float() - mu_b.float()
            f_gated = g_seam.float() * raw_out.float()
            x0_hat = mu_b.float() + c_skip * y_tau + c_out * f_gated
            v_hat = c_vy * y_tau - c_vF * f_gated
            lk = hard_lock.bool().unsqueeze(-1)
            x0_hat = torch.where(lk, clean_ref.float(), x0_hat)
            v_hat = torch.where(lk, torch.zeros_like(v_hat), v_hat)
            t = tau.float().unsqueeze(-1)
            x1_hat = x_tau.float() + (1.0 - t) * v_hat
            x1_hat = torch.where(lk, clean_ref.float(), x1_hat)
            return x0_hat, v_hat, x1_hat

    @torch.no_grad()
    def _compute_fk_input_features(
        self,
        x_state: Tensor,
        rest_joints: Tensor | None,
        *,
        world_with_vel: bool = False,
    ) -> Tensor:
        """Compute detached geometric FK features for network input conditioning."""
        b, n_a, t_len, _ = x_state.shape
        out_dim = BODY_JOINTS * 6 if world_with_vel else BODY_JOINTS * 3
        if rest_joints is None:
            return torch.zeros((b, n_a, t_len, out_dim), device=x_state.device, dtype=x_state.dtype)
        tr, r6, _ = self.norm_cfg.decode(x_state.detach())
        r6_safe = safe_rot6d_for_fk(r6, eps=1e-3)
        wp = human52_fk_torch(r6_safe, tr, rest_joints.detach())[..., :BODY_JOINTS, :]  # [B, N_A, T, 22, 3]
        if world_with_vel:
            vel = torch.zeros_like(wp)
            if t_len >= 2:
                vel[:, :, 1:] = (wp[:, :, 1:] - wp[:, :, :-1]) * float(FPS)
                vel[:, :, 0] = vel[:, :, 1]
            # Clamp extreme high-tau outliers so input features stay well-conditioned
            wp_c = torch.clamp(wp, -8.0, 8.0)
            vel_c = torch.clamp(vel, -12.0, 12.0)
            return torch.cat((wp_c.flatten(-2), vel_c.flatten(-2)), dim=-1).to(x_state.dtype)
        # Pelvis-local 22-joint positions (translation/yaw-invariant local geometry)
        root_mats = rot6d_to_matrix_fp32(r6_safe[..., 0, :])
        local_p = torch.einsum("bntji,bntkj->bntki", root_mats, wp - wp[..., 0:1, :])
        return torch.clamp(local_p.flatten(-2), -3.0, 3.0).to(x_state.dtype)

    def forward(
        self,
        actor_x_t: Tensor,
        tau_actor: Tensor,
        *,
        hard_lock: Tensor,
        target_mask: Tensor,
        morph_feat: Tensor,
        rest_joints: Tensor | None = None,
        x0_self_cond: Tensor | None = None,
        env_feat: Tensor | None = None,
        obs_feat: Tensor | None = None,
        text_tokens: Tensor | None = None,
        text_mask: Tensor | None = None,
        scene_boxes: Tensor | None = None,
        scene_boxes_mask: Tensor | None = None,
        scene_status: Tensor | None = None,
        object_x_t: Tensor | None = None,
        tau_object: Tensor | None = None,
        object_hard_lock: Tensor | None = None,
        object_geom_feat: Tensor | None = None,
        obs_precision: Tensor | None = None,
        attention_mode: AttentionMode = "streaming_causal",
        predict_hands: bool = False,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Predict 145D Joint Rectified Flow velocity [B, N_A, T, 145] (+ optional object vel & hands)."""
        b, n_a, t_len, _ = actor_x_t.shape
        device, dtype = actor_x_t.device, actor_x_t.dtype

        # 1. Grouped input projection
        x_in = actor_x_t.to(dtype)
        a_tok = (
            self.in_transl(x_in[..., SLICE_TRANSL])
            + self.in_root(x_in[..., SLICE_ROOT_ROT])
            + self.in_body(x_in[..., SLICE_BODY_ROT])
            + self.in_contact(x_in[..., SLICE_CONTACT])
        )

        # 2. Geometric FK input features from current noisy state x_tau
        fk_cur = self._compute_fk_input_features(actor_x_t, rest_joints, world_with_vel=False)
        a_tok = a_tok + self.in_fk_cur(fk_cur.to(dtype))

        # 3. Self-Conditioning geometric features from x0_hat_sc (or zeroed with flag=0)
        if x0_self_cond is not None:
            sc_geom = self._compute_fk_input_features(x0_self_cond, rest_joints, world_with_vel=True)
            sc_flag = torch.ones((b, n_a, t_len, 1), device=device, dtype=dtype)
        else:
            sc_geom = torch.zeros((b, n_a, t_len, BODY_JOINTS * 6), device=device, dtype=dtype)
            sc_flag = torch.zeros((b, n_a, t_len, 1), device=device, dtype=dtype)
        a_tok = a_tok + self.in_sc_geom(torch.cat((sc_geom.to(dtype), sc_flag), dim=-1))

        # 4. Conditioning (unified precision rho + ego_env + soft_obs + morphology)
        env = env_feat.to(dtype) if env_feat is not None else torch.zeros((b, n_a, t_len, self.cfg.env_in_dim), device=device, dtype=dtype)
        obs = obs_feat.to(dtype) if obs_feat is not None else torch.zeros((b, n_a, t_len, self.cfg.obs_in_dim), device=device, dtype=dtype)
        if obs_precision is not None:
            rho = precision_to_rho(hard_lock, obs_precision).to(dtype)
            flags = torch.stack((rho, 1.0 - rho), dim=-1)
        else:
            flags = torch.stack((hard_lock.to(dtype), target_mask.to(dtype)), dim=-1)
        a_tok = a_tok + self.in_cond(torch.cat((flags, env, obs), dim=-1))
        a_tok = a_tok + self.actor_morph_proj(morph_feat.to(dtype)).unsqueeze(2) + self.actor_type_emb

        # Entity position in meters for cross-entity relative bias
        tr_m, _, _ = self.norm_cfg.decode(actor_x_t.detach())
        a_pos = tr_m.to(dtype)

        # 5. World-frame 3D scene tokens
        scene_tok, scene_msk = self.scene_encoder(
            scene_boxes, scene_boxes_mask, scene_status, batch_size=b, device=device, dtype=dtype
        )

        # Optional dynamic object tokens
        has_obj = object_x_t is not None and object_x_t.shape[1] > 0
        if has_obj:
            assert object_x_t is not None and tau_object is not None and object_geom_feat is not None
            n_e = int(object_x_t.shape[1])
            o_lock = (
                object_hard_lock.to(dtype)
                if object_hard_lock is not None
                else torch.zeros((b, n_e, t_len), device=device, dtype=dtype)
            )
            o_flags = torch.stack((o_lock, 1.0 - o_lock), dim=-1)
            o_geom = object_geom_feat.to(dtype).unsqueeze(2).expand(b, n_e, t_len, -1)
            o_tok = self.object_in(torch.cat((object_x_t.to(dtype), o_flags, o_geom), dim=-1)) + self.object_type_emb
            tokens = torch.cat((a_tok, o_tok), dim=1)
            tau_all = torch.cat((tau_actor, tau_object), dim=1)
            pos_all = torch.cat((a_pos, object_x_t[..., :3].to(dtype)), dim=1)
        else:
            tokens = a_tok
            tau_all = tau_actor
            pos_all = a_pos

        h = self.backbone(
            tokens,
            tau_all,
            attention_mode=attention_mode,
            chunk_size=self.cfg.chunk_size,
            text_tokens=text_tokens,
            text_mask=text_mask,
            entity_pos=pos_all,
            scene_tokens=scene_tok,
            scene_mask=scene_msk,
        )
        h_actor = h[:, :n_a]
        v_actor = torch.cat(
            (
                self.head_transl(h_actor),
                self.head_root(h_actor),
                self.head_body(h_actor),
                self.head_contact(h_actor),
            ),
            dim=-1,
        )
        v_obj = self.object_head(h[:, n_a:]) if has_obj else None
        hands = None
        if predict_hands:
            # Condition hand head on actor hidden + predicted denoised contacts
            c_est = (actor_x_t[..., SLICE_CONTACT] - tau_actor.unsqueeze(-1) * v_actor[..., SLICE_CONTACT]).detach()
            hands = self.hand_head(h_actor, c_est.to(dtype))
        return v_actor, v_obj, hands

    @torch.no_grad()
    def sample(
        self,
        clean_actor_ref: Tensor,
        hard_lock: Tensor,
        target_mask: Tensor,
        morph_feat: Tensor,
        *,
        rest_joints: Tensor | None = None,
        env_feat: Tensor | None = None,
        obs_feat: Tensor | None = None,
        text_tokens: Tensor | None = None,
        text_mask: Tensor | None = None,
        scene_boxes: Tensor | None = None,
        scene_boxes_mask: Tensor | None = None,
        scene_status: Tensor | None = None,
        obs_precision: Tensor | None = None,
        attention_mode: AttentionMode = "bidirectional_evidence",
        num_steps: int = 16,
        cfg_scale: float = 1.0,
        cfg_tau_min: float = 0.15,
        cfg_tau_max: float = 0.75,
        cfg_rescale_phi: float = 0.65,
        cfg_ramp_width: float = 0.05,
        bridge_mode: Literal["g_sbfm", "g_sbfm_uncorr", "none"] = "g_sbfm",
        sobolev_bridge: SobolevBridge | None = None,
        sobolev_noise_scale: float = 0.5,
        sobolev_white_mix: float | None = None,
        sobolev_gate_kappa: float = 2.5,
        use_self_cond: bool = True,
        per_branch_self_cond: bool = True,
        sbf_projector: Any | None = None,
        sbf_context: dict[str, Any] | None = None,
        predict_hands: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor | None, dict[str, Any]]:
        """Integrate Single-Stage Joint G-SBFM (2nd-order Heun ODE in FP32) from tau=1 -> 0 with:
        - Exact RF-EDM / x0 / v reconstruction (zero 1/tau singularity in rf_edm & v modes),
        - Per-Branch Self-Conditioning under CFG (separate unguided x0_sc_c & x0_sc_u -> zero CFG feedback jitter!),
        - Smooth Guidance-Interval velocity CFG + CFG-rescale,
        - 3-Phase Coarse-to-Fine KKT Projection on x0_hat with noise-preserving recombination,
        - Dynamic ego_env re-query from x0_hat when `sbf_context['scene']` is provided.
        """
        b, n_a, t_len, _ = clean_actor_ref.shape
        device, dtype = clean_actor_ref.device, clean_actor_ref.dtype
        lock = hard_lock.bool()
        tmask = target_mask.bool()
        obs_prec = obs_precision.float() if obs_precision is not None else None
        diag_info: dict[str, Any] = {"kkt_root_steps": 0, "kkt_body_steps": 0, "mfcq_relaxed": False}
        white_mix = float(getattr(self.cfg, "sobolev_white_mix", 0.0)) if sobolev_white_mix is None else float(sobolev_white_mix)
        pred_mode = str(getattr(self.cfg, "pred_mode", "x0"))

        # 1. Build unified G-SBFM prior x_1 = mu_b + alpha * M z (kept in FP32 for exact ODE stepping!)
        s_bridge = sobolev_bridge or SobolevBridge(channel_groups=JOINT_GSBFM_CHANNEL_GROUPS)
        clean_ref_f = clean_actor_ref.float()
        if bridge_mode in ("g_sbfm", "g_sbfm_uncorr"):
            base_a = s_bridge.conditional_mean(clean_ref_f, lock, attention_mode, obs_precision=obs_prec).float()
            if pred_mode == "rf_edm":
                base_a = self.rf_edm_prior_mean(base_a, lock, obs_precision=obs_prec)
            g_seam = s_bridge.boundary_gate(
                clean_ref_f, lock, attention_mode, obs_precision=obs_prec, kappa=sobolev_gate_kappa
            ).float()
            if bridge_mode == "g_sbfm":
                eps = s_bridge.sample_prior_noise(
                    clean_ref_f,
                    lock,
                    attention_mode,
                    obs_precision=obs_prec,
                    noise_scale=sobolev_noise_scale,
                    white_mix=white_mix,
                    generator=generator,
                ).float()
            else:
                w_ex = s_bridge.exact_marginal_std(clean_ref_f, lock, attention_mode, obs_precision=obs_prec).float()
                z = torch.randn(clean_ref_f.shape, device=device, dtype=torch.float32, generator=generator)
                eps = float(sobolev_noise_scale) * w_ex * z
            x = base_a + eps
        else:
            base_a = torch.where(lock.unsqueeze(-1), clean_ref_f, torch.zeros_like(clean_ref_f))
            z = torch.randn(clean_ref_f.shape, device=device, dtype=torch.float32, generator=generator)
            x = torch.where(lock.unsqueeze(-1), clean_ref_f, z * float(sobolev_noise_scale))
            g_seam = (~lock).float().unsqueeze(-1).expand_as(clean_ref_f)

        # Keep exact hard_lock frames pinned in FP32
        x = torch.where(lock.unsqueeze(-1), clean_ref_f, x)

        scene_obj = sbf_context.get("scene") if sbf_context is not None else None
        caps = sbf_context.get("capsule_radii") if sbf_context is not None else None
        cg_base = sbf_context.get("contact_graph") if sbf_context is not None else None
        spatial_pins = sbf_context.get("spatial_pins") if sbf_context is not None else None
        rest_j = rest_joints if rest_joints is not None else (sbf_context.get("rest_joints") if sbf_context is not None else None)

        x0_sc_c: Tensor | None = None
        x0_sc_u: Tensor | None = None

        def _query_ego(x_ref: Tensor | None) -> Tensor | None:
            if scene_obj is None or x_ref is None:
                return env_feat
            tr_q, r6_q, _ = self.norm_cfg.decode(x_ref)
            r6_s = safe_rot6d_for_fk(r6_q, eps=1e-3)
            return scene_obj.extract_ego_env_features_torch(tr_q, r6_s[..., 0, :], grid_n=8)

        def _cfg_scale_for_tau(tau_val: float) -> float:
            if cfg_scale <= 1.0 or text_tokens is None:
                return 1.0
            if tau_val < cfg_tau_min or tau_val > cfg_tau_max:
                return 1.0
            rw = max(0.0, float(cfg_ramp_width))
            if rw <= 1e-6 or (cfg_tau_max - cfg_tau_min) <= 2.0 * rw:
                return float(cfg_scale)
            if tau_val < cfg_tau_min + rw:
                u = (tau_val - cfg_tau_min) / rw
                w = 0.5 * (1.0 - math.cos(math.pi * u))
            elif tau_val > cfg_tau_max - rw:
                u = (cfg_tau_max - tau_val) / rw
                w = 0.5 * (1.0 - math.cos(math.pi * u))
            else:
                w = 1.0
            return 1.0 + (float(cfg_scale) - 1.0) * w

        def _reconstruct_branch(x_cur_f: Tensor, tau_val: float, tau_t: Tensor, raw_b: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            if pred_mode == "rf_edm":
                return self.rf_edm_reconstruct(
                    x_cur_f, base_a, g_seam, raw_b, tau_t, lock, clean_ref_f, sigma_n=sobolev_noise_scale
                )
            if pred_mode == "x0":
                x0_e = base_a + g_seam * raw_b.float()
                x0_e = torch.where(lock.unsqueeze(-1), clean_ref_f, x0_e)
                t_safe = max(tau_val, 1e-3)
                v_e = (x_cur_f - x0_e) / t_safe
                x1_e = (x_cur_f - (1.0 - tau_val) * x0_e) / t_safe
                return x0_e, v_e, x1_e
            v_e = raw_b.float() * g_seam
            v_e = torch.where(lock.unsqueeze(-1), torch.zeros_like(v_e), v_e)
            x0_e = torch.where(lock.unsqueeze(-1), clean_ref_f, x_cur_f - tau_val * v_e)
            x1_e = torch.where(lock.unsqueeze(-1), clean_ref_f, x_cur_f + (1.0 - tau_val) * v_e)
            return x0_e, v_e, x1_e

        def _eval_pred(
            x_cur_f: Tensor, tau_val: float, sc_c: Tensor | None, sc_u: Tensor | None
        ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
            """Return FP32 (x0_hat, v_eff, x1_hat, x0_cond_unguided, x0_uncond_unguided)."""
            tau_t = torch.where(
                lock,
                torch.zeros((b, n_a, t_len), device=device, dtype=torch.float32),
                torch.full((b, n_a, t_len), tau_val, device=device, dtype=torch.float32),
            )
            cur_env_c = _query_ego(sc_c) if (scene_obj is not None and sc_c is not None) else env_feat
            raw_cond, _, _ = self.forward(
                x_cur_f.to(dtype),
                tau_t.to(dtype),
                hard_lock=lock,
                target_mask=tmask,
                morph_feat=morph_feat,
                rest_joints=rest_j,
                x0_self_cond=sc_c.to(dtype) if (use_self_cond and sc_c is not None) else None,
                env_feat=cur_env_c,
                obs_feat=obs_feat,
                text_tokens=text_tokens,
                text_mask=text_mask,
                scene_boxes=scene_boxes,
                scene_boxes_mask=scene_boxes_mask,
                scene_status=scene_status,
                obs_precision=obs_prec,
                attention_mode=attention_mode,
                predict_hands=False,
            )
            x0_c, v_c, x1_c = _reconstruct_branch(x_cur_f, tau_val, tau_t, raw_cond)

            s_eff = _cfg_scale_for_tau(tau_val)
            if s_eff > 1.0 + 1e-4 and text_tokens is not None:
                null_txt = torch.zeros_like(text_tokens)
                null_msk = torch.zeros_like(text_mask) if text_mask is not None else None
                sc_for_u = sc_u if per_branch_self_cond else sc_c
                cur_env_u = _query_ego(sc_for_u) if (scene_obj is not None and sc_for_u is not None) else env_feat
                raw_uncond, _, _ = self.forward(
                    x_cur_f.to(dtype),
                    tau_t.to(dtype),
                    hard_lock=lock,
                    target_mask=tmask,
                    morph_feat=morph_feat,
                    rest_joints=rest_j,
                    x0_self_cond=sc_for_u.to(dtype) if (use_self_cond and sc_for_u is not None) else None,
                    env_feat=cur_env_u,
                    obs_feat=obs_feat,
                    text_tokens=null_txt,
                    text_mask=null_msk,
                    scene_boxes=scene_boxes,
                    scene_boxes_mask=scene_boxes_mask,
                    scene_status=scene_status,
                    obs_precision=obs_prec,
                    attention_mode=attention_mode,
                    predict_hands=False,
                )
                x0_u, v_u, _ = _reconstruct_branch(x_cur_f, tau_val, tau_t, raw_uncond)
                # Velocity-space CFG with optional CFG-Rescale (zero 1/tau amplification!)
                v_cfg = v_u + s_eff * (v_c - v_u)
                if cfg_rescale_phi > 0.0:
                    std_c = v_c.std(dim=(-2, -1), keepdim=True).clamp_min(1e-5)
                    std_g = v_cfg.std(dim=(-2, -1), keepdim=True).clamp_min(1e-5)
                    v_rescaled = v_cfg * (std_c / std_g)
                    v_out = float(cfg_rescale_phi) * v_rescaled + (1.0 - float(cfg_rescale_phi)) * v_cfg
                else:
                    v_out = v_cfg
                v_out = torch.where(lock.unsqueeze(-1), torch.zeros_like(v_out), v_out)
                x0_out = torch.where(lock.unsqueeze(-1), clean_ref_f, x_cur_f - tau_val * v_out)
                x1_out = torch.where(lock.unsqueeze(-1), clean_ref_f, x_cur_f + (1.0 - tau_val) * v_out)
                return x0_out, v_out, x1_out, x0_c, x0_u

            return x0_c, v_c, x1_c, x0_c, x0_c

        def _smoothstep(edge0: float, edge1: float, val: float) -> float:
            # Smoothly rises from 0 at edge0 to 1 at edge1 (edge0 > edge1 as tau decreases)
            u = (edge0 - val) / max(edge0 - edge1, 1e-6)
            u = max(0.0, min(1.0, u))
            return u * u * (3.0 - 2.0 * u)

        taus = torch.linspace(1.0, 0.0, max(1, int(num_steps)) + 1, device=device, dtype=torch.float32)

        for si in range(int(num_steps)):
            t_cur = float(taus[si].item())
            t_nxt = float(taus[si + 1].item())
            dt = t_cur - t_nxt

            x0_est, v1, x1_est, x0_c1, x0_u1 = _eval_pred(x, t_cur, x0_sc_c, x0_sc_u)

            if t_nxt <= 1e-4:
                # Terminal step directly lands on clean denoised x0_est (zero residual tau*eps jitter!)
                x_nxt = x0_est
                x0_hat = x0_est
                x1_hat = x1_est
                x0_c_next, x0_u_next = x0_c1, x0_u1
            else:
                # 2nd-order Heun predictor-corrector in FP32 with per-branch unguided SC!
                x_pred = torch.where(lock.unsqueeze(-1), clean_ref_f, x - dt * v1)
                x0_est2, v2, _, x0_c2, x0_u2 = _eval_pred(
                    x_pred, t_nxt, x0_c1 if per_branch_self_cond else x0_est, x0_u1 if per_branch_self_cond else x0_est
                )
                v_eff = 0.5 * (v1 + v2)
                x_nxt = torch.where(lock.unsqueeze(-1), clean_ref_f, x - dt * v_eff)
                if pred_mode == "x0":
                    x0_hat = x0_est2
                    x1_hat = (x_nxt - (1.0 - t_nxt) * x0_hat) / max(t_nxt, 1e-3)
                else:
                    x0_hat = torch.where(lock.unsqueeze(-1), clean_ref_f, x_nxt - t_nxt * v_eff)
                    x1_hat = torch.where(lock.unsqueeze(-1), clean_ref_f, x_nxt + (1.0 - t_nxt) * v_eff)
                x0_c_next, x0_u_next = x0_c2, x0_u2

            # Single-ODE Coarse-to-Fine KKT Projection on x0_hat with noise-preserving recombination!
            if sbf_projector is not None and scene_obj is not None and t_nxt > 1e-4:
                if 0.45 < t_nxt <= 0.75:
                    # Phase 1: Root-only clearance routing (V1_root + V4_root) with tau-inflated radius
                    tr0, r60, cp0 = self.norm_cfg.decode(x0_hat)
                    r_eff = 0.28 + 0.15 * t_nxt
                    tr_proj, modified = sbf_projector.project_macro_trajectory(
                        tr0,
                        scene_obj,
                        hard_lock=lock,
                        spatial_pins=spatial_pins,
                        obs_precision=obs_prec,
                        attention_mode=attention_mode,
                        body_clearance_m=r_eff,
                        num_steps=3,
                        alpha=0.70,
                    )
                    if modified:
                        beta = _smoothstep(0.75, 0.50, t_nxt)
                        tr_blend = tr0 + beta * (tr_proj - tr0)
                        x0_proj = self.norm_cfg.encode(tr_blend, r60, cp0).float()
                        x0_hat = torch.where(lock.unsqueeze(-1), clean_ref_f, x0_proj)
                        x_nxt = (1.0 - t_nxt) * x0_hat + t_nxt * x1_hat
                        x_nxt = torch.where(lock.unsqueeze(-1), clean_ref_f, x_nxt)
                        x0_c_next = x0_hat
                        diag_info["kkt_root_steps"] += 1
                elif t_nxt <= 0.45 and rest_j is not None and caps is not None:
                    # Phase 2 (0.25..0.45): Whole-body V1+V2+V4; Phase 3 (0..0.25): Full V1+V2+V3+V4
                    tr0, r60, cp0 = self.norm_cfg.decode(x0_hat)
                    r60_safe = safe_rot6d_for_fk(r60, eps=1e-3)
                    cg_use = (
                        decode_hysteresis_contact_graph(cp0, base_contact_graph=cg_base, hard_lock=lock)
                        if t_nxt <= 0.25
                        else None
                    )
                    ct, cr, diag = sbf_projector.project_step(
                        tr0,
                        r60_safe,
                        rest_j,
                        caps,
                        scene_obj,
                        hard_lock=lock,
                        contact_graph=cg_use,
                        spatial_pins=spatial_pins,
                        obs_precision=obs_prec,
                        alpha=sbf_projector.alpha_for_tau(t_nxt),
                        attention_mode=attention_mode,
                        use_stance_anchors=(t_nxt <= 0.25),
                    )
                    if diag.mfcq_relaxed:
                        diag_info["mfcq_relaxed"] = True
                    if diag.corr_transl_max_m > 1e-8 or diag.corr_rot_max_rad > 1e-8:
                        tr_p, r6_p = sbf_projector.apply_correction(tr0, r60_safe, ct, cr, hard_lock=lock)
                        x0_proj = self.norm_cfg.encode(tr_p, r6_p, cp0).float()
                        x0_hat = torch.where(lock.unsqueeze(-1), clean_ref_f, x0_proj)
                        x_nxt = (1.0 - t_nxt) * x0_hat + t_nxt * x1_hat
                        x_nxt = torch.where(lock.unsqueeze(-1), clean_ref_f, x_nxt)
                        x0_c_next = x0_hat
                        diag_info["kkt_body_steps"] += 1

            x = x_nxt
            if per_branch_self_cond:
                x0_sc_c = x0_c_next.detach()
                x0_sc_u = x0_u_next.detach()
            else:
                x0_sc_c = x0_hat.detach()
                x0_sc_u = x0_hat.detach()

        # Project clean 6D rotations onto SO(3) in FP32 for exact orthonormal output
        tr_out, r6_out, cp_out = self.norm_cfg.decode(x)
        r6_out_so3 = matrix_to_rot6d_fp32(rot6d_to_matrix_fp32(safe_rot6d_for_fk(r6_out, eps=1e-4)))
        x = torch.where(lock.unsqueeze(-1), clean_ref_f, self.norm_cfg.encode(tr_out, r6_out_so3, cp_out).float())

        # Terminal tau=0 whole-body KKT polish + MFCQ diagnostics
        if sbf_projector is not None and scene_obj is not None and rest_j is not None and caps is not None:
            tr_f, r6_f, cp_f = self.norm_cfg.decode(x)
            r6_f_safe = safe_rot6d_for_fk(r6_f, eps=1e-3)
            cg_final = decode_hysteresis_contact_graph(cp_f, base_contact_graph=cg_base, hard_lock=lock)
            tr_pol, r6_pol, hist = sbf_projector.polish_trajectory(
                tr_f,
                r6_f_safe,
                rest_j,
                caps,
                scene_obj,
                hard_lock=lock,
                contact_graph=cg_final,
                spatial_pins=spatial_pins,
                obs_precision=obs_prec,
                attention_mode=attention_mode,
            )
            if hist:
                diag_info["final_v_env"] = hist[-1].v_env
                diag_info["final_v_col"] = hist[-1].v_col
                diag_info["final_v_slip"] = hist[-1].v_slip
                diag_info["final_v_pin"] = hist[-1].v_pin
                if any(h.mfcq_relaxed for h in hist):
                    diag_info["mfcq_relaxed"] = True
            x = self.norm_cfg.encode(tr_pol, r6_pol, cp_f).float()
            x = torch.where(lock.unsqueeze(-1), clean_ref_f, x)
            if sbf_context is not None:
                sbf_context["out_transl"] = tr_pol
                sbf_context["out_body_rot6d"] = r6_pol
                sbf_context["out_contact_graph"] = cg_final

        x = x.to(dtype)

        hands_out: Tensor | None = None
        if predict_hands:
            tau0 = torch.zeros((b, n_a, t_len), device=device, dtype=dtype)
            _, _, hands_out = self.forward(
                x,
                tau0,
                hard_lock=lock,
                target_mask=tmask,
                morph_feat=morph_feat,
                rest_joints=rest_j,
                x0_self_cond=x if use_self_cond else None,
                env_feat=_query_ego(x) if scene_obj is not None else env_feat,
                obs_feat=obs_feat,
                text_tokens=text_tokens,
                text_mask=text_mask,
                scene_boxes=scene_boxes,
                scene_boxes_mask=scene_boxes_mask,
                scene_status=scene_status,
                obs_precision=obs_prec,
                attention_mode=attention_mode,
                predict_hands=True,
            )

        return x, hands_out, diag_info
