"""Stage 1: MacroFlowDiT — Joint Multi-Actor Root + Dynamic Object SE(3) + Contact Graph Flow Matching.

Presets:
- `diagnostic` (~24M params): d=512, L=8, heads=8 (Milestone 0 Experiments A/B/C on 4090/A100/Colab)
- `target`     (~90M params): d=768, L=12, heads=12 (Milestone 1 G4 full scale)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor, nn

from g2h.kora2_runtime.geometry.human_kinematics import rot6d_to_matrix_fp32
from g2h.kora2_runtime.models.boundary_bridge import build_boundary_anchor_base
from g2h.kora2_runtime.models.hybrid_dit import AttentionMode, HybridSTDiTBackbone
from g2h.kora2_runtime.models.sobolev_bridge import (
    GSBFM_KINEMATIC_STIFFNESS,
    KINEMATIC_H2_STIFFNESS,
    KINEMATIC_STIFFNESS,
    MACRO_CHANNEL_GROUPS,
    MACRO_GSBFM_CHANNEL_GROUPS,
    MACRO_PHYS_CHANNEL_GROUPS,
    SobolevBridge,
    precision_to_rho,
)


# Macro actor state vector per frame:
#   transl(3) + root_lin_vel(3) + root_rot6d(6) + root_ang_vel(3) + contact_probs(10) = 25D
# (compact, directly decodable into transl + root_rot6d + 10-site contact logits)
MACRO_STATE_DIM = 25
OBJECT_MACRO_DIM = 15   # pos(3) + rot6d(6) + lin_vel(3) + ang_vel(3)
MORPH_DIM = 153         # 51 relative rest bone vectors * 3
ENV_FEAT_DIM = 144      # dual-scale 8x8*(height+walk)*2 = 256 or compact; configurable!


@dataclass(frozen=True)
class MacroFlowConfig:
    d_model: int = 512
    num_layers: int = 8
    num_heads: int = 8
    d_ff: int = 1536
    cross_entity_every: int = 2
    text_in_dim: int = 256
    env_in_dim: int = 272   # CompiledScene.extract_ego_env_features_torch(grid_n=8) -> 2*64*2 + 16 = 272
    obs_in_dim: int = 67    # 22*3 (u_norm, v_norm, vis/sigma) + cam_conf(1)
    chunk_size: int = 30

    @classmethod
    def diagnostic(cls, text_in_dim: int = 256) -> "MacroFlowConfig":
        """~26M-param Milestone 0 diagnostic preset (AdaLN-Single)."""
        return cls(
            d_model=448,
            num_layers=8,
            num_heads=7,
            d_ff=1152,
            cross_entity_every=2,
            text_in_dim=text_in_dim,
        )

    @classmethod
    def target(cls, text_in_dim: int = 2560) -> "MacroFlowConfig":
        """~95M-param Milestone 1 G4 preset (Qwen3-Embedding-4B dim=2560)."""
        return cls(
            d_model=768,
            num_layers=10,
            num_heads=12,
            d_ff=2048,
            cross_entity_every=3,
            text_in_dim=text_in_dim,
        )


class MacroFlowDiT(nn.Module):
    """Stage 1 Flow Matching DiT predicting velocity fields for actors' macro states & dynamic objects."""

    def __init__(self, cfg: MacroFlowConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or MacroFlowConfig.diagnostic()
        d = self.cfg.d_model
        # Separate input encoders for actors vs dynamic objects -> unified entity token space
        # Actor input: noisy_macro(25) + cond_flags(2: hard_lock, target_mask) + env_feat + obs_feat
        self.actor_in = nn.Linear(MACRO_STATE_DIM + 2 + self.cfg.env_in_dim + self.cfg.obs_in_dim, d)
        self.actor_morph_proj = nn.Linear(MORPH_DIM, d)
        self.actor_type_emb = nn.Parameter(torch.randn(1, 1, 1, d) * 0.02)

        # Object input: noisy_obj(15) + cond_flags(2) + obb_extents(3) + bps64_flat(192) = 212
        self.object_in = nn.Linear(OBJECT_MACRO_DIM + 2 + 3 + 64 * 3, d)
        self.object_type_emb = nn.Parameter(torch.randn(1, 1, 1, d) * 0.02)

        self.backbone = HybridSTDiTBackbone(
            d_model=d,
            num_layers=self.cfg.num_layers,
            num_heads=self.cfg.num_heads,
            d_ff=self.cfg.d_ff,
            cross_entity_every=self.cfg.cross_entity_every,
            text_in_dim=self.cfg.text_in_dim,
        )
        self.actor_head = nn.Linear(d, MACRO_STATE_DIM)
        self.object_head = nn.Linear(d, OBJECT_MACRO_DIM)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        actor_x_t: Tensor,
        tau_actor: Tensor,
        *,
        hard_lock: Tensor,
        target_mask: Tensor,
        morph_feat: Tensor,
        env_feat: Tensor | None = None,
        obs_feat: Tensor | None = None,
        text_tokens: Tensor | None = None,
        text_mask: Tensor | None = None,
        object_x_t: Tensor | None = None,
        tau_object: Tensor | None = None,
        object_hard_lock: Tensor | None = None,
        object_geom_feat: Tensor | None = None,
        obs_precision: Tensor | None = None,
        attention_mode: AttentionMode = "streaming_causal",
    ) -> tuple[Tensor, Tensor | None]:
        """Predict Rectified Flow velocity v = x_1 - x_0 (noise - data) for actors and optional objects.

        Args:
            actor_x_t:     [B, N_A, T, 25]
            tau_actor:     [B, N_A, T] in [0, 1] (0 on hard_lock/clean evidence, >0 on noisy targets)
            hard_lock:     bool [B, N_A, T]
            target_mask:   bool [B, N_A, T]
            morph_feat:    [B, N_A, 153] per-actor bone vectors
            env_feat:      optional [B, N_A, T, env_in_dim]
            obs_feat:      optional [B, N_A, T, obs_in_dim]
            obs_precision: optional [B, N_A, T] continuous precision lambda >= 0 (unified into rho = lam/(1+lam))
        """
        b, n_a, t_len, _ = actor_x_t.shape
        device, dtype = actor_x_t.device, actor_x_t.dtype
        env = env_feat.to(dtype) if env_feat is not None else torch.zeros((b, n_a, t_len, self.cfg.env_in_dim), device=device, dtype=dtype)
        obs = obs_feat.to(dtype) if obs_feat is not None else torch.zeros((b, n_a, t_len, self.cfg.obs_in_dim), device=device, dtype=dtype)
        if obs_precision is not None:
            rho = precision_to_rho(hard_lock, obs_precision).to(dtype)
            flags = torch.stack((rho, 1.0 - rho), dim=-1)
        else:
            flags = torch.stack((hard_lock.to(dtype), target_mask.to(dtype)), dim=-1)

        a_tok = self.actor_in(torch.cat((actor_x_t, flags, env, obs), dim=-1))
        a_tok = a_tok + self.actor_morph_proj(morph_feat.to(dtype)).unsqueeze(2) + self.actor_type_emb
        a_pos = actor_x_t[..., :3]  # approximate entity world position for spatial relational bias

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
            o_tok = self.object_in(torch.cat((object_x_t, o_flags, o_geom), dim=-1)) + self.object_type_emb
            tokens = torch.cat((a_tok, o_tok), dim=1)
            tau_all = torch.cat((tau_actor, tau_object), dim=1)
            pos_all = torch.cat((a_pos, object_x_t[..., :3]), dim=1)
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
        )
        v_actor = self.actor_head(h[:, :n_a])
        v_obj = self.object_head(h[:, n_a:]) if has_obj else None
        return v_actor, v_obj

    @torch.no_grad()
    def sample(
        self,
        clean_actor_ref: Tensor,
        hard_lock: Tensor,
        target_mask: Tensor,
        morph_feat: Tensor,
        *,
        env_feat: Tensor | None = None,
        obs_feat: Tensor | None = None,
        text_tokens: Tensor | None = None,
        text_mask: Tensor | None = None,
        clean_object_ref: Tensor | None = None,
        object_hard_lock: Tensor | None = None,
        object_geom_feat: Tensor | None = None,
        obs_precision: Tensor | None = None,
        attention_mode: AttentionMode = "streaming_causal",
        num_steps: int = 16,
        cfg_scale: float = 1.0,
        bridge_mode: Literal["hermite", "sobolev", "sobolev_whitened", "g_sbfm", "g_sbfm_uncorr", "none"] = "hermite",
        sobolev_bridge: SobolevBridge | None = None,
        sobolev_noise_scale: float = 1.0,
        sobolev_gate_kappa: float = 2.5,
        sbf_projector: Any | None = None,
        sbf_context: dict[str, Any] | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Integrate Rectified Flow (2nd-order Heun ODE) from tau=1 -> 0.

        Supports `bridge_mode`:
          - 'g_sbfm':           Generalized Correlated Physical-Space Sobolev-GMRF Bridge (H_FF = A_FF + Lambda_obs)
          - 'g_sbfm_uncorr':    Ablation arm: physical-space G-SBFM with uncorrelated white noise
          - 'sobolev':          Legacy v1.3-v1.5 floored Marginal-Sobolev Bridge
          - 'sobolev_whitened': Legacy v1.2 Cholesky-whitened Sobolev Bridge (ablation arm)
          - 'hermite':          Legacy C^1 boundary-anchored residual bridge (v1.0/v1.1 checkpoints)
          - 'none':             Unbridged Euclidean FM (ablation baseline)
        """
        b, n_a, t_len, _ = clean_actor_ref.shape
        device, dtype = clean_actor_ref.device, clean_actor_ref.dtype

        use_gsbfm = bridge_mode in ("g_sbfm", "g_sbfm_uncorr")
        use_sobolev_phys = bridge_mode == "sobolev"
        use_sobolev_white = bridge_mode == "sobolev_whitened"
        g_seam_a: Tensor | None = None
        g_seam_o: Tensor | None = None

        if use_gsbfm:
            s_bridge_a = sobolev_bridge or SobolevBridge(channel_groups=MACRO_GSBFM_CHANNEL_GROUPS)
            s_bridge_o = SobolevBridge(stiffness=GSBFM_KINEMATIC_STIFFNESS)
            base_a = s_bridge_a.conditional_mean(clean_actor_ref, hard_lock, attention_mode, obs_precision=obs_precision)
            g_seam_a = s_bridge_a.boundary_gate(
                clean_actor_ref, hard_lock, attention_mode, obs_precision=obs_precision, kappa=sobolev_gate_kappa
            )
            w_seam_a = g_seam_a
            if bridge_mode == "g_sbfm":
                eps_a = s_bridge_a.sample_prior_noise(
                    clean_actor_ref,
                    hard_lock,
                    attention_mode,
                    obs_precision=obs_precision,
                    noise_scale=sobolev_noise_scale,
                    generator=generator,
                )
            else:
                w_ex_a = s_bridge_a.exact_marginal_std(
                    clean_actor_ref, hard_lock, attention_mode, obs_precision=obs_precision
                ) * float(sobolev_noise_scale)
                z_a = torch.randn(clean_actor_ref.shape, device=device, dtype=dtype, generator=generator)
                eps_a = torch.where(hard_lock.unsqueeze(-1), torch.zeros_like(z_a), w_ex_a * z_a)
            r_a = torch.where(hard_lock.unsqueeze(-1), clean_actor_ref, base_a + eps_a)
        elif use_sobolev_phys:
            s_bridge_a = sobolev_bridge or SobolevBridge(channel_groups=MACRO_PHYS_CHANNEL_GROUPS)
            s_bridge_o = SobolevBridge(stiffness=KINEMATIC_H2_STIFFNESS)
            base_a = s_bridge_a.conditional_mean(clean_actor_ref, hard_lock, attention_mode)
            w_seam_a = s_bridge_a.marginal_std(clean_actor_ref, hard_lock, attention_mode) * float(sobolev_noise_scale)
            r_a = torch.randn(clean_actor_ref.shape, device=device, dtype=dtype, generator=generator)
        elif use_sobolev_white:
            s_bridge_a = sobolev_bridge or SobolevBridge(channel_groups=MACRO_CHANNEL_GROUPS)
            s_bridge_o = SobolevBridge(stiffness=KINEMATIC_STIFFNESS)
            base_a = s_bridge_a.conditional_mean(clean_actor_ref, hard_lock, attention_mode)
            w_seam_a = torch.ones((b, n_a, t_len, 1), device=device, dtype=dtype)
            r_a = torch.randn(clean_actor_ref.shape, device=device, dtype=dtype, generator=generator)
        elif bridge_mode == "none":
            s_bridge_a = sobolev_bridge or SobolevBridge(channel_groups=MACRO_PHYS_CHANNEL_GROUPS)
            s_bridge_o = SobolevBridge(stiffness=KINEMATIC_H2_STIFFNESS)
            base_a = torch.where(hard_lock.unsqueeze(-1), clean_actor_ref, torch.zeros_like(clean_actor_ref))
            w_seam_a = torch.where(hard_lock.unsqueeze(-1), torch.zeros((b, n_a, t_len, 1), device=device, dtype=dtype), torch.ones((b, n_a, t_len, 1), device=device, dtype=dtype))
            r_a = torch.randn(clean_actor_ref.shape, device=device, dtype=dtype, generator=generator)
        else:
            s_bridge_a = sobolev_bridge or SobolevBridge(channel_groups=MACRO_PHYS_CHANNEL_GROUPS)
            s_bridge_o = SobolevBridge(stiffness=KINEMATIC_H2_STIFFNESS)
            base_a, w_seam_a = build_boundary_anchor_base(clean_actor_ref, hard_lock, attention_mode)
            r_a = torch.randn(clean_actor_ref.shape, device=device, dtype=dtype, generator=generator)

        if not use_gsbfm:
            r_a = torch.where(hard_lock.unsqueeze(-1), torch.zeros_like(r_a), r_a)

        has_obj = clean_object_ref is not None and clean_object_ref.shape[1] > 0
        r_o: Tensor | None = None
        base_o: Tensor | None = None
        w_seam_o: Tensor | None = None
        if has_obj:
            assert clean_object_ref is not None
            o_lock = (
                object_hard_lock
                if object_hard_lock is not None
                else torch.zeros(clean_object_ref.shape[:3], device=device, dtype=torch.bool)
            )
            if use_gsbfm:
                base_o = s_bridge_o.conditional_mean(clean_object_ref, o_lock, attention_mode)
                g_seam_o = s_bridge_o.boundary_gate(clean_object_ref, o_lock, attention_mode, kappa=sobolev_gate_kappa)
                w_seam_o = g_seam_o
                if bridge_mode == "g_sbfm":
                    eps_o = s_bridge_o.sample_prior_noise(
                        clean_object_ref, o_lock, attention_mode, noise_scale=sobolev_noise_scale, generator=generator
                    )
                else:
                    w_ex_o = s_bridge_o.exact_marginal_std(clean_object_ref, o_lock, attention_mode) * float(sobolev_noise_scale)
                    z_o = torch.randn(clean_object_ref.shape, device=device, dtype=dtype, generator=generator)
                    eps_o = torch.where(o_lock.unsqueeze(-1), torch.zeros_like(z_o), w_ex_o * z_o)
                r_o = torch.where(o_lock.unsqueeze(-1), clean_object_ref, base_o + eps_o)
            elif use_sobolev_phys:
                base_o = s_bridge_o.conditional_mean(clean_object_ref, o_lock, attention_mode)
                w_seam_o = s_bridge_o.marginal_std(clean_object_ref, o_lock, attention_mode) * float(sobolev_noise_scale)
                r_o = torch.randn(clean_object_ref.shape, device=device, dtype=dtype, generator=generator)
            elif use_sobolev_white:
                base_o = s_bridge_o.conditional_mean(clean_object_ref, o_lock, attention_mode)
                w_seam_o = torch.ones((*clean_object_ref.shape[:3], 1), device=device, dtype=dtype)
                r_o = torch.randn(clean_object_ref.shape, device=device, dtype=dtype, generator=generator)
            elif bridge_mode == "none":
                base_o = torch.where(o_lock.unsqueeze(-1), clean_object_ref, torch.zeros_like(clean_object_ref))
                w_seam_o = torch.where(o_lock.unsqueeze(-1), torch.zeros((*clean_object_ref.shape[:3], 1), device=device, dtype=dtype), torch.ones((*clean_object_ref.shape[:3], 1), device=device, dtype=dtype))
                r_o = torch.randn(clean_object_ref.shape, device=device, dtype=dtype, generator=generator)
            else:
                base_o, w_seam_o = build_boundary_anchor_base(clean_object_ref, o_lock, attention_mode)
                r_o = torch.randn(clean_object_ref.shape, device=device, dtype=dtype, generator=generator)
            if not use_gsbfm:
                r_o = torch.where(o_lock.unsqueeze(-1), torch.zeros_like(r_o), r_o)
        else:
            o_lock = None

        def _to_phys(ra: Tensor, ro: Tensor | None) -> tuple[Tensor, Tensor | None]:
            if use_gsbfm:
                xa = torch.where(hard_lock.unsqueeze(-1), clean_actor_ref, ra)
                xo = (
                    torch.where(o_lock.unsqueeze(-1), clean_object_ref, ro)
                    if (has_obj and ro is not None and o_lock is not None and clean_object_ref is not None)
                    else None
                )
            elif use_sobolev_white:
                xa = s_bridge_a.unwhiten(ra, base_a, hard_lock, attention_mode, clean_ref=clean_actor_ref)
                xo = (
                    s_bridge_o.unwhiten(ro, base_o, o_lock, attention_mode, clean_ref=clean_object_ref)
                    if (has_obj and ro is not None and base_o is not None and o_lock is not None)
                    else None
                )
            else:
                xa = torch.where(hard_lock.unsqueeze(-1), clean_actor_ref, base_a + w_seam_a * ra)
                xo = (
                    torch.where(o_lock.unsqueeze(-1), clean_object_ref, base_o + w_seam_o * ro)
                    if (has_obj and ro is not None and base_o is not None and w_seam_o is not None and o_lock is not None and clean_object_ref is not None)
                    else None
                )
            return xa, xo

        def _eval_v(ra: Tensor, ro: Tensor | None, t_val: float) -> tuple[Tensor, Tensor | None]:
            xa, xo = _to_phys(ra, ro)
            tau_a = torch.where(hard_lock, torch.zeros((b, n_a, t_len), device=device), torch.full((b, n_a, t_len), t_val, device=device))
            tau_o = (
                torch.where(o_lock, torch.zeros_like(o_lock, dtype=torch.float32), torch.full_like(o_lock, t_val, dtype=torch.float32))
                if has_obj and o_lock is not None
                else None
            )
            v_cond_a, v_cond_o = self.forward(
                xa,
                tau_a,
                hard_lock=hard_lock,
                target_mask=target_mask,
                morph_feat=morph_feat,
                env_feat=env_feat,
                obs_feat=obs_feat,
                text_tokens=text_tokens,
                text_mask=text_mask,
                object_x_t=xo,
                tau_object=tau_o,
                object_hard_lock=o_lock,
                object_geom_feat=object_geom_feat,
                obs_precision=obs_precision,
                attention_mode=attention_mode,
            )
            if abs(float(cfg_scale) - 1.0) > 1e-4 and text_tokens is not None:
                v_unc_a, v_unc_o = self.forward(
                    xa,
                    tau_a,
                    hard_lock=hard_lock,
                    target_mask=target_mask,
                    morph_feat=morph_feat,
                    env_feat=env_feat,
                    obs_feat=obs_feat,
                    text_tokens=None,
                    text_mask=None,
                    object_x_t=xo,
                    tau_object=tau_o,
                    object_hard_lock=o_lock,
                    object_geom_feat=object_geom_feat,
                    obs_precision=obs_precision,
                    attention_mode=attention_mode,
                )
                v_cond_a = v_unc_a + float(cfg_scale) * (v_cond_a - v_unc_a)
                if v_cond_o is not None and v_unc_o is not None:
                    v_cond_o = v_unc_o + float(cfg_scale) * (v_cond_o - v_unc_o)
            if use_gsbfm and g_seam_a is not None:
                v_cond_a = g_seam_a * v_cond_a
                if v_cond_o is not None and g_seam_o is not None:
                    v_cond_o = g_seam_o * v_cond_o
            return v_cond_a, v_cond_o

        lock_fill_a = clean_actor_ref if use_gsbfm else torch.zeros_like(r_a)
        lock_fill_o = (clean_object_ref if use_gsbfm else torch.zeros_like(r_o)) if (has_obj and r_o is not None and clean_object_ref is not None) else None

        taus = torch.linspace(1.0, 0.0, num_steps + 1, device=device, dtype=torch.float32)
        for step_idx in range(num_steps):
            t_cur = float(taus[step_idx].item())
            t_next = float(taus[step_idx + 1].item())
            dt = t_next - t_cur  # negative step 1 -> 0

            v1_a, v1_o = _eval_v(r_a, r_o, t_cur)
            ra_pred = torch.where(hard_lock.unsqueeze(-1), lock_fill_a, r_a + dt * v1_a)
            ro_pred = (
                torch.where(o_lock.unsqueeze(-1), lock_fill_o, r_o + dt * v1_o)
                if (has_obj and r_o is not None and v1_o is not None and o_lock is not None and lock_fill_o is not None)
                else None
            )
            if step_idx < num_steps - 1:
                v2_a, v2_o = _eval_v(ra_pred, ro_pred, t_next)
                r_a = r_a + 0.5 * dt * (v1_a + v2_a)
                if has_obj and r_o is not None and v1_o is not None and v2_o is not None:
                    r_o = r_o + 0.5 * dt * (v1_o + v2_o)
            else:
                r_a = ra_pred
                r_o = ro_pred
            r_a = torch.where(hard_lock.unsqueeze(-1), lock_fill_a, r_a)
            if has_obj and r_o is not None and o_lock is not None and lock_fill_o is not None:
                r_o = torch.where(o_lock.unsqueeze(-1), lock_fill_o, r_o)

            # Hierarchical Stage-1 Macro In-Flow SBF Projection (obstacles V1_macro & pelvis pins V4_macro)
            if (
                use_gsbfm
                and sbf_projector is not None
                and sbf_context is not None
                and t_next <= float(sbf_projector.cfg.tau_start)
                and hasattr(sbf_projector, "project_macro_trajectory")
            ):
                r_x0_m = r_a if (step_idx == num_steps - 1) else torch.where(hard_lock.unsqueeze(-1), lock_fill_a, r_a - t_next * v1_a)
                tr_proj, changed = sbf_projector.project_macro_trajectory(
                    r_x0_m[..., :3],
                    sbf_context["scene"],
                    hard_lock=hard_lock,
                    spatial_pins=sbf_context.get("spatial_pins"),
                    obs_precision=sbf_context.get("obs_precision", obs_precision),
                    attention_mode=attention_mode,
                    num_steps=2,
                    alpha=sbf_projector.alpha_for_tau(t_next),
                )
                if changed:
                    delta_tr = tr_proj - r_x0_m[..., :3]
                    r_a = r_a.clone()
                    r_a[..., :3] = r_a[..., :3] + delta_tr
                    r_a = torch.where(hard_lock.unsqueeze(-1), lock_fill_a, r_a)

        x_a, x_o = _to_phys(r_a, r_o)
        # Terminal Stage-1 Macro KKT polish & consistent root linear velocity recomputation
        if (
            sbf_projector is not None
            and sbf_context is not None
            and hasattr(sbf_projector, "project_macro_trajectory")
        ):
            tr_pol, changed_p = sbf_projector.project_macro_trajectory(
                x_a[..., :3],
                sbf_context["scene"],
                hard_lock=hard_lock,
                spatial_pins=sbf_context.get("spatial_pins"),
                obs_precision=sbf_context.get("obs_precision", obs_precision),
                attention_mode=attention_mode,
                num_steps=8,
                alpha=0.85,
            )
            if changed_p:
                x_a = x_a.clone()
                x_a[..., :3] = torch.where(hard_lock.unsqueeze(-1), clean_actor_ref[..., :3], tr_pol)
                # Recompute consistent pelvis-local linear velocity on free frames
                if t_len >= 2:
                    v_w = torch.zeros_like(x_a[..., :3])
                    v_w[:, :, 1:] = (x_a[:, :, 1:, :3] - x_a[:, :, :-1, :3]) * 30.0
                    v_w[:, :, 0] = v_w[:, :, 1]
                    rm = rot6d_to_matrix_fp32(x_a[..., 6:12].float())
                    v_loc = torch.einsum("bntji,bntj->bnti", rm, v_w.float()).to(x_a.dtype)
                    x_a[..., 3:6] = torch.where(hard_lock.unsqueeze(-1), clean_actor_ref[..., 3:6], v_loc)
        return x_a, x_o
