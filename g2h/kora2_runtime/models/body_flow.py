"""Stage 2: BodyFlowDiT + MaskedHandHead — Full-Body Articulation conditioned on Macro, Morph & Evidence.

Presets:
- `diagnostic` (~56M params): d=640, L=12, heads=10 (combined with Macro 24M = ~80M total M0 prototype!)
- `target`     (~275M params): d=1024, L=18, heads=16 (combined with Macro 90M = ~365M total G4 model!)

Key Decision 3 & Experiment B details:
- Body-21 local 6D rotations (126D) + local 22-joint 3D positions (66D) = 192D core target.
- Independent `MaskedHandHead` predicts 30-joint hand 6D rotations (180D) conditioned on wrists +
  macro contacts + object context, with `has_hands_gt` loss masking.
- Conditions explicitly on Stage-1 Macro `[transl, root_lin_vel, root_rot6d, root_ang_vel, contacts]`,
  supporting Experiment B (`GT Macro` vs `Generated Macro` vs `Perturbed Macro`) out-of-the-box.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor, nn

from g2h.kora2_runtime.models.boundary_bridge import build_boundary_anchor_base
from g2h.kora2_runtime.models.hybrid_dit import AttentionMode, HybridSTDiTBackbone
from g2h.kora2_runtime.models.macro_flow import MACRO_STATE_DIM, MORPH_DIM, OBJECT_MACRO_DIM
from g2h.kora2_runtime.models.sobolev_bridge import (
    BODY_PHYS_STIFFNESS,
    BODY_STIFFNESS,
    GSBFM_BODY_STIFFNESS,
    SobolevBridge,
    precision_to_rho,
)
from g2h.kora2_runtime.schema.foundation_v2 import BODY_JOINTS, HAND_JOINTS


# Body state per actor per frame:
#   body21 local 6D rotations (21 * 6 = 126) + pelvis-local 22-joint 3D positions (22 * 3 = 66) = 192D
BODY_ROT_DIM = (BODY_JOINTS - 1) * 6  # 126
BODY_POS_DIM = BODY_JOINTS * 3        # 66
BODY_STATE_DIM = BODY_ROT_DIM + BODY_POS_DIM  # 192
HAND_ROT_DIM = HAND_JOINTS * 6        # 180


@dataclass(frozen=True)
class BodyFlowConfig:
    d_model: int = 640
    num_layers: int = 12
    num_heads: int = 10
    d_ff: int = 1792
    cross_entity_every: int = 3
    text_in_dim: int = 256
    env_in_dim: int = 272
    obs_in_dim: int = 67
    chunk_size: int = 30
    hand_d_model: int = 256
    hand_layers: int = 2

    @classmethod
    def diagnostic(cls, text_in_dim: int = 256) -> "BodyFlowConfig":
        """~54M-param Milestone 0 diagnostic preset (Macro 26M + Body 54M ~= 80M total)."""
        return cls(
            d_model=512,
            num_layers=12,
            num_heads=8,
            d_ff=1408,
            cross_entity_every=3,
            text_in_dim=text_in_dim,
            hand_d_model=256,
            hand_layers=2,
        )

    @classmethod
    def target(cls, text_in_dim: int = 2560) -> "BodyFlowConfig":
        """~280M-param Milestone 1 G4 preset (Macro 95M + Body 280M ~= 375M total)."""
        return cls(
            d_model=1024,
            num_layers=16,
            num_heads=16,
            d_ff=2816,
            cross_entity_every=3,
            text_in_dim=text_in_dim,
            hand_d_model=384,
            hand_layers=4,
        )


class MaskedHandHead(nn.Module):
    """Lightweight independent Hand-30 branch conditioned on Body latent + macro contacts."""

    def __init__(self, in_dim: int, d_hand: int = 256, num_layers: int = 2) -> None:
        super().__init__()
        self.proj_in = nn.Linear(in_dim, d_hand)
        enc = nn.TransformerEncoderLayer(
            d_model=d_hand,
            nhead=max(1, d_hand // 64),
            dim_feedforward=d_hand * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=num_layers)
        self.proj_out = nn.Linear(d_hand, HAND_ROT_DIM)
        # Initialize bias to identity 6D rotation [1,0,0,1,0,0] repeated 30 times
        nn.init.zeros_(self.proj_out.weight)
        id6 = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32).repeat(HAND_JOINTS)
        with torch.no_grad():
            self.proj_out.bias.copy_(id6)

    def forward(self, body_hidden: Tensor, macro_cond: Tensor) -> Tensor:
        """body_hidden: [B, N_A, T, D_body], macro_cond: [B, N_A, T, 25] -> [B, N_A, T, 180]."""
        b, n_a, t_len, _ = body_hidden.shape
        x = torch.cat((body_hidden, macro_cond), dim=-1).reshape(b * n_a, t_len, -1)
        h = self.encoder(self.proj_in(x))
        return self.proj_out(h).view(b, n_a, t_len, HAND_ROT_DIM)


class BodyFlowDiT(nn.Module):
    """Stage 2 Flow Matching DiT predicting full-body articulation conditioned on Stage-1 Macro."""

    def __init__(self, cfg: BodyFlowConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or BodyFlowConfig.diagnostic()
        d = self.cfg.d_model
        # Actor input: noisy_body(192) + macro_cond(25) + cond_flags(2) + env_feat + obs_feat
        self.actor_in = nn.Linear(BODY_STATE_DIM + MACRO_STATE_DIM + 2 + self.cfg.env_in_dim + self.cfg.obs_in_dim, d)
        self.actor_morph_proj = nn.Linear(MORPH_DIM, d)
        self.actor_type_emb = nn.Parameter(torch.randn(1, 1, 1, d) * 0.02)

        # Read-only dynamic object context tokens (from Stage 1) for cross-entity HOI awareness
        self.object_ctx_in = nn.Linear(OBJECT_MACRO_DIM + 3 + 64 * 3, d)
        self.object_type_emb = nn.Parameter(torch.randn(1, 1, 1, d) * 0.02)

        self.backbone = HybridSTDiTBackbone(
            d_model=d,
            num_layers=self.cfg.num_layers,
            num_heads=self.cfg.num_heads,
            d_ff=self.cfg.d_ff,
            cross_entity_every=self.cfg.cross_entity_every,
            text_in_dim=self.cfg.text_in_dim,
        )
        self.body_head = nn.Linear(d, BODY_STATE_DIM)
        self.hand_head = MaskedHandHead(
            in_dim=d + MACRO_STATE_DIM,
            d_hand=self.cfg.hand_d_model,
            num_layers=self.cfg.hand_layers,
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        body_x_t: Tensor,
        tau_actor: Tensor,
        macro_cond: Tensor,
        *,
        hard_lock: Tensor,
        target_mask: Tensor,
        morph_feat: Tensor,
        env_feat: Tensor | None = None,
        obs_feat: Tensor | None = None,
        text_tokens: Tensor | None = None,
        text_mask: Tensor | None = None,
        object_cond: Tensor | None = None,
        object_geom_feat: Tensor | None = None,
        obs_precision: Tensor | None = None,
        attention_mode: AttentionMode = "streaming_causal",
        predict_hands: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        """Predict Body-22 Rectified Flow velocity [B, N_A, T, 192] (+ optional Hand-30 [B, N_A, T, 180])."""
        b, n_a, t_len, _ = body_x_t.shape
        device, dtype = body_x_t.device, body_x_t.dtype
        env = env_feat.to(dtype) if env_feat is not None else torch.zeros((b, n_a, t_len, self.cfg.env_in_dim), device=device, dtype=dtype)
        obs = obs_feat.to(dtype) if obs_feat is not None else torch.zeros((b, n_a, t_len, self.cfg.obs_in_dim), device=device, dtype=dtype)
        if obs_precision is not None:
            rho = precision_to_rho(hard_lock, obs_precision).to(dtype)
            flags = torch.stack((rho, 1.0 - rho), dim=-1)
        else:
            flags = torch.stack((hard_lock.to(dtype), target_mask.to(dtype)), dim=-1)

        a_tok = self.actor_in(torch.cat((body_x_t, macro_cond.to(dtype), flags, env, obs), dim=-1))
        a_tok = a_tok + self.actor_morph_proj(morph_feat.to(dtype)).unsqueeze(2) + self.actor_type_emb
        a_pos = macro_cond[..., :3].to(dtype)

        has_obj = object_cond is not None and object_cond.shape[1] > 0
        if has_obj:
            assert object_cond is not None and object_geom_feat is not None
            n_e = int(object_cond.shape[1])
            o_geom = object_geom_feat.to(dtype).unsqueeze(2).expand(b, n_e, t_len, -1)
            o_tok = self.object_ctx_in(torch.cat((object_cond.to(dtype), o_geom), dim=-1)) + self.object_type_emb
            tokens = torch.cat((a_tok, o_tok), dim=1)
            tau_o = torch.zeros((b, n_e, t_len), device=device, dtype=tau_actor.dtype)
            tau_all = torch.cat((tau_actor, tau_o), dim=1)
            pos_all = torch.cat((a_pos, object_cond[..., :3].to(dtype)), dim=1)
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
        h_actor = h[:, :n_a]
        v_body = self.body_head(h_actor)
        hands = self.hand_head(h_actor, macro_cond.to(dtype)) if predict_hands else None
        return v_body, hands

    @torch.no_grad()
    def sample(
        self,
        clean_body_ref: Tensor,
        macro_cond: Tensor,
        hard_lock: Tensor,
        target_mask: Tensor,
        morph_feat: Tensor,
        *,
        env_feat: Tensor | None = None,
        obs_feat: Tensor | None = None,
        text_tokens: Tensor | None = None,
        text_mask: Tensor | None = None,
        object_cond: Tensor | None = None,
        object_geom_feat: Tensor | None = None,
        obs_precision: Tensor | None = None,
        attention_mode: AttentionMode = "streaming_causal",
        num_steps: int = 16,
        cfg_scale: float = 1.0,
        predict_hands: bool = False,
        bridge_mode: Literal["hermite", "sobolev", "sobolev_whitened", "g_sbfm", "g_sbfm_uncorr", "none"] = "hermite",
        sobolev_bridge: SobolevBridge | None = None,
        sobolev_noise_scale: float = 1.0,
        sobolev_gate_kappa: float = 2.5,
        sbf_projector: Any | None = None,
        sbf_context: dict[str, Any] | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Integrate Rectified Flow (2nd-order Heun ODE) from tau=1 -> 0.

        Supports `bridge_mode` ('g_sbfm' | 'g_sbfm_uncorr' | 'sobolev' | 'sobolev_whitened' | 'hermite' | 'none')
        and optional In-Flow 0-parameter mxm KKT Sobolev-Barrier projection (`sbf_projector` + `sbf_context`).
        """
        b, n_a, t_len, _ = clean_body_ref.shape
        device, dtype = clean_body_ref.device, clean_body_ref.dtype

        use_gsbfm = bridge_mode in ("g_sbfm", "g_sbfm_uncorr")
        use_sobolev_phys = bridge_mode == "sobolev"
        use_sobolev_white = bridge_mode == "sobolev_whitened"
        g_seam_b: Tensor | None = None

        if use_gsbfm:
            s_bridge = sobolev_bridge or SobolevBridge(stiffness=GSBFM_BODY_STIFFNESS)
            base_b = s_bridge.conditional_mean(clean_body_ref, hard_lock, attention_mode, obs_precision=obs_precision)
            g_seam_b = s_bridge.boundary_gate(
                clean_body_ref, hard_lock, attention_mode, obs_precision=obs_precision, kappa=sobolev_gate_kappa
            )
            w_seam_b = g_seam_b
            if bridge_mode == "g_sbfm":
                eps_b = s_bridge.sample_prior_noise(
                    clean_body_ref,
                    hard_lock,
                    attention_mode,
                    obs_precision=obs_precision,
                    noise_scale=sobolev_noise_scale,
                    generator=generator,
                )
            else:
                w_ex_b = s_bridge.exact_marginal_std(
                    clean_body_ref, hard_lock, attention_mode, obs_precision=obs_precision
                ) * float(sobolev_noise_scale)
                z_b = torch.randn(clean_body_ref.shape, device=device, dtype=dtype, generator=generator)
                eps_b = torch.where(hard_lock.unsqueeze(-1), torch.zeros_like(z_b), w_ex_b * z_b)
            r = torch.where(hard_lock.unsqueeze(-1), clean_body_ref, base_b + eps_b)
        elif use_sobolev_phys:
            s_bridge = sobolev_bridge or SobolevBridge(stiffness=BODY_PHYS_STIFFNESS)
            base_b = s_bridge.conditional_mean(clean_body_ref, hard_lock, attention_mode)
            w_seam_b = s_bridge.marginal_std(clean_body_ref, hard_lock, attention_mode) * float(sobolev_noise_scale)
            r = torch.randn(clean_body_ref.shape, device=device, dtype=dtype, generator=generator)
        elif use_sobolev_white:
            s_bridge = sobolev_bridge or SobolevBridge(stiffness=BODY_STIFFNESS)
            base_b = s_bridge.conditional_mean(clean_body_ref, hard_lock, attention_mode)
            w_seam_b = torch.ones((b, n_a, t_len, 1), device=device, dtype=dtype)
            r = torch.randn(clean_body_ref.shape, device=device, dtype=dtype, generator=generator)
        elif bridge_mode == "none":
            s_bridge = sobolev_bridge or SobolevBridge(stiffness=BODY_PHYS_STIFFNESS)
            base_b = torch.where(hard_lock.unsqueeze(-1), clean_body_ref, torch.zeros_like(clean_body_ref))
            w_seam_b = torch.where(
                hard_lock.unsqueeze(-1),
                torch.zeros((b, n_a, t_len, 1), device=device, dtype=dtype),
                torch.ones((b, n_a, t_len, 1), device=device, dtype=dtype),
            )
            r = torch.randn(clean_body_ref.shape, device=device, dtype=dtype, generator=generator)
        else:
            s_bridge = sobolev_bridge or SobolevBridge(stiffness=BODY_PHYS_STIFFNESS)
            base_b, w_seam_b = build_boundary_anchor_base(clean_body_ref, hard_lock, attention_mode)
            r = torch.randn(clean_body_ref.shape, device=device, dtype=dtype, generator=generator)

        if not use_gsbfm:
            r = torch.where(hard_lock.unsqueeze(-1), torch.zeros_like(r), r)

        def _to_phys(r_cur: Tensor) -> Tensor:
            if use_gsbfm:
                return torch.where(hard_lock.unsqueeze(-1), clean_body_ref, r_cur)
            if use_sobolev_white:
                return s_bridge.unwhiten(r_cur, base_b, hard_lock, attention_mode, clean_ref=clean_body_ref)
            return torch.where(hard_lock.unsqueeze(-1), clean_body_ref, base_b + w_seam_b * r_cur)

        # Optional In-Flow SBF state (composes SBF root offset cleanly with learned body[..., 126:129] delta)
        use_sbf = sbf_projector is not None and sbf_context is not None
        sbf_tr_offset = torch.zeros_like(macro_cond[..., :3]) if use_sbf else None
        root_r6_cur = macro_cond[..., 6:12].clone() if use_sbf else None
        sbf_history: list[Any] = []

        def _body_root_delta(x_phys: Tensor) -> Tensor:
            return 0.12 * torch.tanh(x_phys[..., BODY_ROT_DIM : BODY_ROT_DIM + 3].float() / 1.2)

        def _eval_v(r_cur: Tensor, t_val: float, with_hands: bool = False) -> tuple[Tensor, Tensor | None]:
            x_cur = _to_phys(r_cur)
            tau_a = torch.where(
                hard_lock,
                torch.zeros((b, n_a, t_len), device=device),
                torch.full((b, n_a, t_len), t_val, device=device),
            )
            mc = macro_cond
            if use_sbf and sbf_tr_offset is not None and root_r6_cur is not None:
                mc = macro_cond.clone()
                mc[..., :3] = (macro_cond[..., :3] + sbf_tr_offset).to(mc.dtype)
                mc[..., 6:12] = root_r6_cur.to(mc.dtype)
            v_cond, hands = self.forward(
                x_cur,
                tau_a,
                mc,
                hard_lock=hard_lock,
                target_mask=target_mask,
                morph_feat=morph_feat,
                env_feat=env_feat,
                obs_feat=obs_feat,
                text_tokens=text_tokens,
                text_mask=text_mask,
                object_cond=object_cond,
                object_geom_feat=object_geom_feat,
                obs_precision=obs_precision,
                attention_mode=attention_mode,
                predict_hands=with_hands,
            )
            if abs(float(cfg_scale) - 1.0) > 1e-4 and text_tokens is not None:
                v_unc, _ = self.forward(
                    x_cur,
                    tau_a,
                    mc,
                    hard_lock=hard_lock,
                    target_mask=target_mask,
                    morph_feat=morph_feat,
                    env_feat=env_feat,
                    obs_feat=obs_feat,
                    text_tokens=None,
                    text_mask=None,
                    object_cond=object_cond,
                    object_geom_feat=object_geom_feat,
                    obs_precision=obs_precision,
                    attention_mode=attention_mode,
                    predict_hands=False,
                )
                v_cond = v_unc + float(cfg_scale) * (v_cond - v_unc)
            if use_gsbfm and g_seam_b is not None:
                v_cond = g_seam_b * v_cond
            return v_cond, hands

        lock_fill = clean_body_ref if use_gsbfm else torch.zeros_like(r)
        taus = torch.linspace(1.0, 0.0, num_steps + 1, device=device, dtype=torch.float32)
        hands_out: Tensor | None = None
        for step_idx in range(num_steps):
            t_cur = float(taus[step_idx].item())
            t_next = float(taus[step_idx + 1].item())
            dt = t_next - t_cur
            is_last = step_idx == (num_steps - 1)

            v1, hands = _eval_v(r, t_cur, with_hands=(predict_hands and is_last))
            r_pred = torch.where(hard_lock.unsqueeze(-1), lock_fill, r + dt * v1)
            if not is_last:
                v2, _ = _eval_v(r_pred, t_next, with_hands=False)
                r = r + 0.5 * dt * (v1 + v2)
            else:
                r = r_pred
                hands_out = hands
            r = torch.where(hard_lock.unsqueeze(-1), lock_fill, r)

            # In-Flow mxm KKT Sobolev-Barrier projection on clean one-step estimate for tau <= tau_start
            if (
                use_sbf
                and sbf_projector is not None
                and sbf_context is not None
                and sbf_tr_offset is not None
                and root_r6_cur is not None
                and t_next <= float(sbf_projector.cfg.tau_start)
            ):
                # Clean one-step estimate x0_hat (exact at t_next == 0)
                r_x0_hat = r if is_last else torch.where(hard_lock.unsqueeze(-1), lock_fill, r - t_next * v1)
                x0_hat = _to_phys(r_x0_hat)
                d_net_hat = _body_root_delta(x0_hat)
                tr_eff = macro_cond[..., :3].float() + sbf_tr_offset.float() + d_net_hat
                body21_r6 = x0_hat[..., :BODY_ROT_DIM].reshape(b, n_a, t_len, BODY_JOINTS - 1, 6)
                body22_r6 = torch.cat((root_r6_cur.unsqueeze(-2), body21_r6), dim=-2)
                sbf_obs_prec = sbf_context.get("obs_precision", obs_precision)
                ct, cr, diag = sbf_projector.project_step(
                    tr_eff,
                    body22_r6,
                    sbf_context["rest_joints"],
                    sbf_context["capsule_radii"],
                    sbf_context["scene"],
                    hard_lock=hard_lock,
                    contact_graph=sbf_context.get("contact_graph"),
                    object_pose=sbf_context.get("object_pose"),
                    spatial_pins=sbf_context.get("spatial_pins"),
                    obs_precision=sbf_obs_prec,
                    alpha=sbf_projector.alpha_for_tau(t_next),
                    attention_mode=attention_mode,
                )
                sbf_history.append(diag)
                if diag.corr_transl_max_m > 0.0 or diag.corr_rot_max_rad > 0.0:
                    tr_after, new_b22_r6 = sbf_projector.apply_correction(
                        tr_eff, body22_r6, ct, cr, hard_lock=hard_lock
                    )
                    sbf_tr_offset = (tr_after - macro_cond[..., :3].float() - d_net_hat).to(macro_cond.dtype)
                    sbf_tr_offset = torch.where(hard_lock.unsqueeze(-1), torch.zeros_like(sbf_tr_offset), sbf_tr_offset)
                    root_r6_cur = new_b22_r6[..., 0, :]
                    delta_b21 = new_b22_r6[..., 1:, :].reshape(b, n_a, t_len, BODY_ROT_DIM) - x0_hat[..., :BODY_ROT_DIM]
                    if use_gsbfm:
                        r = r.clone()
                        r[..., :BODY_ROT_DIM] = r[..., :BODY_ROT_DIM] + delta_b21.to(r.dtype)
                    elif use_sobolev_white:
                        x_cur_phys = _to_phys(r)
                        x_cur_phys = x_cur_phys.clone()
                        x_cur_phys[..., :BODY_ROT_DIM] = x_cur_phys[..., :BODY_ROT_DIM] + delta_b21.to(x_cur_phys.dtype)
                        r = s_bridge.whiten(x_cur_phys, base_b, hard_lock, attention_mode)
                    elif use_sobolev_phys:
                        r = r.clone()
                        w_rot = w_seam_b[..., :BODY_ROT_DIM].clamp_min(1e-6).to(r.dtype)
                        r[..., :BODY_ROT_DIM] = r[..., :BODY_ROT_DIM] + delta_b21.to(r.dtype) / w_rot
                    else:
                        r = r.clone()
                        r[..., :BODY_ROT_DIM] = r[..., :BODY_ROT_DIM] + delta_b21.to(r.dtype)
                    r = torch.where(hard_lock.unsqueeze(-1), lock_fill, r)

        x_out = _to_phys(r)

        # Optional terminal tau=0 pure-KKT convergence steps (same 0-parameter mxm solver)
        if use_sbf and sbf_projector is not None and sbf_context is not None and sbf_tr_offset is not None and root_r6_cur is not None:
            transl_final = macro_cond[..., :3].float() + sbf_tr_offset.float() + _body_root_delta(x_out)
            if int(sbf_projector.cfg.final_polish_steps) > 0:
                body21_r6 = x_out[..., :BODY_ROT_DIM].reshape(b, n_a, t_len, BODY_JOINTS - 1, 6)
                body22_r6 = torch.cat((root_r6_cur.unsqueeze(-2), body21_r6), dim=-2)
                sbf_obs_prec = sbf_context.get("obs_precision", obs_precision)
                transl_final, body22_r6, pol_hist = sbf_projector.polish_trajectory(
                    transl_final,
                    body22_r6,
                    sbf_context["rest_joints"],
                    sbf_context["capsule_radii"],
                    sbf_context["scene"],
                    hard_lock=hard_lock,
                    contact_graph=sbf_context.get("contact_graph"),
                    object_pose=sbf_context.get("object_pose"),
                    spatial_pins=sbf_context.get("spatial_pins"),
                    obs_precision=sbf_obs_prec,
                    attention_mode=attention_mode,
                )
                sbf_history.extend(pol_hist)
                root_r6_cur = body22_r6[..., 0, :]
                x_out = x_out.clone()
                x_out[..., :BODY_ROT_DIM] = body22_r6[..., 1:, :].reshape(b, n_a, t_len, BODY_ROT_DIM).to(x_out.dtype)
                x_out = torch.where(hard_lock.unsqueeze(-1), clean_body_ref, x_out)

            sbf_context["out_transl"] = transl_final.to(macro_cond.dtype)
            sbf_context["out_root_rot6d"] = root_r6_cur
            sbf_context["sbf_history"] = sbf_history

        return x_out, hands_out
