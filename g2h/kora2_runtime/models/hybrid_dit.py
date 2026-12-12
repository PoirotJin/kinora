"""Evidence-Aware Hybrid Attention ST-DiT backbone for Kinora-State.

Core design guarantees:
1. RoPE + Pre-RMSNorm + QK-Norm + SwiGLU + per-token AdaLN-Zero (conditioned on per-frame flow time tau).
2. Dual attention topology on identical weights (zero extra params):
   - "streaming_causal": block-causal mask over chunks (zero leakage from future chunks).
   - "bidirectional_evidence": full bidirectional visibility so left/right hard_lock boundaries
     and offline video soft observations directly inform every target frame.
3. Zero-Init Cross-Entity Relational Attention interleaved across entities (N_A actors + N_E objects)
   with pairwise relative SE(3) spatial bias -> exact identity when single-actor (N=1).
4. Token-level Cross-Attention to offline-precomputed bilingual text embeddings.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import Tensor, nn
import torch.nn.functional as F


AttentionMode = Literal["streaming_causal", "bidirectional_evidence"]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


def build_rope_cache(seq_len: int, head_dim: int, device: torch.device, base: float = 10000.0) -> tuple[Tensor, Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / float(half)))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [T, half]
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply rotary position embedding to x [B, H, T, D]."""
    d = x.shape[-1]
    half = d // 2
    x1 = x[..., :half]
    x2 = x[..., half : half * 2]
    c = cos[: x.shape[-2]].to(x.dtype).view(1, 1, -1, half)
    s = sin[: x.shape[-2]].to(x.dtype).view(1, 1, -1, half)
    rot = torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
    if half * 2 < d:
        return torch.cat((rot, x[..., half * 2 :]), dim=-1)
    return rot


def build_hybrid_temporal_mask(
    seq_len: int,
    mode: AttentionMode,
    chunk_size: int = 30,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Return boolean attention mask [T, T] (True = allowed to attend) for SDPA.

    - "streaming_causal": block-causal mask where token i attends to token j iff
      floor(j / chunk_size) <= floor(i / chunk_size). Strictly blocks future chunks.
    - "bidirectional_evidence": all-True mask allowing both left & right evidence frames
      and full-sequence video observations to guide interior target generation.
    """
    dev = torch.device(device)
    if mode == "bidirectional_evidence":
        return torch.ones((seq_len, seq_len), device=dev, dtype=torch.bool)
    if mode == "streaming_causal":
        idx = torch.arange(seq_len, device=dev)
        blk = idx // max(1, int(chunk_size))
        return blk[:, None] >= blk[None, :]
    raise ValueError(f"Unsupported AttentionMode: {mode!r}")


class SinusoidalTimeEmbed(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, tau: Tensor) -> Tensor:
        """Encode per-token flow time tau [...] in [0, 1] -> [..., d_model]."""
        half = self.d_model // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=tau.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = tau.float().unsqueeze(-1) * freqs * 1000.0
        emb = torch.cat((torch.sin(args), torch.cos(args)), dim=-1)
        if emb.shape[-1] < self.d_model:
            emb = F.pad(emb, (0, self.d_model - emb.shape[-1]))
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w12 = nn.Linear(d_model, d_ff * 2, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class TemporalSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: Tensor, attn_mask: Tensor | None, cos: Tensor, sin: Tensor) -> Tensor:
        bsz, t_len, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self.q_norm(q.view(bsz, t_len, self.num_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(k.view(bsz, t_len, self.num_heads, self.head_dim).transpose(1, 2))
        v = v.view(bsz, t_len, self.num_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.proj(out.transpose(1, 2).contiguous().view(bsz, t_len, d))


class TokenCrossAttention(nn.Module):
    """Cross-attention from motion tokens to token-level bilingual text embeddings."""

    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: Tensor, ctx: Tensor, ctx_mask: Tensor | None = None) -> Tensor:
        bsz, t_len, d = x.shape
        l_ctx = ctx.shape[1]
        q = self.q_norm(self.q_proj(x).view(bsz, t_len, self.num_heads, self.head_dim).transpose(1, 2))
        k, v = self.kv_proj(ctx).chunk(2, dim=-1)
        k = self.k_norm(k.view(bsz, l_ctx, self.num_heads, self.head_dim).transpose(1, 2))
        v = v.view(bsz, l_ctx, self.num_heads, self.head_dim).transpose(1, 2)
        mask = None
        row_gate = None
        if ctx_mask is not None:
            # ctx_mask: [B, L_ctx] bool (True = valid token) -> [B, 1, 1, L_ctx]
            # Guard all-False rows (CFG unconditional drop) so SDPA never produces NaN!
            cm = ctx_mask.bool()
            has_any = cm.any(dim=-1)  # [B]
            if not bool(has_any.all()):
                cm = cm.clone()
                cm[~has_any, 0] = True
                row_gate = has_any.view(bsz, 1, 1).to(q.dtype)
            mask = cm.view(bsz, 1, 1, l_ctx)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        proj = self.out_proj(out.transpose(1, 2).contiguous().view(bsz, t_len, d))
        if row_gate is not None:
            proj = proj * row_gate
        return proj


class ZeroInitCrossEntityBlock(nn.Module):
    """Cross-entity relational attention across actors & objects at aligned timestamps.

    Output projection is zero-initialized so Phase-1 single-actor training is undisturbed
    and multi-entity/HOI coupling activates smoothly when N_entities > 1.
    """

    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.norm = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        # Pairwise relative spatial displacement [dx, dy, dz, dist] -> per-head attention bias
        self.rel_bias_mlp = nn.Sequential(
            nn.Linear(4, num_heads * 2),
            nn.SiLU(),
            nn.Linear(num_heads * 2, num_heads),
        )
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, x: Tensor, entity_pos: Tensor | None = None) -> Tensor:
        """x: [B, N_ent, T, D], entity_pos: optional [B, N_ent, T, 3]."""
        b, n_ent, t_len, d = x.shape
        if n_ent <= 1:
            return x
        h = self.norm(x).permute(0, 2, 1, 3).reshape(b * t_len, n_ent, d)  # [B*T, N_ent, D]
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = self.q_norm(q.view(b * t_len, n_ent, self.num_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(k.view(b * t_len, n_ent, self.num_heads, self.head_dim).transpose(1, 2))
        v = v.view(b * t_len, n_ent, self.num_heads, self.head_dim).transpose(1, 2)

        attn_bias: Tensor | None = None
        if entity_pos is not None:
            pos = entity_pos.permute(0, 2, 1, 3).reshape(b * t_len, n_ent, 3)  # [B*T, N_ent, 3]
            delta = pos[:, None, :, :] - pos[:, :, None, :]  # [B*T, N_ent, N_ent, 3]
            dist = torch.linalg.norm(delta, dim=-1, keepdim=True)
            rel_feat = torch.cat((delta, dist), dim=-1).to(h.dtype)
            attn_bias = self.rel_bias_mlp(rel_feat).permute(0, 3, 1, 2)  # [B*T, H, N_ent, N_ent]

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        out = self.out_proj(out.transpose(1, 2).contiguous().view(b * t_len, n_ent, d))
        return x + out.view(b, t_len, n_ent, d).permute(0, 2, 1, 3)


class TextTokenRefinerBlock(nn.Module):
    """Lightweight bidirectional Transformer block adapting LLM text tokens to motion space."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop1 = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)
        self.drop2 = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        bsz, l_ctx, d = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = self.q_norm(q.view(bsz, l_ctx, self.num_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(k.view(bsz, l_ctx, self.num_heads, self.head_dim).transpose(1, 2))
        v = v.view(bsz, l_ctx, self.num_heads, self.head_dim).transpose(1, 2)
        attn_mask = None
        row_gate = None
        if mask is not None:
            cm = mask.bool()
            has_any = cm.any(dim=-1)
            if not bool(has_any.all()):
                cm = cm.clone()
                cm[~has_any, 0] = True
                row_gate = has_any.view(bsz, 1, 1).to(x.dtype)
            attn_mask = cm.view(bsz, 1, 1, l_ctx)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = self.out_proj(out.transpose(1, 2).contiguous().view(bsz, l_ctx, d))
        if row_gate is not None:
            out = out * row_gate
        x = x + self.drop1(out)
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x


class HybridDiTBlock(nn.Module):
    """AdaLN-Single Hybrid ST-DiT block: Temporal Self-Attn -> Gated Text Cross-Attn -> Optional Scene Cross-Attn -> SwiGLU -> Optional Cross-Entity."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        use_cross_entity: bool = False,
        gated_cross_attn: bool = False,
        use_scene_cross_attn: bool = False,
        text_gate_init: float = 0.0,
    ) -> None:
        super().__init__()
        self.gated_cross_attn = bool(gated_cross_attn)
        self.norm1 = RMSNorm(d_model)
        self.temp_attn = TemporalSelfAttention(d_model, num_heads)
        self.norm_ctx = RMSNorm(d_model)
        self.cross_attn = TokenCrossAttention(d_model, num_heads)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)
        # AdaLN-Single per-layer modulation offsets:
        #   6-way (legacy): [shift1, scale1, gate1, shift2, scale2, gate2]
        #   9-way (Kora 2): + [shift_c, scale_c, gate_c] (v2 initializes gate_c=0.05 to avoid zero saddle!)
        n_mod = 9 if self.gated_cross_attn else 6
        init_table = torch.zeros(n_mod, d_model)
        init_table[2].fill_(0.05)  # gate1
        init_table[5].fill_(0.05)  # gate2
        if self.gated_cross_attn and float(text_gate_init) != 0.0:
            init_table[8].fill_(float(text_gate_init))  # gate_c
        self.ada_table = nn.Parameter(init_table)
        if use_scene_cross_attn:
            self.norm_scene = RMSNorm(d_model)
            self.scene_attn = TokenCrossAttention(d_model, num_heads)
            self.scene_gate = nn.Parameter(torch.zeros(1, 1, 1, d_model))
        else:
            self.norm_scene = None
            self.scene_attn = None
            self.scene_gate = None
        self.cross_entity = ZeroInitCrossEntityBlock(d_model, num_heads) if use_cross_entity else None

    def forward(
        self,
        x: Tensor,
        t_mod: Tensor,
        text_tokens: Tensor | None,
        text_mask: Tensor | None,
        temporal_mask: Tensor | None,
        cos: Tensor,
        sin: Tensor,
        entity_pos: Tensor | None = None,
        scene_tokens: Tensor | None = None,
        scene_mask: Tensor | None = None,
    ) -> Tensor:
        """x: [B, N_ent, T, D], t_mod: [B, N_ent, T, (6|9)*D] shared time modulation."""
        b, n_ent, t_len, d = x.shape
        n_mod = 9 if self.gated_cross_attn else 6
        mod = t_mod.view(b, n_ent, t_len, n_mod, d) + self.ada_table.view(1, 1, 1, n_mod, d)
        if self.gated_cross_attn:
            sh1, sc1, g1, sh2, sc2, g2, sh_c, sc_c, g_c = mod.unbind(dim=-2)
        else:
            sh1, sc1, g1, sh2, sc2, g2 = mod.unbind(dim=-2)
            sh_c = sc_c = g_c = None

        # 1. Intra-entity temporal attention
        x_flat = x.reshape(b * n_ent, t_len, d)
        h1 = self.norm1(x_flat) * (1.0 + sc1.reshape(b * n_ent, t_len, d)) + sh1.reshape(b * n_ent, t_len, d)
        attn_out = self.temp_attn(h1, temporal_mask, cos, sin).view(b, n_ent, t_len, d)
        x = x + g1 * attn_out

        # 2. Token-level text cross-attention (tau-gated when gated_cross_attn=True)
        if text_tokens is not None and text_tokens.shape[1] > 0:
            ctx = text_tokens.unsqueeze(1).expand(b, n_ent, -1, -1).reshape(b * n_ent, -1, d)
            cmask = text_mask.unsqueeze(1).expand(b, n_ent, -1).reshape(b * n_ent, -1) if text_mask is not None else None
            q_in = self.norm_ctx(x.reshape(b * n_ent, t_len, d))
            if self.gated_cross_attn:
                assert sc_c is not None and sh_c is not None and g_c is not None
                q_in = q_in * (1.0 + sc_c.reshape(b * n_ent, t_len, d)) + sh_c.reshape(b * n_ent, t_len, d)
                c_out = self.cross_attn(q_in, ctx, cmask).view(b, n_ent, t_len, d)
                x = x + g_c * c_out
            else:
                c_out = self.cross_attn(q_in, ctx, cmask).view(b, n_ent, t_len, d)
                x = x + c_out

        # 2b. Optional World-Frame 3D Scene Box Cross-Attention (zero-init gate)
        if self.scene_attn is not None and scene_tokens is not None and scene_tokens.shape[1] > 0:
            assert self.norm_scene is not None and self.scene_gate is not None
            s_ctx = scene_tokens.unsqueeze(1).expand(b, n_ent, -1, -1).reshape(b * n_ent, -1, d)
            smask = scene_mask.unsqueeze(1).expand(b, n_ent, -1).reshape(b * n_ent, -1) if scene_mask is not None else None
            s_out = self.scene_attn(self.norm_scene(x.reshape(b * n_ent, t_len, d)), s_ctx, smask).view(b, n_ent, t_len, d)
            x = x + self.scene_gate * s_out

        # 3. SwiGLU FFN
        x_flat2 = x.reshape(b * n_ent, t_len, d)
        h2 = self.norm2(x_flat2) * (1.0 + sc2.reshape(b * n_ent, t_len, d)) + sh2.reshape(b * n_ent, t_len, d)
        x = x + g2 * self.ffn(h2).view(b, n_ent, t_len, d)

        # 4. Zero-Init Cross-Entity Relational Attention
        if self.cross_entity is not None:
            x = self.cross_entity(x, entity_pos=entity_pos)
        return x


class HybridSTDiTBackbone(nn.Module):
    """Stack of HybridDiTBlocks shared by MacroFlowDiT, BodyFlowDiT, and Single-Stage JointFlowDiT."""

    def __init__(
        self,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        cross_entity_every: int = 3,
        text_in_dim: int = 256,
        *,
        gated_cross_attn: bool = False,
        text_refiner_layers: int = 0,
        use_pooled_text_cond: bool = False,
        scene_cross_every: int = 0,
        text_gate_init: float = 0.0,
        text_in_layernorm: bool = False,
        text_refiner_dropout: float = 0.0,
        use_learned_null_text: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.head_dim = d_model // num_heads
        self.gated_cross_attn = bool(gated_cross_attn)
        self.use_pooled_text_cond = bool(use_pooled_text_cond)
        self.use_learned_null_text = bool(use_learned_null_text)
        n_mod = 9 if self.gated_cross_attn else 6
        self.time_embed = SinusoidalTimeEmbed(d_model)
        self.shared_ada_ln = nn.Sequential(nn.SiLU(), nn.Linear(d_model, d_model * n_mod))
        nn.init.zeros_(self.shared_ada_ln[1].weight)
        nn.init.zeros_(self.shared_ada_ln[1].bias)
        self.text_in_norm = nn.LayerNorm(text_in_dim) if bool(text_in_layernorm) else None
        self.text_proj = nn.Sequential(
            nn.Linear(text_in_dim, d_model),
            RMSNorm(d_model),
        )
        self.text_refiner = (
            nn.ModuleList(
                [
                    TextTokenRefinerBlock(
                        d_model=d_model, num_heads=num_heads, d_ff=d_ff, dropout=float(text_refiner_dropout)
                    )
                    for _ in range(int(text_refiner_layers))
                ]
            )
            if int(text_refiner_layers) > 0
            else None
        )
        if self.use_learned_null_text:
            self.null_text_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
            self.null_pooled_text = nn.Parameter(torch.zeros(1, d_model))
        else:
            self.null_text_token = None
            self.null_pooled_text = None
        if self.use_pooled_text_cond:
            self.pooled_text_mlp = nn.Sequential(
                nn.Linear(text_in_dim, d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
            )
            nn.init.zeros_(self.pooled_text_mlp[2].weight)
            nn.init.zeros_(self.pooled_text_mlp[2].bias)
        else:
            self.pooled_text_mlp = None
        self.blocks = nn.ModuleList(
            [
                HybridDiTBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    use_cross_entity=((idx + 1) % cross_entity_every == 0),
                    gated_cross_attn=self.gated_cross_attn,
                    use_scene_cross_attn=(scene_cross_every > 0 and ((idx + 1) % scene_cross_every == 0)),
                    text_gate_init=float(text_gate_init),
                )
                for idx in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)

    def forward(
        self,
        x: Tensor,
        tau: Tensor,
        *,
        attention_mode: AttentionMode = "streaming_causal",
        chunk_size: int = 30,
        text_tokens: Tensor | None = None,
        text_mask: Tensor | None = None,
        entity_pos: Tensor | None = None,
        extra_time_cond: Tensor | None = None,
        scene_tokens: Tensor | None = None,
        scene_mask: Tensor | None = None,
    ) -> Tensor:
        """
        Args:
            x:   [B, N_ent, T, D]
            tau: [B, N_ent, T] per-token flow matching progress in [0, 1] (0=clean evidence, 1=noise)
        """
        t_len = int(x.shape[2])
        t_cond = self.time_embed(tau)
        if extra_time_cond is not None:
            t_cond = t_cond + extra_time_cond

        raw_txt_norm: Tensor | None = None
        if text_tokens is not None and text_tokens.shape[1] > 0:
            raw_txt = text_tokens.to(x.dtype)
            raw_txt_norm = self.text_in_norm(raw_txt) if self.text_in_norm is not None else raw_txt
            if text_mask is not None:
                raw_txt_norm = raw_txt_norm * text_mask.bool().unsqueeze(-1).to(x.dtype)

        if self.pooled_text_mlp is not None and raw_txt_norm is not None:
            if text_mask is not None:
                m = text_mask.bool().to(x.dtype).unsqueeze(-1)  # [B, L, 1]
                denom = m.sum(dim=1).clamp_min(1.0)
                pooled = (raw_txt_norm * m).sum(dim=1) / denom  # [B, text_in_dim]
                has_txt = text_mask.bool().any(dim=-1, keepdim=True)  # [B, 1] bool
                p_emb = self.pooled_text_mlp(pooled)
                if self.null_pooled_text is not None:
                    p_emb = torch.where(has_txt, p_emb, self.null_pooled_text.to(p_emb.dtype).expand_as(p_emb))
                else:
                    p_emb = p_emb * has_txt.to(p_emb.dtype)
            else:
                p_emb = self.pooled_text_mlp(raw_txt_norm.mean(dim=1))
            t_cond = t_cond + p_emb[:, None, None, :]

        t_mod = self.shared_ada_ln(t_cond)
        cos, sin = build_rope_cache(t_len, self.head_dim, x.device)
        temp_mask = build_hybrid_temporal_mask(t_len, attention_mode, chunk_size=chunk_size, device=x.device)

        eff_text_mask = text_mask
        txt = self.text_proj(raw_txt_norm) if raw_txt_norm is not None else None
        if txt is not None and self.text_refiner is not None:
            for rblk in self.text_refiner:
                txt = rblk(txt, mask=text_mask)
        if txt is not None and self.null_text_token is not None and text_mask is not None:
            has_any = text_mask.bool().any(dim=-1)  # [B]
            if not bool(has_any.all()):
                txt = txt.clone()
                eff_text_mask = text_mask.bool().clone()
                null_tok = self.null_text_token.to(txt.dtype).expand(txt.shape[0], 1, -1)
                # Replace dropped rows with learned null token at slot 0 and mark slot 0 valid
                drop_rows = ~has_any
                txt[drop_rows] = 0.0
                txt[drop_rows, 0:1, :] = null_tok[drop_rows]
                eff_text_mask[drop_rows, 0] = True

        h = x
        for blk in self.blocks:
            h = blk(
                h,
                t_mod=t_mod,
                text_tokens=txt,
                text_mask=eff_text_mask,
                temporal_mask=temp_mask,
                cos=cos,
                sin=sin,
                entity_pos=entity_pos,
                scene_tokens=scene_tokens,
                scene_mask=scene_mask,
            )
        return self.final_norm(h)
