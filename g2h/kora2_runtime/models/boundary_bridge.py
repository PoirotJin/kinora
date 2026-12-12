"""Causality-safe Boundary-Anchored Residual Bridge for MacroFlowDiT and BodyFlowDiT.

Solves Milestone 0 Gap #2 (13.3 cm raw seam jump) while strictly preserving causality:
- In `bidirectional_evidence` mode:
  * Two-sided locked brackets [a, b) receive a C^1 Cubic Hermite bridge matching both
    left/right positions and damped endpoint velocities, plus a smooth sine-squared seam
    envelope ramping from 0 at locked boundaries to 1 over `ramp_frames` interior frames.
  * Left-only continuations receive exponentially damped velocity extrapolation from `a - 1`.
- In `streaming_causal` mode:
  * STRICTLY ignores any locked frames to the right of a free segment (zero future leakage!).
  * Uses only left-prefix damped velocity continuation -> exact 0.0 right-boundary sensitivity.
- When no frames are locked: returns zero base and unit envelope (standard Flow Matching).
"""

from __future__ import annotations

import math
import torch
from torch import Tensor

from g2h.kora2_runtime.models.hybrid_dit import AttentionMode


def _damped_extrap_sum(steps: Tensor, decay_frames: float = 12.0) -> Tensor:
    """Cumulative sum of exp(-k / decay_frames) for k = 1..steps (closed-form geometric series)."""
    r = math.exp(-1.0 / float(decay_frames))
    return r * (1.0 - torch.pow(torch.full_like(steps, r), steps)) / (1.0 - r)


def build_boundary_anchor_base(
    clean_ref: Tensor,
    hard_lock: Tensor,
    attention_mode: AttentionMode,
    *,
    ramp_frames: int = 6,
    tangent_damp: float = 0.5,
    extrap_decay_frames: float = 12.0,
) -> tuple[Tensor, Tensor]:
    """Compute (base [B, N, T, D], w_seam [B, N, T, 1]) strictly respecting `attention_mode`.

    Properties guaranteed:
    1. On `hard_lock == True`: `base == clean_ref` and `w_seam == 0.0`.
    2. Across any locked-to-free seam: `base` matches position & damped velocity smoothly,
       and `w_seam` ramps smoothly from 0 -> 1 over `ramp_frames` frames, eliminating step jumps.
    3. Under `streaming_causal`: `base[:, :, t]` and `w_seam[:, :, t]` depend ONLY on frames `< t`.
    """
    b, n_e, t_len, d = clean_ref.shape
    device, dtype = clean_ref.device, clean_ref.dtype
    base = torch.zeros_like(clean_ref)
    w_seam = torch.ones((b, n_e, t_len, 1), device=device, dtype=dtype)

    if not bool(hard_lock.any()):
        return base, w_seam

    lock_cpu = hard_lock.detach().cpu().numpy()
    ramp = max(1, int(ramp_frames))

    for bi in range(b):
        for ni in range(n_e):
            lk = lock_cpu[bi, ni]
            if not lk.any():
                continue
            # Copy exact clean reference on all locked frames
            lk_t = hard_lock[bi, ni]
            base[bi, ni] = torch.where(lk_t.unsqueeze(-1), clean_ref[bi, ni], base[bi, ni])
            w_seam[bi, ni, lk_t, 0] = 0.0

            # Find contiguous free intervals [a, end)
            idx = 0
            while idx < t_len:
                if lk[idx]:
                    idx += 1
                    continue
                a = idx
                while idx < t_len and not lk[idx]:
                    idx += 1
                end = idx  # free interval is [a, end)
                seg_len = end - a
                has_left = a > 0 and bool(lk[a - 1])
                has_right = (attention_mode == "bidirectional_evidence") and (end < t_len) and bool(lk[end])

                if has_left and has_right:
                    # Exact C^1 Cubic Hermite bridge between (a - 1) and (end)
                    p0 = clean_ref[bi, ni, a - 1]  # [D]
                    p1 = clean_ref[bi, ni, end]    # [D]
                    span = float(seg_len + 1)
                    v0 = (clean_ref[bi, ni, a - 1] - clean_ref[bi, ni, a - 2]) if (a >= 2 and lk[a - 2]) else torch.zeros_like(p0)
                    v1 = (clean_ref[bi, ni, end + 1] - clean_ref[bi, ni, end]) if (end + 1 < t_len and lk[end + 1]) else torch.zeros_like(p1)
                    # Damp tangents proportionally so long gaps stay well-behaved
                    m0 = v0 * min(span * tangent_damp, 10.0)
                    m1 = v1 * min(span * tangent_damp, 10.0)
                    s = torch.arange(1, seg_len + 1, device=device, dtype=torch.float32) / span  # [seg_len]
                    s2 = s * s
                    s3 = s2 * s
                    h00 = (2.0 * s3 - 3.0 * s2 + 1.0).to(dtype).unsqueeze(-1)
                    h10 = (s3 - 2.0 * s2 + s).to(dtype).unsqueeze(-1)
                    h01 = (-2.0 * s3 + 3.0 * s2).to(dtype).unsqueeze(-1)
                    h11 = (s3 - s2).to(dtype).unsqueeze(-1)
                    base[bi, ni, a:end] = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1

                    # Smooth two-sided sine-squared seam envelope
                    d_left = torch.arange(1, seg_len + 1, device=device, dtype=torch.float32)
                    d_right = torch.arange(seg_len, 0, -1, device=device, dtype=torch.float32)
                    u = torch.clamp(torch.minimum(d_left, d_right) / float(ramp), 0.0, 1.0)
                    w_seam[bi, ni, a:end, 0] = (torch.sin(0.5 * math.pi * u) ** 2).to(dtype)

                elif has_left:
                    # Causal-safe damped velocity continuation from a - 1
                    p0 = clean_ref[bi, ni, a - 1]
                    v0 = (clean_ref[bi, ni, a - 1] - clean_ref[bi, ni, a - 2]) if (a >= 2 and lk[a - 2]) else torch.zeros_like(p0)
                    steps = torch.arange(1, seg_len + 1, device=device, dtype=torch.float32)
                    coeff = _damped_extrap_sum(steps, decay_frames=extrap_decay_frames).to(dtype).unsqueeze(-1)
                    base[bi, ni, a:end] = p0.unsqueeze(0) + coeff * v0.unsqueeze(0)

                    u = torch.clamp(steps / float(ramp), 0.0, 1.0)
                    w_seam[bi, ni, a:end, 0] = (torch.sin(0.5 * math.pi * u) ** 2).to(dtype)

                elif has_right:
                    # Bidirectional right-only prefix bridge
                    p1 = clean_ref[bi, ni, end]
                    v1 = (clean_ref[bi, ni, end + 1] - clean_ref[bi, ni, end]) if (end + 1 < t_len and lk[end + 1]) else torch.zeros_like(p1)
                    steps_back = torch.arange(seg_len, 0, -1, device=device, dtype=torch.float32)
                    coeff = _damped_extrap_sum(steps_back, decay_frames=extrap_decay_frames).to(dtype).unsqueeze(-1)
                    base[bi, ni, a:end] = p1.unsqueeze(0) - coeff * v1.unsqueeze(0)

                    u = torch.clamp(steps_back / float(ramp), 0.0, 1.0)
                    w_seam[bi, ni, a:end, 0] = (torch.sin(0.5 * math.pi * u) ** 2).to(dtype)
                # else: no adjacent lock (e.g., streaming_causal before any left lock) -> base=0, w_seam=1
    return base, w_seam
