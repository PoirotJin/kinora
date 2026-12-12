"""Offline bilingual token-level text embedding cache (Qwen3-Embedding ready + lightweight local fallback).

Implements Decision 6:
- Training consumes precomputed token-level embeddings [L_txt, D_txt] -> 0 VRAM for text encoder during training!
- Production/5880/Colab backend uses HuggingFace `Qwen/Qwen3-Embedding-4B` (or 0.6B/8B).
- Deterministic hashed subword token projector provides a zero-download offline fallback for
  CPU unit tests and fast Milestone 0 diagnostic prototyping.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F


def normalize_llm_token_states(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-token LayerNorm (zero mean, unit variance) with padding strictly zeroed.

    Prevents LLM hidden-state channel outliers (common in 4B+ Qwen3/Llama models) from
    overflowing FP16 or destabilizing DiT Cross-Attention keys/values.
    """
    h = F.layer_norm(hidden.float(), (hidden.shape[-1],), eps=1e-5)
    return h * mask.unsqueeze(-1).to(h.dtype)


def encode_texts_deterministic_tokens(
    texts: Sequence[str],
    *,
    max_tokens: int = 32,
    dim: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic bilingual-safe token sequence embeddings [N, L, D] + bool mask [N, L]."""
    n = len(texts)
    embs = np.zeros((n, max_tokens, dim), dtype=np.float32)
    masks = np.zeros((n, max_tokens), dtype=bool)
    token_re = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+")
    for idx, text in enumerate(texts):
        toks = token_re.findall(text.lower())[:max_tokens]
        if not toks:
            toks = ["neutral"]
        for t_i, tok in enumerate(toks):
            seed = int.from_bytes(hashlib.sha256(tok.encode("utf-8")).digest()[:8], "big")
            rng = np.random.default_rng(seed)
            vec = rng.standard_normal(dim).astype(np.float32)
            vec /= max(float(np.linalg.norm(vec)), 1e-6)
            embs[idx, t_i] = vec
            masks[idx, t_i] = True
    return embs, masks


def precompute_qwen3_embedding_cache(
    texts: Sequence[str],
    out_path: str | Path,
    *,
    model_name: str = "Qwen/Qwen3-Embedding-0.6B",
    max_tokens: int = 48,
    batch_size: int = 32,
    device: str = "cuda",
) -> Path:
    """Offline-precompute token-level hidden states from a bilingual Qwen3-Embedding checkpoint."""
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_name, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device)
    model.eval()
    all_tokens: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = list(texts[i : i + batch_size])
            enc = tokenizer(
                batch,
                padding="max_length",
                truncation=True,
                max_length=max_tokens,
                return_tensors="pt",
            ).to(device)
            out = model(**enc)
            h = out.last_hidden_state.float().cpu().numpy().astype(np.float16)
            m = enc["attention_mask"].bool().cpu().numpy()
            all_tokens.append(h)
            all_masks.append(m)
    tokens_arr = np.concatenate(all_tokens, axis=0)
    masks_arr = np.concatenate(all_masks, axis=0)
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, tokens=tokens_arr, masks=masks_arr, model_name=np.asarray(model_name))
    return dest


class OnlineQwen3TextEncoder:
    """Lazy-loaded bilingual (CN/EN) token-level encoder backed by Qwen3-Embedding-4B (or 0.6B)."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Embedding-4B",
        *,
        max_tokens: int = 64,
        device: str | torch.device = "cuda",
    ) -> None:
        self.model_name = model_name
        self.max_tokens = int(max_tokens)
        self.device = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
        self._tokenizer: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModel, AutoTokenizer

        local_only = Path(self.model_name).is_dir()
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True, local_files_only=local_only
        )
        if self._tokenizer.pad_token is None and self._tokenizer.eos_token is not None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._tokenizer.padding_side = "right"
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self._model = AutoModel.from_pretrained(
            self.model_name, torch_dtype=dtype, trust_remote_code=True, local_files_only=local_only
        ).to(self.device)
        self._model.eval()

    @torch.no_grad()
    def encode_batch(self, prompts: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (token_embeds [B, L, D] fp32 on CPU, token_mask [B, L] bool on CPU)."""
        self._ensure_loaded()
        enc = self._tokenizer(
            list(prompts),
            padding="max_length",
            truncation=True,
            max_length=self.max_tokens,
            return_tensors="pt",
        ).to(self.device)
        out = self._model(**enc)
        mask = enc["attention_mask"].bool()
        h = normalize_llm_token_states(out.last_hidden_state, mask)
        return h.cpu(), mask.cpu()


class DiskTextBank:
    """Zero-VRAM precomputed token-level text embedding table keyed by text_id.

    Supports two `.pt` payload layouts (both mmap-friendly):
      1. Dense (legacy v4/v5):
         - `encoder`: str
         - `text_id_to_row`: dict[str, int]
         - `token_embeds`: Tensor [M, L, D] (fp16/bf16 on CPU)
         - `token_mask`: Tensor [M, L] (bool)
      2. Packed ragged (v6, 3.5x-4x smaller, zero padding bytes, bit-exact!):
         - `format`: "packed_v1"
         - `encoder`: str
         - `max_tokens`: int (e.g. 64)
         - `text_id_to_row`: dict[str, int]
         - `packed_embeds`: Tensor [TotalValidTokens, D] (fp16/bf16 on CPU)
         - `token_offsets`: Tensor [M + 1] (int64 on CPU)
    """

    def __init__(
        self,
        bank_path: str | Path,
        *,
        online_encoder: OnlineQwen3TextEncoder | None = None,
    ) -> None:
        try:
            blob = torch.load(str(bank_path), map_location="cpu", weights_only=False, mmap=True)
        except Exception:
            blob = torch.load(str(bank_path), map_location="cpu", weights_only=False)
        self.encoder_name: str = str(blob.get("encoder", "unknown"))
        self.text_id_to_row: dict[str, int] = dict(blob["text_id_to_row"])
        self.is_packed: bool = ("packed_embeds" in blob) and ("token_offsets" in blob)
        if self.is_packed:
            self.packed_embeds: torch.Tensor = blob["packed_embeds"]
            self.token_offsets: torch.Tensor = blob["token_offsets"].long()
            self.token_embeds = None  # type: ignore[assignment]
            self.token_mask = None    # type: ignore[assignment]
            self.max_tokens = int(blob.get("max_tokens", 64))
            self.dim = int(self.packed_embeds.shape[1])
        else:
            self.packed_embeds = None  # type: ignore[assignment]
            self.token_offsets = None  # type: ignore[assignment]
            self.token_embeds = blob["token_embeds"]
            self.token_mask = blob["token_mask"].bool()
            self.max_tokens = int(self.token_embeds.shape[1])
            self.dim = int(self.token_embeds.shape[2])
        self.online_encoder = online_encoder

    def lookup(self, text_id: str | None, fallback_prompt: str = "A person moves naturally.") -> tuple[torch.Tensor, torch.Tensor]:
        if text_id and text_id in self.text_id_to_row:
            row = self.text_id_to_row[text_id]
            if self.is_packed:
                s = int(self.token_offsets[row].item())
                e = int(self.token_offsets[row + 1].item())
                n_tok = min(max(0, e - s), self.max_tokens)
                out_emb = torch.zeros((self.max_tokens, self.dim), dtype=torch.float32)
                out_msk = torch.zeros((self.max_tokens,), dtype=torch.bool)
                if n_tok > 0:
                    out_emb[:n_tok] = self.packed_embeds[s : s + n_tok].float()
                    out_msk[:n_tok] = True
                return out_emb, out_msk
            return self.token_embeds[row].float(), self.token_mask[row].bool()
        if self.online_encoder is not None:
            toks, masks = self.online_encoder.encode_batch([fallback_prompt])
            if toks.shape[-1] == self.dim:
                return toks[0], masks[0]
        toks, masks = encode_texts_deterministic_tokens(
            [fallback_prompt], max_tokens=self.max_tokens, dim=self.dim
        )
        return torch.as_tensor(toks[0], dtype=torch.float32), torch.as_tensor(masks[0], dtype=torch.bool)


def save_packed_text_bank(
    out_path: str | Path,
    *,
    encoder_name: str,
    text_id_to_row: dict[str, int],
    packed_embeds: torch.Tensor,
    token_offsets: torch.Tensor,
    max_tokens: int = 64,
) -> None:
    """Save a zero-padding ragged text bank (3.5x-4x smaller than dense [M, 64, D])."""
    torch.save(
        {
            "format": "packed_v1",
            "encoder": str(encoder_name),
            "max_tokens": int(max_tokens),
            "text_id_to_row": dict(text_id_to_row),
            "packed_embeds": packed_embeds.to(torch.float16).contiguous(),
            "token_offsets": token_offsets.to(torch.int64).contiguous(),
        },
        str(out_path),
    )
