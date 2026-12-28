from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def _rope_freqs(max_len: int, head_dim: int, device: torch.device, theta: float = 10000.0):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_len, device=device, dtype=torch.float32)
    ang = torch.outer(pos, inv)
    return ang.cos(), ang.sin()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [T, D//2]
    xf = x.float()
    x1, x2 = xf[..., ::2], xf[..., 1::2]
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    out = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)
    return out.to(x.dtype)


def _sin_pe(length: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    half = dim // 2
    div = torch.exp(torch.arange(half, device=device, dtype=torch.float32) * (-math.log(10000.0) / max(1, half - 1)))
    ang = pos * div.unsqueeze(0)
    return torch.cat([ang.sin(), ang.cos()], dim=-1).to(dtype)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, ffn_dim: int):
        super().__init__()
        self.w12 = nn.Linear(dim, ffn_dim * 2, bias=False)
        self.w3 = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class TextEncoderBlock(nn.Module):
    """Zero-smear bidirectional text encoder block (no Conv1d blurring, L020-v4 style)."""

    def __init__(self, dim: int, heads: int, ffn_dim: int, init_scale: float = 0.25):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_dim)
        self.g1 = nn.Parameter(torch.full((dim,), init_scale))
        self.g2 = nn.Parameter(torch.full((dim,), init_scale))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,  # [B, 1, 1, L] bool True=keep
    ) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).view(B, L, 3, self.heads, self.head_dim).unbind(dim=2)
        q = _apply_rope(self.q_norm(q).transpose(1, 2), cos, sin)
        k = _apply_rope(self.k_norm(k).transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.g1 * self.proj(a.transpose(1, 2).reshape(B, L, D))
        x = x + self.g2 * self.ffn(self.norm2(x))
        return x


class AudioDecoderBlock(nn.Module):
    """Causal self-attention (with KV cache) + cross-attention to Qwen4 text ctx + SwiGLU."""

    def __init__(self, dim: int, heads: int, ffn_dim: int, init_scale: float = 0.2):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        # Causal self-attention
        self.norm_s = RMSNorm(dim)
        self.qkv_s = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm_s = RMSNorm(self.head_dim)
        self.k_norm_s = RMSNorm(self.head_dim)
        self.proj_s = nn.Linear(dim, dim, bias=False)
        # Cross-attention to frozen Qwen4 text ctx
        self.norm_c = RMSNorm(dim)
        self.q_c = nn.Linear(dim, dim, bias=False)
        self.kv_c = nn.Linear(dim, dim * 2, bias=False)
        self.q_norm_c = RMSNorm(self.head_dim)
        self.k_norm_c = RMSNorm(self.head_dim)
        self.proj_c = nn.Linear(dim, dim, bias=False)
        # FFN
        self.norm_f = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_dim)
        self.g1 = nn.Parameter(torch.full((dim,), init_scale))
        self.g2 = nn.Parameter(torch.full((dim,), init_scale))
        self.g3 = nn.Parameter(torch.full((dim,), init_scale))

    def precompute_cross_kv(self, ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, _ = ctx.shape
        k, v = self.kv_c(ctx).view(B, S, 2, self.heads, self.head_dim).unbind(dim=2)
        k = self.k_norm_c(k).transpose(1, 2)
        v = v.transpose(1, 2)
        return k, v

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        ctx_kv: tuple[torch.Tensor, torch.Tensor],
        ctx_mask: torch.Tensor | None = None,  # [B, 1, 1, S] bool True=keep
        self_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, D = x.shape
        hs = self.norm_s(x)
        q, k, v = self.qkv_s(hs).view(B, T, 3, self.heads, self.head_dim).unbind(dim=2)
        q = _apply_rope(self.q_norm_s(q).transpose(1, 2), cos, sin)
        k = _apply_rope(self.k_norm_s(k).transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        if self_kv is not None:
            k = torch.cat([self_kv[0], k], dim=2)
            v = torch.cat([self_kv[1], v], dim=2)
            # Single-step or multi-step cached decode: query attends to all keys up to current pos
            is_causal = T > 1 and self_kv[0].size(2) == 0
            a_s = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        else:
            a_s = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        new_kv = (k, v)
        x = x + self.g1 * self.proj_s(a_s.transpose(1, 2).reshape(B, T, D))

        hc = self.norm_c(x)
        qc = self.q_norm_c(self.q_c(hc).view(B, T, self.heads, self.head_dim)).transpose(1, 2)
        kc, vc = ctx_kv
        a_c = F.scaled_dot_product_attention(qc, kc, vc, attn_mask=ctx_mask)
        x = x + self.g2 * self.proj_c(a_c.transpose(1, 2).reshape(B, T, D))

        x = x + self.g3 * self.ffn(self.norm_f(x))
        return x, new_kv


class Qwen4ToDramaAR(nn.Module):
    """Unified Frozen-Qwen4 -> Causal Audio AR Connector -> Frozen Drama 3 (lm_head + 13L tower)."""

    def __init__(
        self,
        in_layers: int = 4,
        in_dim: int = 2048,
        d_model: int = 1024,
        heads: int = 16,
        enc_layers: int = 4,
        dec_layers: int = 12,
        ffn_dim: int = 2816,
        out_dim: int = 2048,
        n_q0: int = 4096,
        n_q1: int = 1024,
        q1_drop_p: float = 0.50,
        q0_drop_p: float = 0.08,
    ):
        super().__init__()
        self.in_layers = in_layers
        self.in_dim = in_dim
        self.d_model = d_model
        self.heads = heads
        self.head_dim = d_model // heads
        self.out_dim = out_dim
        self.q1_drop_p = q1_drop_p
        self.q0_drop_p = q0_drop_p

        # 1. Text Cortex Encoder (L0, L20, L30, L40 -> crisp phonetic+semantic ctx)
        raw_dim = in_layers * in_dim
        self.in_proj = nn.Sequential(
            nn.Linear(raw_dim, d_model, bias=False),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model, bias=False),
        )
        self.text_direct_skip = nn.Linear(raw_dim, d_model, bias=False)
        self.text_skip_gain = nn.Parameter(torch.full((d_model,), 0.25))
        self.enc_blocks = nn.ModuleList([
            TextEncoderBlock(d_model, heads, ffn_dim, init_scale=0.25) for _ in range(enc_layers)
        ])
        self.ctx_norm = RMSNorm(d_model)

        # 2. Audio Input Embeddings (BOS + prev q0 + dropout-regularized prev q1)
        self.bos_embed = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.q0_emb = nn.Embedding(n_q0 + 1, d_model)  # index n_q0 = dropped/mask token
        self.q1_emb = nn.Embedding(n_q1 + 1, d_model)  # index n_q1 = dropped/mask token
        self.n_q0 = n_q0
        self.n_q1 = n_q1
        nn.init.normal_(self.q0_emb.weight, std=0.02)
        nn.init.normal_(self.q1_emb.weight, std=0.02)
        self.q1_gate = nn.Parameter(torch.tensor(0.35))

        # 3. Causal Audio AR Decoder
        self.dec_blocks = nn.ModuleList([
            AudioDecoderBlock(d_model, heads, ffn_dim, init_scale=0.2) for _ in range(dec_layers)
        ])

        # 4. Output Head -> Drama 3 Layer-40 Hidden Space (2048-d)
        self.out_norm = RMSNorm(d_model)
        self.out_proj = nn.Sequential(
            nn.Linear(d_model, 2560, bias=False),
            nn.SiLU(),
            nn.Linear(2560, out_dim, bias=False),
        )
        self.out_scale = nn.Parameter(torch.tensor(1.0))

    @torch.no_grad()
    def init_audio_from_bank(self, sem_bank: torch.Tensor, c1_bank: torch.Tensor) -> None:
        """Warm-start q0/q1 embeddings via SVD projection of Drama 3's pretrained code embeddings."""
        # sem_bank: [4096, 2048], c1_bank: [1024, 2048]
        for emb, bank, n in [(self.q0_emb, sem_bank, self.n_q0), (self.q1_emb, c1_bank, self.n_q1)]:
            x = bank[:n].float().to(emb.weight.device)
            x = x - x.mean(dim=0, keepdim=True)
            _, _, vh = torch.linalg.svd(x, full_matrices=False)
            proj = x @ vh[: self.d_model].T
            proj = proj / proj.std().clamp_min(1e-6) * 0.04
            emb.weight[:n].copy_(proj.to(emb.weight.dtype))
            emb.weight[n].zero_()

    def encode_text(self, q_feats: torch.Tensor, q_mask: torch.Tensor) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Encode frozen Qwen4 4-layer text features [B, L, 4, 2048] once per utterance."""
        B, L, nL, D = q_feats.shape
        raw = q_feats.reshape(B, L, nL * D)
        x = self.in_proj(raw) + _sin_pe(L, self.d_model, q_feats.device, raw.dtype) * 0.1
        cos, sin = _rope_freqs(L, self.head_dim, q_feats.device)
        attn_mask = q_mask[:, None, None, :]  # [B, 1, 1, L]
        for blk in self.enc_blocks:
            x = blk(x, cos, sin, attn_mask=attn_mask)
        ctx = self.ctx_norm(x + self.text_skip_gain * self.text_direct_skip(raw))
        ctx = ctx * q_mask.unsqueeze(-1).to(ctx.dtype)
        ctx_kvs = [blk.precompute_cross_kv(ctx) for blk in self.dec_blocks]
        return ctx, ctx_kvs

    def embed_audio_inputs(
        self,
        prev_q0: torch.Tensor,  # [B, T], -1 at t=0 (BOS)
        prev_q1: torch.Tensor | None = None,  # [B, T], -1 at t=0 or dropped
    ) -> torch.Tensor:
        B, T = prev_q0.shape
        is_bos = prev_q0 < 0
        q0_in = prev_q0.clamp_min(0)
        if self.training and self.q0_drop_p > 0:
            drop0 = (torch.rand((B, T), device=prev_q0.device) < self.q0_drop_p) & (~is_bos)
            q0_in = torch.where(drop0, torch.full_like(q0_in, self.n_q0), q0_in)
        e = self.q0_emb(q0_in)

        if prev_q1 is not None:
            q1_in = prev_q1.clamp_min(0)
            drop1 = prev_q1 < 0
            if self.training and self.q1_drop_p > 0:
                drop1 = drop1 | (torch.rand((B, T), device=prev_q0.device) < self.q1_drop_p)
            q1_in = torch.where(drop1, torch.full_like(q1_in, self.n_q1), q1_in)
            e = e + self.q1_gate.to(e.dtype) * self.q1_emb(q1_in)

        bos = self.bos_embed.to(e.dtype).expand(B, T, -1)
        return torch.where(is_bos.unsqueeze(-1), bos, e)

    def forward(
        self,
        q_feats: torch.Tensor,         # [B, L_txt, 4, 2048]
        q_mask: torch.Tensor,          # [B, L_txt] bool
        prev_q0: torch.Tensor,         # [B, T_aud] long, -1 at t=0
        prev_q1: torch.Tensor | None = None,  # [B, T_aud] long, -1 at t=0
    ) -> torch.Tensor:
        """Teacher-forced forward pass returning predicted Drama-3 hidden states [B, T_aud, 2048]."""
        _, ctx_kvs = self.encode_text(q_feats, q_mask)
        x = self.embed_audio_inputs(prev_q0, prev_q1)
        T = x.shape[1]
        cos, sin = _rope_freqs(T, self.head_dim, x.device)
        ctx_mask = q_mask[:, None, None, :]
        for blk, ckv in zip(self.dec_blocks, ctx_kvs):
            x, _ = blk(x, cos, sin, ckv, ctx_mask=ctx_mask, self_kv=None)
        return self.out_proj(self.out_norm(x)) * self.out_scale.to(x.dtype)

    @torch.no_grad()
    def decode_step(
        self,
        step_idx: int,
        prev_q0: torch.Tensor,  # [B, 1], -1 at step 0
        prev_q1: torch.Tensor | None,  # [B, 1] or None
        ctx_kvs: list[tuple[torch.Tensor, torch.Tensor]],
        ctx_mask: torch.Tensor,  # [B, 1, 1, L_txt]
        self_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None,
        rope_cos: torch.Tensor,  # [max_steps, head_dim//2]
        rope_sin: torch.Tensor,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Single autoregressive 21.5 Hz decode step with KV cache."""
        x = self.embed_audio_inputs(prev_q0, prev_q1)
        cos = rope_cos[step_idx : step_idx + 1]
        sin = rope_sin[step_idx : step_idx + 1]
        new_kvs = []
        for i, (blk, ckv) in enumerate(zip(self.dec_blocks, ctx_kvs)):
            skv = None if self_kvs is None else self_kvs[i]
            x, nkv = blk(x, cos, sin, ckv, ctx_mask=ctx_mask, self_kv=skv)
            new_kvs.append(nkv)
        h = self.out_proj(self.out_norm(x)) * self.out_scale.to(x.dtype)
        return h, new_kvs
