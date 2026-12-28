from __future__ import annotations

import math
import torch
import torch.nn as nn

MAX_WAN_LEN = 512

def continuous_sin_pe(coords: torch.Tensor, dim: int, dtype: torch.dtype) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(torch.arange(half, device=coords.device, dtype=torch.float32) * (-math.log(1000.0) / max(1, half - 1)))
    ang = coords.float().unsqueeze(-1) * freqs.view(1, 1, -1) * 2.0 * math.pi
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).to(dtype)


def make_norm_coords(lengths: torch.Tensor, max_len: int, device: torch.device) -> torch.Tensor:
    pos = torch.arange(max_len, device=device, dtype=torch.float32).unsqueeze(0)
    denom = (lengths.float() - 1.0).clamp_min(1.0).unsqueeze(1)
    return (pos / denom).clamp(0.0, 1.0)


class CrossResampleBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ffn_dim: int):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm_self = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, dim),
        )
        # Learnable LayerScale initialized at 0.25 prevents deep attention logit explosion!
        self.g1 = nn.Parameter(torch.full((dim,), 0.25))
        self.g2 = nn.Parameter(torch.full((dim,), 0.25))
        self.g3 = nn.Parameter(torch.full((dim,), 0.25))

    def forward(self, q_seq, ctx, ctx_pad_mask, q_pad_mask):
        q = self.norm_q(q_seq)
        kv = self.norm_kv(ctx)
        q_seq = q_seq + self.g1 * self.cross_attn(q, kv, kv, key_padding_mask=ctx_pad_mask, need_weights=False)[0]
        s = self.norm_self(q_seq)
        q_seq = q_seq + self.g2 * self.self_attn(s, s, s, key_padding_mask=q_pad_mask, need_weights=False)[0]
        q_seq = q_seq + self.g3 * self.ffn(self.norm_ffn(q_seq))
        return q_seq


class LengthAdaptiveQwen4ConnectorV2(nn.Module):
    """~112M Bidirectional Encoder (4L) + Positional Cross-Attention Resampler (4L)."""

    def __init__(self, in_layers: int = 3, in_dim: int = 2048, d_model: int = 1024, heads: int = 16):
        super().__init__()
        self.d_model = d_model
        self.in_proj = nn.Sequential(
            nn.Linear(in_layers * in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(d_model, d_model),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=2816,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.bidir_encoder = nn.TransformerEncoder(enc_layer, num_layers=4)
        self.len_head = nn.Sequential(
            nn.LayerNorm(d_model + 1),
            nn.Linear(d_model + 1, 256),
            nn.GELU(approximate="tanh"),
            nn.Linear(256, 1),
        )
        self.pos_mlp = nn.Sequential(
            nn.Linear(d_model + 1, d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(d_model, d_model),
        )
        self.resamplers = nn.ModuleList([
            CrossResampleBlock(d_model, heads, ffn_dim=2816) for _ in range(4)
        ])
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Sequential(
            nn.Linear(d_model, 2048),
            nn.GELU(approximate="tanh"),
            nn.Linear(2048, 4096),
        )

    def encode_context(self, q_feats: torch.Tensor, q_mask: torch.Tensor):
        B, L_q, nL, D = q_feats.shape
        q_lens = q_mask.sum(dim=1)
        x = self.in_proj(q_feats.reshape(B, L_q, nL * D))
        q_coords = make_norm_coords(q_lens, L_q, x.device)
        x = x + continuous_sin_pe(q_coords, self.d_model, x.dtype)
        ctx = self.bidir_encoder(x, src_key_padding_mask=~q_mask)

        m_f = q_mask.unsqueeze(-1).to(ctx.dtype)
        pooled = (ctx * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1.0)
        log_lq = torch.log(q_lens.float().clamp_min(1.0)).unsqueeze(-1).to(ctx.dtype)
        pred_log_len = self.len_head(torch.cat([pooled, log_lq], dim=-1)).squeeze(-1)
        return ctx, pred_log_len

    def decode_to_length(self, ctx, q_mask, target_lens, max_t: int):
        B = ctx.shape[0]
        device = ctx.device
        t_pos = torch.arange(max_t, device=device).unsqueeze(0)
        t_mask = t_pos < target_lens.unsqueeze(1)
        t_coords = make_norm_coords(target_lens, max_t, device)
        q_lens = q_mask.sum(dim=1)

        src_idx = t_coords * (q_lens.float() - 1.0).clamp_min(0.0).unsqueeze(1)
        idx0 = src_idx.floor().long().clamp(0, ctx.shape[1] - 1)
        idx1 = (idx0 + 1).clamp(0, ctx.shape[1] - 1)
        w1 = (src_idx - idx0.float()).unsqueeze(-1).to(ctx.dtype)
        b_idx = torch.arange(B, device=device).unsqueeze(1)
        interp = (1.0 - w1) * ctx[b_idx, idx0] + w1 * ctx[b_idx, idx1]

        pe = continuous_sin_pe(t_coords, self.d_model, ctx.dtype)
        log_lt = torch.log(target_lens.float().clamp_min(1.0)).view(B, 1, 1).expand(B, max_t, 1).to(ctx.dtype)
        q_seq = interp + self.pos_mlp(torch.cat([pe, log_lt], dim=-1))

        ctx_pad_mask = ~q_mask
        q_pad_mask = ~t_mask
        for blk in self.resamplers:
            q_seq = blk(q_seq, ctx, ctx_pad_mask, q_pad_mask)
        out = self.out_proj(self.out_norm(q_seq))
        return out * t_mask.unsqueeze(-1).to(out.dtype)

    def forward(self, q_feats, q_mask, target_lens=None):
        ctx, pred_log_len = self.encode_context(q_feats, q_mask)
        if target_lens is None:
            pred_lens = pred_log_len.exp().round().long().clamp(1, MAX_WAN_LEN)
            max_t = int(pred_lens.max().item())
            return self.decode_to_length(ctx, q_mask, pred_lens, max_t), pred_log_len, pred_lens
        max_t = int(target_lens.max().item())
        return self.decode_to_length(ctx, q_mask, target_lens, max_t), pred_log_len, target_lens


def to_wan512(valid_seq: torch.Tensor) -> torch.Tensor:
    L = min(valid_seq.shape[0], MAX_WAN_LEN)
    out = torch.zeros(MAX_WAN_LEN, 4096, device=valid_seq.device, dtype=valid_seq.dtype)
    out[:L] = valid_seq[:L]
    return out


