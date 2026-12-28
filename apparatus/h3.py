from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

SEG_TEXT, SEG_VIS, SEG_DLG_HDR, SEG_DLG_BODY, SEG_DLG_FTR = range(5)

def continuous_sin_pe(coords: torch.Tensor, dim: int, dtype: torch.dtype) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        torch.arange(half, device=coords.device, dtype=torch.float32) * (-math.log(1000.0) / max(1, half - 1))
    )
    ang = coords.float().unsqueeze(-1) * freqs.view(1, 1, -1) * 2.0 * math.pi
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).to(dtype)


def make_norm_coords(lengths: torch.Tensor, max_len: int, device: torch.device) -> torch.Tensor:
    pos = torch.arange(max_len, device=device, dtype=torch.float32).unsqueeze(0)
    denom = (lengths.float() - 1.0).clamp_min(1.0).unsqueeze(1)
    return (pos / denom).clamp(0.0, 1.0)


class LayerScaleEncoderBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ffn_dim: int, init_scale: float = 0.25):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=0.05, batch_first=True)
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, dim),
        )
        self.g1 = nn.Parameter(torch.full((dim,), init_scale))
        self.gc = nn.Parameter(torch.full((dim,), init_scale))
        self.g2 = nn.Parameter(torch.full((dim,), init_scale))

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.g1 * self.attn(h, h, h, key_padding_mask=pad_mask, need_weights=False)[0]
        # Local depthwise conv for sharp adjacent-subword phonetic coupling
        if pad_mask is not None:
            valid = (~pad_mask).unsqueeze(-1).to(x.dtype)
            xc = self.dwconv((x * valid).transpose(1, 2)).transpose(1, 2) * valid
        else:
            xc = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        x = x + self.gc * xc
        x = x + self.g2 * self.ffn(self.norm2(x))
        return x


class CrossResampleBlockV2(nn.Module):
    def __init__(self, dim: int, heads: int, ffn_dim: int, init_scale: float = 0.25):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.norm_self = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, dim),
        )
        self.g1 = nn.Parameter(torch.full((dim,), init_scale))
        self.gc = nn.Parameter(torch.full((dim,), init_scale))
        self.g2 = nn.Parameter(torch.full((dim,), init_scale))
        self.g3 = nn.Parameter(torch.full((dim,), init_scale))

    def forward(
        self,
        q_seq: torch.Tensor,
        ctx: torch.Tensor,
        ctx_pad_mask: torch.Tensor | None = None,
        q_pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self.norm_q(q_seq)
        kv = self.norm_kv(ctx)
        q_seq = q_seq + self.g1 * self.cross_attn(q, kv, kv, key_padding_mask=ctx_pad_mask, need_weights=False)[0]
        if q_pad_mask is not None:
            valid = (~q_pad_mask).unsqueeze(-1).to(q_seq.dtype)
            qc = self.dwconv((q_seq * valid).transpose(1, 2)).transpose(1, 2) * valid
        else:
            qc = self.dwconv(q_seq.transpose(1, 2)).transpose(1, 2)
        q_seq = q_seq + self.gc * qc
        s = self.norm_self(q_seq)
        q_seq = q_seq + self.g2 * self.self_attn(s, s, s, key_padding_mask=q_pad_mask, need_weights=False)[0]
        q_seq = q_seq + self.g3 * self.ffn(self.norm_ffn(q_seq))
        return q_seq


class UnifiedQwen4ToH3ConnectorV2(nn.Module):
    """Phonetic-Sharp Unified Multimodal Connector V2: Qwen4 (L0,L20,L30,L40 = 8192d) -> MiniMax-H3 (5120d)."""

    def __init__(self, in_layers: int = 4, in_dim: int = 2048, d_model: int = 1280, heads: int = 20, out_dim: int = 5120):
        super().__init__()
        self.in_layers = in_layers
        self.in_dim = in_dim
        self.d_model = d_model
        self.out_dim = out_dim
        ffn_dim = 3584

        self.in_proj = nn.Sequential(
            nn.Linear(in_layers * in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(d_model, d_model),
        )
        self.mod_emb = nn.Embedding(2, d_model)

        self.encoder_blocks = nn.ModuleList([
            LayerScaleEncoderBlock(d_model, heads, ffn_dim, init_scale=0.25) for _ in range(4)
        ])

        self.pos_mlp = nn.Sequential(
            nn.Linear(d_model + 1, d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(d_model, d_model),
        )

        # Text resampler + Direct Token-Aligned Residual Highway for exact Chinese character identity!
        self.text_resamplers = nn.ModuleList([
            CrossResampleBlockV2(d_model, heads, ffn_dim, init_scale=0.25) for _ in range(4)
        ])
        self.text_out_norm = nn.LayerNorm(d_model)
        self.text_out_proj = nn.Sequential(
            nn.Linear(d_model, 2560),
            nn.GELU(approximate="tanh"),
            nn.Linear(2560, out_dim),
        )
        # Direct lexical highway from position-aligned raw (L0,L20,L30,L40) features straight to 5120d!
        self.text_direct_skip = nn.Linear(in_layers * in_dim, out_dim)
        self.text_skip_gain = nn.Parameter(torch.full((out_dim,), 0.15))

        # Dedicated learnable tok0 scale gate (allows clean 15,372 attention-sink magnitude without distorting tok 1..L-1!)
        self.tok0_scale = nn.Parameter(torch.tensor(45.0))
        self.normal_scale = nn.Parameter(torch.tensor(8.0))

        # Vision 1-to-1 spatial head + direct skip highway
        self.vis_blocks = nn.ModuleList([
            CrossResampleBlockV2(d_model, heads, ffn_dim, init_scale=0.25) for _ in range(2)
        ])
        self.vis_out_norm = nn.LayerNorm(d_model)
        self.vis_out_proj = nn.Sequential(
            nn.Linear(d_model, 2560),
            nn.GELU(approximate="tanh"),
            nn.Linear(2560, out_dim),
        )
        self.vis_direct_skip = nn.Linear(in_layers * in_dim, out_dim)
        self.vis_skip_gain = nn.Parameter(torch.full((out_dim,), 0.15))

    def encode_sequence(
        self, q_feats: torch.Tensor, q_mask: torch.Tensor, q_is_vis: torch.Tensor | None = None
    ) -> torch.Tensor:
        B, L_q, nL, D = q_feats.shape
        x = self.in_proj(q_feats.reshape(B, L_q, nL * D))
        mod_ids = torch.zeros((B, L_q), dtype=torch.long, device=x.device) if q_is_vis is None else q_is_vis.long()
        q_lens = q_mask.sum(dim=1)
        q_coords = make_norm_coords(q_lens, L_q, x.device)
        x = x + self.mod_emb(mod_ids).to(x.dtype) + continuous_sin_pe(q_coords, self.d_model, x.dtype)
        pad_mask = ~q_mask
        for blk in self.encoder_blocks:
            x = blk(x, pad_mask=pad_mask)
        return x

    def decode_text_span(
        self,
        ctx: torch.Tensor,
        ctx_mask: torch.Tensor,
        target_lens: torch.Tensor,
        max_t: int,
        raw_src_flat: torch.Tensor,         # [B, L_span, in_layers*in_dim]
        span_ctx: torch.Tensor | None = None,
        span_mask: torch.Tensor | None = None,
        is_seq_start: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = ctx.shape[0]
        device = ctx.device
        t_pos = torch.arange(max_t, device=device).unsqueeze(0)
        t_mask = t_pos < target_lens.unsqueeze(1)
        t_coords = make_norm_coords(target_lens, max_t, device)
        pe = continuous_sin_pe(t_coords, self.d_model, ctx.dtype)
        log_lt = torch.log(target_lens.float().clamp_min(1.0)).view(B, 1, 1).expand(B, max_t, 1).to(ctx.dtype)

        src = ctx if span_ctx is None else span_ctx
        s_mask = ctx_mask if span_mask is None else span_mask
        s_lens = s_mask.sum(dim=1).clamp_min(1)
        s_idx = (t_coords * (s_lens.float().unsqueeze(1) - 1.0)).round().long().clamp(0, src.shape[1] - 1)

        gathered_ctx = torch.gather(src, 1, s_idx.unsqueeze(-1).expand(-1, -1, self.d_model))
        gathered_raw = torch.gather(raw_src_flat, 1, s_idx.unsqueeze(-1).expand(-1, -1, raw_src_flat.shape[-1]))
        q_seq = self.pos_mlp(torch.cat([pe, log_lt], dim=-1)) + gathered_ctx

        ctx_pad_mask = ~ctx_mask
        q_pad_mask = ~t_mask
        for blk in self.text_resamplers:
            q_seq = blk(q_seq, ctx, ctx_pad_mask=ctx_pad_mask, q_pad_mask=q_pad_mask)

        out = self.text_out_proj(self.text_out_norm(q_seq)) + self.text_skip_gain * self.text_direct_skip(gathered_raw)
        # Apply clean magnitude calibration (distinct tok0 sink scale vs normal token scale!)
        scale = torch.full((1, max_t, 1), 1.0, device=device, dtype=out.dtype) * self.normal_scale.to(out.dtype)
        if is_seq_start and max_t > 0:
            scale[:, 0:1, :] = self.tok0_scale.to(out.dtype)
        out = out * scale
        return out * t_mask.unsqueeze(-1).to(out.dtype), t_mask

    def forward_text_batch(
        self, q_feats: torch.Tensor, q_mask: torch.Tensor, target_lens: torch.Tensor, max_t: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L_q, nL, D = q_feats.shape
        ctx = self.encode_sequence(q_feats, q_mask, q_is_vis=None)
        raw_flat = q_feats.reshape(B, L_q, nL * D)
        return self.decode_text_span(ctx, q_mask, target_lens, max_t, raw_src_flat=raw_flat, is_seq_start=True)

    def forward_mm_item(
        self,
        q_feats_1: torch.Tensor,
        q_is_vis_1: torch.Tensor,
        q_segs: list[list[int]],
        target_segs: list[list[int]] | None = None,
    ) -> tuple[torch.Tensor, list[int]]:
        B, L_q, nL, D = q_feats_1.shape
        q_mask = torch.ones((1, L_q), dtype=torch.bool, device=q_feats_1.device)
        ctx = self.encode_sequence(q_feats_1, q_mask, q_is_vis=q_is_vis_1)
        raw_flat = q_feats_1.reshape(1, L_q, nL * D)

        out_parts, out_tags = [], []
        pos = 0
        for s_i, (is_v, s_len) in enumerate(q_segs):
            seg_ctx = ctx[:, pos : pos + s_len]
            seg_raw = raw_flat[:, pos : pos + s_len]
            pos += s_len
            if is_v == 1:
                v_h = seg_ctx
                for blk in self.vis_blocks:
                    v_h = blk(v_h, ctx, ctx_pad_mask=None, q_pad_mask=None)
                v_out = (self.vis_out_proj(self.vis_out_norm(v_h)) + self.vis_skip_gain * self.vis_direct_skip(seg_raw)) * self.normal_scale.to(v_h.dtype)
                out_parts.append(v_out)
                out_tags.extend([1] * s_len)
            else:
                seg_mask = torch.ones((1, s_len), dtype=torch.bool, device=ctx.device)
                tgt_len = int(target_segs[s_i][1]) if target_segs is not None else s_len
                t_lens = torch.tensor([tgt_len], dtype=torch.long, device=ctx.device)
                t_out, _ = self.decode_text_span(
                    ctx, q_mask, t_lens, tgt_len, raw_src_flat=seg_raw,
                    span_ctx=seg_ctx, span_mask=seg_mask, is_seq_start=(s_i == 0),
                )
                out_parts.append(t_out)
                out_tags.extend([0] * tgt_len)

        return torch.cat(out_parts, dim=1), out_tags


class SharpPhoneticBlock(nn.Module):
    """Cross-attention + self-attention + FFN with ZERO Conv1d smearing across adjacent characters!"""

    def __init__(self, dim: int, heads: int, ffn_dim: int, init_scale: float = 0.25):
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
        self.g1 = nn.Parameter(torch.full((dim,), init_scale))
        self.g2 = nn.Parameter(torch.full((dim,), init_scale))
        self.g3 = nn.Parameter(torch.full((dim,), init_scale))

    def forward(
        self,
        q_seq: torch.Tensor,
        ctx: torch.Tensor,
        ctx_pad_mask: torch.Tensor | None = None,
        q_pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self.norm_q(q_seq)
        kv = self.norm_kv(ctx)
        q_seq = q_seq + self.g1 * self.cross_attn(q, kv, kv, key_padding_mask=ctx_pad_mask, need_weights=False)[0]
        s = self.norm_self(q_seq)
        q_seq = q_seq + self.g2 * self.self_attn(s, s, s, key_padding_mask=q_pad_mask, need_weights=False)[0]
        q_seq = q_seq + self.g3 * self.ffn(self.norm_ffn(q_seq))
        return q_seq


class UnifiedQwen4ToH3ConnectorV4(UnifiedQwen4ToH3ConnectorV2):
    """V4: Zero-Stutter Exact 1-to-1 Character Phonetic + 1-to-1 Vision + Text Connector."""

    def __init__(
        self,
        in_layers: int = 4,
        in_dim: int = 2048,
        d_model: int = 1280,
        heads: int = 20,
        out_dim: int = 5120,
        hdr_tgt_len: int = 5,
        ftr_tgt_len: int = 1,
    ):
        super().__init__(in_layers=in_layers, in_dim=in_dim, d_model=d_model, heads=heads, out_dim=out_dim)
        self.hdr_tgt_len = hdr_tgt_len
        self.ftr_tgt_len = ftr_tgt_len
        ffn_dim = 3584

        # 1. Exact 1-to-1 Zero-Smear Character Phonetic Body Head (SEG_DLG_BODY)
        self.body_pos_mlp = nn.Sequential(
            nn.Linear(d_model + 1, d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(d_model, d_model),
        )
        self.body_blocks = nn.ModuleList([
            SharpPhoneticBlock(d_model, heads, ffn_dim, init_scale=0.25) for _ in range(4)
        ])
        self.body_out_norm = nn.LayerNorm(d_model)
        self.body_out_proj = nn.Sequential(
            nn.Linear(d_model, 2560),
            nn.GELU(approximate="tanh"),
            nn.Linear(2560, out_dim),
        )
        self.body_phonetic_mlp = nn.Sequential(
            nn.LayerNorm(in_layers * in_dim),
            nn.Linear(in_layers * in_dim, 4096),
            nn.GELU(approximate="tanh"),
            nn.Linear(4096, out_dim),
        )
        self.body_skip_gain = nn.Parameter(torch.full((out_dim,), 0.75))
        self.body_scale = nn.Parameter(torch.tensor(8.0))

        # 2. Dedicated exact-length Dialogue Header (<d>[Chinese]  -> 5 Q3 toks) & Footer (</d> -> 1 Q3 tok)
        self.tag_hdr_queries = nn.Parameter(torch.randn(1, hdr_tgt_len, d_model) * 0.02)
        self.tag_ftr_queries = nn.Parameter(torch.randn(1, ftr_tgt_len, d_model) * 0.02)
        self.tag_blocks = nn.ModuleList([
            SharpPhoneticBlock(d_model, heads, ffn_dim, init_scale=0.25) for _ in range(2)
        ])
        self.tag_out_norm = nn.LayerNorm(d_model)
        self.tag_out_proj = nn.Sequential(
            nn.Linear(d_model, 2560),
            nn.GELU(approximate="tanh"),
            nn.Linear(2560, out_dim),
        )
        self.tag_scale = nn.Parameter(torch.tensor(8.0))

    def decode_dlg_body(
        self,
        ctx: torch.Tensor,            # [B, L_full, d_model]
        ctx_mask: torch.Tensor,       # [B, L_full]
        span_ctx: torch.Tensor,       # [B, L_c, d_model]
        span_mask: torch.Tensor,      # [B, L_c]
        raw_src_flat: torch.Tensor,   # [B, L_c, 8192]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """STRICT 1-to-1 character decoding: output length == input char length, ZERO resampling stretch!"""
        B, L_c, _ = span_ctx.shape
        device = ctx.device
        lens = span_mask.sum(dim=1).clamp_min(1)
        coords = make_norm_coords(lens, L_c, device)
        pe = continuous_sin_pe(coords, self.d_model, ctx.dtype)
        log_l = torch.log(lens.float()).view(B, 1, 1).expand(B, L_c, 1).to(ctx.dtype)

        q_seq = span_ctx + self.body_pos_mlp(torch.cat([pe, log_l], dim=-1))
        ctx_pad_mask = ~ctx_mask
        q_pad_mask = ~span_mask
        for blk in self.body_blocks:
            q_seq = blk(q_seq, ctx, ctx_pad_mask=ctx_pad_mask, q_pad_mask=q_pad_mask)

        out = (
            self.body_out_proj(self.body_out_norm(q_seq))
            + self.body_skip_gain * self.body_phonetic_mlp(raw_src_flat)
        ) * self.body_scale.to(q_seq.dtype)
        return out * span_mask.unsqueeze(-1).to(out.dtype), span_mask

    def decode_dlg_tag(
        self,
        ctx: torch.Tensor,
        ctx_mask: torch.Tensor,
        span_ctx: torch.Tensor,
        span_mask: torch.Tensor,
        is_hdr: bool,
        tgt_len: int | None = None,
    ) -> torch.Tensor:
        """Decode exact Q3 tag length (5 toks for `<d>[Chinese] `, 1 tok for `</d>`)."""
        B = ctx.shape[0]
        q_base = self.tag_hdr_queries if is_hdr else self.tag_ftr_queries
        L_t = q_base.shape[1] if tgt_len is None else tgt_len
        if L_t <= q_base.shape[1]:
            q_seq = q_base[:, :L_t].expand(B, -1, -1).to(ctx.dtype)
        else:
            q_seq = F.interpolate(q_base.float().transpose(1, 2), size=L_t, mode="linear", align_corners=True).transpose(1, 2).to(ctx.dtype).expand(B, -1, -1)
        # Seed with mean of Q4 tag span context so language/tag nuances pass straight through
        s_w = span_mask.float().unsqueeze(-1)
        span_mean = (span_ctx.float() * s_w).sum(dim=1, keepdim=True) / s_w.sum(dim=1, keepdim=True).clamp_min(1.0)
        q_seq = q_seq + span_mean.to(ctx.dtype)
        ctx_pad_mask = ~ctx_mask
        for blk in self.tag_blocks:
            q_seq = blk(q_seq, ctx, ctx_pad_mask=ctx_pad_mask, q_pad_mask=None)
        return self.tag_out_proj(self.tag_out_norm(q_seq)) * self.tag_scale.to(q_seq.dtype)

    def forward_v4_item(
        self,
        q_feats_1: torch.Tensor,               # [1, L_slots, 4, 2048]
        q_is_vis_1: torch.Tensor | None,       # [1, L_slots] bool or None
        q_segs: list[list[int]],               # [[seg_type, seg_len], ...]
        target_segs: list[list[int]] | None = None,
    ) -> tuple[torch.Tensor, list[int]]:
        """Unified zero-stutter forward for T2VA, Ref2VA, and FL2VA."""
        _, L_q, nL, D = q_feats_1.shape
        q_mask = torch.ones((1, L_q), dtype=torch.bool, device=q_feats_1.device)
        ctx = self.encode_sequence(q_feats_1, q_mask, q_is_vis=q_is_vis_1)
        raw_flat = q_feats_1.reshape(1, L_q, nL * D)

        out_parts, out_tags = [], []
        pos = 0
        for s_i, (s_type, s_len) in enumerate(q_segs):
            seg_ctx = ctx[:, pos : pos + s_len]
            seg_raw = raw_flat[:, pos : pos + s_len]
            seg_mask = torch.ones((1, s_len), dtype=torch.bool, device=ctx.device)
            pos += s_len

            if s_type == SEG_VIS:
                v_h = seg_ctx
                for blk in self.vis_blocks:
                    v_h = blk(v_h, ctx, ctx_pad_mask=None, q_pad_mask=None)
                v_out = (
                    self.vis_out_proj(self.vis_out_norm(v_h))
                    + self.vis_skip_gain * self.vis_direct_skip(seg_raw)
                ) * self.normal_scale.to(v_h.dtype)
                out_parts.append(v_out)
                out_tags.extend([1] * s_len)
            elif s_type == SEG_DLG_HDR:
                tgt_len = int(target_segs[s_i][1]) if target_segs is not None else self.hdr_tgt_len
                h_out = self.decode_dlg_tag(ctx, q_mask, seg_ctx, seg_mask, is_hdr=True, tgt_len=tgt_len)
                out_parts.append(h_out)
                out_tags.extend([0] * tgt_len)
            elif s_type == SEG_DLG_BODY:
                b_out, _ = self.decode_dlg_body(ctx, q_mask, seg_ctx, seg_mask, seg_raw)
                out_parts.append(b_out)
                out_tags.extend([0] * s_len)
            elif s_type == SEG_DLG_FTR:
                tgt_len = int(target_segs[s_i][1]) if target_segs is not None else self.ftr_tgt_len
                f_out = self.decode_dlg_tag(ctx, q_mask, seg_ctx, seg_mask, is_hdr=False, tgt_len=tgt_len)
                out_parts.append(f_out)
                out_tags.extend([0] * tgt_len)
            else:
                tgt_len = int(target_segs[s_i][1]) if target_segs is not None else s_len
                t_lens = torch.tensor([tgt_len], dtype=torch.long, device=ctx.device)
                t_out, _ = self.decode_text_span(
                    ctx, q_mask, t_lens, tgt_len, raw_src_flat=seg_raw,
                    span_ctx=seg_ctx, span_mask=seg_mask, is_seq_start=(s_i == 0),
                )
                out_parts.append(t_out)
                out_tags.extend([0] * tgt_len)

        return torch.cat(out_parts, dim=1), out_tags

    def forward_v4_batch(
        self,
        q_feats: torch.Tensor,
        q_mask: torch.Tensor,
        q_segs_batch: list[list[list[int]]],
        t_segs_batch: list[list[list[int]]],
        max_t: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L_q, nL, D = q_feats.shape
        device = q_feats.device
        ctx = self.encode_sequence(q_feats, q_mask, q_is_vis=None)
        raw_flat = q_feats.reshape(B, L_q, nL * D)

        groups: dict[str, list[tuple[int, int, int, int, int]]] = {
            "start": [], "mid": [], "hdr": [], "body": [], "ftr": [],
        }
        for bi in range(B):
            q_pos = 0
            t_pos = 0
            for si, ((st, q_sl), (_, t_sl)) in enumerate(zip(q_segs_batch[bi], t_segs_batch[bi])):
                rec = (bi, q_pos, q_sl, t_pos, t_sl)
                if st == SEG_DLG_HDR:
                    groups["hdr"].append(rec)
                elif st == SEG_DLG_BODY:
                    groups["body"].append(rec)
                elif st == SEG_DLG_FTR:
                    groups["ftr"].append(rec)
                elif si == 0:
                    groups["start"].append(rec)
                else:
                    groups["mid"].append(rec)
                q_pos += q_sl
                t_pos += t_sl

        h_hat = torch.zeros((B, max_t, self.out_dim), dtype=ctx.dtype, device=device)
        t_lens = torch.tensor([sum(sl for _, sl in ts) for ts in t_segs_batch], dtype=torch.long, device=device)
        t_mask = torch.arange(max_t, device=device).unsqueeze(0) < t_lens.unsqueeze(1)

        def _pack(recs):
            N = len(recs)
            b_ids = torch.tensor([r[0] for r in recs], dtype=torch.long, device=device)
            max_qs = max(r[2] for r in recs)
            span_ctx = torch.zeros((N, max_qs, self.d_model), dtype=ctx.dtype, device=device)
            span_raw = torch.zeros((N, max_qs, nL * D), dtype=ctx.dtype, device=device)
            span_mask = torch.zeros((N, max_qs), dtype=torch.bool, device=device)
            for ni, (bi, qp, qsl, _, _) in enumerate(recs):
                span_ctx[ni, :qsl] = ctx[bi, qp : qp + qsl]
                span_raw[ni, :qsl] = raw_flat[bi, qp : qp + qsl]
                span_mask[ni, :qsl] = True
            return b_ids, span_ctx, span_raw, span_mask

        for kind in ("start", "mid"):
            recs = groups[kind]
            if not recs:
                continue
            b_ids, span_ctx, span_raw, span_mask = _pack(recs)
            tgt_lens = torch.tensor([r[4] for r in recs], dtype=torch.long, device=device)
            max_ts = max(r[4] for r in recs)
            out, _ = self.decode_text_span(
                ctx[b_ids], q_mask[b_ids], tgt_lens, max_ts, raw_src_flat=span_raw,
                span_ctx=span_ctx, span_mask=span_mask, is_seq_start=(kind == "start"),
            )
            for ni, (bi, _, _, tp, tsl) in enumerate(recs):
                h_hat[bi, tp : tp + tsl] = out[ni, :tsl]

        if groups["body"]:
            recs = groups["body"]
            b_ids, span_ctx, span_raw, span_mask = _pack(recs)
            out, _ = self.decode_dlg_body(ctx[b_ids], q_mask[b_ids], span_ctx, span_mask, span_raw)
            for ni, (bi, _, _, tp, tsl) in enumerate(recs):
                h_hat[bi, tp : tp + tsl] = out[ni, :tsl]

        for kind, is_hdr in (("hdr", True), ("ftr", False)):
            recs = groups[kind]
            if not recs:
                continue
            b_ids, span_ctx, _, span_mask = _pack(recs)
            max_ts = max(r[4] for r in recs)
            out = self.decode_dlg_tag(ctx[b_ids], q_mask[b_ids], span_ctx, span_mask, is_hdr=is_hdr, tgt_len=max_ts)
            for ni, (bi, _, _, tp, tsl) in enumerate(recs):
                h_hat[bi, tp : tp + tsl] = out[ni, :tsl]

        return h_hat, t_mask


