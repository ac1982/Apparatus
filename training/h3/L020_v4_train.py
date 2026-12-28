from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from L019_v2_train import (
    FrozenH3Oracle,
    SAMPLE_DIT_LAYERS,
    UnifiedQwen4ToH3ConnectorV2,
    continuous_sin_pe,
    make_norm_coords,
)
from L020_v4_extract import SEG_DLG_BODY, SEG_DLG_FTR, SEG_DLG_HDR, SEG_VIS

FEAT_V4_DIR = Path("work/tmp_l020_v4_feats")
H3_MODEL_DIR = Path("work/h3_model")
WORK_DIR = Path("work/video_work/L020")
V3_CKPT_PATH = Path("work/video_work/L019/connector_h3_v3_best.pt")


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


def collate_v4(q4_csr: dict, h3_csr: dict, idxs: list[int], device: torch.device):
    B = len(idxs)
    q_lens = [int(q4_csr["offsets"][i + 1] - q4_csr["offsets"][i]) for i in idxs]
    t_lens = [int(h3_csr["offsets"][i + 1] - h3_csr["offsets"][i]) for i in idxs]
    max_q, max_t = max(q_lens), max(t_lens)
    q_feats = torch.zeros((B, max_q, 4, 2048), dtype=torch.bfloat16)
    q_mask = torch.zeros((B, max_q), dtype=torch.bool)
    h_ref = torch.zeros((B, max_t, 5120), dtype=torch.bfloat16)
    slot_types = torch.zeros((B, max_t), dtype=torch.uint8)
    q_segs_b, t_segs_b = [], []
    for bi, idx in enumerate(idxs):
        qs0, qs1 = int(q4_csr["offsets"][idx]), int(q4_csr["offsets"][idx + 1])
        ts0, ts1 = int(h3_csr["offsets"][idx]), int(h3_csr["offsets"][idx + 1])
        q_feats[bi, : qs1 - qs0] = q4_csr["feats"][qs0:qs1]
        q_mask[bi, : qs1 - qs0] = True
        h_ref[bi, : ts1 - ts0] = h3_csr["feats"][ts0:ts1]
        slot_types[bi, : ts1 - ts0] = h3_csr["slot_types"][ts0:ts1]
        q_segs_b.append(q4_csr["segs"][idx])
        t_segs_b.append(h3_csr["segs"][idx])
    return q_feats.to(device), q_mask.to(device), h_ref.to(device), slot_types.to(device), q_segs_b, t_segs_b, max_t


def compute_loss_v4(
    h_hat: torch.Tensor,
    h_ref: torch.Tensor,
    t_mask: torch.Tensor,
    slot_types: torch.Tensor,
    oracle_fl: FrozenH3Oracle,
    oracle_ref: FrozenH3Oracle | None,
    layer_ids: list[int],
) -> tuple[torch.Tensor, dict[str, float]]:
    is_body = slot_types == SEG_DLG_BODY
    is_tag = (slot_types == SEG_DLG_HDR) | (slot_types == SEG_DLG_FTR)
    tok_w = torch.ones_like(t_mask, dtype=torch.float32)
    tok_w = torch.where(is_tag, torch.full_like(tok_w, 3.0), tok_w)
    tok_w = torch.where(is_body, torch.full_like(tok_w, 6.0), tok_w)
    w = tok_w * t_mask.float()
    w_denom = w.sum().clamp_min(1.0)
    u_denom = t_mask.float().sum().clamp_min(1.0)

    h_hat_f, h_ref_f = h_hat.float(), h_ref.float()
    h_hat_n = h_hat_f.norm(dim=-1).clamp_min(1e-3)
    h_ref_n = h_ref_f.norm(dim=-1).detach().clamp_min(1e-3)
    per_tok_h50_rel = (h_hat_f - h_ref_f).pow(2).sum(dim=-1) / (h_ref_n.pow(2) + 1e-2)
    h50_rel = (per_tok_h50_rel * w).sum() / w_denom
    cos_tok = F.cosine_similarity(h_hat_f, h_ref_f, dim=-1)
    h50_cos = (cos_tok * t_mask.float()).sum() / u_denom
    h50_cos_w = (cos_tok * w).sum() / w_denom
    log_norm_loss = (F.smooth_l1_loss(torch.log(h_hat_n), torch.log(h_ref_n), reduction="none") * w).sum() / w_denom

    norm_mask = t_mask.clone()
    if norm_mask.shape[1] > 1:
        norm_mask[:, 0] = False
    nm_f = norm_mask.float()
    norm_ratio = ((h_hat_n / h_ref_n) * nm_f).sum() / nm_f.sum().clamp_min(1.0)

    bm = (is_body & t_mask).float()
    tm_tag = (is_tag & t_mask).float()
    pm = ((~is_body) & (~is_tag) & t_mask).float()
    body_cos = float(((cos_tok * bm).sum() / bm.sum().clamp_min(1.0)).item()) if bm.sum() > 0 else 0.0
    tag_cos = float(((cos_tok * tm_tag).sum() / tm_tag.sum().clamp_min(1.0)).item()) if tm_tag.sum() > 0 else 0.0
    pre_cos = float(((cos_tok * pm).sum() / pm.sum().clamp_min(1.0)).item()) if pm.sum() > 0 else 0.0

    r_ref = oracle_fl.refine(h_ref).detach()
    r_hat = oracle_fl.refine(h_hat)
    rf_ref, rf_hat = r_ref.float(), r_hat.float()
    per_tok_r_rel = (rf_hat - rf_ref).pow(2).sum(dim=-1) / (rf_ref.pow(2).sum(dim=-1).detach() + 1e-2)
    r_rel = (per_tok_r_rel * w).sum() / w_denom
    r_cos_tok = F.cosine_similarity(rf_hat, rf_ref, dim=-1)
    r_cos = (r_cos_tok * t_mask.float()).sum() / u_denom
    r_cos_w = (r_cos_tok * w).sum() / w_denom
    body_ref_cos = float(((r_cos_tok * bm).sum() / bm.sum().clamp_min(1.0)).item()) if bm.sum() > 0 else 0.0

    a_rel, a_cos = oracle_fl.dit_attn_loss(r_hat, r_ref, t_mask, tok_w, layer_ids)

    loss = (
        1.8 * h50_rel
        + 1.4 * (1.0 - h50_cos_w)
        + 0.4 * log_norm_loss
        + 1.6 * r_rel
        + 1.4 * (1.0 - r_cos_w)
        + 0.7 * a_rel
        + 0.4 * (1.0 - a_cos)
    )

    if oracle_ref is not None:
        rr_ref = oracle_ref.refine(h_ref).detach()
        rr_hat = oracle_ref.refine(h_hat)
        per_tok_rr = (rr_hat.float() - rr_ref.float()).pow(2).sum(dim=-1) / (rr_ref.float().pow(2).sum(dim=-1).detach() + 1e-2)
        rr_rel = (per_tok_rr * w).sum() / w_denom
        rr_cos = (F.cosine_similarity(rr_hat.float(), rr_ref.float(), dim=-1) * w).sum() / w_denom
        loss = loss + 0.5 * rr_rel + 0.4 * (1.0 - rr_cos)

    return loss, {
        "h50_cos": float(h50_cos.item()),
        "pre_cos": pre_cos,
        "body_cos": body_cos,
        "body_ref_cos": body_ref_cos,
        "tag_cos": tag_cos,
        "norm_ratio": float(norm_ratio.item()),
        "ref_cos": float(r_cos.item()),
        "attn_cos": float(a_cos.item()),
    }


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    t0 = time.time()

    print("[L020-v4-S2] Loading v4 exact 1-to-1 CSR features...", flush=True)
    q4_v4 = torch.load(FEAT_V4_DIR / "q4_v4_csr.pt", map_location="cpu", weights_only=True)
    h3_v4 = torch.load(FEAT_V4_DIR / "h3_v4_csr.pt", map_location="cpu", weights_only=True)
    hdr_tgt_len = int(h3_v4["hdr_len"])
    ftr_tgt_len = int(h3_v4["ftr_len"])

    n_v4 = len(q4_v4["offsets"]) - 1
    valid_v4 = [
        i for i in range(n_v4)
        if len(q4_v4["segs"][i]) == len(h3_v4["segs"][i])
        and all(
            (a[0] == b[0]) and (a[0] != SEG_DLG_BODY or a[1] == b[1])
            for a, b in zip(q4_v4["segs"][i], h3_v4["segs"][i])
        )
    ]
    print(f"[L020-v4-S2] valid_v4={len(valid_v4)}/{n_v4} (100% exact body N==N!) | hdr={hdr_tgt_len}, ftr={ftr_tgt_len} | loaded in {time.time()-t0:.1f}s", flush=True)

    rng = random.Random(20261228)
    rng.shuffle(valid_v4)
    val_v4, train_v4 = valid_v4[:400], valid_v4[400:]

    oracle_fl = FrozenH3Oracle(H3_MODEL_DIR / "transformer", SAMPLE_DIT_LAYERS, device)
    oracle_ref = (
        FrozenH3Oracle(H3_MODEL_DIR / "transformer_ref", SAMPLE_DIT_LAYERS[:2], device)
        if (H3_MODEL_DIR / "transformer_ref" / "config.json").exists()
        else None
    )

    conn = UnifiedQwen4ToH3ConnectorV4(
        in_layers=4, in_dim=2048, d_model=1280, heads=20, out_dim=5120,
        hdr_tgt_len=hdr_tgt_len, ftr_tgt_len=ftr_tgt_len,
    ).to(device=device, dtype=torch.bfloat16)

    # Warm-start shared encoder, text_resamplers, and vis_blocks from L019-v3!
    v3_ckpt = torch.load(V3_CKPT_PATH, map_location="cpu", weights_only=True)
    v3_sd = v3_ckpt["state_dict"]
    own_sd = conn.state_dict()
    loaded_shared = 0
    for k, v in v3_sd.items():
        if k in own_sd and own_sd[k].shape == v.shape:
            own_sd[k].copy_(v)
            loaded_shared += 1
    # Also transfer v3's learned phonetic MLP weights directly into v4's body_phonetic_mlp!
    for k_old, k_new in [
        ("dlg_pos_mlp.", "body_pos_mlp."),
        ("dlg_out_norm.", "body_out_norm."),
        ("dlg_out_proj.", "body_out_proj."),
        ("dlg_phonetic_mlp.", "body_phonetic_mlp."),
    ]:
        for k, v in v3_sd.items():
            if k.startswith(k_old):
                kn = k_new + k[len(k_old):]
                if kn in own_sd and own_sd[kn].shape == v.shape:
                    own_sd[kn].copy_(v)
    conn.load_state_dict(own_sd)
    print(f"[L020-v4-S2] Warm-started {loaded_shared} shared tensors (+ phonetic MLP) from L019-v3!", flush=True)

    # FREEZE vis_blocks/vis_out_*/vis_direct_skip/vis_skip_gain completely so Ref2VA stays 100% locked at 0.90+!
    for n, p in conn.named_parameters():
        if n.startswith("vis_"):
            p.requires_grad_(False)

    new_params = [p for n, p in conn.named_parameters() if p.requires_grad and (n.startswith("body_") or n.startswith("tag_"))]
    base_params = [p for n, p in conn.named_parameters() if p.requires_grad and not (n.startswith("body_") or n.startswith("tag_"))]
    n_total = sum(p.numel() for p in conn.parameters())
    n_train = sum(p.numel() for p in conn.parameters() if p.requires_grad)
    print(f"[L020-v4-S2] ConnectorV4 params: total={n_total/1e6:.2f}M, trainable={n_train/1e6:.2f}M (vis_blocks frozen!)", flush=True)

    total_steps = 3600
    warmup_steps = 250
    new_lr = 3.0e-4
    base_lr = 3.0e-5
    opt = torch.optim.AdamW(
        [{"params": new_params, "lr": new_lr}, {"params": base_params, "lr": base_lr}],
        betas=(0.9, 0.95),
        weight_decay=1e-2,
    )

    def lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    def evaluate() -> dict:
        conn.eval()
        acc = {k: [] for k in ("h50_cos", "pre_cos", "body_cos", "body_ref_cos", "tag_cos", "norm_ratio", "ref_cos", "attn_cos")}
        with torch.inference_mode():
            for p in range(0, len(val_v4), 20):
                bi = val_v4[p : p + 20]
                qf, qm, href, stypes, qsb, tsb, max_t = collate_v4(q4_v4, h3_v4, bi, device)
                hhat, tm = conn.forward_v4_batch(qf, qm, qsb, tsb, max_t)
                _, st = compute_loss_v4(hhat, href, tm, stypes, oracle_fl, None, [0, 2, 5])
                for k in acc:
                    acc[k].append(st[k])
        conn.train()
        return {f"val_{k}": sum(v) / len(v) for k, v in acc.items()}

    best_score = -1.0
    ema_loss = None
    spikes = 0
    history = []
    t_train = time.time()
    conn.train()

    for step in range(1, total_steps + 1):
        m = lr_mult(step - 1)
        opt.param_groups[0]["lr"] = new_lr * m
        opt.param_groups[1]["lr"] = base_lr * m
        opt.zero_grad(set_to_none=True)

        b_idxs = [train_v4[rng.randrange(len(train_v4))] for _ in range(16)]
        qf, qm, href, stypes, qsb, tsb, max_t = collate_v4(q4_v4, h3_v4, b_idxs, device)
        hhat, tm = conn.forward_v4_batch(qf, qm, qsb, tsb, max_t)
        l_ids = rng.sample(range(len(SAMPLE_DIT_LAYERS)), 3)
        total_loss, _ = compute_loss_v4(hhat, href, tm, stypes, oracle_fl, oracle_ref, l_ids)

        lv = float(total_loss.item())
        if not math.isfinite(lv) or (ema_loss is not None and step > warmup_steps and lv > ema_loss * 4.5):
            spikes += 1
            opt.zero_grad(set_to_none=True)
            continue
        ema_loss = lv if ema_loss is None else 0.98 * ema_loss + 0.02 * lv

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(conn.parameters(), 0.5)
        opt.step()

        if step == 1 or step % 200 == 0 or step == total_steps:
            ev = evaluate()
            score = (
                0.45 * ev["val_body_cos"]
                + 0.30 * ev["val_body_ref_cos"]
                + 0.15 * ev["val_pre_cos"]
                + 0.10 * ev["val_tag_cos"]
            )
            row = {"step": step, "loss": round(lv, 4), "spikes": spikes, **{k: round(v, 4) for k, v in ev.items()}}
            history.append(row)
            dt = time.time() - t_train
            print(
                f"step {step:4d}/{total_steps} ({dt:5.1f}s) | loss={lv:.4f} | "
                f"BODY={ev['val_body_cos']:.4f} BODY_ref={ev['val_body_ref_cos']:.4f} TAG={ev['val_tag_cos']:.4f} | "
                f"pre={ev['val_pre_cos']:.4f} h50={ev['val_h50_cos']:.4f} normR={ev['val_norm_ratio']:.3f} | "
                f"ref={ev['val_ref_cos']:.4f} attn={ev['val_attn_cos']:.4f}",
                flush=True,
            )
            if score > best_score:
                best_score = score
                torch.save(
                    {
                        "version": "v4",
                        "state_dict": conn.state_dict(),
                        "config": {
                            "in_layers": 4, "in_dim": 2048, "d_model": 1280, "heads": 20, "out_dim": 5120,
                            "hdr_tgt_len": hdr_tgt_len, "ftr_tgt_len": ftr_tgt_len,
                        },
                        "metrics": row,
                    },
                    WORK_DIR / "connector_h3_v4_best.pt",
                )

    report = {
        "version": "v4",
        "n_params": n_total,
        "train_v4": len(train_v4),
        "val_v4": len(val_v4),
        "spikes": spikes,
        "elapsed_s": round(time.time() - t_train, 1),
        "best_score": round(best_score, 4),
        "history": history,
    }
    (WORK_DIR / "stage2_h3_v4_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[L020-v4-S2] COMPLETE in {time.time()-t_train:.1f}s | best_score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
