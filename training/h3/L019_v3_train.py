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
    CrossResampleBlockV2,
    FrozenH3Oracle,
    SAMPLE_DIT_LAYERS,
    UnifiedQwen4ToH3ConnectorV2,
    compute_loss_v2,
    continuous_sin_pe,
    make_norm_coords,
)

FEAT_V2_DIR = Path("work/tmp_l019_v2_feats")
FEAT_V3_DIR = Path("work/tmp_l019_v3_feats")
H3_MODEL_DIR = Path("work/h3_model")
WORK_DIR = Path("work/video_work/L019")

SEG_TEXT = 0
SEG_VIS = 1
SEG_DLG = 2


class UnifiedQwen4ToH3ConnectorV3(UnifiedQwen4ToH3ConnectorV2):
    """V3: Span-Locked Character-Exact Phonetic Connector (Text + 1-to-1 Vision + 1-to-1 Char Dialogue)."""

    def __init__(self, in_layers: int = 4, in_dim: int = 2048, d_model: int = 1280, heads: int = 20, out_dim: int = 5120):
        super().__init__(in_layers=in_layers, in_dim=in_dim, d_model=d_model, heads=heads, out_dim=out_dim)
        ffn_dim = 3584

        # Dedicated Span-Locked Phonetic Dialogue Head (seg_type == 2)
        self.dlg_pos_mlp = nn.Sequential(
            nn.Linear(d_model + 1, d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(d_model, d_model),
        )
        self.dlg_resamplers = nn.ModuleList([
            CrossResampleBlockV2(d_model, heads, ffn_dim, init_scale=0.25) for _ in range(3)
        ])
        self.dlg_out_norm = nn.LayerNorm(d_model)
        self.dlg_out_proj = nn.Sequential(
            nn.Linear(d_model, 2560),
            nn.GELU(approximate="tanh"),
            nn.Linear(2560, out_dim),
        )
        # Strong 2-layer Nonlinear Phonetic Highway directly from (L0,L20,L30,L40) -> 5120d!
        self.dlg_phonetic_mlp = nn.Sequential(
            nn.LayerNorm(in_layers * in_dim),
            nn.Linear(in_layers * in_dim, 4096),
            nn.GELU(approximate="tanh"),
            nn.Linear(4096, out_dim),
        )
        self.dlg_skip_gain = nn.Parameter(torch.full((out_dim,), 0.6))
        self.dlg_scale = nn.Parameter(torch.tensor(8.0))

    def decode_dlg_span(
        self,
        ctx: torch.Tensor,            # [B, L_full, d_model]
        ctx_mask: torch.Tensor,       # [B, L_full]
        span_ctx: torch.Tensor,       # [B, L_s, d_model]
        span_mask: torch.Tensor,      # [B, L_s]
        raw_src_flat: torch.Tensor,   # [B, L_s, 8192]
        target_lens: torch.Tensor,    # [B]
        max_t: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = ctx.shape[0]
        device = ctx.device
        t_pos = torch.arange(max_t, device=device).unsqueeze(0)
        t_mask = t_pos < target_lens.unsqueeze(1)
        t_coords = make_norm_coords(target_lens, max_t, device)
        pe = continuous_sin_pe(t_coords, self.d_model, ctx.dtype)
        log_lt = torch.log(target_lens.float().clamp_min(1.0)).view(B, 1, 1).expand(B, max_t, 1).to(ctx.dtype)

        s_lens = span_mask.sum(dim=1).clamp_min(1)
        # When L_s == target_lens (99%+ of char-tokenized Chinese spans!), s_idx is exact identity 0,1,2,...,L-1!
        s_idx = (t_coords * (s_lens.float().unsqueeze(1) - 1.0)).round().long().clamp(0, span_ctx.shape[1] - 1)
        gathered_ctx = torch.gather(span_ctx, 1, s_idx.unsqueeze(-1).expand(-1, -1, self.d_model))
        gathered_raw = torch.gather(raw_src_flat, 1, s_idx.unsqueeze(-1).expand(-1, -1, raw_src_flat.shape[-1]))

        q_seq = self.dlg_pos_mlp(torch.cat([pe, log_lt], dim=-1)) + gathered_ctx
        ctx_pad_mask = ~ctx_mask
        q_pad_mask = ~t_mask
        for blk in self.dlg_resamplers:
            q_seq = blk(q_seq, ctx, ctx_pad_mask=ctx_pad_mask, q_pad_mask=q_pad_mask)

        out = (
            self.dlg_out_proj(self.dlg_out_norm(q_seq))
            + self.dlg_skip_gain * self.dlg_phonetic_mlp(gathered_raw)
        ) * self.dlg_scale.to(q_seq.dtype)
        return out * t_mask.unsqueeze(-1).to(out.dtype), t_mask

    def forward_segmented_item(
        self,
        q_feats_1: torch.Tensor,               # [1, L_q, 4, 2048]
        q_is_vis_1: torch.Tensor | None,       # [1, L_q] bool or None
        q_segs: list[list[int]],               # [[seg_type, seg_len], ...]
        target_segs: list[list[int]] | None = None,
    ) -> tuple[torch.Tensor, list[int]]:
        """Unified forward for BOTH T2VA (text+dlg) and Ref2VA/FL2VA (text+vis+dlg)."""
        B, L_q, nL, D = q_feats_1.shape
        q_mask = torch.ones((1, L_q), dtype=torch.bool, device=q_feats_1.device)
        ctx = self.encode_sequence(q_feats_1, q_mask, q_is_vis=q_is_vis_1)
        raw_flat = q_feats_1.reshape(1, L_q, nL * D)

        out_parts, out_tags = [], []
        pos = 0
        for s_i, (s_type, s_len) in enumerate(q_segs):
            seg_ctx = ctx[:, pos : pos + s_len]
            seg_raw = raw_flat[:, pos : pos + s_len]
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
            elif s_type == SEG_DLG:
                seg_mask = torch.ones((1, s_len), dtype=torch.bool, device=ctx.device)
                tgt_len = int(target_segs[s_i][1]) if target_segs is not None else s_len
                t_lens = torch.tensor([tgt_len], dtype=torch.long, device=ctx.device)
                d_out, _ = self.decode_dlg_span(ctx, q_mask, seg_ctx, seg_mask, seg_raw, t_lens, tgt_len)
                out_parts.append(d_out)
                out_tags.extend([0] * tgt_len)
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

    def forward_segmented_batch(
        self,
        q_feats: torch.Tensor,             # [B, max_q, 4, 2048]
        q_mask: torch.Tensor,              # [B, max_q]
        q_segs_batch: list[list[list[int]]],
        t_segs_batch: list[list[list[int]]],
        max_t: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """High-throughput batched span-locked forward: encodes all B prompts in 1 pass,
        then batches ALL text spans together and ALL <d> dialogue spans together!"""
        B, L_q, nL, D = q_feats.shape
        device = q_feats.device
        ctx = self.encode_sequence(q_feats, q_mask, q_is_vis=None)
        raw_flat = q_feats.reshape(B, L_q, nL * D)

        # Collect all text spans (start vs mid) and all dialogue spans across the batch
        txt_start_recs, txt_mid_recs, dlg_recs = [], [], []
        for bi in range(B):
            q_pos = 0
            t_pos = 0
            for si, ((st, q_sl), (_, t_sl)) in enumerate(zip(q_segs_batch[bi], t_segs_batch[bi])):
                rec = (bi, q_pos, q_sl, t_pos, t_sl)
                if st == SEG_DLG:
                    dlg_recs.append(rec)
                elif si == 0:
                    txt_start_recs.append(rec)
                else:
                    txt_mid_recs.append(rec)
                q_pos += q_sl
                t_pos += t_sl

        h_hat = torch.zeros((B, max_t, self.out_dim), dtype=ctx.dtype, device=device)
        t_lens = torch.tensor([sum(sl for _, sl in ts) for ts in t_segs_batch], dtype=torch.long, device=device)
        t_mask = torch.arange(max_t, device=device).unsqueeze(0) < t_lens.unsqueeze(1)

        def _run_span_group(recs: list[tuple[int, int, int, int, int]], kind: str):
            if not recs:
                return
            N = len(recs)
            b_ids = torch.tensor([r[0] for r in recs], dtype=torch.long, device=device)
            max_qs = max(r[2] for r in recs)
            max_ts = max(r[4] for r in recs)
            span_ctx = torch.zeros((N, max_qs, self.d_model), dtype=ctx.dtype, device=device)
            span_raw = torch.zeros((N, max_qs, nL * D), dtype=ctx.dtype, device=device)
            span_mask = torch.zeros((N, max_qs), dtype=torch.bool, device=device)
            tgt_lens = torch.tensor([r[4] for r in recs], dtype=torch.long, device=device)
            for ni, (bi, qp, qsl, _, _) in enumerate(recs):
                span_ctx[ni, :qsl] = ctx[bi, qp : qp + qsl]
                span_raw[ni, :qsl] = raw_flat[bi, qp : qp + qsl]
                span_mask[ni, :qsl] = True
            ctx_sel = ctx[b_ids]
            ctx_m_sel = q_mask[b_ids]

            if kind == "dlg":
                out, _ = self.decode_dlg_span(ctx_sel, ctx_m_sel, span_ctx, span_mask, span_raw, tgt_lens, max_ts)
            else:
                out, _ = self.decode_text_span(
                    ctx_sel, ctx_m_sel, tgt_lens, max_ts, raw_src_flat=span_raw,
                    span_ctx=span_ctx, span_mask=span_mask, is_seq_start=(kind == "start"),
                )
            for ni, (bi, _, _, tp, tsl) in enumerate(recs):
                h_hat[bi, tp : tp + tsl] = out[ni, :tsl]

        _run_span_group(txt_start_recs, "start")
        _run_span_group(txt_mid_recs, "mid")
        _run_span_group(dlg_recs, "dlg")
        return h_hat, t_mask


def collate_v3(q4_csr: dict, h3_csr: dict, idxs: list[int], device: torch.device):
    B = len(idxs)
    q_lens = [int(q4_csr["offsets"][i + 1] - q4_csr["offsets"][i]) for i in idxs]
    t_lens = [int(h3_csr["offsets"][i + 1] - h3_csr["offsets"][i]) for i in idxs]
    max_q, max_t = max(q_lens), max(t_lens)
    q_feats = torch.zeros((B, max_q, 4, 2048), dtype=torch.bfloat16)
    q_mask = torch.zeros((B, max_q), dtype=torch.bool)
    h_ref = torch.zeros((B, max_t, 5120), dtype=torch.bfloat16)
    is_dlg = torch.zeros((B, max_t), dtype=torch.bool)
    q_segs_b, t_segs_b = [], []
    for bi, idx in enumerate(idxs):
        qs0, qs1 = int(q4_csr["offsets"][idx]), int(q4_csr["offsets"][idx + 1])
        ts0, ts1 = int(h3_csr["offsets"][idx]), int(h3_csr["offsets"][idx + 1])
        q_feats[bi, : qs1 - qs0] = q4_csr["feats"][qs0:qs1]
        q_mask[bi, : qs1 - qs0] = True
        h_ref[bi, : ts1 - ts0] = h3_csr["feats"][ts0:ts1]
        is_dlg[bi, : ts1 - ts0] = h3_csr["is_dlg"][ts0:ts1]
        q_segs_b.append(q4_csr["segs"][idx])
        t_segs_b.append(h3_csr["segs"][idx])
    return q_feats.to(device), q_mask.to(device), h_ref.to(device), is_dlg.to(device), q_segs_b, t_segs_b, max_t


def compute_loss_v3(
    h_hat: torch.Tensor,
    h_ref: torch.Tensor,
    t_mask: torch.Tensor,
    is_dlg: torch.Tensor,
    oracle_fl: FrozenH3Oracle,
    oracle_ref: FrozenH3Oracle | None,
    layer_ids: list[int],
    dlg_weight: float = 4.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    tok_w = torch.where(is_dlg, torch.full_like(t_mask, dlg_weight, dtype=torch.float32), torch.ones_like(t_mask, dtype=torch.float32))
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

    dm = (is_dlg & t_mask).float()
    dlg_cos = float(((cos_tok * dm).sum() / dm.sum().clamp_min(1.0)).item()) if dm.sum() > 0 else 0.0
    pm = ((~is_dlg) & t_mask).float()
    pre_cos = float(((cos_tok * pm).sum() / pm.sum().clamp_min(1.0)).item()) if pm.sum() > 0 else 0.0

    r_ref = oracle_fl.refine(h_ref).detach()
    r_hat = oracle_fl.refine(h_hat)
    rf_ref, rf_hat = r_ref.float(), r_hat.float()
    per_tok_r_rel = (rf_hat - rf_ref).pow(2).sum(dim=-1) / (rf_ref.pow(2).sum(dim=-1).detach() + 1e-2)
    r_rel = (per_tok_r_rel * w).sum() / w_denom
    r_cos_tok = F.cosine_similarity(rf_hat, rf_ref, dim=-1)
    r_cos = (r_cos_tok * t_mask.float()).sum() / u_denom
    r_cos_w = (r_cos_tok * w).sum() / w_denom
    dlg_ref_cos = float(((r_cos_tok * dm).sum() / dm.sum().clamp_min(1.0)).item()) if dm.sum() > 0 else 0.0

    a_rel, a_cos = oracle_fl.dit_attn_loss(r_hat, r_ref, t_mask, tok_w, layer_ids)

    loss = (
        1.6 * h50_rel
        + 1.2 * (1.0 - h50_cos_w)
        + 0.4 * log_norm_loss
        + 1.5 * r_rel
        + 1.2 * (1.0 - r_cos_w)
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
        "dlg_cos": dlg_cos,
        "dlg_ref_cos": dlg_ref_cos,
        "norm_ratio": float(norm_ratio.item()),
        "ref_cos": float(r_cos.item()),
        "attn_cos": float(a_cos.item()),
    }


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    t0 = time.time()

    print("[L019-v3-S2] Loading v3 span-locked CSR + v2 multimodal replay...", flush=True)
    q4_v3 = torch.load(FEAT_V3_DIR / "q4_v3_csr.pt", map_location="cpu", weights_only=True)
    h3_v3 = torch.load(FEAT_V3_DIR / "h3_v3_csr.pt", map_location="cpu", weights_only=True)
    q4_mm = torch.load(FEAT_V2_DIR / "q4_mm_csr.pt", map_location="cpu", weights_only=True)
    h3_mm = torch.load(FEAT_V2_DIR / "h3_mm_csr.pt", map_location="cpu", weights_only=True)

    n_v3 = len(q4_v3["offsets"]) - 1
    valid_v3 = [
        i for i in range(n_v3)
        if len(q4_v3["segs"][i]) == len(h3_v3["segs"][i])
        and all(a[0] == b[0] for a, b in zip(q4_v3["segs"][i], h3_v3["segs"][i]))
    ]
    n_mm = len(q4_mm["offsets"]) - 1
    valid_mm = [
        i for i in range(n_mm)
        if len(q4_mm["segs"][i]) == len(h3_mm["segs"][i])
        and all((a[0] == b[0]) and (a[0] == 0 or a[1] == b[1]) for a, b in zip(q4_mm["segs"][i], h3_mm["segs"][i]))
    ]
    print(f"[L019-v3-S2] valid_v3={len(valid_v3)}/{n_v3}, valid_mm={len(valid_mm)}/{n_mm} loaded in {time.time()-t0:.1f}s", flush=True)

    rng = random.Random(20261227)
    rng.shuffle(valid_v3)
    val_v3, train_v3 = valid_v3[:400], valid_v3[400:]
    rng.shuffle(valid_mm)
    n_val_mm = min(24, max(1, len(valid_mm) // 5))
    val_mm, train_mm = valid_mm[:n_val_mm], valid_mm[n_val_mm:]

    oracle_fl = FrozenH3Oracle(H3_MODEL_DIR / "transformer", SAMPLE_DIT_LAYERS, device)
    oracle_ref = FrozenH3Oracle(H3_MODEL_DIR / "transformer_ref", SAMPLE_DIT_LAYERS[:2], device)

    conn = UnifiedQwen4ToH3ConnectorV3(in_layers=4, in_dim=2048, d_model=1280, heads=20, out_dim=5120).to(device=device, dtype=torch.bfloat16)
    v2_ckpt = torch.load(WORK_DIR / "connector_h3_v2_best.pt", map_location="cpu", weights_only=True)
    missing, unexpected = conn.load_state_dict(v2_ckpt["state_dict"], strict=False)
    print(f"[L019-v3-S2] Warm-started from V2! new_dlg_keys={len(missing)}, unexpected={len(unexpected)}", flush=True)
    # Initialize dlg_resamplers from text_resamplers for instant semantic alignment!
    for i in range(len(conn.dlg_resamplers)):
        conn.dlg_resamplers[i].load_state_dict(conn.text_resamplers[i].state_dict())
    conn.dlg_pos_mlp.load_state_dict(conn.pos_mlp.state_dict())
    conn.dlg_out_norm.load_state_dict(conn.text_out_norm.state_dict())
    conn.dlg_out_proj.load_state_dict(conn.text_out_proj.state_dict())

    n_params = sum(p.numel() for p in conn.parameters())
    print(f"[L019-v3-S2] UnifiedQwen4ToH3ConnectorV3 total params: {n_params/1e6:.2f}M", flush=True)

    dlg_params = [p for n, p in conn.named_parameters() if n.startswith("dlg_")]
    base_params = [p for n, p in conn.named_parameters() if not n.startswith("dlg_")]

    total_steps = 3200
    warmup_steps = 250
    dlg_lr = 3.0e-4
    base_lr = 4.0e-5
    opt = torch.optim.AdamW(
        [{"params": dlg_params, "lr": dlg_lr}, {"params": base_params, "lr": base_lr}],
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
        h50_c, pre_c, dlg_c, dlg_r_c, nr_c, ref_c, attn_c = [], [], [], [], [], [], []
        with torch.inference_mode():
            for p in range(0, len(val_v3), 20):
                bi = val_v3[p : p + 20]
                qf, qm, href, idlg, qsb, tsb, max_t = collate_v3(q4_v3, h3_v3, bi, device)
                hhat, tm = conn.forward_segmented_batch(qf, qm, qsb, tsb, max_t)
                _, st = compute_loss_v3(hhat, href, tm, idlg, oracle_fl, None, [0, 2, 5])
                h50_c.append(st["h50_cos"])
                pre_c.append(st["pre_cos"])
                dlg_c.append(st["dlg_cos"])
                dlg_r_c.append(st["dlg_ref_cos"])
                nr_c.append(st["norm_ratio"])
                ref_c.append(st["ref_cos"])
                attn_c.append(st["attn_cos"])

            mm_vis_c, mm_ref_c = [], []
            for idx in val_mm:
                qs0, qs1 = int(q4_mm["offsets"][idx]), int(q4_mm["offsets"][idx + 1])
                ts0, ts1 = int(h3_mm["offsets"][idx]), int(h3_mm["offsets"][idx + 1])
                qf1 = q4_mm["feats"][qs0:qs1].unsqueeze(0).to(device)
                qv1 = q4_mm["is_vis"][qs0:qs1].unsqueeze(0).to(device)
                href1 = h3_mm["feats"][ts0:ts1].unsqueeze(0).to(device)
                tv1 = h3_mm["is_vis"][ts0:ts1].to(device)
                hhat1, _ = conn.forward_mm_item(qf1, qv1, q4_mm["segs"][idx], h3_mm["segs"][idx])
                cos_all = F.cosine_similarity(hhat1.float(), href1.float(), dim=-1)[0]
                if tv1.any():
                    mm_vis_c.append(cos_all[tv1].mean().item())
                mm_ref_c.append(
                    F.cosine_similarity(oracle_fl.refine(hhat1).float(), oracle_fl.refine(href1).float(), dim=-1).mean().item()
                )

        conn.train()
        return {
            "val_h50_cos": sum(h50_c) / len(h50_c),
            "val_pre_cos": sum(pre_c) / len(pre_c),
            "val_dlg_cos": sum(dlg_c) / len(dlg_c),
            "val_dlg_ref_cos": sum(dlg_r_c) / len(dlg_r_c),
            "val_norm_ratio": sum(nr_c) / len(nr_c),
            "val_ref_cos": sum(ref_c) / len(ref_c),
            "val_attn_cos": sum(attn_c) / len(attn_c),
            "val_mm_vis_cos": sum(mm_vis_c) / max(1, len(mm_vis_c)),
            "val_mm_ref_cos": sum(mm_ref_c) / max(1, len(mm_ref_c)),
        }

    best_score = -1.0
    ema_loss = None
    spikes = 0
    history = []
    t_train = time.time()
    conn.train()

    for step in range(1, total_steps + 1):
        m = lr_mult(step - 1)
        opt.param_groups[0]["lr"] = dlg_lr * m
        opt.param_groups[1]["lr"] = base_lr * m
        opt.zero_grad(set_to_none=True)

        b_idxs = [train_v3[rng.randrange(len(train_v3))] for _ in range(16)]
        qf, qm, href, idlg, qsb, tsb, max_t = collate_v3(q4_v3, h3_v3, b_idxs, device)
        hhat, tm = conn.forward_segmented_batch(qf, qm, qsb, tsb, max_t)
        l_ids = rng.sample(range(len(SAMPLE_DIT_LAYERS)), 3)
        total_loss, _ = compute_loss_v3(hhat, href, tm, idlg, oracle_fl, oracle_ref, l_ids, dlg_weight=4.5)

        if step % 3 == 0 and len(train_mm) > 0:
            mm_sum = torch.tensor(0.0, device=device)
            for _ in range(2):
                mi = train_mm[rng.randrange(len(train_mm))]
                qs0, qs1 = int(q4_mm["offsets"][mi]), int(q4_mm["offsets"][mi + 1])
                ts0, ts1 = int(h3_mm["offsets"][mi]), int(h3_mm["offsets"][mi + 1])
                qf1 = q4_mm["feats"][qs0:qs1].unsqueeze(0).to(device)
                qv1 = q4_mm["is_vis"][qs0:qs1].unsqueeze(0).to(device)
                href1 = h3_mm["feats"][ts0:ts1].unsqueeze(0).to(device)
                idlg1 = h3_mm["is_dlg"][ts0:ts1].unsqueeze(0).to(device)
                hhat1, _ = conn.forward_mm_item(qf1, qv1, q4_mm["segs"][mi], h3_mm["segs"][mi])
                tm1 = torch.ones((1, href1.shape[1]), dtype=torch.bool, device=device)
                ml, _ = compute_loss_v2(hhat1, href1, tm1, idlg1, oracle_fl, oracle_ref, [l_ids[0]])
                mm_sum = mm_sum + ml
            total_loss = total_loss + 0.35 * (mm_sum / 2.0)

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
                0.40 * ev["val_dlg_cos"]
                + 0.25 * ev["val_dlg_ref_cos"]
                + 0.20 * ev["val_pre_cos"]
                + 0.15 * ev["val_mm_ref_cos"]
            )
            row = {"step": step, "loss": round(lv, 4), "spikes": spikes, **{k: round(v, 4) for k, v in ev.items()}}
            history.append(row)
            dt = time.time() - t_train
            print(
                f"step {step:4d}/{total_steps} ({dt:5.1f}s) | loss={lv:.4f} | "
                f"DLG={ev['val_dlg_cos']:.4f} DLG_ref={ev['val_dlg_ref_cos']:.4f} | "
                f"pre={ev['val_pre_cos']:.4f} h50={ev['val_h50_cos']:.4f} normR={ev['val_norm_ratio']:.3f} | "
                f"ref={ev['val_ref_cos']:.4f} attn={ev['val_attn_cos']:.4f} | "
                f"mm_vis={ev['val_mm_vis_cos']:.4f} mm_ref={ev['val_mm_ref_cos']:.4f}",
                flush=True,
            )
            if score > best_score:
                best_score = score
                torch.save(
                    {
                        "version": "v3",
                        "state_dict": conn.state_dict(),
                        "config": {"in_layers": 4, "in_dim": 2048, "d_model": 1280, "heads": 20, "out_dim": 5120},
                        "metrics": row,
                    },
                    WORK_DIR / "connector_h3_v3_best.pt",
                )

    report = {
        "version": "v3",
        "n_params": n_params,
        "train_v3": len(train_v3),
        "val_v3": len(val_v3),
        "train_mm": len(train_mm),
        "val_mm": len(val_mm),
        "spikes": spikes,
        "elapsed_s": round(time.time() - t_train, 1),
        "best_score": round(best_score, 4),
        "history": history,
    }
    (WORK_DIR / "stage2_h3_v3_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[L019-v3-S2] COMPLETE in {time.time()-t_train:.1f}s | best_score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
