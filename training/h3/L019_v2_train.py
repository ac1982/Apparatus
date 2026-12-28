from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

FEAT_DIR = Path("work/tmp_l019_v2_feats")
H3_MODEL_DIR = Path("work/h3_model")
WORK_DIR = Path("work/video_work/L019")
SAMPLE_DIT_LAYERS = [0, 10, 20, 30, 40, 49]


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


class FrozenH3Oracle(nn.Module):
    def __init__(self, transformer_dir: Path, sample_layers: list[int], device: torch.device):
        super().__init__()
        from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3TokenRefiner

        cfg = json.loads((transformer_dir / "config.json").read_text())
        h_dim, t_dim = int(cfg["hidden_size"]), int(cfg["text_dim"])
        n_heads, head_dim = int(cfg["num_attention_heads"]), int(cfg["attention_head_dim"])
        self.h_dim, self.n_heads, self.head_dim = h_dim, n_heads, head_dim
        self.attn_dim = n_heads * head_dim

        index = json.loads((transformer_dir / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
        handles = {}

        def get_t(key: str) -> torch.Tensor:
            fn = index[key]
            if fn not in handles:
                handles[fn] = safe_open(str(transformer_dir / fn), framework="pt", device="cpu")
            return handles[fn].get_tensor(key)

        self.context_embedder = nn.Linear(t_dim, h_dim, bias=True)
        self.context_embedder.weight.data.copy_(get_t("context_embedder.weight"))
        self.context_embedder.bias.data.copy_(get_t("context_embedder.bias"))

        self.token_refiner = MiniMaxH3TokenRefiner(
            hidden_size=h_dim,
            num_attention_heads=n_heads,
            attention_head_dim=head_dim,
            ffn_dim=int(cfg.get("ffn_dim", 14336)),
            num_layers=int(cfg.get("num_refiner_layers", 2)),
            norm_eps=float(cfg.get("norm_eps", 1e-5)),
            qk_norm_eps=float(cfg.get("qk_norm_eps", 1e-5)),
            final_norm_eps=float(cfg.get("final_norm_eps", 1e-5)),
        )
        tr_sd = {k[len("token_refiner."):]: get_t(k) for k in index if k.startswith("token_refiner.")}
        self.token_refiner.load_state_dict(tr_sd, strict=True)

        for i, l_idx in enumerate(sample_layers):
            prefix = f"transformer_blocks.{l_idx}.attn."
            self.register_buffer(f"wk_{i}", get_t(prefix + "to_k.weight"))
            self.register_buffer(f"bk_{i}", get_t(prefix + "to_k.bias") if (prefix + "to_k.bias") in index else None)
            self.register_buffer(f"wv_{i}", get_t(prefix + "to_v.weight"))
            self.register_buffer(f"bv_{i}", get_t(prefix + "to_v.bias") if (prefix + "to_v.bias") in index else None)
            self.register_buffer(f"nk_{i}", get_t(prefix + "norm_k.weight"))

        handles.clear()
        self.to(device=device, dtype=torch.bfloat16).eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def refine(self, h: torch.Tensor) -> torch.Tensor:
        return self.token_refiner(self.context_embedder(h.to(torch.bfloat16)))

    @staticmethod
    def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * w

    def dit_attn_loss(
        self, r_hat: torch.Tensor, r_ref: torch.Tensor, t_mask: torch.Tensor, tok_w: torch.Tensor, layer_ids: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = r_ref.shape
        attn_bias = torch.zeros(B, 1, 1, T, device=r_ref.device, dtype=torch.bfloat16)
        attn_bias.masked_fill_(~t_mask[:, None, None, :], float("-inf"))
        w = tok_w * t_mask.float()
        w_denom = w.sum().clamp_min(1.0)
        u_denom = t_mask.float().sum().clamp_min(1.0)

        rel_sum = torch.tensor(0.0, device=r_ref.device)
        cos_sum = torch.tensor(0.0, device=r_ref.device)
        for i in layer_ids:
            wk, bk = getattr(self, f"wk_{i}"), getattr(self, f"bk_{i}")
            wv, bv = getattr(self, f"wv_{i}"), getattr(self, f"bv_{i}")
            nk = getattr(self, f"nk_{i}")

            k_ref = self.rms_norm(F.linear(r_ref, wk, bk).view(B, T, self.n_heads, self.head_dim), nk).transpose(1, 2)
            v_ref = F.linear(r_ref, wv, bv).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k_hat = self.rms_norm(F.linear(r_hat, wk, bk).view(B, T, self.n_heads, self.head_dim), nk).transpose(1, 2)
            v_hat = F.linear(r_hat, wv, bv).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

            q_sem = k_ref.detach()
            o_ref = F.scaled_dot_product_attention(q_sem, k_ref, v_ref, attn_mask=attn_bias).transpose(1, 2).reshape(B, T, self.attn_dim).float()
            o_hat = F.scaled_dot_product_attention(q_sem, k_hat, v_hat, attn_mask=attn_bias).transpose(1, 2).reshape(B, T, self.attn_dim).float()

            # PER-TOKEN normalized relative MSE (prevents any single outlier token from hijacking!)
            per_tok_rel = (o_hat - o_ref).pow(2).sum(dim=-1) / (o_ref.pow(2).sum(dim=-1).detach() + 1e-2)
            rel_sum = rel_sum + (per_tok_rel * w).sum() / w_denom
            cos_sum = cos_sum + (F.cosine_similarity(o_hat, o_ref, dim=-1) * t_mask.float()).sum() / u_denom
        n = len(layer_ids)
        return rel_sum / n, cos_sum / n


def compute_loss_v2(
    h_hat: torch.Tensor,
    h_ref: torch.Tensor,
    t_mask: torch.Tensor,
    is_dlg: torch.Tensor | None,
    oracle_fl: FrozenH3Oracle,
    oracle_ref: FrozenH3Oracle | None,
    layer_ids: list[int],
) -> tuple[torch.Tensor, dict[str, float]]:
    # Base weight = 1.0, boosted to 3.0x on exact `<d> ... </d>` spoken Chinese dialogue tokens!
    tok_w = torch.ones_like(t_mask, dtype=torch.float32)
    if is_dlg is not None:
        tok_w = torch.where(is_dlg, torch.full_like(tok_w, 3.0), tok_w)
    w = tok_w * t_mask.float()
    w_denom = w.sum().clamp_min(1.0)
    u_denom = t_mask.float().sum().clamp_min(1.0)

    # 1. PER-TOKEN normalized MSE + Cosine + Explicit Log-Norm Calibration (completely cures tok0=15372 hijacking!)
    h_hat_f, h_ref_f = h_hat.float(), h_ref.float()
    h_hat_n = h_hat_f.norm(dim=-1).clamp_min(1e-3)
    h_ref_n = h_ref_f.norm(dim=-1).detach().clamp_min(1e-3)
    per_tok_h50_rel = (h_hat_f - h_ref_f).pow(2).sum(dim=-1) / (h_ref_n.pow(2) + 1e-2)
    h50_rel = (per_tok_h50_rel * w).sum() / w_denom
    cos_tok = F.cosine_similarity(h_hat_f, h_ref_f, dim=-1)
    h50_cos = (cos_tok * t_mask.float()).sum() / u_denom
    h50_cos_w = (cos_tok * w).sum() / w_denom
    log_norm_loss = (F.smooth_l1_loss(torch.log(h_hat_n), torch.log(h_ref_n), reduction="none") * w).sum() / w_denom

    # Track exact norm ratio on non-tok0 normal tokens & dialogue-specific cosine!
    norm_mask = t_mask.clone()
    if norm_mask.shape[1] > 1:
        norm_mask[:, 0] = False
    nm_f = norm_mask.float()
    norm_ratio = ((h_hat_n / h_ref_n) * nm_f).sum() / nm_f.sum().clamp_min(1.0)

    dlg_cos = 0.0
    if is_dlg is not None and (is_dlg & t_mask).any():
        dm = (is_dlg & t_mask).float()
        dlg_cos = float(((cos_tok * dm).sum() / dm.sum().clamp_min(1.0)).item())

    # 2. Frozen context_embedder + token_refiner loss (per-token normalized!)
    r_ref = oracle_fl.refine(h_ref).detach()
    r_hat = oracle_fl.refine(h_hat)
    rf_ref, rf_hat = r_ref.float(), r_hat.float()
    per_tok_r_rel = (rf_hat - rf_ref).pow(2).sum(dim=-1) / (rf_ref.pow(2).sum(dim=-1).detach() + 1e-2)
    r_rel = (per_tok_r_rel * w).sum() / w_denom
    r_cos_tok = F.cosine_similarity(rf_hat, rf_ref, dim=-1)
    r_cos = (r_cos_tok * t_mask.float()).sum() / u_denom
    r_cos_w = (r_cos_tok * w).sum() / w_denom

    # 3. Sampled DiT semantic self-key attention loss
    a_rel, a_cos = oracle_fl.dit_attn_loss(r_hat, r_ref, t_mask, tok_w, layer_ids)

    loss = (
        1.5 * h50_rel
        + 1.0 * (1.0 - h50_cos_w)
        + 0.4 * log_norm_loss
        + 1.5 * r_rel
        + 1.0 * (1.0 - r_cos_w)
        + 0.8 * a_rel
        + 0.4 * (1.0 - a_cos)
    )

    if oracle_ref is not None:
        rr_ref = oracle_ref.refine(h_ref).detach()
        rr_hat = oracle_ref.refine(h_hat)
        per_tok_rr = (rr_hat.float() - rr_ref.float()).pow(2).sum(dim=-1) / (rr_ref.float().pow(2).sum(dim=-1).detach() + 1e-2)
        rr_rel = (per_tok_rr * w).sum() / w_denom
        rr_cos = (F.cosine_similarity(rr_hat.float(), rr_ref.float(), dim=-1) * w).sum() / w_denom
        loss = loss + 0.6 * rr_rel + 0.4 * (1.0 - rr_cos)

    stats = {
        "h50_cos": float(h50_cos.item()),
        "dlg_cos": dlg_cos,
        "norm_ratio": float(norm_ratio.item()),
        "ref_cos": float(r_cos.item()),
        "attn_cos": float(a_cos.item()),
    }
    return loss, stats


def collate_text(q4_csr: dict, h3_csr: dict, idxs: list[int], device: torch.device):
    B = len(idxs)
    q_lens = [int(q4_csr["offsets"][i + 1] - q4_csr["offsets"][i]) for i in idxs]
    t_lens = [int(h3_csr["offsets"][i + 1] - h3_csr["offsets"][i]) for i in idxs]
    max_q, max_t = max(q_lens), max(t_lens)
    n_layers = q4_csr["feats"].shape[1]
    q_feats = torch.zeros((B, max_q, n_layers, 2048), dtype=torch.bfloat16)
    q_mask = torch.zeros((B, max_q), dtype=torch.bool)
    h_ref = torch.zeros((B, max_t, 5120), dtype=torch.bfloat16)
    is_dlg = torch.zeros((B, max_t), dtype=torch.bool)
    for bi, idx in enumerate(idxs):
        qs0, qs1 = int(q4_csr["offsets"][idx]), int(q4_csr["offsets"][idx + 1])
        ts0, ts1 = int(h3_csr["offsets"][idx]), int(h3_csr["offsets"][idx + 1])
        q_feats[bi, : qs1 - qs0] = q4_csr["feats"][qs0:qs1]
        q_mask[bi, : qs1 - qs0] = True
        h_ref[bi, : ts1 - ts0] = h3_csr["feats"][ts0:ts1]
        is_dlg[bi, : ts1 - ts0] = h3_csr["is_dlg"][ts0:ts1]
    return (
        q_feats.to(device),
        q_mask.to(device),
        h_ref.to(device),
        is_dlg.to(device),
        torch.tensor(t_lens, dtype=torch.long, device=device),
    )


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    t0 = time.time()

    print("[L019-v2-S2] Loading extracted 4-layer CSR features...", flush=True)
    q4_txt = torch.load(FEAT_DIR / "q4_text_csr.pt", map_location="cpu", weights_only=True)
    h3_txt = torch.load(FEAT_DIR / "h3_text_csr.pt", map_location="cpu", weights_only=True)
    q4_mm = torch.load(FEAT_DIR / "q4_mm_csr.pt", map_location="cpu", weights_only=True)
    h3_mm = torch.load(FEAT_DIR / "h3_mm_csr.pt", map_location="cpu", weights_only=True)

    n_txt = len(q4_txt["offsets"]) - 1
    n_mm = len(q4_mm["offsets"]) - 1
    valid_mm = [
        i for i in range(n_mm)
        if len(q4_mm["segs"][i]) == len(h3_mm["segs"][i])
        and all((a[0] == b[0]) and (a[0] == 0 or a[1] == b[1]) for a, b in zip(q4_mm["segs"][i], h3_mm["segs"][i]))
    ]
    print(f"[L019-v2-S2] Loaded text={n_txt}, mm={len(valid_mm)}/{n_mm} in {time.time()-t0:.1f}s", flush=True)

    rng = random.Random(20261226)
    txt_order = list(range(n_txt))
    rng.shuffle(txt_order)
    val_txt, train_txt = txt_order[:500], txt_order[500:]
    rng.shuffle(valid_mm)
    n_val_mm = min(24, max(1, len(valid_mm) // 5))
    val_mm, train_mm = valid_mm[:n_val_mm], valid_mm[n_val_mm:]

    oracle_fl = FrozenH3Oracle(H3_MODEL_DIR / "transformer", SAMPLE_DIT_LAYERS, device)
    oracle_ref = FrozenH3Oracle(H3_MODEL_DIR / "transformer_ref", SAMPLE_DIT_LAYERS[:2], device)
    print(f"[L019-v2-S2] Dual Oracles (FL2VA + Ref2VA) ready | VRAM={torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)

    conn = UnifiedQwen4ToH3ConnectorV2(in_layers=4, in_dim=2048, d_model=1280, heads=20, out_dim=5120).to(device=device, dtype=torch.bfloat16)
    n_params = sum(p.numel() for p in conn.parameters())
    print(f"[L019-v2-S2] UnifiedQwen4ToH3ConnectorV2 params: {n_params/1e6:.2f}M", flush=True)

    total_steps = 5500
    warmup_steps = 400
    base_lr = 2.0e-4
    opt = torch.optim.AdamW(conn.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=1e-2)

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return base_lr * float(step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    def evaluate() -> dict:
        conn.eval()
        h50_c, dlg_c, nr_c, ref_c, attn_c, shuf_ref_c = [], [], [], [], [], []
        with torch.inference_mode():
            for p in range(0, len(val_txt), 25):
                bi = val_txt[p : p + 25]
                qf, qm, href, idlg, tlens = collate_text(q4_txt, h3_txt, bi, device)
                max_t = int(tlens.max().item())
                hhat, tm = conn.forward_text_batch(qf, qm, tlens, max_t)
                _, st = compute_loss_v2(hhat, href, tm, idlg, oracle_fl, None, [0, 2, 5])
                h50_c.append(st["h50_cos"])
                if st["dlg_cos"] > 0:
                    dlg_c.append(st["dlg_cos"])
                nr_c.append(st["norm_ratio"])
                ref_c.append(st["ref_cos"])
                attn_c.append(st["attn_cos"])

                perm = torch.roll(torch.arange(len(bi), device=device), 1)
                hhat_s, _ = conn.forward_text_batch(qf[perm], qm[perm], tlens, max_t)
                _, sts = compute_loss_v2(hhat_s, href, tm, idlg, oracle_fl, None, [0, 2, 5])
                shuf_ref_c.append(sts["ref_cos"])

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
                mm_ref_c.append(F.cosine_similarity(oracle_fl.refine(hhat1).float(), oracle_fl.refine(href1).float(), dim=-1).mean().item())

        conn.train()
        return {
            "val_h50_cos": sum(h50_c) / len(h50_c),
            "val_dlg_cos": sum(dlg_c) / max(1, len(dlg_c)),
            "val_norm_ratio": sum(nr_c) / len(nr_c),
            "val_ref_cos": sum(ref_c) / len(ref_c),
            "val_shuf_ref_cos": sum(shuf_ref_c) / len(shuf_ref_c),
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
        lr = lr_at(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)

        b_idxs = [train_txt[rng.randrange(len(train_txt))] for _ in range(20)]
        qf, qm, href, idlg, tlens = collate_text(q4_txt, h3_txt, b_idxs, device)
        max_t = int(tlens.max().item())
        hhat, tm = conn.forward_text_batch(qf, qm, tlens, max_t)
        l_ids = rng.sample(range(len(SAMPLE_DIT_LAYERS)), 3)
        total_loss, _ = compute_loss_v2(hhat, href, tm, idlg, oracle_fl, oracle_ref, l_ids)

        if step % 2 == 0 and len(train_mm) > 0:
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
            total_loss = total_loss + 0.45 * (mm_sum / 2.0)

        lv = float(total_loss.item())
        if not math.isfinite(lv) or (ema_loss is not None and step > warmup_steps and lv > ema_loss * 4.5):
            spikes += 1
            opt.zero_grad(set_to_none=True)
            continue
        ema_loss = lv if ema_loss is None else 0.98 * ema_loss + 0.02 * lv

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(conn.parameters(), 0.5)
        opt.step()

        if step == 1 or step % 250 == 0 or step == total_steps:
            ev = evaluate()
            score = 0.35 * ev["val_dlg_cos"] + 0.35 * ev["val_ref_cos"] + 0.15 * ev["val_attn_cos"] + 0.15 * ev["val_mm_ref_cos"]
            row = {"step": step, "lr": lr, "loss": round(lv, 4), "spikes": spikes, **{k: round(v, 4) for k, v in ev.items()}}
            history.append(row)
            dt = time.time() - t_train
            print(
                f"step {step:4d}/{total_steps} ({dt:5.1f}s) | loss={lv:.4f} | "
                f"h50={ev['val_h50_cos']:.4f} DLG={ev['val_dlg_cos']:.4f} normR={ev['val_norm_ratio']:.3f} | "
                f"ref={ev['val_ref_cos']:.4f} (shuf={ev['val_shuf_ref_cos']:.4f}) attn={ev['val_attn_cos']:.4f} | "
                f"mm_vis={ev['val_mm_vis_cos']:.4f} mm_ref={ev['val_mm_ref_cos']:.4f}",
                flush=True,
            )
            if score > best_score:
                best_score = score
                torch.save(
                    {
                        "version": "v2",
                        "state_dict": conn.state_dict(),
                        "config": {"in_layers": 4, "in_dim": 2048, "d_model": 1280, "heads": 20, "out_dim": 5120},
                        "metrics": row,
                    },
                    WORK_DIR / "connector_h3_v2_best.pt",
                )

    report = {
        "version": "v2",
        "n_params": n_params,
        "train_txt": len(train_txt),
        "val_txt": len(val_txt),
        "train_mm": len(train_mm),
        "val_mm": len(val_mm),
        "spikes": spikes,
        "elapsed_s": round(time.time() - t_train, 1),
        "best_score": round(best_score, 4),
        "history": history,
    }
    (WORK_DIR / "stage2_h3_v2_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[L019-v2-S2] COMPLETE in {time.time()-t_train:.1f}s | best_score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
