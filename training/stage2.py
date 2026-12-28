from __future__ import annotations

import gc
import json
import math
import os
import random
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import WanPipeline
from huggingface_hub import snapshot_download
from safetensors import safe_open

SHARED_DIR = Path(os.getenv("APPARATUS_DATA", "work"))
WORK_DIR = SHARED_DIR / "video_work" / "L018"
CACHE_DIR = WORK_DIR / "tmp_feats"
SAMPLE_LAYERS = [0, 7, 15, 23, 31, 39]
MAX_WAN_LEN = 512


class FrozenWanCrossAttnOracle(nn.Module):
    def __init__(self, wan_root: Path, subfolder: str, sample_layers: list[int], device: torch.device):
        super().__init__()
        sub_dir = wan_root / subfolder
        index = json.loads((sub_dir / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
        handles = {}

        def get_t(key: str) -> torch.Tensor:
            fname = index[key]
            if fname not in handles:
                handles[fname] = safe_open(str(sub_dir / fname), framework="pt", device="cpu")
            return handles[fname].get_tensor(key).to(device=device, dtype=torch.bfloat16)

        self.register_buffer("te_w1", get_t("condition_embedder.text_embedder.linear_1.weight"))
        self.register_buffer("te_b1", get_t("condition_embedder.text_embedder.linear_1.bias"))
        self.register_buffer("te_w2", get_t("condition_embedder.text_embedder.linear_2.weight"))
        self.register_buffer("te_b2", get_t("condition_embedder.text_embedder.linear_2.bias"))

        self.sample_layers = sample_layers
        for i, l_idx in enumerate(sample_layers):
            p = f"blocks.{l_idx}.attn2."
            self.register_buffer(f"wk_{i}", get_t(p + "to_k.weight"))
            self.register_buffer(f"bk_{i}", get_t(p + "to_k.bias"))
            self.register_buffer(f"wv_{i}", get_t(p + "to_v.weight"))
            self.register_buffer(f"bv_{i}", get_t(p + "to_v.bias"))
            self.register_buffer(f"nk_{i}", get_t(p + "norm_k.weight"))
            self.register_buffer(f"nq_{i}", get_t(p + "norm_q.weight"))
        handles.clear()

    def text_embed(self, x: torch.Tensor) -> torch.Tensor:
        h = F.linear(x, self.te_w1, self.te_b1)
        h = F.gelu(h, approximate="tanh")
        return F.linear(h, self.te_w2, self.te_b2)

    @staticmethod
    def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return y.to(x.dtype) * weight

    def semantic_cross_attn_loss(
        self, c_hat: torch.Tensor, c_ref: torch.Tensor, t_mask: torch.Tensor, tok_w: torch.Tensor, layer_indices: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = c_ref.shape
        attn_bias = torch.zeros(B, 1, 1, T, device=c_ref.device, dtype=torch.bfloat16)
        attn_bias.masked_fill_(~t_mask[:, None, None, :], float("-inf"))
        w_f = (tok_w * t_mask.float()).unsqueeze(-1)  # [B, T, 1]
        w_denom = w_f.sum().clamp_min(1.0)
        u_denom = t_mask.float().sum().clamp_min(1.0)

        rel_sum = torch.tensor(0.0, device=c_ref.device)
        cos_sum = torch.tensor(0.0, device=c_ref.device)
        for i in layer_indices:
            wk, bk = getattr(self, f"wk_{i}"), getattr(self, f"bk_{i}")
            wv, bv = getattr(self, f"wv_{i}"), getattr(self, f"bv_{i}")
            nk = getattr(self, f"nk_{i}")

            k_ref = self.rms_norm(F.linear(c_ref, wk, bk), nk).view(B, T, 40, 128).transpose(1, 2)
            v_ref = F.linear(c_ref, wv, bv).view(B, T, 40, 128).transpose(1, 2)
            k_hat = self.rms_norm(F.linear(c_hat, wk, bk), nk).view(B, T, 40, 128).transpose(1, 2)
            v_hat = F.linear(c_hat, wv, bv).view(B, T, 40, 128).transpose(1, 2)

            q_sem = k_ref.detach()
            o_ref = F.scaled_dot_product_attention(q_sem, k_ref, v_ref, attn_mask=attn_bias).transpose(1, 2).reshape(B, T, 5120).float()
            o_hat = F.scaled_dot_product_attention(q_sem, k_hat, v_hat, attn_mask=attn_bias).transpose(1, 2).reshape(B, T, 5120).float()

            diff2 = ((o_hat - o_ref).pow(2) * w_f).sum() / (w_denom * 5120.0)
            ref2 = (o_ref.pow(2) * w_f).sum().detach() / (w_denom * 5120.0) + 1e-6
            rel_sum = rel_sum + diff2 / ref2
            cos_sum = cos_sum + (F.cosine_similarity(o_hat, o_ref, dim=-1) * t_mask.float()).sum() / u_denom

        n = len(layer_indices)
        return rel_sum / n, cos_sum / n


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
    """116.8M Bidirectional Encoder (4L) + Positional Cross-Attention Resampler (4L)."""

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


def encode_umt5_csr(wan_root: Path, unique_targets: list[str], cache_path: Path):
    if cache_path.exists():
        print(f"[L018-S2] Reusing cached umT5 CSR from {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    t0 = time.time()
    print(f"[L018-S2] Fast dynamic-length umT5 CSR encoding for {len(unique_targets):,} targets...", flush=True)
    pipe = WanPipeline.from_pretrained(
        str(wan_root), transformer=None, transformer_2=None, torch_dtype=torch.bfloat16
    )
    tok = pipe.tokenizer
    enc_model = pipe.text_encoder.to("cuda").eval()

    # 1s equivalence check against official pipe.encode_prompt
    probe_txt = ["A red steam train crosses a stone bridge.", "一只橘猫在阳光下伸懒腰。", ""]
    with torch.inference_mode():
        ref_e = pipe.encode_prompt(
            prompt=probe_txt, negative_prompt=None, do_classifier_free_guidance=False,
            max_sequence_length=MAX_WAN_LEN, device="cuda"
        )[0]
        ti = tok(probe_txt, padding=True, truncation=True, max_length=MAX_WAN_LEN, return_tensors="pt").to("cuda")
        fast_h = enc_model(ti.input_ids, attention_mask=ti.attention_mask).last_hidden_state
        lens = ti.attention_mask.sum(dim=1)
        for pi in range(len(probe_txt)):
            L = int(lens[pi].item())
            diff = (fast_h[pi, :L].float() - ref_e[pi, :L].float()).abs().max().item()
            assert diff < 0.05, f"Dynamic umT5 mismatch: {diff}"
    print(f"[L018-S2] Dynamic umT5 equivalence verified (max_diff={diff:.5f}).", flush=True)

    # Pre-tokenize on CPU to compute exact offsets for CSR flat tensor!
    all_ids = tok(unique_targets, padding=False, truncation=True, max_length=MAX_WAN_LEN)["input_ids"]
    lengths = [max(1, len(x)) for x in all_ids]
    total_tok = sum(lengths)
    flat_t5 = torch.empty((total_tok, 4096), dtype=torch.bfloat16)
    offsets = torch.zeros(len(unique_targets) + 1, dtype=torch.long)
    cur = 0
    for i, L in enumerate(lengths):
        offsets[i] = cur
        cur += L
    offsets[len(unique_targets)] = cur

    order = sorted(range(len(unique_targets)), key=lambda i: lengths[i], reverse=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    bs = 128
    with torch.inference_mode():
        for pos in range(0, len(order), bs):
            idxs = order[pos : pos + bs]
            B = len(idxs)
            max_l = max(lengths[i] for i in idxs)
            inp = torch.full((B, max_l), pad_id, dtype=torch.long, device="cuda")
            mask = torch.zeros((B, max_l), dtype=torch.long, device="cuda")
            for bi, oi in enumerate(idxs):
                row_ids = all_ids[oi]
                L = len(row_ids)
                if L > 0:
                    inp[bi, :L] = torch.tensor(row_ids, dtype=torch.long, device="cuda")
                    mask[bi, :L] = 1
            h = enc_model(inp, attention_mask=mask).last_hidden_state.cpu()
            for bi, oi in enumerate(idxs):
                s0, s1 = int(offsets[oi].item()), int(offsets[oi + 1].item())
                flat_t5[s0:s1] = h[bi, : s1 - s0]
            if pos == 0 or (pos // bs) % 80 == 0 or pos + bs >= len(order):
                done_n = min(pos + bs, len(order))
                print(f"  umT5 encoded {done_n:,}/{len(order):,} ({time.time()-t0:.1f}s)", flush=True)

    del pipe, enc_model, tok
    gc.collect()
    torch.cuda.empty_cache()

    txt_to_idx = {t: i for i, t in enumerate(unique_targets)}
    bundle = {"data": flat_t5, "offsets": offsets, "txt_to_idx": txt_to_idx}
    torch.save(bundle, cache_path)
    print(f"[L018-S2] Cached umT5 CSR ({flat_t5.nbytes/2**30:.2f} GiB) in {time.time()-t0:.1f}s.", flush=True)
    return bundle


def slice_csr_qwen(data: torch.Tensor, offsets: torch.Tensor, idxs: list[int], device: torch.device):
    lens = [int(offsets[i + 1] - offsets[i]) for i in idxs]
    max_l = max(lens)
    B = len(idxs)
    out = torch.zeros(B, max_l, 3, 2048, device=device, dtype=torch.bfloat16)
    mask = torch.zeros(B, max_l, device=device, dtype=torch.bool)
    for bi, idx in enumerate(idxs):
        s0, s1 = int(offsets[idx]), int(offsets[idx + 1])
        L = s1 - s0
        out[bi, :L] = data[s0:s1].to(device, non_blocking=True)
        mask[bi, :L] = True
    return out, mask


def slice_csr_t5(data: torch.Tensor, offsets: torch.Tensor, idxs: list[int], device: torch.device):
    lens_list = [min(int(offsets[i + 1] - offsets[i]), MAX_WAN_LEN) for i in idxs]
    lens = torch.tensor(lens_list, device=device, dtype=torch.long)
    max_t = max(lens_list)
    B = len(idxs)
    out = torch.zeros(B, max_t, 4096, device=device, dtype=torch.bfloat16)
    mask = torch.zeros(B, max_t, device=device, dtype=torch.bool)
    for bi, idx in enumerate(idxs):
        s0 = int(offsets[idx])
        L = lens_list[bi]
        out[bi, :L] = data[s0 : s0 + L].to(device, non_blocking=True)
        mask[bi, :L] = True
    return out, mask, lens


def to_wan512(valid_seq: torch.Tensor) -> torch.Tensor:
    L = min(valid_seq.shape[0], MAX_WAN_LEN)
    out = torch.zeros(MAX_WAN_LEN, 4096, device=valid_seq.device, dtype=valid_seq.dtype)
    out[:L] = valid_seq[:L]
    return out


def compute_entity_weighted_loss(hat_valid, ref_valid, t_mask, pred_log_len, ref_lens, oracle_hi, oracle_lo, layer_subset):
    # Relative umT5 token norm weight: content nouns/colors/actions naturally get 1.3x-2.4x weight over stop-words!
    norms = ref_valid.float().norm(dim=-1)  # [B, T]
    mean_norm = (norms * t_mask.float()).sum(dim=1, keepdim=True) / t_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
    tok_w = (norms / mean_norm.clamp_min(1e-4)).clamp(0.5, 2.5).detach()  # [B, T]

    w_f = (tok_w * t_mask.float()).unsqueeze(-1)
    w_denom = w_f.sum().clamp_min(1.0)
    u_denom = t_mask.float().sum().clamp_min(1.0)

    diff_t5 = ((hat_valid.float() - ref_valid.float()).pow(2) * w_f).sum() / (w_denom * 4096.0)
    ref_t5_e = (ref_valid.float().pow(2) * w_f).sum().detach() / (w_denom * 4096.0) + 1e-6
    rel_t5 = diff_t5 / ref_t5_e
    cos_t5 = (F.cosine_similarity(hat_valid.float(), ref_valid.float(), dim=-1) * t_mask.float()).sum() / u_denom

    te_rel_sum = torch.tensor(0.0, device=hat_valid.device)
    attn_rel_sum = torch.tensor(0.0, device=hat_valid.device)
    attn_cos_sum = torch.tensor(0.0, device=hat_valid.device)
    for oracle in (oracle_hi, oracle_lo):
        c_hat = oracle.text_embed(hat_valid)
        c_ref = oracle.text_embed(ref_valid)
        d_te = ((c_hat.float() - c_ref.float()).pow(2) * w_f).sum() / (w_denom * 5120.0)
        r_te = (c_ref.float().pow(2) * w_f).sum().detach() / (w_denom * 5120.0) + 1e-6
        te_rel_sum = te_rel_sum + d_te / r_te

        a_rel, a_cos = oracle.semantic_cross_attn_loss(c_hat, c_ref, t_mask, tok_w, layer_subset)
        attn_rel_sum = attn_rel_sum + a_rel
        attn_cos_sum = attn_cos_sum + a_cos

    te_rel = te_rel_sum / 2.0
    attn_rel = attn_rel_sum / 2.0
    attn_cos = attn_cos_sum / 2.0
    len_loss = F.smooth_l1_loss(pred_log_len.float(), torch.log(ref_lens.float().clamp_min(1.0)))

    loss = 1.2 * attn_rel + 0.6 * (1.0 - attn_cos) + 0.8 * te_rel + 0.7 * rel_t5 + 0.35 * (1.0 - cos_t5) + 0.15 * len_loss
    return loss, {
        "attn_rel_l2": float(attn_rel.sqrt().item()),
        "attn_cos": float(attn_cos.item()),
        "t5_cos": float(cos_t5.item()),
        "len_mae": float((pred_log_len.float().exp() - ref_lens.float()).abs().mean().item()),
    }


@torch.no_grad()
def evaluate_val(connector, val_items, q_data, q_off, t5_data, t5_off, t5_map, oracle_hi, oracle_lo, device, shuffle_qwen=False):
    connector.eval()
    all_layers = list(range(len(SAMPLE_LAYERS)))
    attn_coss, attn_rels, t5_coss, len_maes = [], [], [], []
    bs = 32
    n = len(val_items)
    for i in range(0, n, bs):
        batch = val_items[i : i + bs]
        if shuffle_qwen:
            q_idxs = [val_items[(i + j + 53) % n]["q_idx"] for j in range(len(batch))]
        else:
            q_idxs = [x["q_idx"] for x in batch]
        t_idxs = [t5_map[x["target_prompt"]] for x in batch]
        q_in, q_mask = slice_csr_qwen(q_data, q_off, q_idxs, device)
        t_ref, t_mask, t_lens = slice_csr_t5(t5_data, t5_off, t_idxs, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hat_valid, pred_log_len, _ = connector(q_in, q_mask, target_lens=t_lens)
            _, st = compute_entity_weighted_loss(
                hat_valid.to(torch.bfloat16), t_ref, t_mask, pred_log_len, t_lens, oracle_hi, oracle_lo, all_layers
            )
        attn_coss.append(st["attn_cos"])
        attn_rels.append(st["attn_rel_l2"])
        t5_coss.append(st["t5_cos"])
        len_maes.append(st["len_mae"])
    connector.train()
    return {
        "attn_cos": round(sum(attn_coss) / len(attn_coss), 4),
        "attn_rel_l2": round(sum(attn_rels) / len(attn_rels), 4),
        "t5_cos": round(sum(t5_coss) / len(t5_coss), 4),
        "len_mae": round(sum(len_maes) / len(len_maes), 2),
    }


def main() -> None:
    t0 = time.time()
    torch.manual_seed(18)
    random.seed(18)
    device = torch.device("cuda")

    wan_root = Path(
        snapshot_download(
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            revision="5be7df9619b54f4e2667b2755bc6a756675b5cd7",
            local_files_only=True,
        )
    )
    s1_idx = torch.load(CACHE_DIR / "stage1_index.pt", map_location="cpu", weights_only=True)
    q_csr = torch.load(CACHE_DIR / "qwen4_csr.pt", map_location="cpu", weights_only=True)
    q_data, q_off = q_csr["data"], q_csr["offsets"]
    train_items = s1_idx["train"]
    val_items = s1_idx["val"]
    test_items = s1_idx["test"]
    null_q_idx = s1_idx["null_q_idx"]

    all_targets = list(
        dict.fromkeys(
            [x["target_prompt"] for x in train_items]
            + [x["target_prompt"] for x in val_items]
            + [t["prompt"] for t in test_items]
            + [t["director_text"] for t in test_items]
            + [""]
        )
    )
    t5_csr = encode_umt5_csr(wan_root, all_targets, CACHE_DIR / "umt5_csr.pt")
    t5_data, t5_off, t5_map = t5_csr["data"], t5_csr["offsets"], t5_csr["txt_to_idx"]
    null_t5_idx = t5_map[""]

    t_or = time.time()
    oracle_hi = FrozenWanCrossAttnOracle(wan_root, "transformer", SAMPLE_LAYERS, device).eval()
    oracle_lo = FrozenWanCrossAttnOracle(wan_root, "transformer_2", SAMPLE_LAYERS, device).eval()
    print(f"[L018-S2] Oracles ready in {time.time()-t_or:.2f}s | VRAM={torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)

    connector = LengthAdaptiveQwen4ConnectorV2().to(device)
    n_params = sum(p.numel() for p in connector.parameters())
    print(f"[L018-S2] ConnectorV2 params: {n_params:,} ({n_params/1e6:.2f}M) | train={len(train_items):,} | val={len(val_items)}", flush=True)

    # Slight upsample of bilingual director pairs (4x) within 60K pool
    train_pool = []
    for item in train_items:
        train_pool.append(item)
        if item["mode"] == 1:
            for _ in range(3):
                train_pool.append(item)

    steps = 6500
    warmup_steps = 400
    batch_size = 32
    base_lr = 1.8e-4
    opt = torch.optim.AdamW(connector.parameters(), lr=base_lr, weight_decay=0.01, betas=(0.9, 0.95), eps=1e-6)

    def lr_lambda(cur_step: int) -> float:
        if cur_step < warmup_steps:
            return max(0.02, (cur_step + 1) / warmup_steps)
        prog = (cur_step - warmup_steps) / max(1, steps - warmup_steps)
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_cos = -1.0
    best_state = None
    history = []
    ema_loss = None
    skipped_spikes = 0

    t_train = time.time()
    connector.train()
    for step in range(1, steps + 1):
        batch = random.sample(train_pool, batch_size)
        q_idxs = [x["q_idx"] for x in batch]
        t_idxs = [t5_map[x["target_prompt"]] for x in batch]
        q_in, q_mask = slice_csr_qwen(q_data, q_off, q_idxs, device)
        t_ref, t_mask, t_lens = slice_csr_t5(t5_data, t5_off, t_idxs, device)

        nq_in, nq_mask = slice_csr_qwen(q_data, q_off, [null_q_idx], device)
        nt_ref, nt_mask, nt_lens = slice_csr_t5(t5_data, t5_off, [null_t5_idx], device)
        layer_sub = random.sample(range(len(SAMPLE_LAYERS)), 3)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hat_valid, pred_log_len, _ = connector(q_in, q_mask, target_lens=t_lens)
            loss_main, st_main = compute_entity_weighted_loss(
                hat_valid.to(torch.bfloat16), t_ref, t_mask, pred_log_len, t_lens, oracle_hi, oracle_lo, layer_sub
            )
            nhat, npred_log_len, _ = connector(nq_in, nq_mask, target_lens=nt_lens)
            loss_null, st_null = compute_entity_weighted_loss(
                nhat.to(torch.bfloat16), nt_ref, nt_mask, npred_log_len, nt_lens, oracle_hi, oracle_lo, layer_sub
            )
            loss = loss_main + 0.3 * loss_null
        loss_val = float(loss.item())
        if not math.isfinite(loss_val) or (ema_loss is not None and step > warmup_steps and loss_val > 3.5 * ema_loss):
            skipped_spikes += 1
            sched.step()
            continue
        ema_loss = loss_val if ema_loss is None else 0.98 * ema_loss + 0.02 * loss_val
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(connector.parameters(), 0.5).item())
        if math.isfinite(grad_norm):
            opt.step()
        else:
            skipped_spikes += 1
        sched.step()

        if step == 1 or step % 650 == 0 or step == steps:
            val_ok = evaluate_val(connector, val_items, q_data, q_off, t5_data, t5_off, t5_map, oracle_hi, oracle_lo, device, shuffle_qwen=False)
            val_shuf = evaluate_val(connector, val_items, q_data, q_off, t5_data, t5_off, t5_map, oracle_hi, oracle_lo, device, shuffle_qwen=True)
            row = {
                "step": step,
                "elapsed_s": round(time.time() - t_train, 1),
                "lr": round(opt.param_groups[0]["lr"], 6),
                "spikes": skipped_spikes,
                "train_attn_cos": round(st_main["attn_cos"], 4),
                "train_t5_cos": round(st_main["t5_cos"], 4),
                "null_cos": round(st_null["attn_cos"], 4),
                "val_attn_cos": val_ok["attn_cos"],
                "val_t5_cos": val_ok["t5_cos"],
                "val_attn_rel_l2": val_ok["attn_rel_l2"],
                "val_len_mae": val_ok["len_mae"],
                "val_shuf_attn_cos": val_shuf["attn_cos"],
                "val_shuf_t5_cos": val_shuf["t5_cos"],
            }
            history.append(row)
            print(f"  step {step:4d}/{steps} | {row}", flush=True)
            if val_ok["attn_cos"] > best_cos:
                best_cos = val_ok["attn_cos"]
                best_state = {k: v.detach().cpu().clone() for k, v in connector.state_dict().items()}

    assert best_state is not None
    connector.load_state_dict(best_state)
    connector.eval()
    torch.save({"state_dict": best_state, "n_params": n_params, "arch": "LengthAdaptiveQwen4ConnectorV2"}, WORK_DIR / "connector_best.pt")

    @torch.no_grad()
    def infer_wan512(q_idx: int) -> tuple[torch.Tensor, int]:
        q_in, q_mask = slice_csr_qwen(q_data, q_off, [q_idx], device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hat_valid, _, pred_lens = connector(q_in, q_mask, target_lens=None)
        L_pred = int(pred_lens[0].item())
        return to_wan512(hat_valid[0, :L_pred].to(torch.bfloat16)), L_pred

    @torch.no_grad()
    def get_t5_tensor(txt: str) -> torch.Tensor:
        idx = t5_map[txt]
        return t5_data[int(t5_off[idx]) : int(t5_off[idx + 1])].to(device)

    @torch.no_grad()
    def eval_512_cross_attn(hat_512: torch.Tensor, ref_512: torch.Tensor, ref_len: int) -> dict[str, float]:
        all_layers = list(range(len(SAMPLE_LAYERS)))
        rels, coss = [], []
        for oracle in (oracle_hi, oracle_lo):
            c_hat = oracle.text_embed(hat_512.unsqueeze(0))
            c_ref = oracle.text_embed(ref_512.unsqueeze(0))
            for i in all_layers:
                wk, bk = getattr(oracle, f"wk_{i}"), getattr(oracle, f"bk_{i}")
                wv, bv = getattr(oracle, f"wv_{i}"), getattr(oracle, f"bv_{i}")
                nk = getattr(oracle, f"nk_{i}")
                k_ref = oracle.rms_norm(F.linear(c_ref, wk, bk), nk).view(1, MAX_WAN_LEN, 40, 128).transpose(1, 2)
                v_ref = F.linear(c_ref, wv, bv).view(1, MAX_WAN_LEN, 40, 128).transpose(1, 2)
                k_hat = oracle.rms_norm(F.linear(c_hat, wk, bk), nk).view(1, MAX_WAN_LEN, 40, 128).transpose(1, 2)
                v_hat = F.linear(c_hat, wv, bv).view(1, MAX_WAN_LEN, 40, 128).transpose(1, 2)
                q_sem = k_ref[:, :, :ref_len, :]
                o_ref = F.scaled_dot_product_attention(q_sem, k_ref, v_ref).transpose(1, 2).reshape(1, ref_len, 5120).float()
                o_hat = F.scaled_dot_product_attention(q_sem, k_hat, v_hat).transpose(1, 2).reshape(1, ref_len, 5120).float()
                rel = ((o_hat - o_ref).pow(2).mean() / (o_ref.pow(2).mean() + 1e-6)).sqrt().item()
                cos = F.cosine_similarity(o_hat, o_ref, dim=-1).mean().item()
                rels.append(rel)
                coss.append(cos)
        return {"full512_rel_l2": round(sum(rels) / len(rels), 4), "full512_cos": round(sum(coss) / len(coss), 4)}

    null_ref = get_t5_tensor("")
    neg_umt5 = to_wan512(null_ref)
    neg_qwen4, neg_pred_len = infer_wan512(null_q_idx)
    null_align = eval_512_cross_attn(neg_qwen4, neg_umt5, int(null_ref.shape[0]))
    print(f"[L018-S2] Null CFG anchor: pred_len={neg_pred_len} (ref={null_ref.shape[0]}) | {null_align}", flush=True)

    test_conds = []
    test_align_metrics = []
    n_test = len(test_items)
    for idx, t in enumerate(test_items):
        ref_orig_t5 = get_t5_tensor(t["prompt"])
        ref_rew_t5 = get_t5_tensor(t["director_text"])
        umt5_orig = to_wan512(ref_orig_t5)
        umt5_rewrite = to_wan512(ref_rew_t5)

        q_direct, l_dir = infer_wan512(t["q_idx_direct"])
        q_0gen_vis, l_0gen = infer_wan512(t["q_idx_director_vis"])
        q_drama, l_drama = infer_wan512(t["q_idx_drama_think"])
        shuf_src = test_items[(idx + 3) % n_test]
        q_shuf, _ = infer_wan512(shuf_src["q_idx_drama_think"])

        m_dir = eval_512_cross_attn(q_direct, umt5_orig, int(ref_orig_t5.shape[0]))
        m_0gen = eval_512_cross_attn(q_0gen_vis, umt5_rewrite, int(ref_rew_t5.shape[0]))
        m_drama = eval_512_cross_attn(q_drama, umt5_rewrite, int(ref_rew_t5.shape[0]))
        m_shuf = eval_512_cross_attn(q_shuf, umt5_rewrite, int(ref_rew_t5.shape[0]))

        row_m = {
            "id": t["id"],
            "axis": t["axis"],
            "len_orig_ref": int(ref_orig_t5.shape[0]),
            "len_rew_ref": int(ref_rew_t5.shape[0]),
            "len_pred_direct": l_dir,
            "len_pred_0gen": l_0gen,
            "len_pred_drama": l_drama,
            "direct_vs_umt5_orig_cos": m_dir["full512_cos"],
            "0gen_vis_vs_umt5_rew_cos": m_0gen["full512_cos"],
            "drama_cortex_vs_umt5_rew_cos": m_drama["full512_cos"],
            "shuffled_vs_umt5_rew_cos": m_shuf["full512_cos"],
        }
        test_align_metrics.append(row_m)
        print(" ", row_m, flush=True)

        test_conds.append({
            "id": t["id"],
            "axis": t["axis"],
            "prompt": t["prompt"],
            "director_text": t["director_text"],
            "shuffled_from": shuf_src["id"],
            "arms": {
                "official_umt5": torch.stack([neg_umt5, umt5_orig]).cpu(),
                "qwen4_0gen_vis": torch.stack([neg_qwen4, q_0gen_vis]).cpu(),
                "qwen4_drama_cortex": torch.stack([neg_qwen4, q_drama]).cpu(),
                "qwen4_rewrite_umt5": torch.stack([neg_umt5, umt5_rewrite]).cpu(),
                "qwen4_shuffled": torch.stack([neg_qwen4, q_shuf]).cpu(),
            },
        })

    torch.save(test_conds, WORK_DIR / "test_conds.pt")
    s2_report = {
        "n_params": n_params,
        "sample_layers": SAMPLE_LAYERS,
        "train_steps": steps,
        "num_train": len(train_items),
        "num_val": len(val_items),
        "train_s": round(time.time() - t_train, 2),
        "total_s": round(time.time() - t0, 2),
        "best_val_attn_cos": round(best_cos, 4),
        "null_cfg_align": {"pred_len": neg_pred_len, "ref_len": int(null_ref.shape[0]), **null_align},
        "history": history,
        "test_align": test_align_metrics,
    }
    (WORK_DIR / "stage2_report.json").write_text(json.dumps(s2_report, indent=2, ensure_ascii=False))
    print(f"[L018-S2] Done in {time.time()-t0:.1f}s! Best 60K open-vocab val_attn_cos={best_cos:.4f}", flush=True)


if __name__ == "__main__":
    main()
