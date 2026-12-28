from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from L019_v2_corpus import load_l019_v2_corpus

FEAT_DIR = Path("work/tmp_l019_v2_feats")
H3_MODEL_DIR = Path("work/h3_model")
EXTRACT_LAYERS = (0, 20, 30, 40)
MAX_TEXT_TOK = 320
MAX_MM_IMG_EDGE = 256
N_MM_ITEMS = 160


def rms_norm_bf16(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(torch.bfloat16)


def load_resized_img(path: str, max_edge: int = MAX_MM_IMG_EDGE) -> Image.Image:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = min(1.0, max_edge / max(w, h))
    nw = max(32, int(round(w * scale / 32) * 32))
    nh = max(32, int(round(h * scale / 32) * 32))
    return img.resize((nw, nh), Image.Resampling.LANCZOS) if (nw, nh) != (w, h) else img


def compute_dialogue_mask(token_ids: list[int], d_open: int, d_close: int) -> list[bool]:
    mask = []
    in_d = False
    for tid in token_ids:
        if tid == d_open:
            in_d = True
            mask.append(True)
        elif tid == d_close:
            mask.append(True)
            in_d = False
        else:
            mask.append(in_d)
    return mask


def get_or_build_corpus() -> tuple[list[str], list[dict]]:
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    cache_p = FEAT_DIR / "corpus_v2.json"
    if cache_p.exists():
        d = json.loads(cache_p.read_text(encoding="utf-8"))
        return d["text_prompts"], d["mm_items"]
    text_prompts, mm_items = load_l019_v2_corpus(seed=20261226)
    cache_p.write_text(json.dumps({"text_prompts": text_prompts, "mm_items": mm_items}, ensure_ascii=False), encoding="utf-8")
    print(f"[L019-v2-S1] Saved v2 corpus: text={len(text_prompts)}, mm={len(mm_items)}", flush=True)
    return text_prompts, mm_items


def run_qwen4(text_prompts: list[str], mm_items: list[dict]) -> None:
    os.environ["USE_HUB_KERNELS"] = "1"
    from transformers import AutoProcessor, Qwen4MoeForConditionalGeneration

    from huggingface_hub import snapshot_download
    q4_snap = snapshot_download("Qwen/Qwen4-35B-A3B-FP8",revision="96ea0a8503cae69ab63ba4710bce595e50d2998e",local_files_only=True)
    t0 = time.time()
    print(f"[L019-v2-Q4] Loading Qwen4-35B-A3B-FP8...", flush=True)
    proc = AutoProcessor.from_pretrained(str(q4_snap), local_files_only=True, trust_remote_code=False)
    tok = proc.tokenizer
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        str(q4_snap), local_files_only=True, dtype="auto", device_map="cuda"
    ).eval()
    model.config._experts_implementation = "grouped_mm"
    if hasattr(model.config, "text_config"):
        model.config.text_config._experts_implementation = "grouped_mm"
    for m in model.modules():
        if hasattr(m, "config") and hasattr(m.config, "_experts_implementation"):
            m.config._experts_implementation = "grouped_mm"

    lm = model.model.language_model
    print(f"[L019-v2-Q4] Loaded in {time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)

    captured: dict[int, torch.Tensor] = {}
    hooks = []
    # Layer 0 = exact input embeddings (text tokens + merged vision embeddings entering layer 0!)
    def _hook_l0(_mod, inp, _out):
        # First layer's input hidden_states [B, L, 2048] includes BOTH embed_tokens AND vision embeddings!
        h = inp[0]
        if h.shape[-1] != 2048:
            h = h.view(*h.shape[:-1], -1, 2048).mean(dim=-2)
        captured[0] = h.detach()
    hooks.append(lm.layers[0].attn_hyper_connection.register_forward_hook(_hook_l0))

    for l_idx in (20, 30):
        def _make_hook(idx: int):
            def _hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                if h.shape[-1] != 2048:
                    h = h.view(*h.shape[:-1], -1, 2048).mean(dim=-2)
                captured[idx] = h.detach()
            return _hook
        hooks.append(lm.layers[l_idx].attn_hyper_connection.register_forward_hook(_make_hook(l_idx)))

    try:
        # ---- Part A: 12,000 Text prompts ----
        if not (FEAT_DIR / "q4_text_csr.pt").exists():
            t_txt = time.time()
            enc_list = [tok.encode(p, add_special_tokens=False)[:MAX_TEXT_TOK] for p in text_prompts]
            enc_list = [ids if len(ids) > 0 else [tok.eos_token_id] for ids in enc_list]
            offsets = torch.zeros(len(enc_list) + 1, dtype=torch.long)
            for i, ids in enumerate(enc_list):
                offsets[i + 1] = offsets[i] + len(ids)
            total_tok = int(offsets[-1].item())
            flat_out = torch.empty((total_tok, len(EXTRACT_LAYERS), 2048), dtype=torch.bfloat16)

            order = sorted(range(len(enc_list)), key=lambda i: len(enc_list[i]), reverse=True)
            bs = 48
            print(f"[L019-v2-Q4] Extracting {len(enc_list)} text prompts ({total_tok:,} tokens, 4 layers)...", flush=True)
            with torch.inference_mode():
                for pos in range(0, len(order), bs):
                    idxs = order[pos : pos + bs]
                    max_l = max(len(enc_list[i]) for i in idxs)
                    input_ids = torch.full((len(idxs), max_l), tok.pad_token_id, dtype=torch.long, device="cuda")
                    attn_mask = torch.zeros((len(idxs), max_l), dtype=torch.long, device="cuda")
                    for bi, orig_i in enumerate(idxs):
                        l = len(enc_list[orig_i])
                        input_ids[bi, :l] = torch.tensor(enc_list[orig_i], dtype=torch.long, device="cuda")
                        attn_mask[bi, :l] = 1
                    captured.clear()
                    out = lm(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                    captured[40] = out.last_hidden_state.detach()
                    stacked = torch.stack([rms_norm_bf16(captured[k]) for k in EXTRACT_LAYERS], dim=2).cpu()
                    for bi, orig_i in enumerate(idxs):
                        s0, s1 = int(offsets[orig_i].item()), int(offsets[orig_i + 1].item())
                        flat_out[s0:s1] = stacked[bi, : s1 - s0]
                    if pos == 0 or (pos // bs) % 40 == 0 or pos + bs >= len(order):
                        done = min(pos + bs, len(order))
                        dt = time.time() - t_txt
                        print(f"  [Q4-v2-text] {done}/{len(order)} ({dt:.1f}s, {done/max(dt,1e-3):.1f} rows/s)", flush=True)

            torch.save({"feats": flat_out, "offsets": offsets}, FEAT_DIR / "q4_text_csr.pt")
            del flat_out
            gc.collect()

        # ---- Part B: 160 Multimodal Image+Text items ----
        if not (FEAT_DIR / "q4_mm_csr.pt").exists():
            t_mm = time.time()
            mm_sub = mm_items[:N_MM_ITEMS]
            vis_start_id = tok.convert_tokens_to_ids("<|vision_start|>")
            img_pad_id = tok.convert_tokens_to_ids("<|image_pad|>")
            vis_end_id = tok.convert_tokens_to_ids("<|vision_end|>")
            merge_sq = proc.image_processor.merge_size ** 2

            mm_feats_list, mm_is_vis_list, mm_segs = [None] * len(mm_sub), [None] * len(mm_sub), [None] * len(mm_sub)
            bs_mm = 16
            print(f"[L019-v2-Q4] Extracting {len(mm_sub)} multimodal items (bs={bs_mm})...", flush=True)
            with torch.inference_mode():
                for pos in range(0, len(mm_sub), bs_mm):
                    chunk = mm_sub[pos : pos + bs_mm]
                    B = len(chunk)
                    all_pvs, all_thws, seq_ids, seq_vis, seq_segs, seq_mmtt = [], [], [], [], [], []
                    for item in chunk:
                        imgs = [load_resized_img(p) for p in item["images"]]
                        vis = proc.image_processor(images=imgs, return_tensors="pt")
                        grid_thw = vis["image_grid_thw"]
                        all_pvs.append(vis["pixel_values"])
                        all_thws.append(grid_thw)

                        token_ids, is_vis, segs = [], [], []
                        for im_i in range(len(imgs)):
                            lbl = tok.encode(f"<Picture {im_i + 1}>: ", add_special_tokens=False)
                            token_ids.extend(lbl); is_vis.extend([False] * len(lbl)); segs.append([0, len(lbl)])
                            n_img_tok = int(grid_thw[im_i].prod().item()) // merge_sq
                            v_ids = [vis_start_id] + [img_pad_id] * n_img_tok + [vis_end_id]
                            token_ids.extend(v_ids); is_vis.extend([True] * len(v_ids)); segs.append([1, len(v_ids)])

                        p_ids = tok.encode(item["prompt"], add_special_tokens=False)[:MAX_TEXT_TOK]
                        token_ids.extend(p_ids); is_vis.extend([False] * len(p_ids)); segs.append([0, len(p_ids)])
                        seq_ids.append(token_ids); seq_vis.append(is_vis); seq_segs.append(segs)
                        seq_mmtt.append([1 if tid == img_pad_id else 0 for tid in token_ids])

                    max_l = max(len(s) for s in seq_ids)
                    in_ids = torch.full((B, max_l), tok.pad_token_id, dtype=torch.long, device="cuda")
                    attn_mask = torch.zeros((B, max_l), dtype=torch.long, device="cuda")
                    mm_tt = torch.zeros((B, max_l), dtype=torch.long, device="cuda")
                    for bi in range(B):
                        l = len(seq_ids[bi])
                        in_ids[bi, :l] = torch.tensor(seq_ids[bi], dtype=torch.long, device="cuda")
                        attn_mask[bi, :l] = 1
                        mm_tt[bi, :l] = torch.tensor(seq_mmtt[bi], dtype=torch.long, device="cuda")

                    captured.clear()
                    out = model.model(
                        input_ids=in_ids, attention_mask=attn_mask, mm_token_type_ids=mm_tt,
                        pixel_values=torch.cat(all_pvs, dim=0).to(device="cuda", dtype=model.dtype),
                        image_grid_thw=torch.cat(all_thws, dim=0).to(device="cuda"),
                        use_cache=False,
                    )
                    captured[40] = out.last_hidden_state.detach()
                    stacked = torch.stack([rms_norm_bf16(captured[k]) for k in EXTRACT_LAYERS], dim=2).cpu()
                    for bi in range(B):
                        l = len(seq_ids[bi])
                        mm_feats_list[pos + bi] = stacked[bi, :l]
                        mm_is_vis_list[pos + bi] = torch.tensor(seq_vis[bi], dtype=torch.bool)
                        mm_segs[pos + bi] = seq_segs[bi]
                    done = min(pos + B, len(mm_sub))
                    dt = time.time() - t_mm
                    print(f"  [Q4-v2-mm] {done}/{len(mm_sub)} ({dt:.1f}s, {done/max(dt,1e-3):.2f} rows/s)", flush=True)

            mm_offsets = torch.zeros(len(mm_feats_list) + 1, dtype=torch.long)
            for i, f in enumerate(mm_feats_list):
                mm_offsets[i + 1] = mm_offsets[i] + f.shape[0]
            torch.save(
                {"feats": torch.cat(mm_feats_list, dim=0), "is_vis": torch.cat(mm_is_vis_list, dim=0), "offsets": mm_offsets, "segs": mm_segs},
                FEAT_DIR / "q4_mm_csr.pt",
            )
        print(f"[L019-v2-Q4] DONE in {time.time()-t0:.1f}s!", flush=True)
    finally:
        for h in hooks:
            h.remove()


class _StopAtLayer50(Exception):
    pass


def run_qwen3vl(text_prompts: list[str], mm_items: list[dict]) -> None:
    os.environ["USE_HUB_KERNELS"] = "0"
    from transformers import Qwen2TokenizerFast, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

    t0 = time.time()
    print(f"[L019-v2-H3] Loading Qwen3-VL-32B...", flush=True)
    tok = Qwen2TokenizerFast.from_pretrained(str(H3_MODEL_DIR / "tokenizer"), local_files_only=True)
    proc = Qwen3VLProcessor.from_pretrained(str(H3_MODEL_DIR / "processor"), local_files_only=True)
    te = Qwen3VLForConditionalGeneration.from_pretrained(
        str(H3_MODEL_DIR / "text_encoder"), local_files_only=True, dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    print(f"[L019-v2-H3] Loaded in {time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)

    d_open = tok.encode("<d>", add_special_tokens=False)[0]
    d_close = tok.encode("</d>", add_special_tokens=False)[0]
    lm = te.model.language_model
    target_box: dict[str, torch.Tensor] = {}

    def _cap_hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        target_box["h50"] = h.detach()
        raise _StopAtLayer50()

    hk = lm.layers[49].register_forward_hook(_cap_hook)
    try:
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        # ---- Part A: 12,000 Text prompts ----
        if not (FEAT_DIR / "h3_text_csr.pt").exists():
            t_txt = time.time()
            enc_list = [tok(p, add_special_tokens=False)["input_ids"][:MAX_TEXT_TOK] for p in text_prompts]
            enc_list = [ids if len(ids) > 0 else [tok.eos_token_id] for ids in enc_list]
            offsets = torch.zeros(len(enc_list) + 1, dtype=torch.long)
            dlg_list = []
            for i, ids in enumerate(enc_list):
                offsets[i + 1] = offsets[i] + len(ids)
                dlg_list.extend(compute_dialogue_mask(ids, d_open, d_close))
            total_tok = int(offsets[-1].item())
            flat_out = torch.empty((total_tok, 5120), dtype=torch.bfloat16)
            is_dlg = torch.tensor(dlg_list, dtype=torch.bool)
            print(f"[L019-v2-H3] Dialogue tokens: {int(is_dlg.sum()):,} / {total_tok:,} ({100*is_dlg.float().mean():.1f}%)", flush=True)

            order = sorted(range(len(enc_list)), key=lambda i: len(enc_list[i]), reverse=True)
            bs = 24
            with torch.inference_mode():
                for pos in range(0, len(order), bs):
                    idxs = order[pos : pos + bs]
                    max_l = max(len(enc_list[i]) for i in idxs)
                    input_ids = torch.full((len(idxs), max_l), pad_id, dtype=torch.long, device="cuda")
                    attn_mask = torch.zeros((len(idxs), max_l), dtype=torch.long, device="cuda")
                    for bi, orig_i in enumerate(idxs):
                        l = len(enc_list[orig_i])
                        input_ids[bi, :l] = torch.tensor(enc_list[orig_i], dtype=torch.long, device="cuda")
                        attn_mask[bi, :l] = 1
                    target_box.clear()
                    try:
                        te.model(input_ids=input_ids, attention_mask=attn_mask, mm_token_type_ids=torch.zeros_like(input_ids), use_cache=False)
                    except _StopAtLayer50:
                        pass
                    h50 = target_box["h50"].cpu()
                    for bi, orig_i in enumerate(idxs):
                        s0, s1 = int(offsets[orig_i].item()), int(offsets[orig_i + 1].item())
                        flat_out[s0:s1] = h50[bi, : s1 - s0]
                    if pos == 0 or (pos // bs) % 50 == 0 or pos + bs >= len(order):
                        done = min(pos + bs, len(order))
                        dt = time.time() - t_txt
                        print(f"  [H3-v2-text] {done}/{len(order)} ({dt:.1f}s, {done/max(dt,1e-3):.1f} rows/s)", flush=True)

            torch.save({"feats": flat_out, "offsets": offsets, "is_dlg": is_dlg}, FEAT_DIR / "h3_text_csr.pt")
            del flat_out
            gc.collect()

        # ---- Part B: 160 Multimodal items ----
        if not (FEAT_DIR / "h3_mm_csr.pt").exists():
            t_mm = time.time()
            mm_sub = mm_items[:N_MM_ITEMS]
            vis_start_id = tok.convert_tokens_to_ids("<|vision_start|>")
            img_pad_id = tok.convert_tokens_to_ids("<|image_pad|>")
            vis_end_id = tok.convert_tokens_to_ids("<|vision_end|>")
            merge_sq = proc.image_processor.merge_size ** 2

            mm_feats_list, mm_is_vis_list, mm_is_dlg_list, mm_segs = [None]*len(mm_sub), [None]*len(mm_sub), [None]*len(mm_sub), [None]*len(mm_sub)
            bs_mm = 12
            with torch.inference_mode():
                for pos in range(0, len(mm_sub), bs_mm):
                    chunk = mm_sub[pos : pos + bs_mm]
                    B = len(chunk)
                    all_pvs, all_thws, seq_ids, seq_vis, seq_dlg, seq_segs = [], [], [], [], [], []
                    for item in chunk:
                        imgs = [load_resized_img(p) for p in item["images"]]
                        vis = proc.image_processor(images=imgs, return_tensors="pt")
                        grid_thw = vis["image_grid_thw"]
                        all_pvs.append(vis["pixel_values"])
                        all_thws.append(grid_thw)

                        token_ids, is_vis, segs = [], [], []
                        for im_i in range(len(imgs)):
                            lbl = tok(f"<Picture {im_i + 1}>: ", add_special_tokens=False)["input_ids"]
                            token_ids.extend(lbl); is_vis.extend([False] * len(lbl)); segs.append([0, len(lbl)])
                            n_img_tok = int(grid_thw[im_i].prod().item()) // merge_sq
                            v_ids = [vis_start_id] + [img_pad_id] * n_img_tok + [vis_end_id]
                            token_ids.extend(v_ids); is_vis.extend([True] * len(v_ids)); segs.append([1, len(v_ids)])

                        p_ids = tok(item["prompt"], add_special_tokens=False)["input_ids"][:MAX_TEXT_TOK]
                        token_ids.extend(p_ids); is_vis.extend([False] * len(p_ids)); segs.append([0, len(p_ids)])
                        seq_ids.append(token_ids); seq_vis.append(is_vis); seq_segs.append(segs)
                        seq_dlg.append(compute_dialogue_mask(token_ids, d_open, d_close))

                    max_l = max(len(s) for s in seq_ids)
                    in_ids = torch.full((B, max_l), pad_id, dtype=torch.long, device="cuda")
                    attn_mask = torch.zeros((B, max_l), dtype=torch.long, device="cuda")
                    mm_tt = torch.zeros((B, max_l), dtype=torch.long, device="cuda")
                    for bi in range(B):
                        l = len(seq_ids[bi])
                        in_ids[bi, :l] = torch.tensor(seq_ids[bi], dtype=torch.long, device="cuda")
                        attn_mask[bi, :l] = 1
                        mm_tt[bi, :l] = torch.tensor(proc.create_mm_token_type_ids([seq_ids[bi]])[0], dtype=torch.long, device="cuda")

                    target_box.clear()
                    try:
                        te.model(
                            input_ids=in_ids, attention_mask=attn_mask, mm_token_type_ids=mm_tt,
                            pixel_values=torch.cat(all_pvs, dim=0).to(device="cuda", dtype=te.dtype),
                            image_grid_thw=torch.cat(all_thws, dim=0).to(device="cuda"),
                            use_cache=False,
                        )
                    except _StopAtLayer50:
                        pass
                    h50 = target_box["h50"].cpu()
                    for bi in range(B):
                        l = len(seq_ids[bi])
                        mm_feats_list[pos + bi] = h50[bi, :l]
                        mm_is_vis_list[pos + bi] = torch.tensor(seq_vis[bi], dtype=torch.bool)
                        mm_is_dlg_list[pos + bi] = torch.tensor(seq_dlg[bi], dtype=torch.bool)
                        mm_segs[pos + bi] = seq_segs[bi]
                    done = min(pos + B, len(mm_sub))
                    dt = time.time() - t_mm
                    print(f"  [H3-v2-mm] {done}/{len(mm_sub)} ({dt:.1f}s, {done/max(dt,1e-3):.2f} rows/s)", flush=True)

            mm_offsets = torch.zeros(len(mm_feats_list) + 1, dtype=torch.long)
            for i, f in enumerate(mm_feats_list):
                mm_offsets[i + 1] = mm_offsets[i] + f.shape[0]
            torch.save(
                {"feats": torch.cat(mm_feats_list, dim=0), "is_vis": torch.cat(mm_is_vis_list, dim=0),
                 "is_dlg": torch.cat(mm_is_dlg_list, dim=0), "offsets": mm_offsets, "segs": mm_segs},
                FEAT_DIR / "h3_mm_csr.pt",
            )
        print(f"[L019-v2-H3] DONE in {time.time()-t0:.1f}s!", flush=True)
    finally:
        hk.remove()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["qwen4", "qwen3vl"], required=True)
    args = ap.parse_args()
    text_prompts, mm_items = get_or_build_corpus()
    if args.phase == "qwen4":
        run_qwen4(text_prompts, mm_items)
    else:
        run_qwen3vl(text_prompts, mm_items)


if __name__ == "__main__":
    main()
