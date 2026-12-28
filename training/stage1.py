from __future__ import annotations

import csv
import gc
import io
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ["USE_HUB_KERNELS"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import pyarrow.parquet as pq
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import (
    DIRECTOR_REWRITE_SYSTEM,
    TEST_SCENES,
    build_synthetic_bilingual_corpus,
)

SHARED_DIR = Path(os.getenv("APPARATUS_DATA", "work"))
WORK_DIR = SHARED_DIR / "video_work" / "L018"
DATA_DIR = SHARED_DIR / "open_data"
CACHE_DIR = WORK_DIR / "tmp_feats"
EXTRACT_LAYERS = (20, 30, 40)

LEAK_BANS = [
    "steam train",
    "stone arch bridge",
    "orange juice",
    "blue scarf",
    "yellow raincoat",
    "rain-streaked",
    "matcha latte",
    "origami paper boat",
    "paper cranes",
    "copper key",
    "tokyo alley",
    "wine-red trench",
    "孤舟",
    "蓑笠",
    "寒江雪",
    "抹茶拿铁",
    "铜钥匙",
    "橘猫",
]

ZH_SUMMARY_SYSTEM = (
    "你是一名视频导演助手。请把下面这段英文视频描述浓缩成一句自然、简洁的中文视频提示词"
    "（15到35个汉字，保留核心主体、颜色、动作或氛围）。只输出这句中文，不要解释或引号。"
)


def is_clean(text: str, min_len: int = 16, max_len: int = 680) -> bool:
    if not text or len(text) < min_len or len(text) > max_len:
        return False
    low = text.lower()
    if any(b in low for b in LEAK_BANS):
        return False
    if "http://" in low or "https://" in low or "&quot;" in low or "<person>" in low:
        return False
    return True


def load_60k_open_vocab(seed: int = 20261225) -> tuple[list[str], list[str], list[str]]:
    rng = random.Random(seed)

    # 1. OpenVidHD (~30,000 HD video captions)
    openvid: list[str] = []
    ov_path = DATA_DIR / "openvid_70m.csv"
    if ov_path.exists():
        txt = ov_path.read_text(encoding="utf-8", errors="ignore")
        txt = txt[: txt.rfind("\n")]
        reader = csv.DictReader(io.StringIO(txt))
        seen = set()
        for row in reader:
            cap = " ".join((row.get("caption") or "").split())
            if not is_clean(cap, 30, 680):
                continue
            words = cap.split()
            if 12 <= len(words) <= 125 and cap not in seen:
                seen.add(cap)
                openvid.append(cap)
    rng.shuffle(openvid)

    # 2. Conceptual Captions (~18,000 rich open-vocab entity/animal/accessory captions)
    cc_caps: list[str] = []
    cc_path = DATA_DIR / "cc_unlabeled_0.parquet"
    if cc_path.exists():
        pf = pq.ParquetFile(cc_path)
        seen = set()
        for batch in pf.iter_batches(batch_size=4096, columns=["caption"]):
            for cap in batch.column(0).to_pylist():
                if not cap:
                    continue
                cap = " ".join(str(cap).split())
                if not is_clean(cap, 18, 260):
                    continue
                if 5 <= len(cap.split()) <= 45 and cap not in seen:
                    seen.add(cap)
                    cc_caps.append(cap)
                if len(cc_caps) >= 50000:
                    break
            if len(cc_caps) >= 50000:
                break
    rng.shuffle(cc_caps)

    # 3. VidProM (~8,000 diverse user T2V prompts)
    vidprom: list[str] = []
    vp_path = DATA_DIR / "vidprom_20m.csv"
    if vp_path.exists():
        txt = vp_path.read_text(encoding="utf-8", errors="ignore")
        txt = txt[: txt.rfind("\n")]
        reader = csv.DictReader(io.StringIO(txt))
        seen = set()
        for row in reader:
            try:
                if float(row.get("toxicity") or 0) > 0.1 or float(row.get("sexual_explicit") or 0) > 0.05:
                    continue
            except ValueError:
                continue
            p = " ".join((row.get("prompt") or "").split())
            if not is_clean(p, 18, 450):
                continue
            if 5 <= len(p.split()) <= 85 and p not in seen:
                seen.add(p)
                vidprom.append(p)
    rng.shuffle(vidprom)

    assert len(openvid) >= 20000, f"Too few OpenVidHD rows: {len(openvid)}"
    assert len(cc_caps) >= 12000, f"Too few CC rows: {len(cc_caps)}"
    assert len(vidprom) >= 5000, f"Too few VidProM rows: {len(vidprom)}"
    return openvid[:30500], cc_caps[:18500], vidprom[:8200]


def rms_norm_bf16(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(torch.bfloat16)


def batch_generate(
    model, tok, system_prompt: str, user_prompts: list[str], batch_size: int = 32, max_new_tokens: int = 96
) -> list[str]:
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    outputs: list[str] = []
    for i in range(0, len(user_prompts), batch_size):
        batch = user_prompts[i : i + batch_size]
        formatted = [
            tok.apply_chat_template(
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for p in batch
        ]
        enc = tok(formatted, return_tensors="pt", padding=True, truncation=True, max_length=384).to("cuda")
        in_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id
            )
        for row in gen:
            txt = " ".join(tok.decode(row[in_len:], skip_special_tokens=True).strip().split()).strip('"“”\'')
            outputs.append(txt)
        if i == 0 or (i // batch_size) % 4 == 0 or i + batch_size >= len(user_prompts):
            print(f"  batch_gen {min(i + batch_size, len(user_prompts))}/{len(user_prompts)}", flush=True)
    return outputs


@torch.inference_mode()
def extract_csr_multilayer_with_vis_tags(
    lm,
    tok,
    inputs: list[tuple[str, int]],  # (text, mode_id: 0=direct, 1=director_vis_tag)
    batch_size: int = 64,
    max_length: int = 192,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract frozen Qwen4 layers (20, 30, 40) in flat CSR format [total_tok, 3, 2048] bf16 + offsets [N+1].

    Uses L017's clean virtual sensory tag injection (VIS_DIRECT / VIS_DIRECTOR / VIS_END) via inputs_embeds
    scaled to embed_tokens RMS, while feeding newline ID 198 to ple_input_ids on virtual tag slots!
    """
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = tok.pad_token_id

    # L017-style deterministic RMS-calibrated virtual sensory tag embeddings
    emb_w = lm.embed_tokens.weight
    emb_rms = emb_w[100:2100].float().square().mean().sqrt().item()
    g_tag = torch.Generator(device="cpu").manual_seed(18001)
    # 3 tags: 0=VIS_DIRECT_BOS, 1=VIS_DIRECTOR_BOS, 2=VIS_EOS
    vis_tags = (torch.randn(3, 2048, generator=g_tag) * emb_rms).to(device="cuda", dtype=emb_w.dtype)

    encoded: list[tuple[list[int], int]] = []
    for txt, mode_id in inputs:
        ids = tok.encode(txt, add_special_tokens=False)[: max_length - 2] if len(txt) > 0 else []
        encoded.append((ids, mode_id))

    # Total length per sample = len(ids) + 2 (leading virtual tag + trailing VIS_END)
    # For empty string "", keep just [VIS_DIRECT_BOS] (len=1) for crisp CFG null anchor!
    def seq_len_of(item: tuple[list[int], int]) -> int:
        return 1 if len(item[0]) == 0 else len(item[0]) + 2

    order = sorted(range(len(encoded)), key=lambda idx: seq_len_of(encoded[idx]), reverse=True)
    total_tokens = sum(seq_len_of(x) for x in encoded)
    flat_out = torch.empty((total_tokens, len(EXTRACT_LAYERS), 2048), dtype=torch.bfloat16)
    offsets = torch.zeros(len(encoded) + 1, dtype=torch.long)
    cur = 0
    for i, item in enumerate(encoded):
        offsets[i] = cur
        cur += seq_len_of(item)
    offsets[len(encoded)] = cur

    captured: dict[int, torch.Tensor] = {}
    hooks = []
    for l_idx in EXTRACT_LAYERS:
        if l_idx < 40:
            def _make_hook(idx: int):
                def _hook(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    if h.shape[-1] != 2048:
                        h = h.view(*h.shape[:-1], -1, 2048).mean(dim=-2)
                    captured[idx] = h.detach()
                return _hook
            hooks.append(lm.layers[l_idx].attn_hyper_connection.register_forward_hook(_make_hook(l_idx)))

    # Check if Qwen4 lm supports ple_input_ids kwarg directly (as in L017)
    import inspect
    lm_params = inspect.signature(lm.forward).parameters
    has_ple_arg = "ple_input_ids" in lm_params
    print(f"[L018-S1] Virtual sensory tags RMS={emb_rms:.5f} | lm has ple_input_ids={has_ple_arg} | total_tokens={total_tokens:,}", flush=True)

    t0 = time.time()
    try:
        for pos in range(0, len(order), batch_size):
            idxs = order[pos : pos + batch_size]
            B = len(idxs)
            lens = [seq_len_of(encoded[i]) for i in idxs]
            max_l = max(lens)

            # Real token IDs (fill virtual tag & padding positions with 198 / pad_id for clean PLE lookup)
            raw_ids = torch.full((B, max_l), pad_id, dtype=torch.long, device="cuda")
            is_bos = torch.zeros((B, max_l), dtype=torch.bool, device="cuda")
            is_eos = torch.zeros((B, max_l), dtype=torch.bool, device="cuda")
            bos_kind = torch.zeros(B, dtype=torch.long, device="cuda")

            for bi, orig_i in enumerate(idxs):
                tok_ids, mode_id = encoded[orig_i]
                bos_kind[bi] = mode_id
                raw_ids[bi, 0] = 198  # safe newline ID for PLE at virtual BOS
                is_bos[bi, 0] = True
                if len(tok_ids) > 0:
                    raw_ids[bi, 1 : 1 + len(tok_ids)] = torch.tensor(tok_ids, dtype=torch.long, device="cuda")
                    raw_ids[bi, 1 + len(tok_ids)] = 198  # safe newline ID for PLE at virtual EOS
                    is_eos[bi, 1 + len(tok_ids)] = True

            x_emb = lm.embed_tokens(raw_ids)
            x_emb = torch.where(is_bos.unsqueeze(-1), vis_tags[bos_kind].unsqueeze(1), x_emb)
            x_emb = torch.where(is_eos.unsqueeze(-1), vis_tags[2].view(1, 1, -1), x_emb)

            captured.clear()
            if has_ple_arg:
                out = lm(inputs_embeds=x_emb, ple_input_ids=raw_ids, use_cache=False)
            else:
                # Hook embed_tokens output replacement when using input_ids=raw_ids so PLE still receives raw_ids!
                h_inj = lm.embed_tokens.register_forward_hook(lambda _m, _a, _o: x_emb)
                try:
                    out = lm(input_ids=raw_ids, use_cache=False)
                finally:
                    h_inj.remove()

            captured[40] = out.last_hidden_state.detach()
            stacked = torch.stack([rms_norm_bf16(captured[k]) for k in EXTRACT_LAYERS], dim=2).cpu()  # [B, T, 3, 2048]
            for bi, orig_i in enumerate(idxs):
                s0, s1 = int(offsets[orig_i].item()), int(offsets[orig_i + 1].item())
                flat_out[s0:s1] = stacked[bi, : s1 - s0]

            if pos == 0 or (pos // batch_size) % 100 == 0 or pos + batch_size >= len(order):
                done_n = min(pos + batch_size, len(order))
                dt = time.time() - t0
                print(f"  extracted {done_n}/{len(order)} ({dt:.1f}s, {done_n/max(dt,1e-3):.1f} rows/s)", flush=True)
    finally:
        for h in hooks:
            h.remove()

    return flat_out, offsets


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    openvid, cc_caps, vidprom = load_60k_open_vocab(seed=20261225)
    print(f"[L018-S1] Open-vocab loaded: OpenVidHD={len(openvid)}, CC={len(cc_caps)}, VidProM={len(vidprom)}", flush=True)

    qwen_dir = Path(snapshot_download("Qwen/Qwen4-35B-A3B-FP8", revision="96ea0a8503cae69ab63ba4710bce595e50d2998e", local_files_only=True))
    tok = AutoTokenizer.from_pretrained(str(qwen_dir), trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        str(qwen_dir), device_map="auto", dtype="auto", trust_remote_code=False
    ).eval()
    model.config._experts_implementation = "grouped_mm"
    if hasattr(model.config, "text_config"):
        model.config.text_config._experts_implementation = "grouped_mm"
    for m in model.modules():
        if hasattr(m, "config") and hasattr(m.config, "_experts_implementation"):
            m.config._experts_implementation = "grouped_mm"
    lm = getattr(getattr(model, "model", model), "language_model", getattr(model, "model", model))
    load_s = time.time() - t_start
    print(f"[L018-S1] Loaded Qwen4-FP8 in {load_s:.1f}s | VRAM={torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)

    # 1. Generate/cache Drama director texts for 8 held-out TEST_SCENES + 384 open ZH->EN director pairs
    gen_cache = WORK_DIR / "director_cache.json"
    t_gen = time.time()
    n_zh_pairs = 384
    zh_pair_targets = openvid[:n_zh_pairs]
    test_prompts = [s["prompt"] for s in TEST_SCENES]
    if gen_cache.exists():
        c = json.loads(gen_cache.read_text(encoding="utf-8"))
        test_director_texts = c["test_director_texts"]
        zh_short_prompts = c["zh_short_prompts"]
        print(f"[L018-S1] Reused cached director pairs ({len(zh_short_prompts)} + {len(test_director_texts)}).", flush=True)
    else:
        print(f"[L018-S1] Generating 8 test director shots + {n_zh_pairs} ZH->EN open director pairs...", flush=True)
        test_director_texts = batch_generate(model, tok, DIRECTOR_REWRITE_SYSTEM, test_prompts, batch_size=8, max_new_tokens=110)
        zh_short_prompts = batch_generate(model, tok, ZH_SUMMARY_SYSTEM, zh_pair_targets, batch_size=32, max_new_tokens=56)
        gen_cache.write_text(
            json.dumps({"test_director_texts": test_director_texts, "zh_short_prompts": zh_short_prompts}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    gen_s = time.time() - t_gen

    # 2. Assemble 60K train + 512 strictly held-out open-vocab val
    val_items: list[dict] = []
    train_items: list[dict] = []

    for cap in openvid[n_zh_pairs : n_zh_pairs + 220]:
        val_items.append({"prompt": cap, "target_prompt": cap, "mode": 0, "lang": "en_ov"})
    for cap in cc_caps[:160]:
        val_items.append({"prompt": cap, "target_prompt": cap, "mode": 0, "lang": "en_cc"})
    for p in vidprom[:68]:
        val_items.append({"prompt": p, "target_prompt": p, "mode": 0, "lang": "en_vp"})
    for zh_p, en_t in zip(zh_short_prompts[:32], zh_pair_targets[:32]):
        if len(zh_p) >= 6:
            val_items.append({"prompt": zh_p, "target_prompt": en_t, "mode": 1, "lang": "zh_ov"})
            val_items.append({"prompt": zh_p, "target_prompt": zh_p, "mode": 0, "lang": "zh_ov"})

    for cap in openvid[n_zh_pairs + 220 :]:
        train_items.append({"prompt": cap, "target_prompt": cap, "mode": 0, "lang": "en_ov"})
    for cap in cc_caps[160:]:
        train_items.append({"prompt": cap, "target_prompt": cap, "mode": 0, "lang": "en_cc"})
    for p in vidprom[68:]:
        train_items.append({"prompt": p, "target_prompt": p, "mode": 0, "lang": "en_vp"})
    for zh_p, en_t in zip(zh_short_prompts[32:], zh_pair_targets[32:]):
        if len(zh_p) >= 6:
            train_items.append({"prompt": zh_p, "target_prompt": en_t, "mode": 1, "lang": "zh_ov"})
            train_items.append({"prompt": zh_p, "target_prompt": zh_p, "mode": 0, "lang": "zh_ov"})
            train_items.append({"prompt": en_t, "target_prompt": en_t, "mode": 0, "lang": "en_ov"})

    synth = build_synthetic_bilingual_corpus(seed=20261225)
    for item in synth["train"]:
        train_items.append({
            "prompt": item["prompt"],
            "target_prompt": item["target_prompt"],
            "mode": 1 if item["mode"] == "director" else 0,
            "lang": item["lang"],
        })

    val_set = {x["prompt"] for x in val_items} | {x["target_prompt"] for x in val_items}
    seen_tr = set()
    clean_train = []
    for x in train_items:
        k = (x["prompt"], x["target_prompt"], x["mode"])
        if k in seen_tr or x["prompt"] in val_set or x["target_prompt"] in val_set:
            continue
        seen_tr.add(k)
        clean_train.append(x)
    train_items = clean_train

    print(f"[L018-S1] Final 60K corpus: train={len(train_items)}, val={len(val_items)}, test={len(TEST_SCENES)}", flush=True)

    unique_inputs: list[tuple[str, int]] = list(
        dict.fromkeys(
            [(x["prompt"], x["mode"]) for x in train_items]
            + [(x["prompt"], x["mode"]) for x in val_items]
            + [(p, 0) for p in test_prompts]
            + [(p, 1) for p in test_prompts]
            + [(dt, 0) for dt in test_director_texts]
            + [("", 0)]
        )
    )
    in_to_idx = {k: i for i, k in enumerate(unique_inputs)}

    t_ext = time.time()
    flat_feats, offsets = extract_csr_multilayer_with_vis_tags(lm, tok, unique_inputs, batch_size=64, max_length=192)
    ext_s = time.time() - t_ext

    # Save large flat CSR tensor separately for instant mmap load in Stage 2!
    torch.save({"data": flat_feats, "offsets": offsets}, CACHE_DIR / "qwen4_csr.pt")
    meta_payload = {
        "meta": {
            "qwen_dir": str(qwen_dir),
            "extract_layers": list(EXTRACT_LAYERS),
            "load_s": round(load_s, 2),
            "gen_s": round(gen_s, 2),
            "extract_s": round(ext_s, 2),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "num_unique_qwen_inputs": len(unique_inputs),
            "total_qwen_tokens": int(flat_feats.shape[0]),
            "num_train": len(train_items),
            "num_val": len(val_items),
        },
        "train": [
            {
                "q_idx": in_to_idx[(x["prompt"], x["mode"])],
                "target_prompt": x["target_prompt"],
                "mode": x["mode"],
                "lang": x["lang"],
            }
            for x in train_items
        ],
        "val": [
            {
                "q_idx": in_to_idx[(x["prompt"], x["mode"])],
                "target_prompt": x["target_prompt"],
                "mode": x["mode"],
                "lang": x["lang"],
            }
            for x in val_items
        ],
        "test": [
            {
                "id": s["id"],
                "axis": s["axis"],
                "prompt": s["prompt"],
                "director_text": dt,
                "q_idx_direct": in_to_idx[(s["prompt"], 0)],
                "q_idx_director_vis": in_to_idx[(s["prompt"], 1)],
                "q_idx_drama_think": in_to_idx[(dt, 0)],
            }
            for s, dt in zip(TEST_SCENES, test_director_texts)
        ],
        "null_q_idx": in_to_idx[("", 0)],
    }
    torch.save(meta_payload, CACHE_DIR / "stage1_index.pt")
    (WORK_DIR / "stage1_meta.json").write_text(
        json.dumps(
            {
                "meta": meta_payload["meta"],
                "test_director_texts": [
                    {"id": t["id"], "prompt": t["prompt"], "director_text": t["director_text"]}
                    for t in meta_payload["test"]
                ],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[L018-S1] Done in {time.time()-t_start:.1f}s! CSR tensor: {flat_feats.nbytes/2**30:.2f} GiB", flush=True)
    del model, lm
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
