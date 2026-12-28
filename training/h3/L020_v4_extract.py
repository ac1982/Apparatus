from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import torch

FEAT_DIR = Path("work/tmp_l020_v4_feats")
H3_MODEL_DIR = Path("work/h3_model")
ZH_PATH = Path("work/zh_corpus/clean_zh_sentences.json")
EXTRACT_LAYERS = (0, 20, 30, 40)
MAX_TEXT_TOK = 380

SEG_TEXT = 0
SEG_VIS = 1
SEG_DLG_HDR = 2
SEG_DLG_BODY = 3
SEG_DLG_FTR = 4


def rms_norm_bf16(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(torch.bfloat16)


def segment_prompt_v4(
    tok, prompt: str, max_tok: int = MAX_TEXT_TOK
) -> tuple[list[int], list[list[int]], list[list[int]]]:
    """Split prompt into exact typed segments with per-character token spans inside SEG_DLG_BODY.

    Returns:
      ids        : flat token IDs for the backbone forward pass
      segs       : list of [seg_type, logical_len] where logical_len for SEG_DLG_BODY is len(body) chars!
      char_spans : parallel to flat tokens? No — list of [tok_start, tok_end] for EVERY logical slot!
                   For non-body tokens, each slot is [t, t+1].
                   For SEG_DLG_BODY, each character k has [tok_start, tok_end] (almost always length 1;
                   if a rare CJK char is 2 sub-tokens in Q4, they pool into 1 exact character vector!).
    """
    parts = re.split(r"(<d>\[[^\]]+\]\s*.*?</d>)", prompt, flags=re.S)
    ids: list[int] = []
    segs: list[list[int]] = []
    slot_spans: list[list[int]] = []

    def append_raw(seg_type: int, t_ids: list[int]) -> None:
        if not t_ids:
            return
        base = len(ids)
        ids.extend(t_ids)
        for k in range(len(t_ids)):
            slot_spans.append([base + k, base + k + 1])
        if seg_type == SEG_TEXT and segs and segs[-1][0] == SEG_TEXT:
            segs[-1][1] += len(t_ids)
        else:
            segs.append([seg_type, len(t_ids)])

    for p in parts:
        if not p:
            continue
        m = re.fullmatch(r"(<d>\[[^\]]+\]\s*)(.*?)(</d>)", p, flags=re.S)
        if m:
            hdr, body, ftr = m.groups()
            h_ids = tok.encode(hdr, add_special_tokens=False)
            f_ids = tok.encode(ftr, add_special_tokens=False)
            b_chunks = [tok.encode(ch, add_special_tokens=False) for ch in body]
            b_chunks = [c for c in b_chunks if c]
            needed = len(h_ids) + sum(len(c) for c in b_chunks) + len(f_ids)
            if len(ids) + needed > max_tok:
                break
            append_raw(SEG_DLG_HDR, h_ids)
            if b_chunks:
                for ch_ids in b_chunks:
                    s0 = len(ids)
                    ids.extend(ch_ids)
                    slot_spans.append([s0, len(ids)])
                segs.append([SEG_DLG_BODY, len(b_chunks)])
            append_raw(SEG_DLG_FTR, f_ids)
        else:
            t_ids = tok.encode(p, add_special_tokens=False)
            if len(ids) + len(t_ids) > max_tok:
                t_ids = t_ids[: max(0, max_tok - len(ids))]
            append_raw(SEG_TEXT, t_ids)
        if len(ids) >= max_tok:
            break

    if not ids:
        ids = [tok.eos_token_id]
        segs = [[SEG_TEXT, 1]]
        slot_spans = [[0, 1]]
    return ids, segs, slot_spans


def pool_by_slot_spans(feats: torch.Tensor, slot_spans: list[list[int]]) -> torch.Tensor:
    """Pool raw token features [L_raw, ...] into exact logical slot features [L_slots, ...].
    Fast zero-copy path when every slot has length 1 (true for >98% of sequences!)."""
    if len(slot_spans) == feats.shape[0] and all(e - s == 1 and s == i for i, (s, e) in enumerate(slot_spans)):
        return feats
    out = torch.empty((len(slot_spans), *feats.shape[1:]), dtype=feats.dtype, device=feats.device)
    for i, (s, e) in enumerate(slot_spans):
        if e - s == 1:
            out[i] = feats[s]
        else:
            out[i] = feats[s:e].float().mean(dim=0).to(feats.dtype)
    return out


def gb2312_level1_hanzi() -> list[str]:
    chars = []
    for area in range(16, 56):
        for pos in range(1, 95):
            if area == 55 and pos > 89:
                break
            try:
                ch = bytes([area + 0xA0, pos + 0xA0]).decode("gb2312")
                if "\u4e00" <= ch <= "\u9fff":
                    chars.append(ch)
            except UnicodeDecodeError:
                pass
    return chars


def build_v4_dialogue_corpus(seed: int = 20261228) -> list[str]:
    rng = random.Random(seed)
    zh_sents = json.loads(ZH_PATH.read_text(encoding="utf-8"))
    rng.shuffle(zh_sents)
    zi = 0

    def next_zh() -> str:
        nonlocal zi
        s = zh_sents[zi % len(zh_sents)]
        zi += 1
        return s

    styles = [
        "2D-animated, classic late-1990s Japanese TV anime style with crisp dark ink outlines, clean cel-shading, and clean full-bleed animation frame with strictly no subtitles or text overlays",
        "2D-animated, dramatic Japanese mystery anime style with bold nocturnal lighting contrast, expressive eyes, and strictly no captions or bottom text",
        "2D-animated, hand-drawn studio anime aesthetic with clean linework, warm cinematic skies, and clean borderless animation with no text overlays",
        "2D-animated, dynamic action anime style with speed lines, sharp low-angle framing, and strictly no subtitles",
        "Live-action, cinematic 35mm film aesthetic with naturalistic lighting and shallow depth of field",
    ]
    settings = [
        "a rain-slick neon Tokyo rooftop at twilight",
        "a dimly lit antique wooden library during a midnight storm",
        "a quiet sunlit railway platform in rural Kyoto",
        "a grand mansion hallway lit by flashes of lightning",
        "a cozy warm detective office by a window",
        "a shadowy subterranean corridor with flickering fluorescent lights",
        "a windy school rooftop under golden sunset clouds",
        "a warm wooden atelier filled with mechanical brass gears and lamps",
    ]
    chars = [
        ("a sharp-eyed elementary-school boy in a dark navy blazer and round glasses", "a bright, sharp, energetic young boyish voice", "his"),
        ("a kind, athletic high-school girl with long dark hair and a cream cardigan", "a gentle, clear, expressive teenage girl voice", "her"),
        ("a gruff middle-aged investigator in a rumpled grey suit with a neat mustache", "a boisterous, slightly gruff middle-aged male voice", "his"),
        ("a composed older gentleman in a formal black tailcoat and thin wire-frame glasses", "a polite, measured, slightly chilly older male voice", "his"),
        ("a lively young courier in a crimson jacket carrying a canvas satchel", "an energetic, cheerful young female voice", "her"),
        ("a calm silver-haired professor in a tweed jacket holding a leather notebook", "a steady, resonant older female voice", "her"),
        ("an intense young inspector in a tan trench coat", "a crisp, serious young male voice", "his"),
        ("a thoughtful clock-repair apprentice in a vest", "a warm, clear young male voice", "his"),
    ]
    soundscapes = [
        "Heavy midnight rain pattering on glass, antique pendulum clocks ticking steadily, and quiet wooden floorboards.",
        "Crisp evening rooftop wind, fast sneaker footsteps on wet concrete, and jacket fabric rustling.",
        "Low distant thunder rolling outside, quiet indoor ambience, and a subtle water droplet echo.",
        "Warm daytime breeze, soft footsteps, turning paper pages, and quiet room tone.",
        "Sharp metallic clicks, crackling electrical hum, urgent footsteps, and muffled storm wind.",
    ]
    musics = [
        "High-energy detective-mystery jazz with brisk walking bass, tight snare beat, and bold alto saxophone.",
        "Slow, brooding mystery piano arpeggios layered over sustained low cello notes.",
        "Fast driving electric guitar riff over upbeat jazz drums and sharp brass stabs.",
        "Gentle nostalgic acoustic piano and soft strings at a slow tempo.",
        "Pulsing low mystery synth bass building into a sharp orchestral piano hit.",
        "N/A",
    ]

    prompts: list[str] = []

    # 1. 4,800 rich multi-shot anime/cinematic T2VA & Ref2VA prompts with open-vocab Chinese <d> dialogue
    for i in range(4800):
        st = rng.choice(styles)
        loc = rng.choice(settings)
        (c1, v1, p1), (c2, v2, p2) = rng.sample(chars, 2)
        l1, l2 = next_zh(), next_zh()
        snd, mus = rng.choice(soundscapes), rng.choice(musics)
        cut_t = f"00:0{rng.randint(2,5)}.{rng.choice([200,400,600,800])}"
        pick = i % 4
        if pick == 0:
            p = (
                f"integrated_multimodal_description: [Shot 1] {st}, a medium shot inside {loc}. "
                f"{c1} looks toward the camera and declares in {v1} (S1): <d>[Chinese] {l1}</d> "
                f"[Shot 2] At {cut_t}, the camera cuts to a close-up of {c2}, who replies in {v2} (S2): "
                f"<d>[Chinese] {l2}</d>\n\noverall_soundscape: {snd}\n\nnon_diegetic_music: {mus}"
            )
        elif pick == 1:
            p = (
                f"integrated_multimodal_description: [Shot 1] {st}, a close-up inside {loc}. "
                f"{c1} examines a subtle clue carefully. [Shot 2] At {cut_t}, the camera snaps to a tight close-up of {p1} eyes "
                f"gleaming with insight; the character whispers in an off-screen voiceover (S1): "
                f"<d>[Chinese] {l1}{l2}</d> while {p1} lips remain completely closed.\n\n"
                f"overall_soundscape: {snd}\n\nnon_diegetic_music: {mus}"
            )
        elif pick == 2:
            p = (
                f"integrated_multimodal_description: [Shot 1] {st}, a dynamic shot inside {loc}. "
                f"{c1} points forward decisively and shouts in {v1} (S1): <d>[Chinese] {l1}</d>\n\n"
                f"overall_soundscape: {snd}\n\nnon_diegetic_music: {mus}"
            )
        else:
            p = (
                f"subject_definitions:\n"
                f"<Subject 1> is {c1} in <Picture 1>, preserving face, hair, glasses, and outfit.\n"
                f"<Subject 2> is {c2} in <Picture 2>, preserving hair and clothing.\n\n"
                f"summary:\n[reference generation] Inside {loc}, <Subject 1> and <Subject 2> speak.\n\n"
                f"retention_analysis:\n<Subject 1> (appears throughout): fully_preserved.\n<Subject 2> (appears throughout): fully_preserved.\n\n"
                f"detailed_description:\n{st}.\n\n"
                f"[Shot 1, 00:00.000-00:04.500] Inside {loc}, <Subject 1> speaks in {v1} (S1): <d>[Chinese] {l1}</d>\n\n"
                f"[Shot 2, 00:04.500-00:09.000] <Subject 2> answers in {v2} (S2): <d>[Chinese] {l2}</d>\n\n"
                f"overall_soundscape:\n{snd}\n\nnon_diegetic_music:\n{mus}"
            )
        prompts.append(p)

    # 2. 1,800 dense multi-sentence Chinese speech prompts
    for _ in range(1800):
        c1, v1, _ = rng.choice(chars)
        l1, l2, l3 = next_zh(), next_zh(), next_zh()
        mus = rng.choice(musics)
        p = (
            f"integrated_multimodal_description: [Shot 1] 2D-animated Japanese anime medium close-up, strictly no subtitles. "
            f"{c1} speaks clearly in {v1} (S1): <d>[Chinese] {l1}{l2}{l3}</d>\n\n"
            f"overall_soundscape: Quiet indoor room ambience.\n\nnon_diegetic_music: {mus}"
        )
        prompts.append(p)

    # 3. 1,400 GB2312 Level-1 full-charset phonetic lines (ALL 3,755 common Hanzi x 6 voice contexts!)
    gb_chars = gb2312_level1_hanzi()
    puncts = ["，", "。", "！", "？", "、"]
    for _ in range(6):
        pool = list(gb_chars)
        rng.shuffle(pool)
        for pos in range(0, len(pool), 16):
            ch_chunk = pool[pos : pos + 16]
            mid = len(ch_chunk) // 2
            line = "".join(ch_chunk[:mid]) + rng.choice(puncts[:2]) + "".join(ch_chunk[mid:]) + rng.choice(puncts[1:4])
            c1, v1, _ = rng.choice(chars)
            p = (
                f"integrated_multimodal_description: [Shot 1] 2D-animated Japanese anime portrait, no text overlays. "
                f"{c1} pronounces clearly in {v1} (S1): <d>[Chinese] {line}</d>\n\n"
                f"overall_soundscape: Crisp quiet studio room tone.\n\nnon_diegetic_music: N/A"
            )
            prompts.append(p)

    rng.shuffle(prompts)
    return prompts


def get_or_build_corpus() -> list[str]:
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    cp = FEAT_DIR / "corpus_v4.json"
    if cp.exists():
        return json.loads(cp.read_text(encoding="utf-8"))
    prompts = build_v4_dialogue_corpus(seed=20261228)
    cp.write_text(json.dumps(prompts, ensure_ascii=False), encoding="utf-8")
    print(f"[L020-v4-S1] Built v4 corpus: {len(prompts)} prompts (100% GB2312 L1 x6 + open-vocab ZH)", flush=True)
    return prompts


class _StopAtLayer50(Exception):
    pass


def run_qwen3vl(prompts: list[str]) -> None:
    if (FEAT_DIR / "h3_v4_csr.pt").exists():
        print("[L020-v4-H3] Already extracted.", flush=True)
        return
    os.environ["USE_HUB_KERNELS"] = "0"
    from transformers import Qwen2TokenizerFast, Qwen3VLForConditionalGeneration

    t0 = time.time()
    print("[L020-v4-H3] Loading Qwen3-VL-32B...", flush=True)
    tok = Qwen2TokenizerFast.from_pretrained(str(H3_MODEL_DIR / "tokenizer"), local_files_only=True)
    te = Qwen3VLForConditionalGeneration.from_pretrained(
        str(H3_MODEL_DIR / "text_encoder"), local_files_only=True, dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    hdr_len = len(tok.encode("<d>[Chinese] ", add_special_tokens=False))
    ftr_len = len(tok.encode("</d>", add_special_tokens=False))
    print(f"[L020-v4-H3] Loaded in {time.time()-t0:.1f}s | Q3 hdr_len={hdr_len}, ftr_len={ftr_len} | VRAM={torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)

    lm = te.model.language_model
    target_box: dict[str, torch.Tensor] = {}

    def _cap_hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        target_box["h50"] = h.detach()
        raise _StopAtLayer50()

    hk = lm.layers[49].register_forward_hook(_cap_hook)
    try:
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        enc_list, segs_list, spans_list = [], [], []
        for p in prompts:
            ids, segs, spans = segment_prompt_v4(tok, p, max_tok=MAX_TEXT_TOK)
            enc_list.append(ids)
            segs_list.append(segs)
            spans_list.append(spans)

        offsets = torch.zeros(len(enc_list) + 1, dtype=torch.long)
        slot_types_list = []
        for i, (segs, spans) in enumerate(zip(segs_list, spans_list)):
            offsets[i + 1] = offsets[i] + len(spans)
            for st, sl in segs:
                slot_types_list.extend([st] * sl)

        total_slots = int(offsets[-1].item())
        flat_out = torch.empty((total_slots, 5120), dtype=torch.bfloat16)
        slot_types = torch.tensor(slot_types_list, dtype=torch.uint8)
        n_body = int((slot_types == SEG_DLG_BODY).sum().item())
        print(f"[L020-v4-H3] Extracting {len(enc_list)} prompts ({total_slots:,} logical slots, dlg_body={n_body:,})...", flush=True)

        order = sorted(range(len(enc_list)), key=lambda i: len(enc_list[i]), reverse=True)
        bs = 32
        t_run = time.time()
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
                    te.model(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        mm_token_type_ids=torch.zeros_like(input_ids),
                        use_cache=False,
                    )
                except _StopAtLayer50:
                    pass
                h50 = target_box["h50"].cpu()
                for bi, orig_i in enumerate(idxs):
                    l_raw = len(enc_list[orig_i])
                    pooled = pool_by_slot_spans(h50[bi, :l_raw], spans_list[orig_i])
                    s0, s1 = int(offsets[orig_i].item()), int(offsets[orig_i + 1].item())
                    flat_out[s0:s1] = pooled
                if pos == 0 or (pos // bs) % 40 == 0 or pos + bs >= len(order):
                    done = min(pos + bs, len(order))
                    dt = time.time() - t_run
                    print(f"  [H3-v4] {done}/{len(order)} ({dt:.1f}s, {done/max(dt,1e-3):.1f} rows/s)", flush=True)

        torch.save(
            {"feats": flat_out, "offsets": offsets, "slot_types": slot_types, "segs": segs_list, "hdr_len": hdr_len, "ftr_len": ftr_len},
            FEAT_DIR / "h3_v4_csr.pt",
        )
        print(f"[L020-v4-H3] DONE in {time.time()-t0:.1f}s!", flush=True)
    finally:
        hk.remove()
        del te
        gc.collect()
        torch.cuda.empty_cache()


def run_qwen4(prompts: list[str]) -> None:
    if (FEAT_DIR / "q4_v4_csr.pt").exists():
        print("[L020-v4-Q4] Already extracted.", flush=True)
        return
    os.environ["USE_HUB_KERNELS"] = "1"
    from transformers import AutoProcessor, Qwen4MoeForConditionalGeneration

    from huggingface_hub import snapshot_download
    q4_snap = snapshot_download("Qwen/Qwen4-35B-A3B-FP8",revision="96ea0a8503cae69ab63ba4710bce595e50d2998e",local_files_only=True)
    t0 = time.time()
    print("[L020-v4-Q4] Loading Qwen4-35B-A3B-FP8...", flush=True)
    proc = AutoProcessor.from_pretrained(str(q4_snap), local_files_only=True, trust_remote_code=False)
    tok = proc.tokenizer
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
    print(f"[L020-v4-Q4] Loaded in {time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)

    captured: dict[int, torch.Tensor] = {}
    hooks = []

    def _hook_l0(_mod, inp, _out):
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
        enc_list, segs_list, spans_list = [], [], []
        for p in prompts:
            ids, segs, spans = segment_prompt_v4(tok, p, max_tok=MAX_TEXT_TOK)
            enc_list.append(ids)
            segs_list.append(segs)
            spans_list.append(spans)

        offsets = torch.zeros(len(enc_list) + 1, dtype=torch.long)
        for i, spans in enumerate(spans_list):
            offsets[i + 1] = offsets[i] + len(spans)
        total_slots = int(offsets[-1].item())
        flat_out = torch.empty((total_slots, len(EXTRACT_LAYERS), 2048), dtype=torch.bfloat16)

        order = sorted(range(len(enc_list)), key=lambda i: len(enc_list[i]), reverse=True)
        bs = 48
        t_run = time.time()
        print(f"[L020-v4-Q4] Extracting {len(enc_list)} prompts ({total_slots:,} logical slots, 4 layers)...", flush=True)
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
                    l_raw = len(enc_list[orig_i])
                    pooled = pool_by_slot_spans(stacked[bi, :l_raw], spans_list[orig_i])
                    s0, s1 = int(offsets[orig_i].item()), int(offsets[orig_i + 1].item())
                    flat_out[s0:s1] = pooled
                if pos == 0 or (pos // bs) % 40 == 0 or pos + bs >= len(order):
                    done = min(pos + bs, len(order))
                    dt = time.time() - t_run
                    print(f"  [Q4-v4] {done}/{len(order)} ({dt:.1f}s, {done/max(dt,1e-3):.1f} rows/s)", flush=True)

        torch.save({"feats": flat_out, "offsets": offsets, "segs": segs_list}, FEAT_DIR / "q4_v4_csr.pt")
        print(f"[L020-v4-Q4] DONE in {time.time()-t0:.1f}s!", flush=True)
    finally:
        for h in hooks:
            h.remove()
        del model, proc
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["qwen3vl", "qwen4", "both"], default="both")
    args = ap.parse_args()
    prompts = get_or_build_corpus()
    if args.phase in ("qwen3vl", "both"):
        run_qwen3vl(prompts)
    if args.phase in ("qwen4", "both"):
        run_qwen4(prompts)


if __name__ == "__main__":
    main()
