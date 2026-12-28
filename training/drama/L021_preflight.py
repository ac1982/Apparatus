"""L021 Pre-Flight Check (<60s):
  1. Verify Frozen Qwen4-35B-A3B-FP8 loads cleanly and extracts L0/20/30/40.
  2. Verify Drama 3 + 13-layer Acoustic Tower + DAC Codec load cleanly.
  3. CRITICAL CHECK: Compare Frozen Drama 3 Acoustic Tower residual NLL (q1..q9) on 16 real
     LJSpeech utterances under TWO regimes:
       (A) Official prefix + audio h_drama
       (B) Audio-only h_drama (starting at frame 0, NO text prefix in tower)
     Also measure exact h_drama RMS norm, EOS position NLL, and Drama 3 teacher-forcing speed!
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "0")
os.environ.setdefault("HF_DATASETS_OFFLINE", "0")
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["USE_HUB_KERNELS"] = "0"

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))


def check_qwen4_fp8(q4_snap: Path) -> dict:
    os.environ["USE_HUB_KERNELS"] = "1"
    from transformers import AutoProcessor, Qwen4MoeForConditionalGeneration

    t0 = time.time()
    proc = AutoProcessor.from_pretrained(str(q4_snap), local_files_only=True, trust_remote_code=True)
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
    captured = {}
    hooks = []
    for l_idx in (20, 30):
        def _mk(idx=l_idx):
            def _hk(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                if h.shape[-1] != 2048:
                    h = h.view(*h.shape[:-1], -1, 2048).mean(dim=-2)
                captured[idx] = h.detach()
            return _hk
        hooks.append(lm.layers[l_idx].attn_hyper_connection.register_forward_hook(_mk()))

    def _emb_hk(_mod, _inp, out):
        captured[0] = out.detach()
    hooks.append(lm.embed_tokens.register_forward_hook(_emb_hk))

    texts = ["Good morning.", "Printing, in the only sense with which we are at present concerned, differs from most if not from all the arts and crafts."]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    with torch.inference_mode():
        out = lm(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
        captured[40] = out.last_hidden_state.detach()

    for hk in hooks:
        hk.remove()

    norms = {str(k): float(captured[k].float().norm(dim=-1).mean().item()) for k in (0, 20, 30, 40)}
    finite = all(bool(captured[k].isfinite().all().item()) for k in (0, 20, 30, 40))
    info = dict(
        load_s=round(time.time() - t0, 2),
        vram_GiB=round(torch.cuda.memory_allocated() / 2**30, 2),
        finite=finite,
        layer_norms=norms,
        shapes={str(k): list(captured[k].shape) for k in (0, 20, 30, 40)},
    )
    print("[PREFLIGHT Qwen4-FP8]", json.dumps(info), flush=True)
    captured.clear()
    del model, lm
    gc.collect()
    torch.cuda.empty_cache()
    return info


def check_drama_and_tower(lj_dir: Path) -> dict:
    import soundfile as sf
    import torchaudio
    import pyarrow.parquet as pq
    import io
    from L016_audio import load_codec, encode, RATE
    from L016_donors import Donor, START, END, EOS, N_CODES, prompt
    from L016_tower import load_tower
    from L017_tower import _teacher_logits

    # Read first 16 real LJSpeech utterances from parquet 0000
    tbl = pq.read_table(lj_dir / "main/train/0000.parquet")
    rows = []
    for i in range(16):
        txt = tbl["normalized_text"][i].as_py()
        ab = tbl["audio"][i].as_py()["bytes"]
        wav, sr = sf.read(io.BytesIO(ab), dtype="float32")
        if sr != RATE:
            wav = torchaudio.functional.resample(torch.from_numpy(wav), sr, RATE)
        else:
            wav = torch.from_numpy(wav)
        rows.append((txt, wav))

    codec = load_codec()
    codes_list = encode(codec, [w for _, w in rows])
    del codec
    gc.collect()
    torch.cuda.empty_cache()

    d = Donor("drama")
    head = torch.cat([d.lm_head[START : END + 1], d.lm_head[EOS : EOS + 1]], dim=0).float()

    t0 = time.time()
    prompts = [prompt(txt) for txt, _ in rows]
    p_lens = [len(p) for p in prompts]
    c_lens = [len(c) for c in codes_list]
    max_len = max(p + c for p, c in zip(p_lens, c_lens))
    B = len(rows)
    x = torch.zeros((B, max_len, 2048), dtype=torch.bfloat16, device="cuda")
    for i, (p, c) in enumerate(zip(prompts, codes_list)):
        pl, cl = len(p), len(c)
        x[i, :pl] = d.embed(torch.tensor(p, device="cuda"))
        x[i, pl : pl + cl] = d.audio_embed(c.cuda())

    with torch.inference_mode():
        h_full = d.forward(x)  # [B, max_len, 2048]
    dt = time.time() - t0

    # Measure sem NLL, EOS NLL, h norm
    sem_nlls, eos_nlls, h_norms = [], [], []
    h_aud_list = []
    for i, (pl, cl, c) in enumerate(zip(p_lens, c_lens, codes_list)):
        c_gpu = c.cuda()
        h_aud = h_full[i, pl - 1 : pl + cl]  # [cl + 1, 2048], last slot predicts EOS!
        h_aud_list.append(h_aud.clone())
        logits = F.linear(h_aud.float(), head)
        sem_nlls.append(F.cross_entropy(logits[:-1], c_gpu[:, 0]).item())
        eos_nlls.append(F.cross_entropy(logits[-1:], torch.tensor([N_CODES], device="cuda")).item())
        h_norms.append(h_aud.float().norm(dim=-1).mean().item())

    h_full_cpu = h_full.cpu()
    d.close()
    del d, x, h_full
    gc.collect()
    torch.cuda.empty_cache()

    # Now test Frozen Tower under BOTH (A) full prefix+audio vs (B) audio-only!
    tower = load_tower()
    res_full_sum, res_aud_sum, res_cnt = 0.0, 0.0, 0
    q1_acc_full, q1_acc_aud, q1_cnt = 0, 0, 0
    with torch.inference_mode():
        for i, (pl, cl, c) in enumerate(zip(p_lens, c_lens, codes_list)):
            c_gpu = c.cuda()
            # (A) Full prefix + audio
            hf = h_full_cpu[i : i + 1, : pl + cl - 1].cuda()
            cf = torch.full((1, pl + cl - 1, 10), -1, dtype=torch.long, device="cuda")
            cf[0, pl - 1 : pl + cl - 1] = c_gpu
            for j, lg in enumerate(_teacher_logits(tower, hf, cf), 1):
                res_full_sum += F.cross_entropy(lg.float().reshape(-1, 1024), cf[..., j].reshape(-1), reduction="sum", ignore_index=-1).item()
                if j == 1:
                    q1_acc_full += ((lg[0, pl - 1 :].argmax(-1) == c_gpu[:, 1]).sum().item())
            # (B) Audio-only (NO text prefix!)
            ha = h_aud_list[i][:-1].unsqueeze(0)  # [1, cl, 2048]
            ca = c_gpu.unsqueeze(0)
            for j, lg in enumerate(_teacher_logits(tower, ha, ca), 1):
                res_aud_sum += F.cross_entropy(lg.float().reshape(-1, 1024), ca[..., j].reshape(-1), reduction="sum", ignore_index=-1).item()
                if j == 1:
                    q1_acc_aud += ((lg[0].argmax(-1) == c_gpu[:, 1]).sum().item())
            res_cnt += cl * 9
            q1_cnt += cl

    info = dict(
        n_utts=B,
        total_frames=sum(c_lens),
        drama_fwd_s=round(dt, 2),
        drama_tok_per_s=round(B * max_len / dt, 1),
        sem_nll=round(sum(sem_nlls) / len(sem_nlls), 4),
        eos_nll=round(sum(eos_nlls) / len(eos_nlls), 4),
        h_drama_norm_mean=round(sum(h_norms) / len(h_norms), 3),
        tower_res_nll_with_prefix=round(res_full_sum / res_cnt, 4),
        tower_res_nll_audio_only=round(res_aud_sum / res_cnt, 4),
        tower_q1_acc_with_prefix=round(q1_acc_full / q1_cnt, 4),
        tower_q1_acc_audio_only=round(q1_acc_aud / q1_cnt, 4),
    )
    print("[PREFLIGHT Drama+Tower]", json.dumps(info), flush=True)
    return info


if __name__ == "__main__":
    q4_snap = Path("data/qwen4")
    r1 = check_qwen4_fp8(q4_snap)
    r2 = check_drama_and_tower(Path("data/lj"))
    Path("out").mkdir(exist_ok=True)
    Path("out/preflight.json").write_text(json.dumps({"qwen4": r1, "drama_tower": r2}, indent=2))
