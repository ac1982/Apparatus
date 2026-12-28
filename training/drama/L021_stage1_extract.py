"""L021 Stage 1: Real LJSpeech-1.1 (13,100 utts / 24h) DAC Encoding + Frozen Qwen4-FP8 (L0/20/30/40)
+ Frozen Drama 3 Teacher-Forcing Dense Target Extraction (h_drama for frames 0..T including EOS).

Phases:
  --phase codec  : Encode all 13,100 LJSpeech wavs with frozen 44.1 kHz DAC codec (~70s)
  --phase qwen4  : Extract frozen Qwen4-35B-A3B-FP8 L0/20/30/40 text features (~45s)
  --phase drama  : Extract frozen Drama 3 teacher-forced h_drama + official val/test NLL (~10-14m)
  --phase all    : Run all three sequentially
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import os
import random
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

WORK = Path("data/l021")
OUT = Path("out")

L017_PROBES = [
    "How is work?",
    "Good evening.",
    "Please open the window.",
    "I'm ready.",
    "See you tomorrow.",
    "Time for lunch.",
    "Can you hear me?",
    "Turn right.",
]

NEW_PROBES = [
    "The quick brown fox jumps gracefully over the sleepy old hound by the wooden fence.",
    "Wait a second, did you hear that strange tapping sound coming from upstairs?",
    "Good morning everyone, and welcome back to our laboratory in London.",
    "Although the midnight rain grew heavier, the detective refused to leave the locked study.",
    "Three hundred years ago, printers crafted every single metal letter by hand.",
    "Could you please pass me the glass of cold water on the table?",
    "In the quiet glow of autumn twilight, the train vanished into the mountain mist.",
    "Yes, I understand completely, and we will finish the entire experiment tonight.",
]


def rms_norm_bf16(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(torch.bfloat16)


def phase_codec(lj_dir: Path, batch_size: int = 16) -> None:
    import pyarrow.parquet as pq
    import soundfile as sf
    import torchaudio
    from L016_audio import RATE, encode, load_codec

    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    dst = WORK / "lj_codes.pt"
    if dst.exists():
        print(f"[S1-codec] Already exists: {dst}", flush=True)
        return

    t0 = time.time()
    parquets = sorted((lj_dir / "main/train").glob("*.parquet"))
    assert len(parquets) == 8, f"Expected 8 LJ parquets, got {len(parquets)}"

    ids, texts, raw_audio = [], [], []
    for pf in parquets:
        tbl = pq.read_table(pf, columns=["id", "normalized_text", "audio"])
        ids.extend(tbl["id"].to_pylist())
        texts.extend(tbl["normalized_text"].to_pylist())
        raw_audio.extend([a["bytes"] for a in tbl["audio"].to_pylist()])

    N = len(ids)
    assert N == 13100, f"Unexpected LJSpeech count: {N}"
    # Deterministic isolated split: 200 test, 200 val, 12700 train
    perm = list(range(N))
    random.Random(20261226).shuffle(perm)
    splits = ["train"] * N
    for idx in perm[:200]:
        splits[idx] = "test"
    for idx in perm[200:400]:
        splits[idx] = "val"

    # Save 20 held-out test reference wavs for paired ASR/listening audit
    test_indices = [i for i, s in enumerate(splits) if s == "test"][:20]
    ref_dir = OUT / "ref_wavs"
    ref_dir.mkdir(parents=True, exist_ok=True)
    resampler = torchaudio.transforms.Resample(22050, RATE)

    codec = load_codec()
    codes_all: list[torch.Tensor] = [None] * N  # type: ignore
    total_frames = 0
    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        wavs = []
        for idx in range(start, end):
            a, sr = sf.read(io.BytesIO(raw_audio[idx]), dtype="float32")
            assert sr == 22050 and a.ndim == 1
            w = resampler(torch.from_numpy(a))
            if idx in test_indices:
                sf.write(str(ref_dir / f"{ids[idx]}.wav"), w.numpy(), RATE, subtype="PCM_16")
            wavs.append(w)
        enc_codes = encode(codec, wavs)
        for idx, c in zip(range(start, end), enc_codes):
            codes_all[idx] = c.to(torch.uint16).contiguous()
            total_frames += len(c)
        if start == 0 or (start // batch_size) % 100 == 0 or end == N:
            print(f"[S1-codec] {end}/{N} utts | frames={total_frames:,} | {time.time()-t0:.1f}s", flush=True)

    # Check codebook coverage on train
    train_q0 = set()
    train_q1 = set()
    for i, c in enumerate(codes_all):
        if splits[i] == "train":
            train_q0.update(c[:, 0].tolist())
            train_q1.update(c[:, 1].tolist())

    payload = dict(
        ids=ids,
        texts=texts,
        splits=splits,
        codes=codes_all,
        l017_probes=L017_PROBES,
        new_probes=NEW_PROBES,
        total_frames=total_frames,
        train_unique_q0=len(train_q0),
        train_unique_q1=len(train_q1),
    )
    tmp = dst.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(dst)
    print(
        f"[S1-codec] DONE in {time.time()-t0:.1f}s | frames={total_frames:,} | "
        f"train unique q0={len(train_q0)}/4096, q1={len(train_q1)}/1024",
        flush=True,
    )
    del codec
    gc.collect()
    torch.cuda.empty_cache()


def phase_qwen4(batch_size: int = 64) -> None:
    os.environ["USE_HUB_KERNELS"] = "1"
    from transformers import AutoProcessor, Qwen4MoeForConditionalGeneration

    dst = WORK / "q4_text_csr.pt"
    if dst.exists():
        print(f"[S1-qwen4] Already exists: {dst}", flush=True)
        return

    lj = torch.load(WORK / "lj_codes.pt", map_location="cpu", weights_only=True)
    texts = lj["texts"]
    probes = lj["l017_probes"] + lj["new_probes"]
    all_texts = texts + probes
    N = len(texts)

    q4_snap = Path("data/qwen4")
    t0 = time.time()
    print(f"[S1-qwen4] Loading Qwen4-35B-A3B-FP8 from {q4_snap}...", flush=True)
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
    captured: dict[int, torch.Tensor] = {}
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

    print(f"[S1-qwen4] Loaded in {time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)

    tok_ids = [tok.encode(t, add_special_tokens=False) for t in all_texts]
    assert all(len(x) > 0 for x in tok_ids)
    order = sorted(range(len(all_texts)), key=lambda i: len(tok_ids[i]), reverse=True)
    feats_list: list[torch.Tensor] = [None] * len(all_texts)  # type: ignore

    t1 = time.time()
    pad_id = tok.pad_token_id
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            batch_idx = order[start : start + batch_size]
            lens = [len(tok_ids[i]) for i in batch_idx]
            max_l = max(lens)
            inp = torch.full((len(batch_idx), max_l), pad_id, dtype=torch.long, device="cuda")
            mask = torch.zeros((len(batch_idx), max_l), dtype=torch.long, device="cuda")
            for bi, idx in enumerate(batch_idx):
                l = lens[bi]
                inp[bi, :l] = torch.tensor(tok_ids[idx], dtype=torch.long, device="cuda")
                mask[bi, :l] = 1
            captured.clear()
            out = lm(input_ids=inp, attention_mask=mask, use_cache=False)
            captured[40] = out.last_hidden_state.detach()
            stacked = torch.stack([rms_norm_bf16(captured[k]) for k in (0, 20, 30, 40)], dim=2)  # [B, max_l, 4, 2048]
            stacked_cpu = stacked.cpu()
            for bi, idx in enumerate(batch_idx):
                feats_list[idx] = stacked_cpu[bi, : lens[bi]].clone()
            if start == 0 or (start // batch_size) % 40 == 0 or start + batch_size >= len(order):
                print(f"[S1-qwen4] {min(len(order), start+batch_size)}/{len(order)} | {time.time()-t1:.1f}s", flush=True)

    for hk in hooks:
        hk.remove()

    # Pack LJSpeech features into contiguous CSR tensor + keep probes separately
    lj_feats = feats_list[:N]
    probe_feats = feats_list[N:]
    offsets = [0]
    for f in lj_feats:
        offsets.append(offsets[-1] + f.shape[0])
    flat = torch.cat(lj_feats, dim=0).contiguous()
    assert flat.dtype == torch.bfloat16 and flat.shape[1:] == (4, 2048)

    tmp = dst.with_suffix(".tmp")
    torch.save(
        dict(
            feats=flat,
            offsets=torch.tensor(offsets, dtype=torch.int64),
            probe_texts=probes,
            probe_feats=probe_feats,
            layers=(0, 20, 30, 40),
        ),
        tmp,
    )
    tmp.replace(dst)
    print(f"[S1-qwen4] DONE in {time.time()-t0:.1f}s | CSR shape={tuple(flat.shape)} ({flat.nbytes/2**30:.2f} GiB)", flush=True)

    captured.clear()
    del model, lm
    gc.collect()
    torch.cuda.empty_cache()


def phase_drama(max_tokens: int = 3840, max_bs: int = 24) -> None:
    from L016_donors import Donor, END, EOS, N_CODES, START, prompt

    dst = WORK / "drama_h_csr.pt"
    if dst.exists():
        print(f"[S1-drama] Already exists: {dst}", flush=True)
        return

    lj = torch.load(WORK / "lj_codes.pt", map_location="cpu", weights_only=True)
    texts = lj["texts"]
    splits = lj["splits"]
    codes_all = lj["codes"]
    N = len(texts)

    t0 = time.time()
    d = Donor("drama")
    head = torch.cat([d.lm_head[START : END + 1], d.lm_head[EOS : EOS + 1]], dim=0)  # [4097, 2048] bf16
    bank = dict(
        semantic=d.embed(torch.arange(START, END + 1, device="cuda")).cpu(),
        c1=d.code1[:1024].cpu(),
        lm_head=head.cpu(),
    )
    torch.save(bank, WORK / "bank.pt")
    head_f = head.float()

    prompts = [prompt(t) for t in texts]
    seq_lens = [len(p) + len(c) for p, c in zip(prompts, codes_all)]
    order = sorted(range(N), key=lambda i: seq_lens[i], reverse=True)

    # Pre-allocate contiguous CSR buffer for all (T+1) audio+EOS frames!
    frame_offsets = [0]
    for c in codes_all:
        frame_offsets.append(frame_offsets[-1] + len(c) + 1)
    total_slots = frame_offsets[-1]
    h_buf = torch.empty((total_slots, 2048), dtype=torch.bfloat16)  # ~7.6 GiB in CPU RAM (we have 218 GiB!)

    # Track official Drama 3 val/test metrics simultaneously!
    eval_stats = {
        s: dict(sem_nll_sum=0.0, sem_top1=0, sem_top10=0, frames=0, eos_nll_sum=0.0, eos_top1=0, utts=0, norm_sum=0.0)
        for s in ("val", "test")
    }

    t1 = time.time()
    pos = 0
    batches = 0
    with torch.inference_mode():
        while pos < N:
            longest = seq_lens[order[pos]]
            bs = min(max_bs, max(1, max_tokens // longest))
            batch_idx = order[pos : pos + bs]
            B = len(batch_idx)
            max_l = max(seq_lens[i] for i in batch_idx)
            x = torch.zeros((B, max_l, 2048), dtype=torch.bfloat16, device="cuda")
            for bi, idx in enumerate(batch_idx):
                p = prompts[idx]
                c = codes_all[idx].to(device="cuda", dtype=torch.long)
                pl, cl = len(p), len(c)
                x[bi, :pl] = d.embed(torch.tensor(p, device="cuda"))
                x[bi, pl : pl + cl] = d.audio_embed(c)

            h = d.forward(x)  # [B, max_l, 2048] bf16
            for bi, idx in enumerate(batch_idx):
                pl = len(prompts[idx])
                cl = len(codes_all[idx])
                h_slice = h[bi, pl - 1 : pl + cl]  # [cl + 1, 2048], last slot = EOS!
                o0, o1 = frame_offsets[idx], frame_offsets[idx + 1]
                h_buf[o0:o1] = h_slice.cpu()

                sp = splits[idx]
                if sp in eval_stats:
                    st = eval_stats[sp]
                    c_q0 = codes_all[idx][:, 0].to(device="cuda", dtype=torch.long)
                    logits = F.linear(h_slice.float(), head_f)
                    st["sem_nll_sum"] += F.cross_entropy(logits[:-1], c_q0, reduction="sum").item()
                    top10 = logits[:-1].topk(10, dim=-1).indices
                    st["sem_top1"] += (top10[:, 0] == c_q0).sum().item()
                    st["sem_top10"] += (top10 == c_q0.unsqueeze(-1)).any(-1).sum().item()
                    st["frames"] += cl
                    st["eos_nll_sum"] += F.cross_entropy(logits[-1:], torch.tensor([N_CODES], device="cuda")).item()
                    st["eos_top1"] += int(logits[-1].argmax().item() == N_CODES)
                    st["utts"] += 1
                    st["norm_sum"] += h_slice.float().norm(dim=-1).sum().item()

            pos += B
            batches += 1
            if batches == 1 or batches % 40 == 0 or pos == N:
                elapsed = time.time() - t1
                rate = pos / max(elapsed, 1e-6)
                eta = (N - pos) / max(rate, 1e-6)
                print(f"[S1-drama] {pos}/{N} utts ({batches} batches) | {elapsed:.1f}s | ETA {eta/60:.1f}m", flush=True)

    d.close()
    del d, head, head_f
    gc.collect()
    torch.cuda.empty_cache()

    tmp = dst.with_suffix(".tmp")
    torch.save(
        dict(
            feats=h_buf,
            offsets=torch.tensor(frame_offsets, dtype=torch.int64),
        ),
        tmp,
    )
    tmp.replace(dst)

    summary = {}
    for sp, st in eval_stats.items():
        summary[sp] = dict(
            sem_nll=round(st["sem_nll_sum"] / st["frames"], 4),
            sem_top1=round(st["sem_top1"] / st["frames"], 4),
            sem_top10=round(st["sem_top10"] / st["frames"], 4),
            eos_nll=round(st["eos_nll_sum"] / st["utts"], 4),
            eos_top1=round(st["eos_top1"] / st["utts"], 4),
            h_norm_mean=round(st["norm_sum"] / (st["frames"] + st["utts"]), 3),
            frames=st["frames"],
            utts=st["utts"],
        )
    meta = dict(
        drama_extract_s=round(time.time() - t0, 1),
        total_slots=total_slots,
        drama_h_GiB=round(h_buf.nbytes / 2**30, 2),
        official_drama_eval=summary,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stage1_stats.json").write_text(json.dumps(meta, indent=2))
    print("[S1-drama] DONE:", json.dumps(meta, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["codec", "qwen4", "drama", "all"], default="all")
    ap.add_argument("--lj-dir", type=Path, default=Path("data/lj"))
    ap.add_argument("--drama-max-tokens", type=int, default=3840)
    args = ap.parse_args()
    if args.phase in ("codec", "all"):
        phase_codec(args.lj_dir)
    if args.phase in ("qwen4", "all"):
        phase_qwen4()
    if args.phase in ("drama", "all"):
        phase_drama(max_tokens=args.drama_max_tokens)


if __name__ == "__main__":
    main()
