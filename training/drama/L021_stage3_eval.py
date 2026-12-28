from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "0")
os.environ.setdefault("HF_DATASETS_OFFLINE", "0")
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["USE_HUB_KERNELS"] = "0"

import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from L016_audio import RATE, decode as dac_decode, load_codec, validate
from L016_tower import load_tower, step as tower_step
from L021_model import Qwen4ToDramaAR, _rope_freqs

WORK = Path("data/l021")
OUT = Path("out")
EOS_IDX = 4096


def normalize_text(s: str) -> list[str]:
    s = s.upper()
    s = re.sub(r"[^A-Z0-9'\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.split() if s else []


def edit_distance(a: list, b: list) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            dp[j] = prev if a[i - 1] == b[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[n]


def sample_q0(
    logits: torch.Tensor,  # [V] float32
    history_q0: list[int],
    temperature: float = 0.65,
    top_p: float = 0.85,
    top_k: int = 30,
    rep_penalty: float = 1.15,
    rep_window: int = 16,
    min_frames: int = 6,
) -> int:
    lg = logits.clone()
    if len(history_q0) < min_frames:
        lg[EOS_IDX] = -float("inf")
    if history_q0:
        # Ban exact immediate repeat (Drama 3 standard) + apply repetition penalty on recent window
        lg[history_q0[-1]] = -float("inf")
        if rep_penalty > 1.0:
            recent = set(history_q0[-rep_window:])
            for tok in recent:
                if lg[tok] > 0:
                    lg[tok] /= rep_penalty
                else:
                    lg[tok] *= rep_penalty
    if temperature <= 0.0:
        return int(lg.argmax().item())
    lg = lg / temperature
    if top_k > 0 and top_k < lg.numel():
        v, idx = lg.topk(top_k)
        probs = F.softmax(v, dim=-1)
        if 0.0 < top_p < 1.0:
            csum = probs.cumsum(dim=-1)
            keep = csum - probs <= top_p
            probs = probs * keep.float()
            probs = probs / probs.sum().clamp_min(1e-8)
        pick = torch.multinomial(probs, 1).item()
        return int(idx[pick].item())
    probs = F.softmax(lg, dim=-1)
    return int(torch.multinomial(probs, 1).item())


@torch.no_grad()
def synthesize_one(
    model: Qwen4ToDramaAR,
    lm_head_f: torch.Tensor,
    tower,
    q_feat: torch.Tensor,  # [L_txt, 4, 2048] bf16
    max_frames: int = 260,
    temperature: float = 0.65,
    top_p: float = 0.85,
    top_k: int = 30,
    rep_penalty: float = 1.15,
    use_q1_feedback: bool = True,
    seed: int = 2026,
) -> tuple[torch.Tensor, bool, float]:
    torch.manual_seed(seed)
    device = lm_head_f.device
    qf = q_feat.unsqueeze(0).to(device=device, dtype=torch.bfloat16)
    qm = torch.ones((1, qf.size(1)), dtype=torch.bool, device=device)

    t0 = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, ckvs = model.encode_text(qf, qm)
    rcos, rsin = _rope_freqs(max_frames + 4, model.head_dim, device)
    ctx_mask = qm[:, None, None, :]

    self_kvs = None
    tower_cache = None
    prev_q0 = torch.tensor([[-1]], dtype=torch.long, device=device)
    prev_q1 = torch.tensor([[-1]], dtype=torch.long, device=device) if use_q1_feedback else None
    prev_packet = torch.full((1, 1, 10), -1, dtype=torch.long, device=device)

    history_q0: list[int] = []
    frames: list[torch.Tensor] = []
    stopped = False

    for step_idx in range(max_frames):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h_step, self_kvs = model.decode_step(
                step_idx, prev_q0, prev_q1, ckvs, ctx_mask, self_kvs, rcos, rsin
            )
        logits = F.linear(h_step[0, 0].float(), lm_head_f)
        q0 = sample_q0(
            logits,
            history_q0,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            rep_penalty=rep_penalty,
        )
        if q0 == EOS_IDX:
            stopped = True
            break

        q0_t = torch.tensor([[q0]], dtype=torch.long, device=device)
        packet, tower_cache = tower_step(
            tower, h_step, q0_t, prev_packet, tower_cache,
            temperature=0.0 if temperature == 0.0 else 0.5,
            top_k=30,
        )
        frame = packet[0, 0]  # [10]
        frames.append(frame.cpu())
        history_q0.append(q0)
        prev_packet = packet
        prev_q0 = q0_t
        if use_q1_feedback:
            prev_q1 = frame[1].view(1, 1)

    dt = time.time() - t0
    codes = torch.stack(frames, dim=0) if frames else torch.zeros((0, 10), dtype=torch.long)
    return codes, stopped, dt


def run_wav2vec2_asr(wav_paths: list[Path], asr_dir: Path) -> list[str]:
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    proc = Wav2Vec2Processor.from_pretrained(str(asr_dir), local_files_only=True)
    model = Wav2Vec2ForCTC.from_pretrained(str(asr_dir), local_files_only=True).cuda().eval()
    texts = []
    with torch.inference_mode():
        for wp in wav_paths:
            wav, sr = sf.read(str(wp), dtype="float32")
            if sr != 16000:
                wav = torchaudio.functional.resample(torch.from_numpy(wav), sr, 16000).numpy()
            inp = proc(wav, sampling_rate=16000, return_tensors="pt").input_values.cuda()
            logits = model(inp).logits
            pred_ids = logits.argmax(dim=-1)
            texts.append(proc.batch_decode(pred_ids)[0].strip())
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return texts


def score_suite(rows: list[dict]) -> dict:
    w_edits, w_total, c_edits, c_total, exact, eos_cnt = 0, 0, 0, 0, 0, 0
    for r in rows:
        ref_w = normalize_text(r["text"])
        hyp_w = normalize_text(r["asr"])
        we = edit_distance(ref_w, hyp_w)
        ref_c = list(" ".join(ref_w))
        hyp_c = list(" ".join(hyp_w))
        ce = edit_distance(ref_c, hyp_c)
        r["word_edits"] = we
        r["ref_words"] = len(ref_w)
        r["wer"] = round(we / max(1, len(ref_w)), 4)
        w_edits += we
        w_total += len(ref_w)
        c_edits += ce
        c_total += len(ref_c)
        exact += int(we == 0)
        eos_cnt += int(r["eos"])
    return dict(
        count=len(rows),
        wer=round(w_edits / max(1, w_total), 4),
        cer=round(c_edits / max(1, c_total), 4),
        exact_match=f"{exact}/{len(rows)}",
        eos_rate=f"{eos_cnt}/{len(rows)}",
        word_edits=w_edits,
        total_words=w_total,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=OUT / "qwen4_drama_ar_best.pt")
    ap.add_argument("--tower-ckpt", type=Path, default=None)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.85)
    ap.add_argument("--rep-penalty", type=float, default=1.15)
    ap.add_argument("--no-q1", action="store_true")
    ap.add_argument("--tag", type=str, default="main")
    args = ap.parse_args()

    device = torch.device("cuda")
    wav_dir = OUT / f"eval_{args.tag}"
    wav_dir.mkdir(parents=True, exist_ok=True)

    lj = torch.load(WORK / "lj_codes.pt", map_location="cpu", weights_only=True)
    q4 = torch.load(WORK / "q4_text_csr.pt", map_location="cpu", weights_only=True)
    bank = torch.load(WORK / "bank.pt", map_location="cpu", weights_only=True)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)

    model = Qwen4ToDramaAR(**ckpt["config"]).to(device).eval()
    model.load_state_dict(ckpt["model"])
    lm_head_f = bank["lm_head"].to(device=device, dtype=torch.float32)
    tower = load_tower(device="cuda", dtype=torch.bfloat16)
    if args.tower_ckpt is not None and args.tower_ckpt.exists():
        tower.load_state_dict(torch.load(args.tower_ckpt, map_location="cpu", weights_only=True))
        print(f"[S3] Loaded adapted tower from {args.tower_ckpt}", flush=True)
    codec = load_codec(device="cuda")

    # Build 4 evaluation suites
    test_idxs = [i for i, s in enumerate(lj["splits"]) if s == "test"][:20]
    items = []
    # Suite A: 20 held-out LJSpeech test utterances
    for k, idx in enumerate(test_idxs):
        s0, s1 = int(q4["offsets"][idx]), int(q4["offsets"][idx + 1])
        items.append(dict(suite="lj_test20", id=lj["ids"][idx], text=lj["texts"][idx], q_feat=q4["feats"][s0:s1], max_frames=260))
    # Suite B: 8 exact unseen L017_voice test sentences
    for k, txt in enumerate(lj["l017_probes"]):
        items.append(dict(suite="l017_unseen8", id=f"l017_{k:02d}", text=txt, q_feat=q4["probe_feats"][k], max_frames=120))
    # Suite C: 8 fresh complex unseen English sentences
    n_l017 = len(lj["l017_probes"])
    for k, txt in enumerate(lj["new_probes"]):
        items.append(dict(suite="new_unseen8", id=f"new_{k:02d}", text=txt, q_feat=q4["probe_feats"][n_l017 + k], max_frames=220))
    # Suite D: 4 shuffled-condition causal controls (prompt k fed with prompt (k+4)%8 Qwen4 features!)
    for k in range(4):
        src_k = (k + 4) % n_l017
        items.append(dict(
            suite="shuffled_ctrl4",
            id=f"shuf_{k:02d}",
            text=lj["l017_probes"][src_k],  # expected audio matches src_k (NOT k!)
            mismatch_label=lj["l017_probes"][k],
            q_feat=q4["probe_feats"][src_k],
            max_frames=120,
        ))

    records = []
    wav_paths = []
    total_audio_s = 0.0
    total_gen_s = 0.0
    for i, it in enumerate(items):
        codes, eos, dt = synthesize_one(
            model, lm_head_f, tower, it["q_feat"],
            max_frames=it["max_frames"],
            temperature=args.temperature,
            top_p=args.top_p,
            rep_penalty=args.rep_penalty,
            use_q1_feedback=not args.no_q1,
            seed=20260 + i,
        )
        wp = wav_dir / f"{it['suite']}_{it['id']}.wav"
        if len(codes) > 0:
            validate(codes)
            wav = dac_decode(codec, codes).cpu()
        else:
            wav = torch.zeros(RATE // 4)
        sf.write(str(wp), wav.numpy(), RATE, subtype="PCM_16")
        dur = len(wav) / RATE
        total_audio_s += dur
        total_gen_s += dt
        rec = dict(
            suite=it["suite"],
            id=it["id"],
            text=it["text"],
            wav=str(wp),
            frames=int(len(codes)),
            seconds=round(dur, 3),
            gen_seconds=round(dt, 3),
            rtf=round(dt / max(dur, 1e-3), 3),
            eos=bool(eos),
        )
        if "mismatch_label" in it:
            rec["mismatch_label"] = it["mismatch_label"]
        records.append(rec)
        wav_paths.append(wp)
        if (i + 1) % 8 == 0 or i + 1 == len(items):
            print(f"[S3-{args.tag}] Generated {i+1}/{len(items)} | last={it['id']} {len(codes)}f eos={eos} {dt:.2f}s", flush=True)

    # Release generator models before ASR
    del model, tower, codec
    gc.collect()
    torch.cuda.empty_cache()

    # Run Wav2Vec2 ASR on all generated wavs + the 20 ground-truth LJSpeech reference wavs
    asrs = run_wav2vec2_asr(wav_paths, Path("data/asr"))
    for rec, asr_txt in zip(records, asrs):
        rec["asr"] = asr_txt

    ref_wavs = [OUT / "ref_wavs" / f"{lj['ids'][idx]}.wav" for idx in test_idxs]
    ref_asrs = run_wav2vec2_asr(ref_wavs, Path("data/asr"))
    ref_rows = [
        dict(id=lj["ids"][idx], text=lj["texts"][idx], asr=a, eos=True)
        for idx, a in zip(test_idxs, ref_asrs)
    ]

    summary = dict(
        tag=args.tag,
        ckpt=str(args.ckpt),
        ckpt_step=ckpt.get("step"),
        temperature=args.temperature,
        top_p=args.top_p,
        rep_penalty=args.rep_penalty,
        use_q1_feedback=not args.no_q1,
        total_audio_s=round(total_audio_s, 2),
        total_gen_s=round(total_gen_s, 2),
        mean_rtf=round(total_gen_s / max(total_audio_s, 1e-3), 4),
        peak_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 2),
        suites={
            "lj_ref_gt20": score_suite(ref_rows),
        },
    )
    for suite in ("lj_test20", "l017_unseen8", "new_unseen8", "shuffled_ctrl4"):
        s_rows = [r for r in records if r["suite"] == suite]
        summary["suites"][suite] = score_suite(s_rows)
    summary["rows"] = records
    summary["ref_rows"] = ref_rows

    out_json = OUT / f"stage3_eval_{args.tag}.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\n[S3-{args.tag}] SUMMARY:", json.dumps(summary["suites"], indent=2), flush=True)
    print(f"[S3-{args.tag}] L017 unseen 8 details:")
    for r in records:
        if r["suite"] in ("l017_unseen8", "new_unseen8"):
            print(f"  {r['id']} | REF: {r['text']!r} | ASR: {r['asr']!r} | wer={r['wer']} eos={r['eos']} {r['seconds']}s")


if __name__ == "__main__":
    main()
