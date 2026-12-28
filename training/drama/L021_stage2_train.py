"""L021 Stage 2: Train Qwen4ToDramaAR (~286.9M) using Video Group L019/L020 Dense Oracle Alignment.

Supervision (all strictly on 12,700 train LJSpeech utterances; 200 val / 200 test strictly held out):
  - Dense Drama 3 h_drama alignment: per-frame relative MSE + cosine + log-norm (zero norm collapse)
  - Frozen Drama 3 lm_head (4097-way): exact ground-truth q0 CE + dedicated EOS CE + soft-logits KL
  - Frozen Drama 3 Acoustic Tower Oracle (L017_judge): shared_layers[0] mixed/K/V feature alignment
  - Standard AdamW + cosine decay + length-bucketed batching + live val alignment gate
"""

from __future__ import annotations

import argparse
import json
import math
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
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from L016_tower import load_tower
from L017_judge import Judge
from L017_tower import _teacher_logits
from L021_model import Qwen4ToDramaAR

WORK = Path("data/l021")
OUT = Path("out")
EOS_IDX = 4096


def collate_batch(
    idxs: list[int],
    lj_codes: list[torch.Tensor],
    q4_feats: torch.Tensor,
    q4_off: torch.Tensor,
    dh_feats: torch.Tensor,
    dh_off: torch.Tensor,
    device: torch.device,
):
    B = len(idxs)
    q_lens = [int(q4_off[i + 1] - q4_off[i]) for i in idxs]
    a_lens = [len(lj_codes[i]) for i in idxs]  # T audio frames; total slots = T + 1 (includes EOS)
    max_q = max(q_lens)
    max_s = max(a_lens) + 1  # T + 1

    qf = torch.zeros((B, max_q, 4, 2048), dtype=torch.bfloat16)
    qm = torch.zeros((B, max_q), dtype=torch.bool)
    prev_q0 = torch.full((B, max_s), -1, dtype=torch.long)
    prev_q1 = torch.full((B, max_s), -1, dtype=torch.long)
    tgt_q0 = torch.full((B, max_s), -1, dtype=torch.long)
    codes_pad = torch.full((B, max_s, 10), -1, dtype=torch.long)
    h_ref = torch.zeros((B, max_s, 2048), dtype=torch.bfloat16)
    aud_mask = torch.zeros((B, max_s), dtype=torch.bool)
    eos_mask = torch.zeros((B, max_s), dtype=torch.bool)

    for bi, idx in enumerate(idxs):
        qs0, qs1 = int(q4_off[idx]), int(q4_off[idx + 1])
        ql = qs1 - qs0
        qf[bi, :ql] = q4_feats[qs0:qs1]
        qm[bi, :ql] = True

        c = lj_codes[idx].long()  # [T, 10]
        T = len(c)
        # Slot 0: BOS (-1, -1) -> predicts c[0]
        # Slot t (1..T-1): prev = c[t-1] -> predicts c[t]
        # Slot T: prev = c[T-1] -> predicts EOS (4096)
        prev_q0[bi, 1 : T + 1] = c[:, 0]
        prev_q1[bi, 1 : T + 1] = c[:, 1]
        tgt_q0[bi, :T] = c[:, 0]
        tgt_q0[bi, T] = EOS_IDX
        codes_pad[bi, :T] = c
        aud_mask[bi, :T] = True
        eos_mask[bi, T] = True

        ds0, ds1 = int(dh_off[idx]), int(dh_off[idx + 1])
        assert ds1 - ds0 == T + 1, (idx, ds1 - ds0, T + 1)
        h_ref[bi, : T + 1] = dh_feats[ds0:ds1]

    return (
        qf.to(device, non_blocking=True),
        qm.to(device, non_blocking=True),
        prev_q0.to(device, non_blocking=True),
        prev_q1.to(device, non_blocking=True),
        tgt_q0.to(device, non_blocking=True),
        codes_pad.to(device, non_blocking=True),
        h_ref.to(device, non_blocking=True),
        aud_mask.to(device, non_blocking=True),
        eos_mask.to(device, non_blocking=True),
    )


def compute_loss(
    h_hat: torch.Tensor,
    h_ref: torch.Tensor,
    tgt_q0: torch.Tensor,
    codes_pad: torch.Tensor,
    aud_mask: torch.Tensor,
    eos_mask: torch.Tensor,
    lm_head_f: torch.Tensor,
    judge: Judge,
    kl_temp: float = 1.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    valid = aud_mask | eos_mask
    w = valid.float() + 2.0 * eos_mask.float()  # 3x weight on EOS slot
    w_den = w.sum().clamp_min(1.0)
    v_den = valid.float().sum().clamp_min(1.0)

    hf = h_hat.float()
    rf = h_ref.float()
    hn = hf.norm(dim=-1).clamp_min(1e-3)
    rn = rf.norm(dim=-1).detach().clamp_min(1e-3)

    # 1. Per-frame relative MSE + Cosine + Log-Norm (Video Group L019/L020 recipe)
    rel_mse = (((hf - rf).pow(2).sum(dim=-1) / (rn.pow(2) + 1e-2)) * w).sum() / w_den
    cos_tok = F.cosine_similarity(hf, rf, dim=-1)
    h_cos_w = (cos_tok * w).sum() / w_den
    h_cos = (cos_tok * valid.float()).sum() / v_den
    log_norm = (F.smooth_l1_loss(torch.log(hn), torch.log(rn), reduction="none") * w).sum() / w_den
    norm_ratio = ((hn / rn) * valid.float()).sum() / v_den

    # 2. Frozen Drama 3 lm_head: exact GT CE (sem + EOS) + soft-logits KL distillation
    logits_hat = F.linear(hf, lm_head_f)
    ce_all = F.cross_entropy(logits_hat.flatten(0, 1), tgt_q0.flatten(), ignore_index=-1, reduction="none").view_as(tgt_q0)
    ce_sem = (ce_all * aud_mask.float()).sum() / aud_mask.float().sum().clamp_min(1.0)
    ce_eos = (ce_all * eos_mask.float()).sum() / eos_mask.float().sum().clamp_min(1.0)

    with torch.no_grad():
        logits_ref = F.linear(rf, lm_head_f)
        p_ref = F.softmax(logits_ref / kl_temp, dim=-1)
    log_p_hat = F.log_softmax(logits_hat / kl_temp, dim=-1)
    kl_tok = F.kl_div(log_p_hat, p_ref, reduction="none").sum(dim=-1) * (kl_temp * kl_temp)
    kl_loss = (kl_tok * w).sum() / w_den

    # 3. Frozen Drama 3 Acoustic Tower Oracle (shared_layers[0] mixed/K/V on audio frames)
    tower_oracle = judge(h_hat, h_ref, codes_pad)

    total = (
        1.5 * rel_mse
        + 1.5 * (1.0 - h_cos_w)
        + 0.4 * log_norm
        + 0.5 * ce_sem
        + 0.5 * ce_eos
        + 0.8 * kl_loss
        + 0.5 * tower_oracle
    )

    with torch.no_grad():
        pred = logits_hat.argmax(dim=-1)
        top10 = logits_hat.topk(10, dim=-1).indices
        sem_top1 = ((pred == tgt_q0) & aud_mask).float().sum() / aud_mask.float().sum().clamp_min(1.0)
        sem_top10 = ((top10 == tgt_q0.unsqueeze(-1)).any(dim=-1) & aud_mask).float().sum() / aud_mask.float().sum().clamp_min(1.0)
        eos_top1 = ((pred == EOS_IDX) & eos_mask).float().sum() / eos_mask.float().sum().clamp_min(1.0)

    metrics = dict(
        loss=float(total.item()),
        rel_mse=float(rel_mse.item()),
        h_cos=float(h_cos.item()),
        norm_ratio=float(norm_ratio.item()),
        sem_nll=float(ce_sem.item()),
        eos_nll=float(ce_eos.item()),
        kl=float(kl_loss.item()),
        tower_oracle=float(tower_oracle.item()),
        sem_top1=float(sem_top1.item()),
        sem_top10=float(sem_top10.item()),
        eos_top1=float(eos_top1.item()),
    )
    return total, metrics


@torch.no_grad()
def evaluate(
    model: Qwen4ToDramaAR,
    idxs: list[int],
    lj_codes,
    q4_feats,
    q4_off,
    dh_feats,
    dh_off,
    lm_head_f: torch.Tensor,
    judge: Judge,
    tower=None,
    bs: int = 20,
    device: torch.device = torch.device("cuda"),
    check_tower_n: int = 0,
) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    n_batches = 0
    # Also evaluate WITHOUT q1 input (pure q0 AR) to verify immunity to q1 drift!
    q0_only_nll_sum = 0.0
    q0_only_cos_sum = 0.0
    for s in range(0, len(idxs), bs):
        batch = idxs[s : s + bs]
        qf, qm, pq0, pq1, tq0, cpad, href, amask, emask = collate_batch(
            batch, lj_codes, q4_feats, q4_off, dh_feats, dh_off, device
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h_hat = model(qf, qm, pq0, pq1)
            _, m = compute_loss(h_hat, href, tq0, cpad, amask, emask, lm_head_f, judge)
            h_hat_noq1 = model(qf, qm, pq0, None)
            _, m0 = compute_loss(h_hat_noq1, href, tq0, cpad, amask, emask, lm_head_f, judge)
        for k, v in m.items():
            sums[k] = sums.get(k, 0.0) + v
        q0_only_nll_sum += m0["sem_nll"]
        q0_only_cos_sum += m0["h_cos"]
        n_batches += 1

    out = {k: round(v / n_batches, 4) for k, v in sums.items()}
    out["sem_nll_no_q1"] = round(q0_only_nll_sum / n_batches, 4)
    out["h_cos_no_q1"] = round(q0_only_cos_sum / n_batches, 4)

    if tower is not None and check_tower_n > 0:
        res_hat, res_ref, cnt = 0.0, 0.0, 0
        q1_hat, q1_ref, q1_cnt = 0, 0, 0
        for idx in idxs[:check_tower_n]:
            qf, qm, pq0, pq1, _, cpad, href, _, _ = collate_batch(
                [idx], lj_codes, q4_feats, q4_off, dh_feats, dh_off, device
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h_hat = model(qf, qm, pq0, pq1)
            T = len(lj_codes[idx])
            ha = h_hat[:, :T]
            hr = href[:, :T]
            ca = cpad[:, :T]
            for j, (lg_h, lg_r) in enumerate(zip(_teacher_logits(tower, ha, ca), _teacher_logits(tower, hr, ca)), 1):
                res_hat += F.cross_entropy(lg_h.float().reshape(-1, 1024), ca[..., j].reshape(-1), reduction="sum").item()
                res_ref += F.cross_entropy(lg_r.float().reshape(-1, 1024), ca[..., j].reshape(-1), reduction="sum").item()
                if j == 1:
                    q1_hat += (lg_h[0].argmax(-1) == ca[0, :, 1]).sum().item()
                    q1_ref += (lg_r[0].argmax(-1) == ca[0, :, 1]).sum().item()
            cnt += T * 9
            q1_cnt += T
        out["tower_res_nll_hat"] = round(res_hat / cnt, 4)
        out["tower_res_nll_ref"] = round(res_ref / cnt, 4)
        out["tower_q1_acc_hat"] = round(q1_hat / q1_cnt, 4)
        out["tower_q1_acc_ref"] = round(q1_ref / q1_cnt, 4)

    return out


def make_bucketed_batches(train_idxs: list[int], lengths: list[int], bs: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    # Sort with small jitter for length-bucketed batching without deterministic ordering
    ordered = sorted(train_idxs, key=lambda i: lengths[i] + rng.uniform(-12, 12))
    batches = [ordered[k : k + bs] for k in range(0, len(ordered), bs) if k + bs <= len(ordered)]
    rng.shuffle(batches)
    return batches


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--d-model", type=int, default=1024)
    ap.add_argument("--enc-layers", type=int, default=4)
    ap.add_argument("--dec-layers", type=int, default=12)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(20261226)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")
    OUT.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print("[S2] Loading pre-extracted LJSpeech codes, Qwen4-FP8 CSR, Drama-3 h CSR, bank...", flush=True)
    lj = torch.load(WORK / "lj_codes.pt", map_location="cpu", weights_only=True)
    q4 = torch.load(WORK / "q4_text_csr.pt", map_location="cpu", weights_only=True)
    dh = torch.load(WORK / "drama_h_csr.pt", map_location="cpu", weights_only=True)
    bank = torch.load(WORK / "bank.pt", map_location="cpu", weights_only=True)

    lj_codes = lj["codes"]
    splits = lj["splits"]
    train_idxs = [i for i, s in enumerate(splits) if s == "train"]
    val_idxs = [i for i, s in enumerate(splits) if s == "val"]
    test_idxs = [i for i, s in enumerate(splits) if s == "test"]
    lengths = [len(c) for c in lj_codes]
    print(
        f"[S2] Loaded in {time.time()-t0:.1f}s | train={len(train_idxs)}, val={len(val_idxs)}, test={len(test_idxs)}",
        flush=True,
    )

    lm_head_f = bank["lm_head"].to(device=device, dtype=torch.float32)
    tower = load_tower(device="cuda", dtype=torch.bfloat16)
    judge = Judge(tower).to(device).eval().requires_grad_(False)

    model = Qwen4ToDramaAR(
        in_layers=4,
        in_dim=2048,
        d_model=args.d_model,
        heads=args.d_model // 64,
        enc_layers=args.enc_layers,
        dec_layers=args.dec_layers,
        ffn_dim=int(args.d_model * 2.75),
        out_dim=2048,
        q1_drop_p=0.50,
        q0_drop_p=0.08,
    ).to(device)
    model.init_audio_from_bank(bank["semantic"], bank["c1"])
    # Initialize out_scale from empirical Drama 3 hidden RMS
    sample_norm = dh["feats"][:50000].float().norm(dim=-1).mean().item()
    with torch.no_grad():
        model.out_scale.fill_(sample_norm / math.sqrt(2048.0) * 1.5)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[S2] Qwen4ToDramaAR params={n_params/1e6:.2f}M | h_drama norm={sample_norm:.2f} | VRAM={torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)

    # Real-model pre-flight smoke check (exact KV-cache parity check!)
    model.eval()
    with torch.no_grad():
        qf, qm, pq0, pq1, _, _, _, _, _ = collate_batch(
            val_idxs[:2], lj_codes, q4["feats"], q4["offsets"], dh["feats"], dh["offsets"], device
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h_par = model(qf, qm, pq0[:, :8], pq1[:, :8])
            _, ckvs = model.encode_text(qf, qm)
            from L021_model import _rope_freqs
            rcos, rsin = _rope_freqs(16, model.head_dim, device)
            skvs = None
            steps_out = []
            for st in range(8):
                hs, skvs = model.decode_step(st, pq0[:, st : st + 1], pq1[:, st : st + 1], ckvs, qm[:, None, None, :], skvs, rcos, rsin)
                steps_out.append(hs)
            h_seq = torch.cat(steps_out, dim=1)
        kv_diff = (h_par.float() - h_seq.float()).abs().max().item()
        print(f"[S2] KV-cache parity check max_abs_diff={kv_diff:.6f}", flush=True)
        assert kv_diff < 1e-2, f"KV cache mismatch: {kv_diff}"

    if args.smoke:
        val_m = evaluate(model, val_idxs[:40], lj_codes, q4["feats"], q4["offsets"], dh["feats"], dh["offsets"], lm_head_f, judge, tower, bs=20, check_tower_n=8)
        print("[S2-smoke] init val:", val_m, flush=True)
        return

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    history = []
    best_val_nll = float("inf")
    best_step = 0
    best_val_metrics = {}
    t_train = time.time()

    epoch = 0
    batches = make_bucketed_batches(train_idxs, lengths, args.bs, seed=2026 + epoch)
    b_ptr = 0
    running = {}
    r_cnt = 0

    for step in range(1, args.steps + 1):
        if b_ptr >= len(batches):
            epoch += 1
            batches = make_bucketed_batches(train_idxs, lengths, args.bs, seed=2026 + epoch)
            b_ptr = 0
        batch = batches[b_ptr]
        b_ptr += 1

        if step <= args.warmup:
            lr = args.lr * step / max(1, args.warmup)
        else:
            prog = (step - args.warmup) / max(1, args.steps - args.warmup)
            lr = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        model.train()
        opt.zero_grad(set_to_none=True)
        qf, qm, pq0, pq1, tq0, cpad, href, amask, emask = collate_batch(
            batch, lj_codes, q4["feats"], q4["offsets"], dh["feats"], dh["offsets"], device
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h_hat = model(qf, qm, pq0, pq1)
            loss, m = compute_loss(h_hat, href, tq0, cpad, amask, emask, lm_head_f, judge)
        assert torch.isfinite(loss), f"Non-finite loss at step {step}: {m}"
        loss.backward()
        grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()

        for k, v in m.items():
            running[k] = running.get(k, 0.0) + v
        r_cnt += 1

        if step == 1 or step % 100 == 0 or step == args.steps:
            avg = {k: round(v / r_cnt, 4) for k, v in running.items()}
            print(
                f"[S2] step={step:5d}/{args.steps} ep={epoch:2d} lr={lr:.2e} "
                f"loss={avg['loss']:.3f} h_cos={avg['h_cos']:.4f} normR={avg['norm_ratio']:.3f} "
                f"sem_nll={avg['sem_nll']:.3f} top1={avg['sem_top1']:.3f} eos_nll={avg['eos_nll']:.3f} "
                f"kl={avg['kl']:.3f} twr={avg['tower_oracle']:.3f} gn={grad_norm:.2f} | {time.time()-t_train:.1f}s",
                flush=True,
            )
            running.clear()
            r_cnt = 0

        if step % args.eval_every == 0 or step == args.steps:
            check_twr = 24 if (step % (args.eval_every * 3) == 0 or step == args.steps) else 0
            val_m = evaluate(
                model, val_idxs, lj_codes, q4["feats"], q4["offsets"], dh["feats"], dh["offsets"],
                lm_head_f, judge, tower=tower, bs=20, device=device, check_tower_n=check_twr,
            )
            val_m["step"] = step
            val_m["seconds"] = round(time.time() - t_train, 1)
            history.append(val_m)
            print(f"  [VAL step={step}] {json.dumps(val_m)}", flush=True)

            if val_m["sem_nll"] < best_val_nll:
                best_val_nll = val_m["sem_nll"]
                best_step = step
                best_val_metrics = val_m
                ckpt = dict(
                    model=model.state_dict(),
                    config=dict(
                        in_layers=4, in_dim=2048, d_model=args.d_model, heads=args.d_model // 64,
                        enc_layers=args.enc_layers, dec_layers=args.dec_layers,
                        ffn_dim=int(args.d_model * 2.75), out_dim=2048,
                    ),
                    step=step,
                    val_metrics=val_m,
                )
                tmp = OUT / "qwen4_drama_ar_best.tmp"
                torch.save(ckpt, tmp)
                tmp.replace(OUT / "qwen4_drama_ar_best.pt")
                print(f"  [BEST UPDATED] step={step} val_sem_nll={best_val_nll:.4f} val_h_cos={val_m['h_cos']:.4f}", flush=True)

            report = dict(
                params=n_params,
                steps=args.steps,
                completed_step=step,
                train_seconds=round(time.time() - t_train, 1),
                peak_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                best_step=best_step,
                best_val=best_val_metrics,
                history=history,
            )
            (OUT / "stage2_train_report.json").write_text(json.dumps(report, indent=2))

    # Final held-out test set evaluation (200 strictly unseen utterances!) using BEST checkpoint
    best = torch.load(OUT / "qwen4_drama_ar_best.pt", map_location=device, weights_only=True)
    model.load_state_dict(best["model"])
    test_m = evaluate(
        model, test_idxs, lj_codes, q4["feats"], q4["offsets"], dh["feats"], dh["offsets"],
        lm_head_f, judge, tower=tower, bs=20, device=device, check_tower_n=32,
    )
    print("[S2 FINAL HELD-OUT TEST (200 utts)]:", json.dumps(test_m, indent=2), flush=True)
    report = json.loads((OUT / "stage2_train_report.json").read_text())
    report["heldout_test"] = test_m
    (OUT / "stage2_train_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
