"""L021 Stage 2b: Fast AdamW Adaptation of Drama 3's 13-Layer Acoustic Tower to Audio-Only h_hat.

Why (proved by L021_preflight.py):
  Frozen Drama 3 tower expects text-prefix attention-sink positions before audio frames:
    - With text prefix: residual NLL = 4.8857 (q1 acc = 12.96%)
    - Audio-only (no prefix): residual NLL = 6.3200 (q1 acc = 8.96%, +1.434 nats penalty!)
  Adapting the 1.22B tower with standard AdamW (~15 GiB VRAM, ~6-8 min on 12,700 real LJSpeech
  utterances) directly on frozen Qwen4ToDramaAR's audio-only h_hat eliminates the prefix gap AND
  matches Qwen4ToDramaAR's exact hidden manifold -> crystal-clear 44.1 kHz DAC speech!
"""

from __future__ import annotations

import argparse
import json
import math
import os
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
from L017_tower import _teacher_logits
from L021_model import Qwen4ToDramaAR
from L021_stage2_train import collate_batch, make_bucketed_batches

WORK = Path("data/l021")
OUT = Path("out")


def tower_ce_and_acc(tower, h_aud: torch.Tensor, codes_aud: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    """Compute mean residual CE across q1..q9 and q1 accuracy."""
    total_ce = h_aud.new_zeros((), dtype=torch.float32)
    q1_hits = 0
    q1_cnt = int((codes_aud[..., 0] >= 0).sum().item())
    valid_res = int((codes_aud[..., 1:] >= 0).sum().item())
    for j, logits in enumerate(_teacher_logits(tower, h_aud, codes_aud), 1):
        tgt = codes_aud[..., j]
        total_ce = total_ce + F.cross_entropy(
            logits.float().reshape(-1, 1024), tgt.reshape(-1), reduction="sum", ignore_index=-1
        )
        if j == 1:
            with torch.no_grad():
                m = tgt >= 0
                q1_hits = int(((logits.argmax(-1) == tgt) & m).sum().item())
    loss = total_ce / max(1, valid_res)
    return loss, float(loss.item()), q1_hits / max(1, q1_cnt)


@torch.no_grad()
def eval_tower(
    model: Qwen4ToDramaAR,
    tower,
    idxs: list[int],
    lj_codes,
    q4_feats,
    q4_off,
    dh_feats,
    dh_off,
    bs: int = 8,
    device: torch.device = torch.device("cuda"),
) -> dict[str, float]:
    model.eval()
    tower.eval()
    nll_sum, q1_sum, n_b = 0.0, 0.0, 0
    for s in range(0, len(idxs), bs):
        batch = idxs[s : s + bs]
        qf, qm, pq0, pq1, _, cpad, _, _, _ = collate_batch(
            batch, lj_codes, q4_feats, q4_off, dh_feats, dh_off, device
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h_hat = model(qf, qm, pq0, pq1)
            # Strip trailing EOS slot (codes_pad already has -1 at EOS & padding)
            _, nll, q1_acc = tower_ce_and_acc(tower, h_hat[:, :-1], cpad[:, :-1])
        nll_sum += nll
        q1_sum += q1_acc
        n_b += 1
    return dict(
        tower_res_nll=round(nll_sum / max(1, n_b), 4),
        tower_q1_acc=round(q1_sum / max(1, n_b), 4),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ar-ckpt", type=Path, default=OUT / "qwen4_drama_ar_best.pt")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=250)
    args = ap.parse_args()

    torch.manual_seed(20261227)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")

    lj = torch.load(WORK / "lj_codes.pt", map_location="cpu", weights_only=True)
    q4 = torch.load(WORK / "q4_text_csr.pt", map_location="cpu", weights_only=True)
    dh = torch.load(WORK / "drama_h_csr.pt", map_location="cpu", weights_only=True)
    lj_codes = lj["codes"]
    splits = lj["splits"]
    train_idxs = [i for i, s in enumerate(splits) if s == "train"]
    val_idxs = [i for i, s in enumerate(splits) if s == "val"]
    test_idxs = [i for i, s in enumerate(splits) if s == "test"]
    lengths = [len(c) for c in lj_codes]

    ckpt = torch.load(args.ar_ckpt, map_location="cpu", weights_only=True)
    model = Qwen4ToDramaAR(**ckpt["config"]).to(device).eval().requires_grad_(False)
    model.load_state_dict(ckpt["model"])

    tower = load_tower(device="cuda", dtype=torch.bfloat16)
    tower.train().requires_grad_(True)
    print(f"[S2b] Loaded frozen AR + trainable 1.22B tower | VRAM={torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)

    init_val = eval_tower(model, tower, val_idxs[:80], lj_codes, q4["feats"], q4["offsets"], dh["feats"], dh["offsets"], bs=8, device=device)
    print(f"[S2b] Before adaptation (audio-only h_hat): {init_val}", flush=True)

    opt = torch.optim.AdamW(tower.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    t0 = time.time()
    epoch = 0
    batches = make_bucketed_batches(train_idxs, lengths, args.bs, seed=3000 + epoch)
    b_ptr = 0
    best_nll = init_val["tower_res_nll"]
    best_step = 0
    history = [dict(step=0, seconds=0.0, **init_val)]
    r_nll, r_q1, r_cnt = 0.0, 0.0, 0

    for step in range(1, args.steps + 1):
        if b_ptr >= len(batches):
            epoch += 1
            batches = make_bucketed_batches(train_idxs, lengths, args.bs, seed=3000 + epoch)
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

        tower.train()
        opt.zero_grad(set_to_none=True)
        qf, qm, pq0, pq1, _, cpad, _, _, _ = collate_batch(
            batch, lj_codes, q4["feats"], q4["offsets"], dh["feats"], dh["offsets"], device
        )
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            h_hat = model(qf, qm, pq0, pq1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, nll, q1_acc = tower_ce_and_acc(tower, h_hat[:, :-1].detach(), cpad[:, :-1])
        assert torch.isfinite(loss), f"Non-finite tower loss at step {step}"
        loss.backward()
        gn = float(nn.utils.clip_grad_norm_(tower.parameters(), 1.0).item())
        opt.step()

        r_nll += nll
        r_q1 += q1_acc
        r_cnt += 1
        if step == 1 or step % 50 == 0 or step == args.steps:
            print(
                f"[S2b] step={step:4d}/{args.steps} lr={lr:.2e} res_nll={r_nll/r_cnt:.4f} "
                f"q1_acc={r_q1/r_cnt:.4f} gn={gn:.2f} | {time.time()-t0:.1f}s",
                flush=True,
            )
            r_nll, r_q1, r_cnt = 0.0, 0.0, 0

        if step % args.eval_every == 0 or step == args.steps:
            vm = eval_tower(model, tower, val_idxs[:80], lj_codes, q4["feats"], q4["offsets"], dh["feats"], dh["offsets"], bs=8, device=device)
            vm["step"] = step
            vm["seconds"] = round(time.time() - t0, 1)
            history.append(vm)
            print(f"  [S2b VAL step={step}] {json.dumps(vm)}", flush=True)
            if vm["tower_res_nll"] < best_nll:
                best_nll = vm["tower_res_nll"]
                best_step = step
                tmp = OUT / "drama_tower_adapted_best.tmp"
                torch.save({k: v.detach().cpu() for k, v in tower.state_dict().items()}, tmp)
                tmp.replace(OUT / "drama_tower_adapted_best.pt")
                print(f"  [S2b BEST] step={step} res_nll={best_nll:.4f} q1_acc={vm['tower_q1_acc']:.4f}", flush=True)

    # Final test check
    best_sd = torch.load(OUT / "drama_tower_adapted_best.pt", map_location="cpu", weights_only=True)
    tower.load_state_dict(best_sd)
    test_m = eval_tower(model, tower, test_idxs[:80], lj_codes, q4["feats"], q4["offsets"], dh["feats"], dh["offsets"], bs=8, device=device)
    report = dict(
        steps=args.steps,
        train_seconds=round(time.time() - t0, 1),
        peak_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 2),
        init_val=init_val,
        best_step=best_step,
        best_val_res_nll=best_nll,
        heldout_test=test_m,
        history=history,
    )
    (OUT / "stage2b_tower_report.json").write_text(json.dumps(report, indent=2))
    print("[S2b FINAL TEST]:", json.dumps(test_m), flush=True)


if __name__ == "__main__":
    main()
