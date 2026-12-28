"""Score the native Drama 3 path on the 16 short probes after the standard evaluation."""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["USE_HUB_KERNELS"] = "0"

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from L016_audio import RATE, decode as dac_decode, load_codec
from L016_donors import Donor, END, EOS, N_CODES, START, prompt
from L016_tower import load_tower, step as tower_step
from L021_stage3_eval import run_wav2vec2_asr, sample_q0, score_suite

OUT = Path("out")


@torch.no_grad()
def synth_drama_one(
    d: Donor,
    head_f: torch.Tensor,
    tower,
    text: str,
    max_frames: int,
    temperature: float = 0.5,
    top_p: float = 0.85,
    top_k: int = 30,
    rep_penalty: float = 1.15,
    seed: int = 7000,
) -> tuple[torch.Tensor, bool, float]:
    torch.manual_seed(seed)
    p = torch.tensor(prompt(text), dtype=torch.long, device="cuda")
    pl = len(p)
    x = F.pad(
        d.embed(p.unsqueeze(0)), (0, 0, 0, max_frames)
    )  # [1, pl + max_frames, 2048]
    t0 = time.time()
    history_q0: list[int] = []
    frames: list[torch.Tensor] = []
    tower_cache = None
    prev_packet = None
    stopped = False

    for j in range(max_frames):
        h = d.forward(x[:, : pl + j].contiguous())
        logits = F.linear(h[0, pl + j - 1].float(), head_f)
        q0 = sample_q0(
            logits,
            history_q0,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            rep_penalty=rep_penalty,
        )
        if q0 == N_CODES:
            stopped = True
            break
        if j == 0:
            hidden = h[:, :pl]
            prev = torch.full((1, pl, 10), -1, dtype=torch.long, device="cuda")
            q0_in = torch.full((1, pl), -1, dtype=torch.long, device="cuda")
            q0_in[0, -1] = q0
        else:
            hidden = h[:, pl + j - 1 : pl + j]
            prev = prev_packet
            q0_in = torch.tensor([[q0]], dtype=torch.long, device="cuda")
        packet, tower_cache = tower_step(
            tower,
            hidden,
            q0_in,
            prev,
            tower_cache,
            temperature=0.5,
            top_k=30,
        )
        frame = packet[0, -1]
        frames.append(frame.cpu())
        history_q0.append(q0)
        prev_packet = packet[:, -1:]
        x[0, pl + j] = d.audio_embed(frame.view(1, 1, 10))[0, 0]

    dt = time.time() - t0
    codes = (
        torch.stack(frames, dim=0) if frames else torch.zeros((0, 10), dtype=torch.long)
    )
    return codes, stopped, dt


def main():
    rows = json.loads((OUT / "stage3_eval_adapted_tower_lowt.json").read_text())[
        "rows"
    ][20:36]
    assert [r["suite"] for r in rows] == ["l017_unseen8"] * 8 + ["new_unseen8"] * 8
    d = Donor("drama")
    head = torch.cat(
        [d.lm_head[START : END + 1], d.lm_head[EOS : EOS + 1]], dim=0
    ).float()
    tower = load_tower()
    codec = load_codec()
    folder = OUT / "native"
    folder.mkdir(exist_ok=True)
    paths = []
    results = []
    for i, row in enumerate(rows):
        path = folder / f"{i:02}.wav"
        codes, ended, elapsed = synth_drama_one(
            d,
            head,
            tower,
            row["text"],
            120 if i < 8 else 220,
            temperature=0.35,
            seed=20280 + i,
        )
        wav = (
            dac_decode(codec, codes).cpu().numpy()
            if len(codes)
            else np.zeros(RATE // 4)
        )
        sf.write(str(path), wav, RATE, subtype="PCM_16")
        results.append(
            dict(
                text=row["text"],
                eos=ended,
                frames=len(codes),
                seconds=len(wav) / RATE,
                gen_seconds=elapsed,
            )
        )
        paths.append(path)
        print(i, len(codes), ended, elapsed, flush=True)
    d.close()
    del d, tower, codec, head
    gc.collect()
    torch.cuda.empty_cache()
    for r, a in zip(results, run_wav2vec2_asr(paths, Path("data/asr"))):
        r["asr"] = a
    suites = {
        k: score_suite(results[j : j + 8])
        for j, k in [(0, "l017_unseen8"), (8, "new_unseen8")]
    }
    (OUT / "native.json").write_text(json.dumps(dict(suites=suites, rows=results)))
    print(suites)


if __name__ == "__main__":
    main()
