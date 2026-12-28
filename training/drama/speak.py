"""Built with Fish Audio. Run a short English utterance with no speaker reference."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import time
import subprocess

os.environ.setdefault("TVM_FFI_DISABLE_TORCH_C_DLPACK", "1")
import torch
import imageio_ffmpeg
from safetensors import safe_open
from safetensors.torch import load_file
from L016_audio import load_codec, decode, RATE
from L016_tower import load_tower
from L021_model import Qwen4ToDramaAR
from L021_stage3_eval import synthesize_one


def rms_norm_bf16(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(torch.bfloat16)


def extract_qwen4_features(sentences: list[str]) -> list[torch.Tensor]:
    os.environ["USE_HUB_KERNELS"] = "1"
    from transformers import AutoProcessor, Qwen4MoeForConditionalGeneration

    q4_snap = Path("data/qwen4")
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

    tok_ids = [tok.encode(s, add_special_tokens=False) for s in sentences]
    max_l = max(len(x) for x in tok_ids)
    inp = torch.full((len(sentences), max_l), tok.pad_token_id, dtype=torch.long, device="cuda")
    mask = torch.zeros((len(sentences), max_l), dtype=torch.long, device="cuda")
    for i, x in enumerate(tok_ids):
        inp[i, : len(x)] = torch.tensor(x, dtype=torch.long, device="cuda")
        mask[i, : len(x)] = 1

    with torch.inference_mode():
        out = lm(input_ids=inp, attention_mask=mask, use_cache=False)
        captured[40] = out.last_hidden_state.detach()
        stacked = torch.stack([rms_norm_bf16(captured[k]) for k in (0, 20, 30, 40)], dim=2).cpu()

    for hk in hooks:
        hk.remove()
    feats = [stacked[i, : len(tok_ids[i])].clone() for i in range(len(sentences))]
    print(f"[Audiobook] Qwen4-FP8 extracted {len(sentences)} sentences in {time.time()-t0:.1f}s", flush=True)
    captured.clear()
    del model, lm
    gc.collect()
    torch.cuda.empty_cache()
    return feats



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--weights", type=Path, default=Path("weights/drama"))
    parser.add_argument("--output", type=Path, default=Path("speech.mp3"))
    parser.add_argument("--seed", type=int, default=7000)
    args = parser.parse_args()
    if not args.text.strip() or len(args.text.split()) > 24:
        parser.error("Use 1–24 English words per call")
    if args.output.suffix.lower() != ".mp3" or args.output.exists():
        parser.error("Choose a new MP3 output filename")
    text_feature = extract_qwen4_features([args.text])[0]
    gc.collect()
    torch.cuda.empty_cache()
    model = Qwen4ToDramaAR()
    model.load_state_dict(load_file(args.weights / "connector.safetensors"), strict=True)
    model.cuda().eval()
    tower = load_tower()
    tower.load_state_dict(load_file(args.weights / "tower.safetensors"), strict=True)
    root = Path("data/drama")
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(root / index["lm_head.weight"], framework="pt") as f:
        weight = f.get_slice("lm_head.weight")
        head = torch.cat([weight[248099:252195], weight[248046:248047]]).float().cuda()
    codec = load_codec()
    codes, ended, elapsed = synthesize_one(model, head, tower, text_feature, temperature=0.35,
                                            top_p=0.85, rep_penalty=1.15, seed=args.seed)
    if not ended or not len(codes):
        raise RuntimeError("Generation failed to finish. Try a shorter sentence.")
    audio = decode(codec, codes).cpu().numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-n", "-f", "f32le",
                    "-ar", str(RATE), "-ac", "1", "-i", "pipe:0", "-b:a", "192k",
                    "-metadata", "comment=AI-generated speech. Built with Fish Audio",
                    str(args.output)], input=audio.tobytes(), check=True)
    print(f"{args.output} · {len(audio)/RATE:.2f} seconds · code generation {elapsed:.2f}s")


if __name__ == "__main__":
    main()
