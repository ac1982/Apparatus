"""Generate a Wan clip from a prompt using the released visual connector."""
from __future__ import annotations
import argparse
import gc
import time
from pathlib import Path

import imageio.v2 as imageio
import torch
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanTransformer3DModel
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from .wan import LengthAdaptiveQwen4ConnectorV2, to_wan512

EXTRACT_LAYERS = (20, 30, 40)
CFG = {
    "steps": 20,
    "frames": 21,
    "height": 320,
    "width": 576,
    "shift": 12.0,
    "boundary": 875,
    "cfg_high": 4.0,
    "cfg_low": 3.0,
    "fps": 16,
    "base_seed": 16000,
}


def rms_norm_bf16(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(torch.bfloat16)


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



@torch.no_grad()
def extract(prompt):
    qwen_dir = Path(snapshot_download("Qwen/Qwen4-35B-A3B-FP8", revision="96ea0a8503cae69ab63ba4710bce595e50d2998e"))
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

    return extract_csr_multilayer_with_vis_tags(lm, tok, [("", 0), (prompt, 1)])

@torch.no_grad()
def condition(prompt):
    features, offsets = extract(prompt)
    gc.collect()
    torch.cuda.empty_cache()
    path = hf_hub_download("alexever/Litho-Qwen4-Wan", "connector.safetensors")
    model = LengthAdaptiveQwen4ConnectorV2()
    model.load_state_dict(load_file(path), strict=True)
    model.eval().cuda()
    rows = []
    for i in range(2):
        x = features[int(offsets[i]):int(offsets[i+1])].unsqueeze(0).cuda()
        mask = torch.ones(x.shape[:2], device="cuda", dtype=torch.bool)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out, _, lengths = model(x, mask)
        rows.append(to_wan512(out[0,:int(lengths[0])].bfloat16()))
    return torch.stack(rows)

@torch.no_grad()
def generate(prompt: str, output: str = "clip.mp4", seed: int = 16000):
    if not prompt.strip():
        raise ValueError("A text prompt is required")
    cond = condition(prompt)
    gc.collect()
    torch.cuda.empty_cache()
    dtype = torch.bfloat16
    wan_root = Path(
        snapshot_download(
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            revision="5be7df9619b54f4e2667b2755bc6a756675b5cd7",
            allow_patterns=["scheduler/*","vae/*","transformer/*","transformer_2/*"],
        )
    )
    t0 = time.time()
    print(f"[L018-S3] Loading frozen Wan2.2 High+Low+VAE from {wan_root}...", flush=True)
    scheduler = UniPCMultistepScheduler.from_pretrained(str(wan_root), subfolder="scheduler")
    scheduler = UniPCMultistepScheduler.from_config(scheduler.config, flow_shift=CFG["shift"])
    vae = AutoencoderKLWan.from_pretrained(str(wan_root), subfolder="vae", torch_dtype=torch.float32).cuda().eval()
    H = WanTransformer3DModel.from_pretrained(str(wan_root), subfolder="transformer", torch_dtype=dtype).cuda().eval()
    L = WanTransformer3DModel.from_pretrained(str(wan_root), subfolder="transformer_2", torch_dtype=dtype).cuda().eval()
    load_s = time.time() - t0
    print(f"[L018-S3] Loaded Wan2.2 in {load_s:.1f}s | VRAM={torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)

    lat_t, lat_h, lat_w = (CFG["frames"] - 1) // 4 + 1, CFG["height"] // 8, CFG["width"] // 8
    mu = torch.tensor(vae.config.latents_mean, device="cuda", dtype=torch.float32).view(1, -1, 1, 1, 1)
    sd = torch.tensor(vae.config.latents_std, device="cuda", dtype=torch.float32).view(1, -1, 1, 1, 1)

    def sample_one(cond_2x512x4096: torch.Tensor, seed: int):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        ts = time.time()
        scheduler.set_timesteps(CFG["steps"], device="cuda")
        gen = torch.Generator(device="cuda").manual_seed(seed)
        z = torch.randn(1, 16, lat_t, lat_h, lat_w, generator=gen, device="cuda", dtype=torch.float32)
        cond = cond_2x512x4096.to(device="cuda", dtype=dtype)
        for t in scheduler.timesteps:
            expert = H if t.item() >= CFG["boundary"] else L
            v = expert(hidden_states=z.expand(2, -1, -1, -1, -1).to(dtype), timestep=t.expand(2), encoder_hidden_states=cond, return_dict=False)[0].float()
            vn, vp = v.chunk(2)
            scale = CFG["cfg_high"] if t.item() >= CFG["boundary"] else CFG["cfg_low"]
            z = scheduler.step(vn + scale * (vp - vn), t, z, return_dict=False)[0]
        assert z.isfinite().all()
        frames = vae.decode(z * sd + mu, return_dict=False)[0][0].permute(1, 2, 3, 0)
        assert frames.isfinite().all()
        rgb = (frames * 0.5 + 0.5).clamp(0.0, 1.0)
        torch.cuda.synchronize()
        return z.detach(), rgb.detach(), time.time() - ts, torch.cuda.max_memory_allocated() / 2**30


    _, rgb, elapsed, peak = sample_one(cond, seed)
    imageio.mimwrite(output, (rgb * 255).round().byte().cpu().numpy(), fps=CFG["fps"], quality=8)
    print(f"{output} · sampling {elapsed:.2f}s · peak {peak:.2f} GiB")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt")
    parser.add_argument("--output", default="clip.mp4")
    parser.add_argument("--seed", type=int, default=16000)
    generate(**vars(parser.parse_args()))
