from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanTransformer3DModel
from huggingface_hub import snapshot_download

WORK_DIR = Path(os.getenv("APPARATUS_DATA", "work")) / "video_work" / "L018"
OUT_DIR = WORK_DIR / "out"
VID_DIR = OUT_DIR / "videos"
KF_DIR = OUT_DIR / "keyframes"

ARM_ORDER = [
    ("official_umt5", "1. Official umT5 (Raw Prompt)"),
    ("qwen4_0gen_vis", "2. Qwen4 0-Gen <vis> + 116.8M Conn (0 umT5)"),
    ("qwen4_drama_cortex", "3. Qwen4 Drama Cortex + 116.8M Conn (0 umT5)"),
    ("qwen4_rewrite_umt5", "4. Qwen4 Rewrite -> umT5 (2-Enc Ref)"),
    ("qwen4_shuffled", "5. Qwen4 Shuffled Control (0 umT5)"),
]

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


def laplacian_sharpness(rgb_tchw: torch.Tensor) -> float:
    gray = rgb_tchw.mean(dim=-1, keepdim=True).permute(0, 3, 1, 2)
    k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=gray.device).view(1, 1, 3, 3)
    return float(F.conv2d(gray, k, padding=1).var(dim=(2, 3)).mean().item() * 1000.0)


def save_keyframe_grid(scene_id: str, arm_frames: dict[str, np.ndarray], out_path: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    frame_idxs = [0, 7, 14, 20]
    tw, th = 288, 160
    left_pad, top_pad, gap = 335, 58, 6
    nrows, ncols = len(ARM_ORDER), len(frame_idxs)
    canvas = Image.new("RGB", (left_pad + ncols * tw + (ncols + 1) * gap, top_pad + nrows * th + (nrows + 1) * gap), (18, 22, 26))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
        font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    except Exception:
        font = font_sm = ImageFont.load_default()

    draw.text((12, 8), f"L018 {scene_id} | 60K Open-Vocab + <vis> Tags + 116.8M Connector -> Frozen Wan2.2-A14B", fill=(235, 245, 240), font=font)
    draw.text((12, 30), f"Frames: {frame_idxs} | Same seed as L016 & frozen Wan2.2 High+Low experts", fill=(155, 185, 180), font=font_sm)

    for r_i, (arm_key, arm_label) in enumerate(ARM_ORDER):
        y = top_pad + gap + r_i * (th + gap)
        draw.text((12, y + th // 2 - 10), arm_label, fill=(225, 235, 230), font=font_sm)
        vid = arm_frames[arm_key]
        for c_i, fi in enumerate(frame_idxs):
            x = left_pad + gap + c_i * (tw + gap)
            im = Image.fromarray(vid[min(fi, len(vid) - 1)]).resize((tw, th), Image.Resampling.BILINEAR)
            canvas.paste(im, (x, y))
    canvas.save(out_path)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    VID_DIR.mkdir(parents=True, exist_ok=True)
    KF_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    dtype = torch.bfloat16

    wan_root = Path(
        snapshot_download(
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            revision="5be7df9619b54f4e2667b2755bc6a756675b5cd7",
            local_files_only=True,
        )
    )
    test_conds = torch.load(WORK_DIR / "test_conds.pt", map_location="cpu", weights_only=True)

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

    # Real-model smoke check
    x_sm = torch.randn(1, 16, 2, 8, 8, device="cuda", dtype=dtype)
    c_sm = test_conds[0]["arms"]["qwen4_drama_cortex"].cuda().to(dtype)
    v_sm = H(hidden_states=x_sm.expand(2, -1, -1, -1, -1), timestep=torch.tensor([950, 950], device="cuda"), encoder_hidden_states=c_sm, return_dict=False)[0]
    assert v_sm.isfinite().all()
    print("[L018-S3] Real-model smoke passed.", flush=True)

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

    stats = {"config": CFG, "gpu": torch.cuda.get_device_name(), "load_s": round(load_s, 2), "scenes": [], "complete": False}

    def atomic_save():
        tmp = OUT_DIR / "stage3_stats.tmp"
        tmp.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
        tmp.replace(OUT_DIR / "stage3_stats.json")

    for s_idx, item in enumerate(test_conds):
        sid = item["id"]
        seed = CFG["base_seed"] + s_idx
        print(f"\n[L018-S3] === Rendering {sid} ({s_idx+1}/{len(test_conds)}, seed={seed}) ===", flush=True)
        z_bank, rgb_np_bank, arm_metrics = {}, {}, {}
        for arm_key, _ in ARM_ORDER:
            z, rgb, sec, peak = sample_one(item["arms"][arm_key], seed=seed)
            z_bank[arm_key] = z.cpu()
            vid_u8 = (rgb * 255.0).round().byte().cpu().numpy()
            rgb_np_bank[arm_key] = vid_u8
            mp4_rel = f"videos/{sid}__{arm_key}.mp4"
            imageio.mimwrite(OUT_DIR / mp4_rel, vid_u8, fps=CFG["fps"], quality=8)
            arm_metrics[arm_key] = {
                "file": mp4_rel,
                "seconds": round(sec, 2),
                "peak_vram_gib": round(peak, 2),
                "sharpness": round(laplacian_sharpness(rgb), 3),
                "frame_motion": round(float(rgb.diff(dim=0).abs().mean().item()), 4),
            }
            print(f"  {arm_key:<20s} | {sec:5.2f}s | sharp={arm_metrics[arm_key]['sharpness']:6.2f}", flush=True)

        z_off, z_rew = z_bank["official_umt5"], z_bank["qwen4_rewrite_umt5"]
        for arm_key, _ in ARM_ORDER:
            za = z_bank[arm_key]
            arm_metrics[arm_key]["latent_rel_vs_official"] = round(float((za - z_off).norm() / (z_off.norm() + 1e-8)), 4)
            arm_metrics[arm_key]["latent_rel_vs_rewrite_umt5"] = round(float((za - z_rew).norm() / (z_rew.norm() + 1e-8)), 4)
            arm_metrics[arm_key]["latent_cos_vs_official"] = round(float(F.cosine_similarity(za.flatten().unsqueeze(0), z_off.flatten().unsqueeze(0)).item()), 4)
            arm_metrics[arm_key]["latent_cos_vs_rewrite_umt5"] = round(float(F.cosine_similarity(za.flatten().unsqueeze(0), z_rew.flatten().unsqueeze(0)).item()), 4)

        kf_rel = f"keyframes/{sid}_grid.png"
        save_keyframe_grid(sid, rgb_np_bank, OUT_DIR / kf_rel)
        stats["scenes"].append({
            "id": sid, "axis": item["axis"], "seed": seed, "prompt": item["prompt"],
            "director_text": item["director_text"], "shuffled_from": item["shuffled_from"],
            "keyframe_grid": kf_rel, "arms": arm_metrics,
        })
        atomic_save()
        gc.collect()
        torch.cuda.empty_cache()

    stats["complete"] = True
    stats["total_s"] = round(time.time() - t0, 2)
    atomic_save()
    print(f"\n[L018-S3] All 40 videos complete in {stats['total_s']}s!", flush=True)


if __name__ == "__main__":
    main()
