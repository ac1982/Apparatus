"""Generate a short audiovisual clip with Qwen4 and the V4 connector."""
from __future__ import annotations

import argparse
import gc
import os
import re
import tempfile
import time
from pathlib import Path

os.environ.setdefault("TVM_FFI_DISABLE_TORCH_C_DLPACK", "1")
import numpy as np
import torch
from PIL import Image
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file

from .h3 import (UnifiedQwen4ToH3ConnectorV4, SEG_TEXT, SEG_VIS, SEG_DLG_HDR,
                 SEG_DLG_BODY, SEG_DLG_FTR)

MAX_TEXT_TOK = 380
H3_REV = "12253298adb81e36757eabebb81d2ba1c0cc70cc"
Q4_REV = "96ea0a8503cae69ab63ba4710bce595e50d2998e"
TURBO_REV = "ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e"
TURBO = "minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors"
EXTRACT_LAYERS = (0, 20, 30, 40)
MINIMAX_H3_VIDEO_TAG = 0
MINIMAX_H3_TEXT_TAG = 1


def rms_norm_bf16(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(torch.bfloat16)


def resize_for_vl(img: Image.Image, max_edge: int = 256) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    scale = min(1.0, max_edge / max(w, h))
    nw = max(32, int(round(w * scale / 32) * 32))
    nh = max(32, int(round(h * scale / 32) * 32))
    return img.resize((nw, nh), Image.Resampling.LANCZOS) if (nw, nh) != (w, h) else img


def save_keyframe_strip(frames: list[Image.Image], out_path: Path, n_frames: int = 5) -> None:
    if not frames:
        return
    idxs = np.linspace(0, len(frames) - 1, min(n_frames, len(frames)), dtype=int)
    picks = [frames[i] for i in idxs]
    w, h = picks[0].size
    tw = 384
    th = int(round(h * (tw / w)))
    canvas = Image.new("RGB", (tw * len(picks), th))
    for i, im in enumerate(picks):
        canvas.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (i * tw, 0))
    canvas.save(out_path)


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


def precompute_qwen4_v4_embeds(jobs: list[dict], ckpt_path: Path, force: bool = False) -> None:
    """Encode all jobs via Frozen Qwen4-35B-A3B-FP8 + Connector V4 (100% ZERO Qwen3-VL!)."""
    EMBED_DIR.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if force or not (EMBED_DIR / f"{j['embed_key']}.pt").exists()]
    if not todo:
        print(f"[Q4-V4] All {len(jobs)} embeddings already cached.", flush=True)
        return

    os.environ["USE_HUB_KERNELS"] = "1"
    from transformers import AutoProcessor, Qwen4MoeForConditionalGeneration

    t0 = time.time()
    q4_snap = snapshot_download("Qwen/Qwen4-35B-A3B-FP8", revision=Q4_REV)
    print(f"[Q4-V4] Loading Qwen4-35B-A3B-FP8 + ConnectorV4 ({len(todo)} jobs)...", flush=True)
    proc = AutoProcessor.from_pretrained(str(q4_snap), local_files_only=True, trust_remote_code=True)
    tok = proc.tokenizer
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        str(q4_snap), local_files_only=True, dtype="auto", device_map="cuda"
    ).eval()
    model.config._experts_implementation = "grouped_mm"
    if hasattr(model.config, "text_config"):
        model.config.text_config._experts_implementation = "grouped_mm"
    for m in model.modules():
        if hasattr(m, "config") and hasattr(m.config, "_experts_implementation"):
            m.config._experts_implementation = "grouped_mm"

    conn = UnifiedQwen4ToH3ConnectorV4().to(dtype=torch.bfloat16)
    conn.load_state_dict(load_file(ckpt_path), strict=True)
    conn = conn.cuda().eval()
    print(f"[Q4-V4] Ready in {time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)

    lm = model.model.language_model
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

    vis_start_id = tok.convert_tokens_to_ids("<|vision_start|>")
    img_pad_id = tok.convert_tokens_to_ids("<|image_pad|>")
    vis_end_id = tok.convert_tokens_to_ids("<|vision_end|>")
    merge_sq = proc.image_processor.merge_size ** 2

    try:
        with torch.inference_mode():
            for j in todo:
                key = j["embed_key"]
                prompt = j["prompt"]
                ref_paths = j.get("vl_image_paths") or []
                if not ref_paths:
                    ids, segs, spans = segment_prompt_v4(tok, prompt, max_tok=1024)
                    in_ids = torch.tensor([ids], dtype=torch.long, device="cuda")
                    captured.clear()
                    out = lm(input_ids=in_ids, attention_mask=torch.ones_like(in_ids), use_cache=False)
                    captured[40] = out.last_hidden_state.detach()
                    raw_feats = torch.stack([rms_norm_bf16(captured[k]) for k in EXTRACT_LAYERS], dim=2)[0]
                    q_feats = pool_by_slot_spans(raw_feats, spans).unsqueeze(0)
                    h_hat, _ = conn.forward_v4_item(q_feats, None, segs, target_segs=None)
                    tags = torch.full((h_hat.shape[1],), MINIMAX_H3_TEXT_TAG, dtype=torch.long)
                else:
                    imgs = [resize_for_vl(Image.open(p)) for p in ref_paths]
                    vis = proc.image_processor(images=imgs, return_tensors="pt")
                    grid_thw = vis["image_grid_thw"]
                    pixel_values = vis["pixel_values"].to(device="cuda", dtype=model.dtype)
                    grid_thw_cuda = grid_thw.to(device="cuda")

                    token_ids, is_vis_slots, segs, slot_spans = [], [], [], []
                    for im_i in range(len(imgs)):
                        lbl = tok.encode(f"<Picture {im_i + 1}>: ", add_special_tokens=False)
                        b0 = len(token_ids)
                        token_ids.extend(lbl)
                        for k in range(len(lbl)):
                            slot_spans.append([b0 + k, b0 + k + 1])
                        is_vis_slots.extend([False] * len(lbl))
                        segs.append([SEG_TEXT, len(lbl)])

                        n_img_tok = int(grid_thw[im_i].prod().item()) // merge_sq
                        v_ids = [vis_start_id] + [img_pad_id] * n_img_tok + [vis_end_id]
                        b1 = len(token_ids)
                        token_ids.extend(v_ids)
                        for k in range(len(v_ids)):
                            slot_spans.append([b1 + k, b1 + k + 1])
                        is_vis_slots.extend([True] * len(v_ids))
                        segs.append([SEG_VIS, len(v_ids)])

                    p_ids, p_segs, p_spans = segment_prompt_v4(tok, prompt, max_tok=1024)
                    b2 = len(token_ids)
                    token_ids.extend(p_ids)
                    for s0, s1 in p_spans:
                        slot_spans.append([b2 + s0, b2 + s1])
                    is_vis_slots.extend([False] * len(p_spans))
                    segs.extend(p_segs)

                    in_ids = torch.tensor([token_ids], dtype=torch.long, device="cuda")
                    mm_tt = torch.tensor([[1 if tid == img_pad_id else 0 for tid in token_ids]], dtype=torch.long, device="cuda")
                    captured.clear()
                    out = model.model(
                        input_ids=in_ids,
                        attention_mask=torch.ones_like(in_ids),
                        mm_token_type_ids=mm_tt,
                        pixel_values=pixel_values,
                        image_grid_thw=grid_thw_cuda,
                        use_cache=False,
                    )
                    captured[40] = out.last_hidden_state.detach()
                    raw_feats = torch.stack([rms_norm_bf16(captured[k]) for k in EXTRACT_LAYERS], dim=2)[0]
                    q_feats = pool_by_slot_spans(raw_feats, slot_spans).unsqueeze(0)
                    q_is_vis = torch.tensor([is_vis_slots], dtype=torch.bool, device="cuda")
                    h_hat, raw_tags = conn.forward_v4_item(q_feats, q_is_vis, segs, target_segs=None)
                    tags = torch.tensor(
                        [MINIMAX_H3_VIDEO_TAG if t == 1 else MINIMAX_H3_TEXT_TAG for t in raw_tags],
                        dtype=torch.long,
                    )

                torch.save(
                    {"prompt_embeds": h_hat.cpu().to(torch.bfloat16), "text_token_tags": tags.cpu()},
                    EMBED_DIR / f"{key}.pt",
                )
                print(f"  [Q4-V4] {key}: embeds={tuple(h_hat.shape)} tags={tuple(tags.shape)}", flush=True)
    finally:
        for h in hooks:
            h.remove()
        del model, conn, proc
        gc.collect()
        torch.cuda.empty_cache()


def load_and_fuse_turbo_lora(transformer: torch.nn.Module, lora_path: Path, lora_alpha: int | None = None) -> None:
    from safetensors import safe_open

    t0 = time.time()
    with safe_open(str(lora_path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        meta_alpha = float(lora_alpha) if lora_alpha is not None else float(meta.get("alpha", 128))
        keys = list(f.keys())
        lora_a = {k[: -len(".lora_A.default.weight")]: f.get_tensor(k) for k in keys if k.endswith(".lora_A.default.weight")}
        lora_b = {k[: -len(".lora_B.default.weight")]: f.get_tensor(k) for k in keys if k.endswith(".lora_B.default.weight")}

    mod_map = dict(transformer.named_modules())
    fused = 0
    ranks_seen = {}
    with torch.no_grad():
        for mod_name, a in lora_a.items():
            b = lora_b[mod_name]
            r = int(a.shape[0])
            scale = min(meta_alpha, float(r)) / float(r)
            ranks_seen[r] = ranks_seen.get(r, 0) + 1
            mod = mod_map[mod_name]
            delta = (b.to("cuda", dtype=torch.float32) @ a.to("cuda", dtype=torch.float32)) * scale
            mod.weight.data.add_(delta.to(device=mod.weight.device, dtype=mod.weight.dtype))
            fused += 1
    print(f"[H3-LoRA] Fused {fused} layers ({lora_path.name}, alpha={meta_alpha}, ranks={ranks_seen}) in {time.time()-t0:.1f}s", flush=True)


def build_h3_pipeline_no_text_encoder(
    workflow: str,
    lora_path: Path | None,
    video_shift: float,
    audio_shift: float,
    ref_short_edge: int = 704,
):
    os.environ["USE_HUB_KERNELS"] = "0"
    from diffusers import (
        AutoencoderKLMiniMaxH3,
        AutoencoderKLMiniMaxH3Audio,
        MiniMaxH3Scheduler,
        MiniMaxH3Transformer3DModel,
        ModularPipeline,
    )
    from diffusers.modular_pipelines.modular_pipeline import ModularPipelineBlocks, PipelineState
    from diffusers.modular_pipelines.modular_pipeline_utils import InputParam, OutputParam

    class PrecomputedPromptEmbedsStep(ModularPipelineBlocks):
        model_name = "minimax-h3"

        @property
        def description(self) -> str:
            return "Injects precomputed Qwen4-FP8 + Connector V4 prompt_embeds (zero Qwen3-VL!)."

        @property
        def inputs(self):
            return [
                InputParam(name="precomputed_prompt_embeds", type_hint=torch.Tensor, required=True),
                InputParam(name="precomputed_text_token_tags", type_hint=torch.Tensor, required=True),
            ]

        @property
        def intermediate_outputs(self):
            return [
                OutputParam("prompt_embeds", type_hint=torch.Tensor),
                OutputParam("text_token_tags", type_hint=torch.Tensor),
            ]

        @torch.no_grad()
        def __call__(self, components, state: PipelineState):
            bs = self.get_block_state(state)
            bs.prompt_embeds = bs.precomputed_prompt_embeds.to(device="cuda", dtype=torch.bfloat16)
            bs.text_token_tags = bs.precomputed_text_token_tags.to(dtype=torch.long)
            self.set_block_state(state, bs)
            return components, state

    t0 = time.time()
    pipe = ModularPipeline.from_pretrained(str(H3_MODEL_DIR), workflow=workflow, local_files_only=True)
    blocks = pipe.blocks
    blocks.sub_blocks["text_encoder"] = PrecomputedPromptEmbedsStep()
    pipe = blocks.init_pipeline(str(H3_MODEL_DIR))

    tr_sub = "transformer_ref" if workflow == "ref2va" else "transformer"
    tr_name = "transformer_ref" if workflow == "ref2va" else "transformer"
    print(f"[H3-Render] Loading {tr_sub} + VideoVAE + AudioVAE onto CUDA (NO Qwen3-VL!)...", flush=True)
    tr = MiniMaxH3Transformer3DModel.from_pretrained(
        str(H3_MODEL_DIR), subfolder=tr_sub, torch_dtype=torch.bfloat16, local_files_only=True
    ).to("cuda").eval()
    if lora_path is not None:
        load_and_fuse_turbo_lora(tr, lora_path)

    vae = AutoencoderKLMiniMaxH3.from_pretrained(
        str(H3_MODEL_DIR), subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True
    ).to("cuda").eval()
    audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(
        str(H3_MODEL_DIR), subfolder="audio_vae", torch_dtype=torch.bfloat16, local_files_only=True
    ).to("cuda").eval()

    sched = MiniMaxH3Scheduler.from_pretrained(str(H3_MODEL_DIR), subfolder="scheduler", local_files_only=True)
    audio_sched = MiniMaxH3Scheduler.from_pretrained(str(H3_MODEL_DIR), subfolder="audio_scheduler", local_files_only=True)
    sched = MiniMaxH3Scheduler.from_config(sched.config, shift=float(video_shift))
    audio_sched = MiniMaxH3Scheduler.from_config(audio_sched.config, shift=float(audio_shift))

    pipe.update_components(**{tr_name: tr, "vae": vae, "audio_vae": audio_vae, "scheduler": sched, "audio_scheduler": audio_sched})
    for comp_spec in pipe.blocks.expected_components:
        if getattr(pipe, comp_spec.name, None) is None and comp_spec.name not in ("text_encoder", "tokenizer", "processor"):
            pipe.load_components(names=[comp_spec.name], dtype=torch.bfloat16)
    if workflow == "ref2va" and hasattr(pipe, "config"):
        try:
            pipe.register_to_config(reference_image_short_edge=ref_short_edge)
        except Exception:
            pass
    print(f"[H3-Render] Pipeline({workflow}) ready in {time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)
    return pipe


def render_batch(
    workflow: str,
    jobs: list[dict],
    out_dir: Path,
    steps: int = 8,
    width: int = 1280,
    height: int = 704,
    use_turbo: bool = True,
    video_shift: float = 6.0,
    audio_shift: float = 3.0,
    force: bool = False,
) -> list[dict]:
    from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference
    from diffusers.utils.export_utils import encode_video

    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if force or not (out_dir / f"{j['out_name']}.mp4").exists()]
    if not todo:
        print(f"[H3-Render] All {len(jobs)} videos already rendered in {out_dir}.", flush=True)
        return []

    lora_path = None
    if use_turbo:
        lora_path = H3_LORA_DIR / (
            "minimax_h3_ref2v_turbo_8step_v1.1_768p_bf16.safetensors"
            if workflow == "ref2va"
            else "minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors"
        )

    pipe = build_h3_pipeline_no_text_encoder(
        workflow=workflow, lora_path=lora_path, video_shift=video_shift, audio_shift=audio_shift, ref_short_edge=height
    )

    stats = []
    try:
        for idx, j in enumerate(todo, 1):
            t0 = time.time()
            emb_data = torch.load(EMBED_DIR / f"{j['embed_key']}.pt", map_location="cpu", weights_only=True)
            gen = torch.Generator(device="cuda").manual_seed(int(j.get("seed", 2000)))
            call_kwargs = dict(
                precomputed_prompt_embeds=emb_data["prompt_embeds"],
                precomputed_text_token_tags=emb_data["text_token_tags"],
                num_frames=int(j["num_frames"]),
                height=height,
                width=width,
                num_inference_steps=steps + 1,
                generator=gen,
                output=["videos", "audio", "sampling_rate"],
            )
            if workflow == "ref2va":
                call_kwargs["references"] = [MiniMaxH3ImageReference.from_file(p) for p in j["ref_image_paths"]]
            elif workflow == "fl2va":
                if j.get("first_image"):
                    call_kwargs["image"] = Image.open(j["first_image"]).convert("RGB")
                if j.get("last_image"):
                    call_kwargs["last_image"] = Image.open(j["last_image"]).convert("RGB")

            res = pipe(**call_kwargs)
            frames = res["videos"][0]
            audio = res["audio"][0]
            sr = int(res["sampling_rate"])

            mp4_path = out_dir / f"{j['out_name']}.mp4"
            encode_video(frames, fps=24, output_path=str(mp4_path), audio=audio, audio_sample_rate=sr)
            import imageio_ffmpeg
            import subprocess
            marked = out_dir / f"{j['out_name']}.marked.mp4"
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-i", str(mp4_path),
                            "-c", "copy", "-metadata", "comment=AI-generated with Litho Apparatus. Powered by MiniMax H3",
                            str(marked)], check=True)
            marked.replace(mp4_path)
            save_keyframe_strip(frames, out_dir / f"{j['out_name']}_strip.jpg", n_frames=5)
            # Always save crisp final frame PNG for potential FL2VA chaining!
            frames[-1].save(out_dir / f"{j['out_name']}_last.png")
            if j.get("save_anchor_candidates"):
                for tag_name, fi in [("f0", min(6, len(frames) - 1)), ("f1", len(frames) // 4), ("f2", len(frames) // 2), ("f3", (3 * len(frames)) // 4)]:
                    frames[fi].save(out_dir / f"{j['out_name']}_{tag_name}.png")

            aud_np = audio.float().cpu().numpy() if isinstance(audio, torch.Tensor) else np.asarray(audio, dtype=np.float32)
            aud_rms = float(np.sqrt(np.mean(aud_np ** 2)))
            dt = time.time() - t0
            rec = {
                "out_name": j["out_name"],
                "workflow": workflow,
                "resolution": f"{width}x{height}",
                "num_frames": len(frames),
                "duration_s": round(len(frames) / 24.0, 2),
                "audio_sr": sr,
                "audio_rms": round(aud_rms, 5),
                "render_s": round(dt, 1),
            }
            stats.append(rec)
            print(f"  [{idx}/{len(todo)}] {j['out_name']}.mp4 ({width}x{height}, {rec['duration_s']}s, rms={aud_rms:.4f}) in {dt:.1f}s", flush=True)
    finally:
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
    return stats



def main():
    global H3_MODEL_DIR, H3_LORA_DIR, EMBED_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--output", type=Path, default=Path("clip.mp4"))
    parser.add_argument("--seed", type=int, default=4200)
    parser.add_argument("--frames", type=int, default=141)
    parser.add_argument("--connector", type=Path)
    parser.add_argument("--h3-dir", type=Path)
    parser.add_argument("--lora-dir", type=Path)
    parser.add_argument("--first-image", type=Path)
    parser.add_argument("--last-image", type=Path)
    args = parser.parse_args()
    if not args.prompt.strip():
        parser.error("Provide a nonempty prompt")
    aligned_frames = ((args.frames - 5 + 16) // 17) * 17 + 5
    if not 120 <= aligned_frames <= 360:
        parser.error("H3 requires 5–15 seconds at 24 fps after alignment. Use 124 or 141 frames.")
    if args.last_image and not args.first_image:
        parser.error("--last-image requires --first-image")
    if args.output.suffix.lower() != ".mp4" or args.output.exists():
        parser.error("Choose a new .mp4 output filename")
    connector = args.connector or Path(hf_hub_download("alexever/Litho-Qwen4-H3", "connector.safetensors"))
    H3_MODEL_DIR = args.h3_dir or Path(snapshot_download("MiniMaxAI/MiniMax-H3", revision=H3_REV,
        allow_patterns=["*.json", "transformer/*", "vae/*", "audio_vae/*", "scheduler/*", "audio_scheduler/*",
                        "tokenizer/*", "processor/*"],ignore_patterns=["FL2VA/*","Ref2VA/*","transformer_ref/*","text_encoder/*"]))
    H3_LORA_DIR = args.lora_dir or Path(hf_hub_download("lightx2v/Minimax-h3-Turbo",TURBO,revision=TURBO_REV)).parent
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        EMBED_DIR = Path(tmp)
        job = dict(embed_key="clip", out_name="clip", prompt=args.prompt, num_frames=args.frames,
                   seed=args.seed, first_image=args.first_image, last_image=args.last_image)
        precompute_qwen4_v4_embeds([job], connector)
        gc.collect()
        torch.cuda.empty_cache()
        workflow = "fl2va" if args.first_image else "t2va"
        render_batch(workflow, [job], EMBED_DIR)
        (EMBED_DIR / "clip.mp4").replace(args.output)
    print(args.output)

if __name__ == "__main__":
    main()
