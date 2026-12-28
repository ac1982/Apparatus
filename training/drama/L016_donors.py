"""Frozen Qwen3.5 Base and Drama 3 language backbones on one GPU, one at a time.

The shared architecture uses transformers 5.27.1 Qwen3_5MoeTextModel. Fish
prompt, codebook mixing, FP8 block and zero-centered norm conventions checked
against fishaudio/fish-speech revision 0f8a12e8a651062fdee9c33a894bdccd3a8513f1.
Uses grouped BF16 MoE GEMMs after FP32 dequantization. This does not reproduce
the optional Fish FP8 inference kernel or assume bit-identical reductions.
"""
import gc
import json
import math
import os
import re
import sys
import time
from functools import lru_cache
from pathlib import Path

for env, value in {
    "USE_HUB_KERNELS": "0", "HF_HUB_DISABLE_XET": "1",
    "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
}.items():
    os.environ.setdefault(env, value)

import torch
import torch.nn.functional as F
from safetensors import safe_open

START = 248099
END = 252194  # inclusive
EOS = 248046
N_CODES = 4096
PREFIX = "model.language_model."
ROOT = Path(os.getenv("L016_DATA", "data"))


@lru_cache(maxsize=1)
def _tokenizer():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(ROOT / "drama/tokenizer.json"))
    for literal, idx in [("<|semantic:0|>", START), ("<|semantic:4095|>", END),
                         ("<|im_end|>", EOS)]:
        assert tok.token_to_id(literal) == idx
    return tok


def prompt(text):
    """No-reference TTS. Segment boundaries are part of the official template."""
    if not text.strip() or any(t in text for t in (
        "<|im_start|>", "<|im_end|>", "<|voice|>", "<|text|>",
        "<|interleave|>", "<|semantic:",
    )):
        raise ValueError("Invalid Drama input text")
    speaker = re.compile(r"<\|speaker:(?:[0-9]|1[0-5])\|>")
    if any(not speaker.match(text, m.start()) for m in re.finditer(r"<\|speaker", text)):
        raise ValueError("Invalid Drama speaker")
    if not speaker.match(text.lstrip()):
        text = "<|speaker:0|> " + text
    parts = ["<|im_start|>system\n", "convert the provided text to speech",
             "<|im_end|>\n", "<|im_start|>user\n", text,
             "<|im_end|>\n", "<|im_start|>assistant\n<|voice|>"]
    tok = _tokenizer()
    tokens = [i for s in parts for i in tok.encode(s).ids]
    assert len(tokens) <= 8192 and tokens[-1] == tok.token_to_id("<|voice|>")
    return tokens


class _Reader:
    def __init__(self, path):
        self.path = path
        self.index = json.loads((path/"model.safetensors.index.json").read_text())["weight_map"]
        self.handles = {}
        self.seen = set()

    def get(self, key):
        shard = self.path / self.index[key]
        if shard not in self.handles:
            self.handles[shard] = safe_open(str(shard), framework="pt", device="cpu")
        self.seen.add(key)
        return self.handles[shard].get_tensor(key)

    def unpack(self, stem, name):
        keys = [f"{stem}.{e}.{name}_proj.weight" for e in range(256)]
        raw = [self.get(k) for k in keys]
        assert raw[0].dtype == torch.float8_e4m3fn
        packed = torch.stack([x.view(torch.uint8) for x in raw]).cuda().view(raw[0].dtype)
        scales = torch.stack([self.get(k+"_scale_inv") for k in keys]).cuda().float()
        n, m, d = scales.shape
        assert packed.shape == (n, m*128, d*128)
        blocks = packed.float().view(n,m,128,d,128)
        return blocks.mul_(scales[:,:,None,:,None]).view_as(packed).bfloat16()

    def weight(self, name, drama):
        key = PREFIX + name
        if drama and ".experts." in key:
            stem, proj = key.rsplit(".", 1)
            if proj == "down_proj":
                return self.unpack(stem, "down")
            assert proj == "gate_up_proj"
            return torch.cat([self.unpack(stem, "gate"), self.unpack(stem, "up")], 1)
        return self.get(key).cuda(non_blocking=True)


def _config(base, drama):
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    cfg = json.loads((base/"config.json").read_text())["text_config"]
    if drama:
        f = json.loads((ROOT/"drama/config.json").read_text())
        c = f["text_config"]
        keys = ["hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                "head_dim", "num_experts", "num_experts_per_tok", "moe_intermediate_size",
                "shared_expert_intermediate_size", "layer_types", "hidden_act", "attention_bias",
                "linear_key_head_dim", "linear_value_head_dim", "linear_num_key_heads",
                "linear_num_value_heads", "linear_conv_kernel_dim", "rms_norm_eps", "attn_output_gate"]
        for k in keys:
            assert cfg[k] == c[k], (k,cfg[k],c[k])
        assert c["layernorm_zero_centered_gamma"] and not c["rotary_interleaved"]
        assert c["shared_expert_gate"] and c["use_qk_norm"]
        for k in ("rope_theta", "partial_rotary_factor", "rope_type"):
            assert cfg["rope_parameters"][k] == c["rope_parameters"][k]
        for k in ("vocab_size","bos_token_id","eos_token_id","pad_token_id"):
            cfg[k] = c[k]
        assert f["semantic_start_token_id"] == START and f["semantic_end_token_id"] == END
        assert f["eos_token_id"] == EOS
        assert f["audio_decoder_config"]["vq_backbone_codebooks"] == 1
        assert f["quantization_config"]["weight_block_size"] == [128,128]
    config = Qwen3_5MoeTextConfig.from_dict(cfg)
    config._attn_implementation = "sdpa"
    config._experts_implementation = "grouped_mm"
    config.use_cache = False
    return config


def _float_output(module, inputs, output):
    # Fish computes DeltaNet beta = sigmoid(in_proj_b(x).float()).
    return output.float()


class Donor:
    prompt = staticmethod(prompt)

    @torch.no_grad()
    def __init__(self, name):
        from accelerate import init_empty_weights
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTextModel
        if name not in ("base","drama"):
            raise ValueError(name)
        start = time.monotonic()
        torch.set_num_threads(8)
        self.name = name
        drama = name == "drama"
        config = _config(ROOT/"base", drama)
        with init_empty_weights(include_buffers=False):
            model = Qwen3_5MoeTextModel(config)
        reader = _Reader(ROOT/name)
        state = {}
        for k,t in model.state_dict().items():
            w = reader.weight(k,drama)
            assert w.shape == t.shape, (k,w.shape,t.shape)
            state[k] = w
        extra = {k for k in reader.index if k.startswith(PREFIX)} - reader.seen
        assert not extra, sorted(extra)[:10]
        model.load_state_dict(state,strict=True,assign=True)
        for k,b in list(model.named_buffers()):
            if not b.is_cuda:
                owner,leaf = k.rsplit(".",1)
                setattr(model.get_submodule(owner),leaf,b.cuda())
        assert model.rotary_emb.inv_freq.dtype == torch.float32
        assert len(model.layers)==40 and all(p.is_cuda for p in model.parameters())
        self.model = model.requires_grad_(False).eval()
        self.lm_head = self.code1 = None
        if drama:
            self.lm_head = reader.get("lm_head.weight").cuda()
            self.code1 = reader.get("audio_decoder.codebook_embeddings.weight")[4096:8192].cuda()
            assert self.code1.shape == (N_CODES,2048)
            assert self.lm_head.shape == (config.vocab_size,2048)
            for layer in model.layers:
                if hasattr(layer,"linear_attn"):
                    layer.linear_attn.in_proj_b.register_forward_hook(_float_output)
        torch.cuda.synchronize()
        self.stats = dict(name=name,load_s=time.monotonic()-start,
                          tensors=len(reader.seen),gpu_GiB=torch.cuda.memory_allocated()/2**30)
        print("donor loaded",self.stats,flush=True)

    @torch.no_grad()
    def embed(self, ids):
        return self.model.embed_tokens(ids.to(device="cuda",dtype=torch.long))

    @torch.no_grad()
    def audio_embed(self, codes):
        if self.name != "drama" or codes.shape[-1] not in (2,10) or codes.dtype.is_floating_point:
            raise ValueError("Drama needs integer [...,2] or [...,10] audio codes")
        pair = codes[...,:2].to(device="cuda",dtype=torch.long)
        if pair.numel() and ((pair < 0) | (pair >= N_CODES)).any():
            raise ValueError("Audio codes outside Drama's embedding table")
        return (self.embed(START + pair[...,0]) + F.embedding(pair[...,1], self.code1))/math.sqrt(2)

    @torch.no_grad()
    def semantic_logits(self, h):
        return F.linear(h.bfloat16(),self.lm_head[START:END+1])

    @torch.no_grad()
    def forward(self, x, capture=None):
        """Call capture(layer_number, states) for each layer 0..39. Never retain the full trace."""
        assert x.is_cuda and x.dtype == torch.bfloat16 and x.ndim==3 and x.size(-1)==2048
        b,t,_ = x.shape
        hooks = []
        current = {}

        def store(key):
            def record(module,args,out):
                current[key] = out[0] if isinstance(out,tuple) else out
            return record

        def route(module,args,out):
            logits, weights, expert = out
            current["router"] = logits.reshape(b,t,-1)
            current["topk"] = expert.reshape(b,t,-1)
            current["weights"] = weights.reshape(b,t,-1)

        def finish(i):
            def emit(module,args,out):
                nonlocal current
                current["mlp_out"] = out[0] if isinstance(out,tuple) else out
                capture(i,current)
                current = {}
            return emit

        try:
            if capture is not None:
                for i,layer in enumerate(self.model.layers):
                    attn = layer.linear_attn if hasattr(layer,"linear_attn") else layer.self_attn
                    hooks += [
                        layer.input_layernorm.register_forward_hook(store("attn_in")),
                        attn.register_forward_hook(store("attn_out")),
                        layer.post_attention_layernorm.register_forward_hook(store("mlp_in")),
                        layer.mlp.gate.register_forward_hook(route),
                        layer.mlp.register_forward_hook(finish(i)),
                    ]
            return self.model(inputs_embeds=x,use_cache=False).last_hidden_state
        finally:
            for hook in hooks:
                hook.remove()

    @torch.no_grad()
    def native_check(self, text, tokens, codes, x, hidden):
        """Run the official Fish BF16 implementation once using shared, read-only tensors."""
        fish = str((ROOT/"fish").resolve())
        sys.path.insert(0,fish)
        try:
            from fish_speech.models.text2semantic.fish_omni.config import FishOmniConfig
            from fish_speech.models.text2semantic.fish_omni.generate import build_drama3_prompt
            from fish_speech.models.text2semantic.fish_omni.backbone import FishOmniBackbone
            from fish_speech.models.text2semantic.fish_omni.tower import FishOmniAudioDecoder
        finally:
            sys.path.remove(fish)
        cfg = FishOmniConfig.from_dict(json.loads((ROOT/"drama/config.json").read_text()))
        official = build_drama3_prompt(text,_tokenizer(),cfg)
        assert official[:,0].tolist() == tokens, "Official prompt mismatch"
        tower = FishOmniAudioDecoder(cfg,device="meta",dtype=torch.bfloat16)
        table = _Reader(ROOT/"drama").get("audio_decoder.codebook_embeddings.weight").cuda()
        tower.codebook_embeddings.weight = torch.nn.Parameter(table,requires_grad=False)
        frames = torch.cat([codes[:,:,:1]+START,codes],dim=-1)[0]
        genuine = tower.embed_backbone(frames,self.embed(frames[:,0]))
        assert torch.equal(genuine,x[0,len(tokens):]), "Official audio embedding mismatch"
        native = FishOmniBackbone(cfg.text,fp8_experts=False,device="meta",dtype=torch.bfloat16)
        params = {"lm_head.weight":self.lm_head}
        for k,v in self.model.state_dict().items():
            key = k.replace("experts.gate_up_proj","experts.w13_weight")
            key = key.replace("experts.down_proj","experts.w2_weight")
            params["model."+key] = v
        native.load_state_dict(params,strict=True,assign=True)
        native.requires_grad_(False).eval()
        target = native(inputs_embeds=x)
        assert target.isfinite().all()
        cos = F.cosine_similarity(target.float(),hidden.float(),dim=-1)
        at = len(tokens)-1
        logit_cos = F.cosine_similarity(self.semantic_logits(hidden[:,at:]).float(),
                                        self.semantic_logits(target[:,at:]).float(),dim=-1)
        return dict(prompt_equal=True,audio_equal=True,mean_hidden_cos=cos.mean().item(),
                    min_hidden_cos=cos.min().item(),mean_semantic_logits_cos=logit_cos.mean().item())

    @torch.no_grad()
    def smoke(self):
        tokens = prompt("The morning sun is bright.") if self.name=="drama" else [200,201,202,203]
        ids = torch.tensor([tokens],device="cuda")
        x = self.embed(ids)
        if self.name=="drama":
            codes = torch.arange(30,device="cuda").view(1,3,10)
            x = torch.cat([x,self.audio_embed(codes)],dim=1)
        trace = []
        def check(i,s):
            assert s["router"].shape==(*x.shape[:2],256)
            assert s["topk"].shape==(*x.shape[:2],8)
            assert all(s[k].shape == x.shape for k in ("attn_in","attn_out","mlp_in","mlp_out"))
            trace.append(i)
        h = self.forward(x,check)
        assert trace==list(range(40)) and h.isfinite().all()
        h2 = self.forward(x)
        assert torch.equal(h,h2), "recording hooks changed the final hidden state"
        report = dict(self.stats,trace_bit_equal=True,layers=len(trace),norm=h.float().norm().item())
        if self.name=="drama":
            logits = self.semantic_logits(h[:,len(tokens)-1])
            assert logits.shape==(1,N_CODES) and logits.isfinite().all()
            report["prompt_length"] = len(tokens)
            report["first_code_argmax"] = logits.argmax().item()
            if (ROOT/"fish").is_dir() and os.getenv("L016_NATIVE_CHECK","1")=="1":
                try:
                    with torch.random.fork_rng(devices=[0]):
                        report["native"] = self.native_check(
                            "The morning sun is bright.", tokens,codes,x,h
                        )
                except Exception as exc:
                    report["native_error"] = f"{type(exc).__name__}: {exc}"[:400]
        print("donor smoke",report,flush=True)
        return report

    def close(self):
        self.model = self.lm_head = self.code1 = None
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    for name in ("base","drama"):
        donor = Donor(name)
        donor.smoke()
        donor.close()
