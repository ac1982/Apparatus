"""Batch and cache Fish Drama 3's 4 shared and 9 residual codebook layers.

h[:,j] predicts q0[:,j] with the previous frame prev[:,j] as history.
Use q0=-1 on a nonaudio target and prev=-1 on a nonaudio input.
No model backbone, tokenizer or reference speaker is required.
"""
import json
from pathlib import Path

import torch
from safetensors import safe_open

from L016_audio import source_path


def load_tower(root="data/drama", source="data/fish", device="cuda", dtype=torch.bfloat16):
    source_path(source)
    from fish_speech.models.text2semantic.fish_omni.config import FishOmniConfig
    from fish_speech.models.text2semantic.fish_omni.tower import (
        FishOmniAudioDecoder, TOWER_CHECKPOINT_PREFIXES, load_audio_decoder_weights,
    )
    path = Path(root)
    cfg = FishOmniConfig.from_dict(json.loads((path/"config.json").read_text()))
    index = json.loads((path/"model.safetensors.index.json").read_text())["weight_map"]
    keys = [k for k in index if k.startswith(tuple(TOWER_CHECKPOINT_PREFIXES))]
    shards = sorted({index[k] for k in keys})
    assert shards == [f"model-{i:05d}-of-00015.safetensors" for i in (14,15)]

    def tensors():
        for shard in shards:
            with safe_open(path/shard,framework="pt") as f:
                for key in keys:
                    if index[key]==shard:
                        yield key,f.get_tensor(key)

    with torch.device("meta"):
        tower = FishOmniAudioDecoder(cfg,dtype=dtype)
    tower.to_empty(device=device)
    load_audio_decoder_weights(tower,tensors())
    assert len(tower.shared_layers)==4 and len(tower.residual_layers)==9
    assert tower.config.vq_backbone_codebooks==1
    return tower.eval().requires_grad_(False)


def attention(att, x, pos, past):
    """Use native projection, Q/K normalization, rotary convention and GQA.
    Keep the batch dimension independent, with a separate KV history per layer.
    """
    from fish_speech.models.text2semantic.fish_omni.layers import grouped_attention
    b,s,_ = x.shape
    cfg = att.config
    d = cfg.head_dim
    qw,kw = cfg.n_head*d, cfg.n_local_heads*d
    q,g,k,v = att.wqkv(x).split((qw,qw,kw,kw),-1)
    positions = pos.repeat(b)
    def rotate(y,norm):
        r = att.rotate(norm(y.reshape(b*s,-1,d)),positions)
        return r.reshape(b,s,-1,d).transpose(1,2)
    q = rotate(q,att.q_norm)
    k = rotate(k,att.k_norm)
    v = v.reshape(b,s,-1,d).transpose(1,2)
    if past is not None:
        k = torch.cat([past[0],k],2)
        v = torch.cat([past[1],v],2)
    mask = torch.arange(k.size(2),device=x.device)[None,:]<=pos[:,None]
    result = grouped_attention(q,k,v,mask).transpose(1,2).reshape(b,s,qw)
    return att.wo(result*g.sigmoid()), (k,v)


def block(layer,h,code,semantic,pos,past,extra=None):
    emb = layer.semantic_embedding if layer.shared else layer.codebook_embedding
    e = emb(code)*semantic[...,None]
    if extra is not None:
        e = e+extra
    x = layer.eh_proj(torch.cat([layer.enorm(e),layer.hnorm(h)],-1))
    core = layer.transformer_layer
    residual = x.float() if x.dtype==torch.float16 else x
    a,kv = attention(core.attention,core.attention_norm(residual).to(x.dtype),pos,past)
    z = residual+a
    z = z+core.feed_forward(core.ffn_norm(z).to(x.dtype))
    return layer.final_layernorm(z).to(x.dtype),kv


@torch.no_grad()
def step(tower,h,q0,prev,cache=None,*,temperature=0.0,top_k=30):
    """Return int64 codes [B,S,10] and a new tuple of 13 KV pairs."""
    b,s,d = h.shape
    assert d==2048 and q0.shape==(b,s) and prev.shape==(b,s,10)
    assert prev.dtype==q0.dtype==torch.long
    device = tower.device
    h = h.to(device=device,dtype=tower.codebook_embeddings.weight.dtype)
    q0,prev = q0.to(device),prev.to(device)
    past = (None,)*13 if cache is None else cache
    assert len(past)==13
    start = 0 if cache is None else past[0][0].shape[2]
    pos = torch.arange(start,start+s,device=device)
    semantic = q0>=0
    code = q0.clamp_min(0)
    history = torch.nn.functional.pad(prev.clamp_min(0),(1,0)).reshape(b*s,11)
    extra = tower.embedding_sum(history,2,10).reshape(b,s,d)
    extra = extra*(prev[:,:,:1]>=0)
    fresh = []
    for i,layer in enumerate(tower.shared_layers):
        h,kv = block(layer,h,code,semantic,pos,past[i],extra if i==0 else None)
        fresh.append(kv)
    codes = [code]
    for i,(layer,head) in enumerate(zip(tower.residual_layers,tower.codebook_heads,strict=True)):
        h,kv = block(layer,h,codes[-1],semantic,pos,past[4+i])
        fresh.append(kv)
        # The head has 4096 columns but only 1024 correspond to real residual IDs.
        logits = head(h)[...,:1024]
        if temperature>0:
            values,cols = logits.float().topk(min(1024,top_k),dim=-1)
            probs = (values/temperature).softmax(-1)
            which = torch.multinomial(probs.flatten(0,1),1).reshape(b,s,1)
            pred = cols.gather(-1,which).squeeze(-1)
        else:
            pred = logits.argmax(-1)
        codes.append(pred)
    return torch.stack(codes,-1).masked_fill(~semantic[...,None],-1),tuple(fresh)
