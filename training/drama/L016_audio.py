"""Extract real LJ Speech recordings with the official frozen Drama 3 codec.

Use an offline source archive of fishaudio/fish-speech at FISH_REV in
data/fish, and fishaudio/drama-3 at DRAMA_REV in data/drama.
"""
import sys
from pathlib import Path

import torch

FISH_REV = "0f8a12e8a651062fdee9c33a894bdccd3a8513f1"
DRAMA_REV = "9718202c34c295af2c12a665b715f2669797a2c3"
RATE = 44100
HOP = 2048


def source_path(path="data/fish"):
    root = Path(path).resolve()
    cfg = root/"fish_speech/configs/modded_dac_vq.yaml"
    if not cfg.is_file():
        raise FileNotFoundError(cfg)
    if str(root) not in sys.path:
        sys.path.insert(0,str(root))
    return cfg


def load_codec(path="data/drama/codec.pth", source="data/fish", device="cuda"):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    model = instantiate(OmegaConf.load(source_path(source)))
    state = torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    state = state.get("state_dict",state)
    if any(k.startswith("generator.") for k in state):
        state = {k.removeprefix("generator."):v for k,v in state.items() if k.startswith("generator.")}
    result = model.load_state_dict(state,strict=False,assign=True)
    missing = set(result.missing_keys).intersection(dict(model.named_parameters()))
    if missing:
        raise ValueError(f"Missing codec parameters: {sorted(missing)[:8]}")
    print("codec weights",str(result)[:300],flush=True)
    assert model.sample_rate==RATE and int(model.frame_length)==HOP
    model.loading_report = dict(missing=result.missing_keys, unexpected=result.unexpected_keys)
    return model.eval().requires_grad_(False).float().to(device)


def validate(codes):
    assert codes.ndim==2 and codes.shape[1]==10 and codes.dtype==torch.long
    assert len(codes)>0 and codes.min()>=0 and codes[:,0].max()<4096 and codes[:,1:].max()<1024


@torch.inference_mode()
def decode(codec, codes):
    """[T,10] int64 indices to mono 44.1 kHz audio on the codec's device."""
    validate(codes)
    x = codes.T[None].to(next(codec.parameters()).device).contiguous().clone()
    y = codec.from_indices(x).float().reshape(-1)
    assert y.numel()==HOP*len(codes) and y.isfinite().all()
    return y


@torch.inference_mode()
def encode(codec, waves):
    """List of mono 44.1 kHz 1D tensors, returned in original order."""
    device = next(codec.parameters()).device
    lengths = torch.tensor([len(x) for x in waves],device=device)
    x = torch.nn.utils.rnn.pad_sequence(waves,batch_first=True).to(device)
    codes, lens = codec.encode(x[:,None],lengths)
    assert codes.size(1)==10 and torch.equal(lens,(lengths+HOP-1)//HOP)
    codes = codes.transpose(1,2).long().cpu()
    out = [row[:n].contiguous().clone() for row,n in zip(codes,lens.tolist(),strict=True)]
    for c in out:
        validate(c)
    return out
