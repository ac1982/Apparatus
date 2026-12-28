"""Write two tensor-only weight files after training."""
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file

from L021_model import Qwen4ToDramaAR


def export(name, tensors):
    path = Path("weights/drama") / f"{name}.safetensors"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    assert all(t.isfinite().all() for t in tensors.values())
    save_file({k: t.detach().contiguous() for k, t in tensors.items()}, path)
    check = load_file(path)
    assert set(check) == set(tensors)
    assert all(torch.equal(check[k], t) for k, t in tensors.items())
    print(name, len(check), sum(t.numel() for t in check.values()))


if __name__ == "__main__":
    ckpt = torch.load("out/qwen4_drama_ar_best.pt", map_location="cpu", weights_only=True)
    with torch.device("meta"):
        model = Qwen4ToDramaAR()
    model.load_state_dict(ckpt["model"], strict=True, assign=True)
    export("connector", ckpt["model"])
    export("tower", torch.load("out/drama_tower_adapted_best.pt", map_location="cpu", weights_only=True))
