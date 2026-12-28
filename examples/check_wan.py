"""Check the published connector without downloading either backbone."""
import hashlib
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from apparatus.wan import LengthAdaptiveQwen4ConnectorV2

path = Path(hf_hub_download("alexever/Litho-Qwen4-Wan", "connector.safetensors"))
with path.open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == "21000dda6e057ecd010ff708d8f9d2fc084b57e46a49a148237551ef372e5825"
model = LengthAdaptiveQwen4ConnectorV2().eval()
model.load_state_dict(load_file(path), strict=True)
with torch.inference_mode():
    y, _, lengths = model(torch.zeros(1, 5, 3, 2048), torch.ones(1, 5, dtype=torch.bool))
assert y.shape == (1, int(lengths[0]), 4096) and y.isfinite().all()
print("Wan connector verified", tuple(y.shape))
