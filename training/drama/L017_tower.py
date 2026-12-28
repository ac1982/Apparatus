"""Train the original Drama 3 acoustic tower from causally shifted hidden states.

A slot j corresponds to a prediction, not an input frame. h[:, j] and
codes[:, j] refer to the same *target*. Outside audio, set all ten IDs to -1.
The caller computes q0 (or text/EOS) loss separately. No global grad settings.
"""
import torch
from torch.nn import functional as F

from L016_tower import block, load_tower, step


def load(root="data/drama", source="data/fish", device="cuda",
         dtype=torch.bfloat16, trainable=True):
    """Return a native tower with the same state dict and cache API as L016."""
    tower = load_tower(root=root, source=source, device=device, dtype=dtype)
    return tower.train(trainable).requires_grad_(trainable)


def _teacher_logits(tower, h, codes):
    """Yield the nine heads in order without constructing a deep KV cache."""
    b, length, dim = h.shape
    assert codes.shape == (b, length, 10) and codes.dtype == torch.long
    assert h.device == codes.device == tower.device and dim == tower.config.dim
    pos = torch.arange(length, device=h.device)
    valid = codes[..., 0] >= 0
    h = h.to(dtype=tower.codebook_embeddings.weight.dtype)

    # The main stream has already consumed q0 and q1 of the previous frame.
    # The tower gets q2..9 from that same previous frame. Column 0 of the
    # native frame layout is reserved for the text/semantic vocabulary token.
    prev = F.pad(codes[:, :-1], (0, 0, 1, 0), value=-1)
    history = F.pad(prev.clamp_min(0), (1, 0)).reshape(b * length, 11)
    extra = tower.embedding_sum(history, 2, 10).reshape(b, length, dim)
    extra = extra * (prev[..., :1] >= 0)

    # block() is the differentiable part of L016_tower.step. Its attention
    # uses a causal [length,length] mask and keeps batch rows independent.
    q0 = codes[..., 0].clamp_min(0)
    for i, layer in enumerate(tower.shared_layers):
        h = block(layer, h, q0, valid, pos, None, extra if i == 0 else None)[0]
    for j, (layer, head) in enumerate(
        zip(tower.residual_layers, tower.codebook_heads, strict=True), 1
    ):
        # Teacher force code j-1 to predict j, never its own label.
        condition = codes[..., j - 1].clamp_min(0)
        h = block(layer, h, condition, valid, pos, None)[0]
        yield head(h)[..., :1024]


def loss(tower, h, codes):
    """Scalar mean nats per live residual token, with gradients into h.

    h: [B,L,2048] float, codes: [B,L,10] int64. Each nonaudio slot
    is ignored, including EOS, padding and text. A text-only batch gives
    differentiable zero instead of a NaN.
    """
    total = h.new_zeros((), dtype=torch.float32)
    for j, logits in enumerate(_teacher_logits(tower, h, codes), 1):
        total = total + F.cross_entropy(
            logits.float().reshape(-1, 1024), codes[..., j].reshape(-1),
            reduction="sum", ignore_index=-1,
        )
    return total / (codes[..., 1:] >= 0).sum().clamp_min(1)


def smoke(tower):
    """Optional on-device check. Does not update weights or populate their grads."""
    with torch.enable_grad():
        device = tower.device
        x = torch.arange(10, device=device).reshape(2, 5)
        h = tower.codebook_embeddings(x + 12).detach().requires_grad_(True)
        q0 = x.masked_fill(x % 5 != 2, -1)
        prev = torch.full((2, 5, 10), -1, dtype=torch.long, device=device)
        predicted, _ = step(tower, h, q0, prev)
        with torch.no_grad():
            agreement = torch.stack([
                z[:, 2].argmax(-1) == predicted[:, 2, j]
                for j, z in enumerate(_teacher_logits(tower, h, predicted), 1)
            ]).float().mean()
        ce = loss(tower, h, predicted)
        dh, = torch.autograd.grad(ce, h)
        assert ce.isfinite() and dh.isfinite().all()
        assert dh[:, 2].abs().max() > 0
        assert dh[:, 3:].count_nonzero() == 0
        return dict(teacher_agreement=agreement.item(), ce=ce.item(),
                    hidden_grad_norm=dh.float().norm().item(),
                    future_grad_max=dh[:, 3:].abs().max().item())
