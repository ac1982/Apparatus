"""Frozen acoustic-space comparison using Drama 3's first shared tower layer.

Construct before any student update. This module owns independent buffers,
does not retain the source tower, and is unnecessary for generation.
"""
import torch
from torch import nn
from torch.nn import functional as F


class Judge(nn.Module):
    """Compare aligned speech slots using the same acoustic context on both sides."""

    def __init__(self, tower):
        super().__init__()
        layer = tower.shared_layers[0]
        core = layer.transformer_layer
        att = core.attention
        cfg = tower.config
        assert cfg.num_codebooks == 10 and cfg.vq_backbone_codebooks == 1
        assert cfg.vocab_size == 4096
        self.dim = cfg.dim
        self.head_dim = cfg.head_dim
        self.eps = cfg.norm_eps
        # Snapshots must not alias the in-backward optimizer's trainable leaves.
        def freeze(name, tensor):
            self.register_buffer(name, tensor.detach().clone(memory_format=torch.contiguous_format))

        freeze("semantic", layer.semantic_embedding.weight)
        # Compact q2..q9 to the 1024 legal IDs of each residual book.
        books = tower.codebook_embeddings.weight.view(10, cfg.vocab_size, self.dim)
        freeze("residual", books[2:, :1024])
        freeze("enorm", layer.enorm.weight)
        freeze("hnorm", layer.hnorm.weight)
        freeze("mix", layer.eh_proj.weight)
        freeze("anorm", core.attention_norm.weight)
        freeze("knorm", att.k_norm.weight)
        # Native packed output projection order is Q, Gate, K, V.
        kv_dim = cfg.n_local_heads * cfg.head_dim
        freeze("kv", att.wqkv.weight[2 * cfg.n_head * cfg.head_dim:])
        assert self.kv.shape == (2 * kv_dim, self.dim)

    def _norm(self, x, gamma):
        # Drama stores a zero-centered scale. Preserve its fp32 RMS arithmetic.
        z = x.float()
        z = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + self.eps)
        return (z * (1 + gamma.float())).to(x.dtype)

    def _context(self, codes, valid):
        b, s = valid.shape
        q0 = F.embedding(codes[..., 0].clamp_min(0), self.semantic)
        prev = F.pad(codes[:, :-1, 2:], (0, 0, 1, 0), value=-1)
        offsets = 1024 * torch.arange(8, device=codes.device)
        ids = (prev.clamp_min(0) + offsets).reshape(b*s, 8)
        extra = F.embedding_bag(ids, self.residual.view(-1, self.dim), mode="sum")
        have_prev = F.pad(valid[:, :-1], (1, 0), value=False)
        e = q0 + extra.view(b, s, self.dim) * have_prev.unsqueeze(-1)
        return self._norm(e * valid.unsqueeze(-1), self.enorm)

    def _features(self, h, context):
        z = self._norm(h.to(self.mix.dtype), self.hnorm)
        mixed = F.linear(torch.cat((context, z), dim=-1), self.mix)
        k, v = F.linear(self._norm(mixed, self.anorm), self.kv).chunk(2, dim=-1)
        # Compare keys before RoPE: applying a shared rotation to paired keys
        # preserves the squared distance, even with differing prefix lengths.
        k = self._norm(k.unflatten(-1, (-1, self.head_dim)), self.knorm).flatten(-2)
        return mixed, k, v

    def forward(self, h, teacher_h, codes):
        """Return a scalar. h and teacher_h are [B,S,D], codes are [B,S,10].

        Current q0 and preceding q2..9 are teacher-forced. All text, padding
        and EOS slots have all IDs -1. Only h receives gradients.
        """
        assert h.ndim == 3 and teacher_h.shape == h.shape and h.size(2) == self.dim
        assert codes.shape == (*h.shape[:2], 10) and codes.dtype == torch.long
        assert h.device == teacher_h.device == codes.device == self.mix.device
        valid = codes[..., 0] >= 0
        with torch.no_grad():
            context = self._context(codes, valid)
            target = self._features(teacher_h.masked_fill(~valid[..., None], 0), context)
        student = self._features(h.masked_fill(~valid[..., None], 0), context)
        # Give each readout equal weight, regardless of width or physical scale.
        per_frame = h.new_zeros(valid.shape, dtype=torch.float32)
        for x, y in zip(student, target, strict=True):
            err = (x.float() - y.float()).square().mean(-1)
            scale = y.float().square().mean(-1).clamp_min(1e-6)
            per_frame = per_frame + err / scale
        return (per_frame * valid).sum() / (3 * valid.sum().clamp_min(1))
