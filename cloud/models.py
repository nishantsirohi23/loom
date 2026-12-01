"""Models for the ImageNet-256 benchmark (class-conditional, SD-VAE latents 4x32x32).

SiT : faithful re-implementation of SiT-B/2 = the DiT-B/2 architecture (Peebles & Xie 2023;
      Ma et al. 2024): conv patch embed, fixed 2D sin-cos positions, LayerNorm, per-block
      adaLN-Zero, GELU(tanh) MLP, conditioning c = t_emb + class_emb. Predicts velocity.
LoomC: the Loom recipe with a class label in place of text: single-stream joint attention
      over [class token; image tokens], shared adaLN modulation, RMSNorm, QK-norm, 2D RoPE,
      SwiGLU, x-prediction head. Same width/depth/heads, so the same FLOPs per token.

Both use time convention x_t = (1 - t) x + t eps, t = 1 is pure noise (SiT's own code runs
time the other way; that is a relabelling and does not change the learning problem).

Ablation ladder: SiT takes keyword options that each swap one component for Loom's version
(pred, t_scale, norm, qk_norm, mlp, pos_enc, cond). The defaults are SiT, so SiT() is the
baseline unchanged; with every option on, the only architectural step left to LoomC is the
class token inside the attention sequence.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loom.model import LoomBlock, RMSNorm, ScalarEmbed, SwiGLU, apply_rope, rope_tables  # noqa: E402

NUM_CLASSES = 1000  # label NUM_CLASSES is the null class (classifier-free guidance)


# --------------------------------------------------------------------------- SiT / DiT

def timestep_embedding(t, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def sincos_2d(dim, grid):
    """Fixed 2D sin-cos position embedding as in DiT/MAE."""
    def one_d(d, pos):
        omega = 1.0 / 10000 ** (np.arange(d // 2, dtype=np.float64) / (d / 2.0))
        out = np.einsum("m,d->md", pos.reshape(-1), omega)
        return np.concatenate([np.sin(out), np.cos(out)], axis=1)
    gh, gw = np.meshgrid(np.arange(grid, dtype=np.float32), np.arange(grid, dtype=np.float32))
    return np.concatenate([one_d(dim // 2, gw), one_d(dim // 2, gh)], axis=1).astype(np.float32)


def modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


def make_norm(kind, dim):
    return nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6) if kind == "ln" else RMSNorm(dim, affine=False)


class DiTBlock(nn.Module):
    """DiT block; norm / qk_norm / mlp / cond switch single components to Loom's version."""

    def __init__(self, dim, heads, mlp_ratio=4.0, norm="ln", qk_norm=False, mlp="gelu", cond="adaln_zero"):
        super().__init__()
        self.heads = heads
        self.norm1 = make_norm(norm, dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm, self.k_norm = RMSNorm(dim // heads), RMSNorm(dim // heads)
        self.norm2 = make_norm(norm, dim)
        if mlp == "gelu":
            hidden = int(dim * mlp_ratio)
            self.fc1, self.fc2 = nn.Linear(dim, hidden), nn.Linear(hidden, dim)
        else:
            self.swiglu = SwiGLU(dim, mlp_ratio)  # same parameter count as the GELU MLP
        if cond == "adaln_zero":
            self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))  # per-block modulation MLP
        else:
            self.mod_offset = nn.Parameter(torch.zeros(6, dim))  # adaLN-single: shared modulation + offset

    def forward(self, x, c, rope=None):
        B, N, C = x.shape
        if hasattr(self, "adaLN"):
            sh1, sc1, g1, sh2, sc2, g2 = self.adaLN(c).chunk(6, dim=1)
        else:
            sh1, sc1, g1, sh2, sc2, g2 = (c + self.mod_offset[None]).unbind(1)
        h = modulate(self.norm1(x), sh1, sc1)
        q, k, v = self.qkv(h).view(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        h = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C)
        x = x + g1[:, None] * self.proj(h)
        h = modulate(self.norm2(x), sh2, sc2)
        h = self.fc2(F.gelu(self.fc1(h), approximate="tanh")) if hasattr(self, "fc1") else self.swiglu(h)
        return x + g2[:, None] * h


class SiT(nn.Module):
    """SiT-B/2 by default. Ladder options (each one Loom component):
    pred "v"|"x", t_scale 1|1000 (time-embedding resolution), norm "ln"|"rms", qk_norm,
    mlp "gelu"|"swiglu", pos_enc "abs"|"rope", cond "adaln_zero"|"adaln_single"."""

    def __init__(self, input_size=32, patch=2, in_ch=4, dim=768, depth=12, heads=12,
                 pred="v", t_scale=1.0, norm="ln", qk_norm=False, mlp="gelu", pos_enc="abs", cond="adaln_zero"):
        super().__init__()
        self.prediction = "velocity" if pred == "v" else "x"
        self.patch, self.in_ch, self.grid, self.dim = patch, in_ch, input_size // patch, dim
        self.t_scale, self.pos_enc, self.cond = t_scale, pos_enc, cond
        self.x_embed = nn.Conv2d(in_ch, dim, patch, stride=patch)
        if pos_enc == "abs":
            self.register_buffer("pos", torch.from_numpy(sincos_2d(dim, self.grid))[None], persistent=False)
        else:
            G = self.grid
            img_pos = torch.stack(torch.meshgrid(torch.arange(G), torch.arange(G), indexing="ij"), -1).view(-1, 2)
            cos, sin = rope_tables(img_pos, dim // heads)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        self.t_mlp = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.y_embed = nn.Embedding(NUM_CLASSES + 1, dim)
        if cond == "adaln_single":
            self.adaln = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        self.blocks = nn.ModuleList([DiTBlock(dim, heads, norm=norm, qk_norm=qk_norm, mlp=mlp, cond=cond)
                                     for _ in range(depth)])
        self.final_norm = make_norm(norm, dim)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.final = nn.Linear(dim, patch * patch * in_ch)
        self._init()

    def _init(self):  # DiT initialisation
        def basic(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.apply(basic)
        w = self.x_embed.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        nn.init.zeros_(self.x_embed.bias)
        nn.init.normal_(self.y_embed.weight, std=0.02)
        nn.init.normal_(self.t_mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_mlp[2].weight, std=0.02)
        zero = [b.adaLN[-1] for b in self.blocks if hasattr(b, "adaLN")] + [self.final_adaLN[-1], self.final]
        if self.cond == "adaln_single":
            zero.append(self.adaln[-1])
        for m in zero:  # adaLN-Zero: every block starts as the identity
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x, t, y):
        B = x.shape[0]
        h = self.x_embed(x).flatten(2).transpose(1, 2)
        if self.pos_enc == "abs":
            h = h + self.pos
        rope = (self.rope_cos, self.rope_sin) if self.pos_enc == "rope" else None
        c = self.t_mlp(timestep_embedding(t * self.t_scale, 256)) + self.y_embed(y)
        mod = self.adaln(c).view(B, 6, self.dim) if self.cond == "adaln_single" else c
        for b in self.blocks:
            h = b(h, mod, rope)
        sh, sc = self.final_adaLN(c).chunk(2, dim=1)
        h = self.final(modulate(self.final_norm(h), sh, sc))
        p, G = self.patch, self.grid
        return h.view(B, G, G, p, p, self.in_ch).permute(0, 5, 1, 3, 2, 4).reshape(B, self.in_ch, G * p, G * p)


# --------------------------------------------------------------------------- Loom, class-conditional

class LoomC(nn.Module):
    def __init__(self, input_size=32, patch=2, in_ch=4, dim=768, depth=12, heads=12, pred="x"):
        super().__init__()
        self.prediction = "velocity" if pred == "v" else "x"
        self.patch, self.in_ch, self.grid, self.dim = patch, in_ch, input_size // patch, dim
        self.patch_in = nn.Linear(in_ch * patch * patch, dim)
        self.y_embed = nn.Embedding(NUM_CLASSES + 1, dim)
        nn.init.normal_(self.y_embed.weight, std=0.02)
        self.t_embed = ScalarEmbed(dim)
        self.adaln = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.adaln[1].weight); nn.init.zeros_(self.adaln[1].bias)
        self.blocks = nn.ModuleList([LoomBlock(dim, heads) for _ in range(depth)])
        self.final_norm = RMSNorm(dim, affine=False)
        self.final_mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.head = nn.Linear(dim, in_ch * patch * patch)
        for m in (self.final_mod[1], self.head):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        G = self.grid
        img_pos = torch.stack(torch.meshgrid(torch.arange(G), torch.arange(G), indexing="ij"), -1).view(-1, 2)
        pos = torch.cat([torch.tensor([[G, G]]), img_pos], 0)  # class token on the diagonal after the grid
        cos, sin = rope_tables(pos, dim // heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def patchify(self, x):
        B, C, H, W = x.shape
        p = self.patch
        return x.view(B, C, H // p, p, W // p, p).permute(0, 2, 4, 1, 3, 5).reshape(B, (H // p) * (W // p), C * p * p)

    def forward(self, x_t, t, y):
        B = x_t.shape[0]
        ye = self.y_embed(y)
        h = torch.cat([ye[:, None], self.patch_in(self.patchify(x_t))], dim=1)
        c = self.t_embed(t) + ye
        mod = self.adaln(c).view(B, 6, self.dim)
        for b in self.blocks:
            h = b(h, mod, (self.rope_cos, self.rope_sin), None)
        sh, sc = self.final_mod(c).chunk(2, dim=-1)
        h = self.head(self.final_norm(h[:, 1:]) * (1 + sc[:, None]) + sh[:, None])
        p, G = self.patch, self.grid
        return h.view(B, G, G, self.in_ch, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, self.in_ch, G * p, G * p)


ARCHS = {"sit": SiT, "loom": LoomC}
SIZES = {"S": dict(dim=384, depth=12, heads=6), "B": dict(dim=768, depth=12, heads=12)}  # SiT-S/2, SiT-B/2


def build(arch, size, **opts):
    return ARCHS[arch](**SIZES[size], **opts)


def velocity(model, x_t, t, y):
    """Velocity v = eps - x for either parameterisation."""
    out = model(x_t, t, y).float()
    if model.prediction == "velocity":
        return out
    return (x_t.float() - out) / t.clamp(min=1e-3).view(-1, 1, 1, 1)
