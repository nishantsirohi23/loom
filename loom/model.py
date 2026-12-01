"""Loom denoiser: a single-stream joint-attention transformer, written from scratch.

Layout of one forward pass
  text ids --embed--> [text refiner: bidirectional transformer] --+
                                                                   +-> concat -> N x LoomBlock -> image tokens -> head -> x_hat
  x_t ----patchify--> [bottleneck linear patch embed] -------------+
  (t, step d, guidance w) -> sinusoidal + MLP -> one shared adaLN modulation (+ per-block offsets)

Design choices and where they come from
  * single stream, text and image tokens in one attention (SD3 MMDiT -> FLUX single
    blocks -> Z-Image S3-DiT): every layer can bind words to regions in both directions.
  * text refiner before fusion (Lumina-Image 2 / Z-Image "context refiner"): the text
    stream gets a few layers to become diffusion-friendly before mixing.
  * adaLN-single (PixArt-alpha): one global MLP produces the modulation; each block only
    learns a small offset table. Zero-initialised gates make each block start as identity
    (DiT adaLN-Zero).
  * QK-RMSNorm (ViT-22B, SD3, FLUX): bounds attention logits; removes loss spikes.
  * 2D RoPE for image tokens, text on the diagonal after the grid (Qwen-Image MSRoPE):
    relative positions without learned position tables, text never collides with a pixel.
  * SwiGLU MLPs, RMSNorm (LLaMA-style), bottleneck patch embedding (JiT).
  * x-prediction output (JiT): the head predicts the clean image, which lies on a
    low-dimensional manifold, instead of noise or velocity which fill the patch dimension.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6, affine=True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if affine else None

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.weight is not None:
            x = x * self.weight.float()
        return x.to(dtype)


def sinusoidal(t, dim, max_period=10000.0):
    """t in [0, 1] (any float tensor of shape (B,)) -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = (t.float() * 1000.0)[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class ScalarEmbed(nn.Module):
    """Embeds a scalar condition (time, step size, guidance) into the model width."""

    def __init__(self, dim, zero_init=False):
        super().__init__()
        self.fc1 = nn.Linear(256, dim)
        self.fc2 = nn.Linear(dim, dim)
        if zero_init:  # new conditions start as a no-op when added to a trained model
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

    def forward(self, s):
        return self.fc2(F.silu(self.fc1(sinusoidal(s, 256))))


# --------------------------------------------------------------------------- rotary positions

def rope_tables(pos, head_dim, theta=10000.0):
    """pos: (N, 2) integer (row, col). The first half of each head rotates with the row,
    the second half with the column. Returns cos, sin of shape (N, head_dim // 2)."""
    quarter = head_dim // 4
    freqs = 1.0 / (theta ** (torch.arange(quarter, dtype=torch.float32) / quarter))
    ang_r = pos[:, 0:1].float() * freqs[None]
    ang_c = pos[:, 1:2].float() * freqs[None]
    ang = torch.cat([ang_r, ang_c], dim=-1)
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    """x: (B, H, N, D). Rotates consecutive pairs (x0, x1) by the per-position angle."""
    x0, x1 = x[..., 0::2], x[..., 1::2]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    out = torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1)
    return out.flatten(-2)


# --------------------------------------------------------------------------- blocks

class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, rope, attn_mask):
        B, N, C = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class SwiGLU(nn.Module):
    def __init__(self, dim, mult=4.0):
        super().__init__()
        hidden = int(2 * dim * mult / 3)
        hidden = 64 * ((hidden + 63) // 64)
        self.w12 = nn.Linear(dim, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class RefinerBlock(nn.Module):
    """Plain pre-norm transformer block for the text refiner."""

    def __init__(self, dim, heads):
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(dim), RMSNorm(dim)
        self.attn = Attention(dim, heads)
        self.mlp = SwiGLU(dim)

    def forward(self, x, rope, attn_mask):
        x = x + self.attn(self.norm1(x), rope, attn_mask)
        return x + self.mlp(self.norm2(x))


class LoomBlock(nn.Module):
    """Joint-attention block over [text; image] tokens with adaLN-single modulation."""

    def __init__(self, dim, heads):
        super().__init__()
        self.norm1 = RMSNorm(dim, affine=False)
        self.norm2 = RMSNorm(dim, affine=False)
        self.attn = Attention(dim, heads)
        self.mlp = SwiGLU(dim)
        self.mod_offset = nn.Parameter(torch.zeros(6, dim))  # per-block learned offset

    def forward(self, x, mod, rope, attn_mask):
        sh1, sc1, g1, sh2, sc2, g2 = (mod + self.mod_offset[None]).unbind(1)
        h = self.norm1(x) * (1 + sc1[:, None]) + sh1[:, None]
        x = x + g1[:, None] * self.attn(h, rope, attn_mask)
        h = self.norm2(x) * (1 + sc2[:, None]) + sh2[:, None]
        return x + g2[:, None] * self.mlp(h)


# --------------------------------------------------------------------------- full model

class Loom(nn.Module):
    def __init__(self, vocab_size, img_res=64, patch=8, dim=384, depth=10, heads=6,
                 txt_len=16, txt_depth=2, patch_bottleneck=128, flow_map=False):
        super().__init__()
        self.img_res, self.patch, self.dim = img_res, patch, dim
        self.grid = img_res // patch
        self.txt_len = txt_len
        pdim = 3 * patch * patch

        self.patch_in = nn.Sequential(nn.Linear(pdim, patch_bottleneck, bias=False), nn.Linear(patch_bottleneck, dim))
        self.txt_embed = nn.Embedding(vocab_size, dim)
        self.refiner = nn.ModuleList([RefinerBlock(dim, heads) for _ in range(txt_depth)])

        self.t_embed = ScalarEmbed(dim)
        # Flow-map conditions (stage 2): step size d and guidance scale w. Zero-init so a
        # stage-1 checkpoint loads into a flow-map model and behaves identically at d=0.
        self.flow_map = flow_map
        if flow_map:
            self.d_embed = ScalarEmbed(dim, zero_init=True)
            self.w_embed = ScalarEmbed(dim, zero_init=True)
        self.adaln = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.adaln[1].weight)
        nn.init.zeros_(self.adaln[1].bias)

        self.blocks = nn.ModuleList([LoomBlock(dim, heads) for _ in range(depth)])
        self.final_norm = RMSNorm(dim, affine=False)
        self.final_mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.head = nn.Linear(dim, pdim)
        for m in (self.final_mod[1], self.head):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

        # Positions: image (r, c) on the grid; text token i on the diagonal (G + i, G + i).
        G = self.grid
        img_pos = torch.stack(torch.meshgrid(torch.arange(G), torch.arange(G), indexing="ij"), -1).view(-1, 2)
        txt_pos = (G + torch.arange(txt_len))[:, None].expand(-1, 2)
        hd = dim // heads
        self.register_buffer("rope_txt_cos", rope_tables(txt_pos, hd)[0], persistent=False)
        self.register_buffer("rope_txt_sin", rope_tables(txt_pos, hd)[1], persistent=False)
        joint = torch.cat([txt_pos, img_pos], 0)
        self.register_buffer("rope_cos", rope_tables(joint, hd)[0], persistent=False)
        self.register_buffer("rope_sin", rope_tables(joint, hd)[1], persistent=False)

    # -- patch helpers
    def patchify(self, x):
        B, C, H, W = x.shape
        p = self.patch
        x = x.view(B, C, H // p, p, W // p, p).permute(0, 2, 4, 1, 3, 5)
        return x.reshape(B, (H // p) * (W // p), C * p * p)

    def unpatchify(self, x):
        B = x.shape[0]
        p, G = self.patch, self.grid
        x = x.view(B, G, G, 3, p, p).permute(0, 3, 1, 4, 2, 5)
        return x.reshape(B, 3, G * p, G * p)

    def encode_text(self, ids, mask):
        """Run once per prompt; reusable across sampling steps."""
        h = self.txt_embed(ids)
        key_mask = mask[:, None, None, :]
        for blk in self.refiner:
            h = blk(h, (self.rope_txt_cos, self.rope_txt_sin), key_mask)
        return h

    def forward(self, x_t, t, ids=None, mask=None, txt=None, d=None, w=None, return_hidden=None):
        """Predict the clean image x_hat from noisy x_t.

        t: (B,) noise level in [0, 1] (1 = pure noise). d: step size for flow-map
        jumps (0 = instantaneous). w: guidance scale baked into the prediction.
        return_hidden: block index whose image-token features are also returned.
        """
        B = x_t.shape[0]
        if txt is None:
            txt = self.encode_text(ids, mask)
        img = self.patch_in(self.patchify(x_t))
        x = torch.cat([txt, img], dim=1)
        key_mask = torch.cat([mask, mask.new_ones(B, img.shape[1])], dim=1)[:, None, None, :]

        c = self.t_embed(t)
        if self.flow_map:
            c = c + self.d_embed(d if d is not None else torch.zeros_like(t))
            c = c + self.w_embed((w if w is not None else torch.ones_like(t)) / 10.0)
        mod = self.adaln(c).view(B, 6, self.dim)

        rope = (self.rope_cos, self.rope_sin)
        hidden = None
        for i, blk in enumerate(self.blocks):
            x = blk(x, mod, rope, key_mask)
            if return_hidden is not None and i == return_hidden:
                hidden = x[:, self.txt_len:]
        x = x[:, self.txt_len:]
        sh, sc = self.final_mod(c).chunk(2, dim=-1)
        x = self.final_norm(x) * (1 + sc[:, None]) + sh[:, None]
        out = self.unpatchify(self.head(x))
        return (out, hidden) if return_hidden is not None else out
