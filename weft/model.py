"""Weft denoiser (WEFT.md): Loom's single-stream transformer with entity-routed text conditioning.

Token sequence of one example (K = MAX_OBJ unit slots, L = UNIT_LEN, N image patches):
    [ <bos>, <ent>_1 .. <ent>_K | unit_1 (L tokens) .. unit_K (L tokens) | image_1 .. image_N ]
     skeleton (global)            entity units (one per object)            image

  * Every unit is encoded on its own: unit tokens attend only to their own unit (and the skeleton),
    so "square" can never pick up "red" from another object's phrase.
  * Each unit k gets a pointer: a fixed random vector from a pool, re-drawn for every example, added
    to its tokens and to its <ent> token in the skeleton. Pointers carry identity, not meaning.
  * All units share the same rotary positions (position within the unit), so the units form a set:
    no order, and a prompt with more units than seen in training reuses the same positions.
  * mode "weft": in every block each image token computes a competitive assignment over the units
    (softmax over {none, unit_1..unit_K}); log g_ik is added to the attention logits between image
    token i and unit k's tokens, in both directions. An image token reads a unit's attributes in
    proportion to how much that unit has claimed it. Image-image attention is untouched.
  * mode "units": the same separate encoding and pointers, with no routing (the ablation).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from loom.model import Attention, RefinerBlock, RMSNorm, ScalarEmbed, SwiGLU, rope_tables

from .multishape import BOS, ENT, MAX_OBJ, UNIT_LEN

NEG = -1e9


class Router(nn.Module):
    """Competitive assignment of image tokens to entity units (plus a learned 'none' option)."""

    def __init__(self, dim, rdim=64):
        super().__init__()
        self.q = nn.Linear(dim, rdim, bias=False)
        self.k = nn.Linear(dim, rdim, bias=False)
        self.none = nn.Parameter(torch.randn(rdim) * 0.02)
        self.q_norm, self.k_norm = RMSNorm(rdim), RMSNorm(rdim)
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.rdim = rdim

    def forward(self, h_img, h_units, present):
        """h_img (B, N, D), h_units (B, K, L, D), present (B, K) -> g (B, N, K) over the units."""
        q = self.q_norm(self.q(h_img))
        k = self.k_norm(self.k(h_units.mean(2)))
        k_none = self.k_norm(self.none)
        s = self.scale / self.rdim ** 0.5
        logits = torch.einsum("bnd,bkd->bnk", q, k) * s
        logits = logits.masked_fill(~present[:, None, :], float("-inf"))
        none = (q @ k_none)[..., None] * s
        return torch.softmax(torch.cat([none, logits], -1), -1)[..., 1:]


class WeftBlock(nn.Module):
    def __init__(self, dim, heads, routed):
        super().__init__()
        self.norm1 = RMSNorm(dim, affine=False)
        self.norm2 = RMSNorm(dim, affine=False)
        self.attn = Attention(dim, heads)
        self.mlp = SwiGLU(dim)
        self.mod_offset = nn.Parameter(torch.zeros(6, dim))
        self.router = Router(dim) if routed else None

    def forward(self, x, mod, rope, base_bias, layout, present):
        n_skel, n_units, n_img = layout
        sh1, sc1, g1, sh2, sc2, g2 = (mod + self.mod_offset[None]).unbind(1)
        h = self.norm1(x) * (1 + sc1[:, None]) + sh1[:, None]
        bias, g = base_bias, None
        if self.router is not None:
            B = x.shape[0]
            u0, i0 = n_skel, n_skel + n_units
            h_units = h[:, u0:i0].reshape(B, MAX_OBJ, UNIT_LEN, -1)
            g = self.router(h[:, i0:], h_units, present)
            logg = torch.log(g.clamp_min(1e-6)).repeat_interleave(UNIT_LEN, dim=2)  # (B, N, K * L)
            bias = base_bias.clone()
            bias[:, 0, i0:, u0:i0] = bias[:, 0, i0:, u0:i0] + logg
            bias[:, 0, u0:i0, i0:] = bias[:, 0, u0:i0, i0:] + logg.transpose(1, 2)
        x = x + g1[:, None] * self.attn(h, rope, bias)
        h = self.norm2(x) * (1 + sc2[:, None]) + sh2[:, None]
        return x + g2[:, None] * self.mlp(h), g


class Weft(nn.Module):
    def __init__(self, vocab_size, mode="weft", img_res=64, patch=8, dim=256, depth=8, heads=4,
                 txt_depth=2, patch_bottleneck=128, pointer_pool=32):
        super().__init__()
        assert mode in ("weft", "units")
        self.mode, self.img_res, self.patch, self.dim = mode, img_res, patch, dim
        self.grid = img_res // patch
        pdim = 3 * patch * patch

        self.patch_in = nn.Sequential(nn.Linear(pdim, patch_bottleneck, bias=False), nn.Linear(patch_bottleneck, dim))
        self.txt_embed = nn.Embedding(vocab_size, dim)
        g = torch.Generator().manual_seed(0)
        self.register_buffer("pointers", torch.randn(pointer_pool, dim, generator=g))
        self.refiner = nn.ModuleList([RefinerBlock(dim, heads) for _ in range(txt_depth)])
        self.t_embed = ScalarEmbed(dim)
        self.adaln = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.adaln[1].weight)
        nn.init.zeros_(self.adaln[1].bias)
        self.blocks = nn.ModuleList([WeftBlock(dim, heads, routed=mode == "weft") for _ in range(depth)])
        self.final_norm = RMSNorm(dim, affine=False)
        self.final_mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.head = nn.Linear(dim, pdim)
        for m in (self.final_mod[1], self.head):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

        # Rotary positions. Text on the diagonal after the image grid (as in Loom): <bos> at G,
        # every <ent> at G + 1, token j of every unit at G + 2 + j. Units therefore share positions.
        G, K, L = self.grid, MAX_OBJ, UNIT_LEN
        self.n_skel, self.n_units, self.n_img = 1 + K, K * L, G * G
        txt_pos = torch.cat([torch.tensor([G]), torch.full((K,), G + 1),
                             (G + 2 + torch.arange(L)).repeat(K)])[:, None].expand(-1, 2)
        img_pos = torch.stack(torch.meshgrid(torch.arange(G), torch.arange(G), indexing="ij"), -1).view(-1, 2)
        hd = dim // heads
        cos, sin = rope_tables(txt_pos, hd)
        self.register_buffer("rope_txt_cos", cos, persistent=False)
        self.register_buffer("rope_txt_sin", sin, persistent=False)
        cos, sin = rope_tables(torch.cat([txt_pos, img_pos], 0), hd)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        # Token groups: 0 = skeleton, k + 1 = unit k, -1 = image.
        group = torch.cat([torch.zeros(1 + K, dtype=torch.long), torch.arange(1, K + 1).repeat_interleave(L),
                           torch.full((G * G,), -1, dtype=torch.long)])
        self.register_buffer("group", group, persistent=False)

    def patchify(self, x):
        B, C, H, W = x.shape
        p = self.patch
        x = x.view(B, C, H // p, p, W // p, p).permute(0, 2, 4, 1, 3, 5)
        return x.reshape(B, (H // p) * (W // p), C * p * p)

    def unpatchify(self, x):
        B, p, G = x.shape[0], self.patch, self.grid
        x = x.view(B, G, G, 3, p, p).permute(0, 3, 1, 4, 2, 5)
        return x.reshape(B, 3, G * p, G * p)

    def _bias(self, present, with_image):
        """Additive attention bias (B, 1, S, S) encoding which token may attend to which."""
        B = present.shape[0]
        grp = self.group if with_image else self.group[: self.n_skel + self.n_units]
        gq, gk = grp[:, None], grp[None, :]
        is_skel_q, is_skel_k = (gq == 0), (gk == 0)
        is_unit_q, is_unit_k = (gq > 0), (gk > 0)
        allowed = (is_skel_q & ~is_unit_k)               # skeleton sees skeleton and image, never units
        allowed |= is_unit_q & ((gk == gq) | is_skel_k | (gk == -1))
        allowed |= (gq == -1)                            # image sees everything (units via routing)
        tok_present = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=present.device), present,
                                 present.repeat_interleave(UNIT_LEN, dim=1)], 1)
        if with_image:
            tok_present = torch.cat([tok_present, tok_present.new_ones(B, self.n_img)], 1)
        allowed = allowed[None] & tok_present[:, None, :]
        allowed |= torch.eye(allowed.shape[-1], dtype=torch.bool, device=present.device)[None]
        bias = torch.zeros(allowed.shape, device=present.device).masked_fill(~allowed, NEG)
        return bias[:, None]

    def encode_text(self, units, present, ptr):
        B = units.shape[0]
        p = self.pointers[ptr] * present[..., None]                      # (B, K, D)
        skel_ids = torch.cat([torch.full((B, 1), BOS, device=units.device),
                              torch.full((B, MAX_OBJ), ENT, device=units.device)], 1)
        skel = self.txt_embed(skel_ids) + torch.cat([p.new_zeros(B, 1, self.dim), p], 1)
        unit = self.txt_embed(units) + p[:, :, None, :]
        h = torch.cat([skel, unit.flatten(1, 2)], 1)
        bias = self._bias(present, with_image=False)
        for blk in self.refiner:
            h = blk(h, (self.rope_txt_cos, self.rope_txt_sin), bias)
        return h

    def forward(self, x_t, t, units, present, ptr, return_routing=False):
        B = x_t.shape[0]
        txt = self.encode_text(units, present, ptr)
        x = torch.cat([txt, self.patch_in(self.patchify(x_t))], 1)
        c = self.t_embed(t)
        mod = self.adaln(c).view(B, 6, self.dim)
        rope = (self.rope_cos, self.rope_sin)
        bias = self._bias(present, with_image=True)
        layout = (self.n_skel, self.n_units, self.n_img)
        routing = []
        for blk in self.blocks:
            x, g = blk(x, mod, rope, bias, layout, present)
            if return_routing and g is not None:
                routing.append(g)
        x = x[:, self.n_skel + self.n_units:]
        sh, sc = self.final_mod(c).chunk(2, dim=-1)
        x = self.final_norm(x) * (1 + sc[:, None]) + sh[:, None]
        out = self.unpatchify(self.head(x))
        return (out, routing) if return_routing else out
