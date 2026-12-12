# EVA models Copyright (c) 2022 BAAI-Vision
# EVA02 models Copyright (c) 2023 BAAI-Vision
#
# 3D vision transformer: Conv3d patch embedding, CLS + register tokens, 3D axial RoPE on the patch
# tokens, pre-norm blocks with LayerScale, GELU MLP. Block layout and the B / L / H sizes follow
# DINOv3's released configs; trained from scratch.
import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from timm.layers import Mlp, LayerNorm, DropPath, apply_rot_embed_cat, trunc_normal_


class patch_embed_3d(nn.Module):
    """
    (B, C, D, H, W) -> (B, N, embed_dim); anisotropic patches allowed.
    """

    def __init__(self,
                 img_size,
                 patch_size,
                 in_chans,
                 embed_dim):
        super().__init__()
        self.img_size = tuple(img_size)
        self.patch_size = tuple(patch_size)

        grid = []
        for i, p in zip(self.img_size, self.patch_size):
            grid.append(i // p)
        self.grid_size = tuple(grid)
        self.num_patches = self.grid_size[0] * self.grid_size[1] * self.grid_size[2]

        self.proj = nn.Conv3d(in_chans,
                              embed_dim,
                              kernel_size=self.patch_size,
                              stride=self.patch_size)

    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2)
        # (B, N, C), D-major, W-fastest
        return x.transpose(1, 2)


class rope_3d(nn.Module):
    """
    3D axial index RoPE: the head_dim/2 rotation pairs are split evenly over (D, H, W), each axis with
    its own 1/theta^(k/n) frequency band.
    """

    def __init__(self,
                 head_dim,
                 theta=100.0):
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"
        self.head_dim = head_dim

        n_pairs = head_dim // 2
        base = n_pairs // 3
        self.splits = [base, base, base]
        for i in range(n_pairs - 3 * base):
            self.splits[i] += 1

        for a, n in enumerate(self.splits):
            k = torch.arange(n, dtype=torch.float32)
            f = 1.0 / (theta ** (k / max(n, 1)))
            self.register_buffer(f"freq_{a}", f, persistent=False)

    def forward(self, grid_size, device, dtype):
        ax = []
        for g in grid_size:
            ax.append(torch.arange(g, device=device, dtype=torch.float32))
        gi, gj, gk = torch.meshgrid(ax[0], ax[1], ax[2], indexing="ij")

        # each (N,), same token order as patch_embed_3d
        idx = [gi.reshape(-1), gj.reshape(-1), gk.reshape(-1)]
        freqs = [self.freq_0, self.freq_1, self.freq_2]
        per_axis = []
        for a in range(3):
            per_axis.append(idx[a][:, None] * freqs[a][None, :])

        # (1, N, head_dim/2)
        angles = torch.cat(per_axis, dim=-1)
        angles = angles.unsqueeze(0)
        sin = angles.sin()
        cos = angles.cos()
        sin_emb = torch.cat([sin, sin], dim=-1)
        cos_emb = torch.cat([cos, cos], dim=-1)

        # (1, 1, N, 2*head_dim)
        emb = torch.cat([sin_emb, cos_emb], dim=-1)
        emb = emb.unsqueeze(1)
        return emb.to(dtype)


class EvaAttention(nn.Module):
    """
    Fused-qkv attention without biases; RoPE (rotate-half layout) on the patch tokens, prefix tokens
    left unrotated.
    """

    def __init__(self,
                 dim,
                 num_heads,
                 num_prefix_tokens,
                 attn_drop=0.0,
                 proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.num_prefix_tokens = num_prefix_tokens

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, rope):
        B, N, C = x.shape

        qkv = self.qkv(x)
        qkv = qkv.reshape(B, N, 3, self.num_heads, -1)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        # each (B, heads, N, head_dim)
        q, k, v = qkv.unbind(0)

        npt = self.num_prefix_tokens
        q_prefix = q[:, :, :npt, :]
        q_patch = apply_rot_embed_cat(q[:, :, npt:, :], rope, half=True)
        q = torch.cat([q_prefix, q_patch], dim=2)
        q = q.type_as(v)

        k_prefix = k[:, :, :npt, :]
        k_patch = apply_rot_embed_cat(k[:, :, npt:, :], rope, half=True)
        k = torch.cat([k_prefix, k_patch], dim=2)
        k = k.type_as(v)

        if self.training:
            dropout_p = self.attn_drop.p
        else:
            dropout_p = 0.0
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)

        x = x.transpose(1, 2)
        x = x.reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class EvaBlock(nn.Module):
    """
    Pre-norm block with LayerScale (gamma_1, gamma_2) and stochastic depth.
    """

    def __init__(self,
                 dim,
                 num_heads,
                 num_prefix_tokens,
                 mlp_ratio,
                 init_values,
                 norm_layer,
                 proj_drop=0.0,
                 attn_drop=0.0,
                 drop_path=0.0):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = EvaAttention(dim,
                                 num_heads,
                                 num_prefix_tokens,
                                 attn_drop=attn_drop,
                                 proj_drop=proj_drop)
        self.gamma_1 = nn.Parameter(torch.full((dim,), float(init_values)))

        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim,
                       hidden_features=int(dim * mlp_ratio),
                       act_layer=nn.GELU,
                       drop=proj_drop)
        self.gamma_2 = nn.Parameter(torch.full((dim,), float(init_values)))

        if drop_path > 0.0:
            self.drop_path1 = DropPath(drop_path)
            self.drop_path2 = DropPath(drop_path)
        else:
            self.drop_path1 = nn.Identity()
            self.drop_path2 = nn.Identity()

    def forward(self, x, rope):
        h = self.attn(self.norm1(x), rope)
        x = x + self.drop_path1(self.gamma_1 * h)

        h = self.mlp(self.norm2(x))
        x = x + self.drop_path2(self.gamma_2 * h)
        return x


class Eva(nn.Module):

    def __init__(self,
                 img_size,
                 patch_size,
                 in_chans,
                 embed_dim,
                 depth,
                 num_heads,
                 mlp_ratio=4.0,
                 init_values=1.0e-5,
                 num_reg_tokens=4,
                 rope_temperature=100.0,
                 norm_layer=LayerNorm,
                 proj_drop_rate=0.0,
                 attn_drop_rate=0.0,
                 drop_path_rate=0.0,
                 grad_checkpointing=False):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_prefix_tokens = 1 + num_reg_tokens
        self.grad_checkpointing = grad_checkpointing

        self.patch_embed = patch_embed_3d(img_size, patch_size, in_chans, embed_dim)
        self.cls_token = nn.Parameter(torch.empty(1, 1, embed_dim))
        self.reg_token = nn.Parameter(torch.empty(1, num_reg_tokens, embed_dim))
        self.rope = rope_3d(embed_dim // num_heads, theta=rope_temperature)

        # stochastic depth increases linearly with depth
        dpr = torch.linspace(0, drop_path_rate, depth).tolist()
        blocks = []
        for i in range(depth):
            blocks.append(EvaBlock(embed_dim,
                                   num_heads,
                                   self.num_prefix_tokens,
                                   mlp_ratio,
                                   init_values,
                                   norm_layer,
                                   proj_drop=proj_drop_rate,
                                   attn_drop=attn_drop_rate,
                                   drop_path=dpr[i]))
        self.blocks = nn.ModuleList(blocks)
        self.norm = norm_layer(embed_dim)

        self.init_weights()

    def init_weights(self):
        self.apply(self._init_weights)
        trunc_normal_(self.cls_token, std=0.02)
        trunc_normal_(self.reg_token, std=0.02)

        # EVA: rescale the residual-branch output projections by depth
        with torch.no_grad():
            for layer_id, layer in enumerate(self.blocks):
                scale = math.sqrt(2.0 * (layer_id + 1))
                layer.attn.proj.weight.div_(scale)
                layer.mlp.fc2.weight.div_(scale)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def _final_tokens(self, vol):
        """
        (B, C, D, H, W) -> (B, P + N, embed_dim): CLS + registers + patch tokens after the final norm.
        """
        t = self.patch_embed(vol)

        grid = []
        for s, p in zip(vol.shape[-3:], self.patch_embed.patch_size):
            grid.append(s // p)
        grid = tuple(grid)

        b = t.shape[0]
        cls = self.cls_token.expand(b, -1, -1)
        reg = self.reg_token.expand(b, -1, -1)
        t = torch.cat([cls, reg, t], dim=1)

        rope = self.rope(grid, t.device, t.dtype)
        ckpt = self.grad_checkpointing and self.training and torch.is_grad_enabled()
        for blk in self.blocks:
            if ckpt:
                t = checkpoint(blk, t, rope, use_reentrant=False)
            else:
                t = blk(t, rope)
        return self.norm(t)


def vit_micro_patch16(**kwargs):
    """
    ViT-Micro: 128 wide, 6 blocks, 2 heads.
    """
    model_args = dict(embed_dim=128,
                      depth=6,
                      num_heads=2,
                      norm_layer=partial(LayerNorm, eps=1e-5))
    return Eva(**dict(model_args, **kwargs))


def vit_tiny_patch16(**kwargs):
    """
    ViT-Ti: 192 wide, 12 blocks, 3 heads.
    """
    model_args = dict(embed_dim=192,
                      depth=12,
                      num_heads=3,
                      norm_layer=partial(LayerNorm, eps=1e-5))
    return Eva(**dict(model_args, **kwargs))


def vit_small_patch16(**kwargs):
    """
    ViT-S: 384 wide, 12 blocks, 6 heads.
    """
    model_args = dict(embed_dim=384,
                      depth=12,
                      num_heads=6,
                      norm_layer=partial(LayerNorm, eps=1e-5))
    return Eva(**dict(model_args, **kwargs))


def vit_base_patch16(**kwargs):
    """
    ViT-B: 768 wide, 12 blocks, 12 heads.
    """
    model_args = dict(embed_dim=768,
                      depth=12,
                      num_heads=12,
                      norm_layer=partial(LayerNorm, eps=1e-5))
    return Eva(**dict(model_args, **kwargs))


def vit_large_patch16(**kwargs):
    """
    ViT-L: 1024 wide, 24 blocks, 16 heads.
    """
    model_args = dict(embed_dim=1024,
                      depth=24,
                      num_heads=16,
                      norm_layer=partial(LayerNorm, eps=1e-5))
    return Eva(**dict(model_args, **kwargs))


def vit_huge_patch16(**kwargs):
    """
    ViT-H: 1280 wide, 32 blocks, 20 heads.
    """
    model_args = dict(embed_dim=1280,
                      depth=32,
                      num_heads=20,
                      norm_layer=partial(LayerNorm, eps=1e-5))
    return Eva(**dict(model_args, **kwargs))
