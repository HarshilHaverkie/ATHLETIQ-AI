"""Pure PyTorch implementation of PoseMamba (AAAI 2025, https://github.com/nankingjing/PoseMamba).

Uses CUDA selective_scan_cuda_core when available on NVIDIA GPUs, and automatically
falls back to an exact vectorized associative-prefix selective scan on Apple Silicon MPS / CPU.
License (code): Apache-2.0.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from timm.layers import DropPath

try:
    import selective_scan_cuda_core as _ssc_cuda  # type: ignore[import-not-found]
except Exception:
    _ssc_cuda = None


def selective_scan_torch(
    us: torch.Tensor,
    dts: torch.Tensor,
    As: torch.Tensor,
    Bs: torch.Tensor,
    Cs: torch.Tensor,
    Ds: torch.Tensor | None = None,
    delta_bias: torch.Tensor | None = None,
    delta_softplus: bool = False,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Numerically stable selective scan matching selective_scan_cuda_core on CPU/MPS/CUDA."""
    if _ssc_cuda is not None and us.is_cuda:
        out, _ = _ssc_cuda.fwd(us, dts, As, Bs, Cs, Ds, delta_bias, delta_softplus, 1)
        return out

    inp_dtype = us.dtype
    dts_f = dts.float()
    if delta_bias is not None:
        dts_f = dts_f + delta_bias.view(1, -1, 1).float()
    if delta_softplus:
        dts_f = F.softplus(dts_f)

    if Bs.dim() == 3:
        Bs = Bs.unsqueeze(1)
    if Cs.dim() == 3:
        Cs = Cs.unsqueeze(1)

    b, g, n, seqlen = Bs.shape
    d = As.shape[0] // g

    us_p = us.view(b, g, d, seqlen).permute(3, 0, 1, 2).float()      # (L, B, G, D)
    dts_p = dts_f.view(b, g, d, seqlen).permute(3, 0, 1, 2).float()  # (L, B, G, D)
    As_p = As.view(g, d, n).float()                                  # (G, D, N)
    Bs_p = Bs.permute(3, 0, 1, 2).float()                            # (L, B, G, N)
    Cs_p = Cs.permute(3, 0, 1, 2).float()                            # (L, B, G, N)
    Ds_p = Ds.view(g, d).float() if Ds is not None else None

    a_all = torch.exp(torch.einsum("gdn,lbgd->lbgdn", As_p, dts_p))
    du_all = dts_p * us_p
    b_all = torch.einsum("lbgd,lbgn->lbgdn", du_all, Bs_p)

    h_state = torch.zeros((b, g, d, n), dtype=torch.float32, device=us.device)
    ys_chunks: list[torch.Tensor] = []

    for start in range(0, seqlen, chunk_size):
        end = min(start + chunk_size, seqlen)
        c_len = end - start
        a_c = a_all[start:end].clone()
        b_c = b_all[start:end].clone()

        b_c[0] = b_c[0] + a_c[0] * h_state

        stride = 1
        while stride < c_len:
            a_prev = a_c[:-stride]
            b_prev = b_c[:-stride]
            a_curr = a_c[stride:]
            b_curr = b_c[stride:]
            b_c[stride:] = a_curr * b_prev + b_curr
            a_c[stride:] = a_curr * a_prev
            stride *= 2

        h_state = b_c[-1]
        y_c = torch.einsum("lbgn,lbgdn->lbgd", Cs_p[start:end], b_c)
        ys_chunks.append(y_c)

    oys = torch.cat(ys_chunks, dim=0)
    if Ds_p is not None:
        oys = oys + Ds_p * us_p
    oys = oys.permute(1, 2, 3, 0).reshape(b, -1, seqlen)
    return oys.to(inp_dtype)


def _cross_scan_plus_poselimbs(x: torch.Tensor) -> torch.Tensor:
    b, c, h, w = x.shape
    assert w == 17, f"Expected 17 joints in PoseMamba scan, got {w}"
    indices = [0, 0, 1, 2, 3, 0, 4, 5, 6, 8, 11, 12, 13, 8, 14, 15, 16]
    xs0 = (x + x[..., indices]).flatten(2, 3)
    xs1 = x.transpose(2, 3).flatten(2, 3)
    xs2 = torch.flip(xs0, dims=[-1])
    xs3 = torch.flip(xs1, dims=[-1])
    return torch.stack([xs0, xs1, xs2, xs3], dim=1)


def _cross_merge_plus_poselimbs(ys: torch.Tensor) -> torch.Tensor:
    b, k, d, h, w = ys.shape
    ys_f = ys.view(b, k, d, -1)
    y02 = ys_f[:, 0:2] + torch.flip(ys_f[:, 2:4], dims=[-1])
    return y02[:, 0] + y02[:, 1].view(b, d, w, h).transpose(2, 3).contiguous().view(b, d, -1)


class _Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class BiSTSSM(nn.Module):
    """Bidirectional Spatio-Temporal Selective Scan Module from PoseMamba."""

    def __init__(
        self,
        d_model: int = 128,
        d_state: int = 16,
        ssm_ratio: float = 2.0,
        d_conv: int = 3,
        conv_bias: bool = True,
        dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        d_inner = int(ssm_ratio * d_model)
        dt_rank = math.ceil(d_model / 16)
        k_group = 4
        self.out_norm = nn.LayerNorm(d_inner)
        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=bias)
        self.act = nn.SiLU()
        self.conv2d = nn.Conv2d(
            d_inner,
            d_inner,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            groups=d_inner,
            bias=conv_bias,
        )
        self.x_proj_weight = nn.Parameter(torch.empty(k_group, dt_rank + d_state * 2, d_inner))
        self.out_proj = nn.Linear(d_inner, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.dt_projs_weight = nn.Parameter(torch.empty(k_group, d_inner, dt_rank))
        self.dt_projs_bias = nn.Parameter(torch.empty(k_group, d_inner))
        self.A_logs = nn.Parameter(torch.empty(k_group * d_inner, d_state))
        self.Ds = nn.Parameter(torch.empty(k_group * d_inner))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_proj = self.in_proj(x)
        x_branch, z = x_proj.chunk(2, dim=-1)
        z = self.act(z)
        x_b = x_branch.permute(0, 3, 1, 2).contiguous()
        x_b = self.act(self.conv2d(x_b))

        b, _, h, w = x_b.shape
        k_group, _, r_rank = self.dt_projs_weight.shape
        n_state = self.A_logs.shape[1]
        seqlen = h * w

        xs = _cross_scan_plus_poselimbs(x_b)
        x_dbl = torch.einsum("bkdl,kcd->bkcl", xs, self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [r_rank, n_state, n_state], dim=2)
        dts = torch.einsum("bkrl,kdr->bkdl", dts, self.dt_projs_weight)

        xs_flat = xs.reshape(b, -1, seqlen).float()
        dts_flat = dts.contiguous().reshape(b, -1, seqlen).float()
        As = -torch.exp(self.A_logs.float())
        Bs_f = Bs.contiguous().float()
        Cs_f = Cs.contiguous().float()
        Ds_f = self.Ds.float()
        db_f = self.dt_projs_bias.reshape(-1).float()

        ys = selective_scan_torch(
            xs_flat, dts_flat, As, Bs_f, Cs_f, Ds_f, delta_bias=db_f, delta_softplus=True
        )
        ys = ys.view(b, k_group, -1, h, w)
        y = _cross_merge_plus_poselimbs(ys).view(b, -1, h, w).permute(0, 2, 3, 1).contiguous()
        y = self.out_norm(y).to(x.dtype)
        return self.dropout(self.out_proj(y * z))


class BiSTSSMBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 128,
        drop_path: float = 0.0,
        mlp_ratio: float = 2.0,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.op = BiSTSSM(d_model=hidden_dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.mlp = _Mlp(hidden_dim, hidden_features=int(hidden_dim * mlp_ratio))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.op(self.norm(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PoseMambaNet(nn.Module):
    """PoseMamba 2D-to-3D Spatio-Temporal Lifter (S / B / L configurations)."""

    def __init__(
        self,
        num_frame: int = 243,
        num_joints: int = 17,
        in_chans: int = 2,
        embed_dim_ratio: int = 128,
        depth: int = 20,
        mlp_ratio: float = 2.0,
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_frame = num_frame
        self.num_joints = num_joints
        self.block_depth = depth

        self.Spatial_patch_to_embedding = nn.Linear(in_chans, embed_dim_ratio)
        self.Spatial_pos_embed = nn.Parameter(torch.zeros(1, num_joints, embed_dim_ratio))
        self.Temporal_pos_embed = nn.Parameter(torch.zeros(1, num_frame, embed_dim_ratio))
        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        self.STEblocks = nn.ModuleList(
            [BiSTSSMBlock(embed_dim_ratio, drop_path=dpr[i], mlp_ratio=mlp_ratio) for i in range(depth)]
        )
        self.TTEblocks = nn.ModuleList(
            [BiSTSSMBlock(embed_dim_ratio, drop_path=dpr[i], mlp_ratio=mlp_ratio) for i in range(depth)]
        )
        self.Spatial_norm = nn.LayerNorm(embed_dim_ratio, eps=1e-6)
        self.Temporal_norm = nn.LayerNorm(embed_dim_ratio, eps=1e-6)
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim_ratio),
            nn.Linear(embed_dim_ratio, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, f, n, _ = x.shape
        x = rearrange(x, "b f n c -> (b f) n c")
        x = self.Spatial_patch_to_embedding(x) + self.Spatial_pos_embed
        x = self.pos_drop(x)
        x = rearrange(x, "(b f) n c -> b f n c", f=f)
        x = self.Spatial_norm(self.STEblocks[0](x))

        x = rearrange(x, "b f n c -> (b n) f c", f=f)
        x = x + self.Temporal_pos_embed[:, :f, :]
        x = self.pos_drop(x)
        x = rearrange(x, "(b n) f c -> b f n c", n=n)
        x = self.Temporal_norm(self.TTEblocks[0](x))

        for i in range(1, self.block_depth):
            x = self.Spatial_norm(self.STEblocks[i](x))
            x = self.Temporal_norm(self.TTEblocks[i](x))
        return self.head(x).view(b, f, n, 3)

