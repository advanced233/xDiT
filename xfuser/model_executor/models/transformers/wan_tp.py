"""Tensor parallelism layers and sharding helpers for Wan DiT blocks.

Sharding layout for TP degree P (applied identically to Wan 2.1 and both Wan 2.2 experts):

- ``attn1`` / ``attn2``:
  - ``to_q``, ``to_k``, ``to_v`` (and ``add_k_proj``, ``add_v_proj`` when present):
    Column-parallel along output channels (heads split from H to H/P). Kept as plain
    ``nn.Linear`` so TorchAO INT8 quantization and ``torch.compile`` apply natively.
  - ``norm_q``, ``norm_k`` (and ``norm_added_k`` when present):
    ``TPRMSNorm`` computing fp32 local sum-of-squares, AllReducing across the TP group,
    and normalizing with full-dimension ``D`` and sliced affine weights.
    Optional M4 optimization merges Q and K statistics into a single AllReduce per attention
    layer (reducing per-block AllReduces from 7 to 5).
  - ``to_out[0]``:
    ``TPRowParallelLinear`` wrapping a plain sharded ``nn.Linear`` (input channels split
    across ranks). Rank 0 retains the original bias while peer ranks keep a zero bias
    tensor of identical shape so every TP rank traces the exact same SPMD graph under
    ``torch.compile`` while contributing the bias exactly once to the AllReduce sum.
    Optional M4 optimization splits the sequence dimension into ``K`` chunks and overlaps
    chunk GEMMs with async ``all_reduce`` via functional collectives.
- ``ffn``:
  - ``net[0].proj``: Column-parallel ``nn.Linear`` (GELU / GEGLU).
  - ``net[2]``: ``TPRowParallelLinear`` with AllReduce (and optional chunked overlap).
- Replicated across TP ranks:
  - ``patch_embedding``, ``condition_embedder``, ``norm1/2/3``, ``scale_shift_table``,
    ``norm_out``, ``proj_out``.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as ft_c
import torch.nn as nn
from diffusers.models.activations import GEGLU, GELU

from xfuser.core.distributed.parallel_state import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)


def _resolve_tp_group(tp_group):
    return tp_group if tp_group is not None else get_tp_group()


def _tp_all_reduce_sum_async(tensor: torch.Tensor, tp_group) -> torch.Tensor:
    """Launch an async TP sum AllReduce (functional collective when backed by a ProcessGroup)."""
    if tp_group is None or getattr(tp_group, "world_size", 1) <= 1:
        return tensor
    device_group = getattr(tp_group, "device_group", None)
    if isinstance(device_group, dist.ProcessGroup):
        return ft_c.all_reduce(tensor.contiguous(), "sum", group=device_group)
    return tp_group.all_reduce(tensor.contiguous().clone())


def _wait_async(tensor: torch.Tensor, tp_group) -> torch.Tensor:
    if tp_group is None or getattr(tp_group, "world_size", 1) <= 1:
        return tensor
    device_group = getattr(tp_group, "device_group", None)
    if isinstance(device_group, dist.ProcessGroup):
        return ft_c.wait_tensor(tensor)
    return tensor


def _tp_all_reduce_sum(tensor: torch.Tensor, tp_group) -> torch.Tensor:
    return _wait_async(_tp_all_reduce_sum_async(tensor, tp_group), tp_group)


class TPRMSNorm(nn.Module):
    """Across-heads RMSNorm sharded on the channel dimension with cross-rank statistics AllReduce.

    Matches PyTorch's ``nn.RMSNorm`` arithmetic: accumulates sum-of-squares in fp32, divides by
    the full (unsharded) dimension, multiplies ``x.float() * inv_rms * weight.float()``, and
    casts back to ``x.dtype``.
    """

    def __init__(
        self,
        full_dim: int,
        eps: float = 1e-6,
        weight: Optional[torch.Tensor] = None,
        tp_group=None,
    ) -> None:
        super().__init__()
        self.full_dim = int(full_dim)
        self.eps = float(eps)
        self._tp_group = tp_group
        if weight is not None:
            self.weight = nn.Parameter(weight.detach().contiguous().clone(), requires_grad=weight.requires_grad)
        else:
            self.register_parameter("weight", None)

    def _group(self):
        return _resolve_tp_group(self._tp_group)

    def local_sq_sum(self, x: torch.Tensor) -> torch.Tensor:
        return x.float().pow(2).sum(dim=-1, keepdim=True)

    def apply_with_global_sq_sum(self, x: torch.Tensor, global_sq_sum: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(global_sq_sum / self.full_dim + self.eps)
        out = x.float() * inv_rms
        if self.weight is not None:
            out = out * self.weight.float()
        return out.to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        global_sq_sum = _tp_all_reduce_sum(self.local_sq_sum(x), self._group())
        return self.apply_with_global_sq_sum(x, global_sq_sum)


def tp_qk_rms_norm(
    query: torch.Tensor,
    key: torch.Tensor,
    norm_q: TPRMSNorm,
    norm_k: TPRMSNorm,
    *,
    merge_allreduce: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply sharded Q/K RMSNorm, optionally merging Q and K statistics into one AllReduce.

    Works for both self-attention (``L_q == L_k``) and cross-attention (``L_q != L_k``) by
    concatenating the per-token fp32 squared norms along the sequence axis.
    """
    if not merge_allreduce:
        return norm_q(query), norm_k(key)

    sq_q = norm_q.local_sq_sum(query)
    sq_k = norm_k.local_sq_sum(key)
    len_q = sq_q.shape[1]
    merged = torch.cat([sq_q, sq_k], dim=1)
    merged = _tp_all_reduce_sum(merged, norm_q._group())
    global_sq_q = merged[:, :len_q, :]
    global_sq_k = merged[:, len_q:, :]
    return (
        norm_q.apply_with_global_sq_sum(query, global_sq_q),
        norm_k.apply_with_global_sq_sum(key, global_sq_k),
    )


class TPRowParallelLinear(nn.Module):
    """Row-parallel linear layer wrapping a plain ``nn.Linear`` followed by TP sum AllReduce.

    Keeping the sharded projection as a standard ``nn.Linear`` child (``self.linear``) ensures
    TorchAO INT8 quantization (M5) automatically quantizes the local shard without custom hooks.
    When ``overlap_chunks > 1`` (M4), splits the sequence dimension into chunks and pipelines
    local GEMMs with async AllReduces.
    """

    def __init__(
        self,
        linear: nn.Linear,
        tp_group=None,
        *,
        overlap_chunks: int = 1,
    ) -> None:
        super().__init__()
        if overlap_chunks < 1:
            raise ValueError(f"overlap_chunks must be >= 1, got {overlap_chunks}")
        self.linear = linear
        self._tp_group = tp_group
        self.overlap_chunks = int(overlap_chunks)

    def _group(self):
        return _resolve_tp_group(self._tp_group)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        group = self._group()
        n_chunks = self.overlap_chunks
        if n_chunks > 1 and x.ndim >= 2 and x.shape[1] >= n_chunks:
            chunks = torch.chunk(x, n_chunks, dim=1)
            pending = [_tp_all_reduce_sum_async(self.linear(chunk), group) for chunk in chunks]
            return torch.cat([_wait_async(item, group) for item in pending], dim=1)
        return _tp_all_reduce_sum(self.linear(x), group)


def _new_linear_from_tensors(weight: torch.Tensor, bias: Optional[torch.Tensor]) -> nn.Linear:
    out_features, in_features = weight.shape
    with torch.device("meta"):
        linear = nn.Linear(in_features, out_features, bias=bias is not None)
    linear.weight = nn.Parameter(weight.detach().contiguous().clone(), requires_grad=weight.requires_grad)
    if bias is not None:
        linear.bias = nn.Parameter(bias.detach().contiguous().clone(), requires_grad=bias.requires_grad)
    return linear


def _shard_linear_column(linear: nn.Linear, tp_rank: int, tp_size: int) -> nn.Linear:
    if linear.out_features % tp_size != 0:
        raise ValueError(
            f"Column-parallel out_features ({linear.out_features}) is not divisible by tp_size ({tp_size})"
        )
    out_per_rank = linear.out_features // tp_size
    start = tp_rank * out_per_rank
    end = start + out_per_rank
    weight_slice = linear.weight.detach()[start:end, :]
    weight_slice.requires_grad_(linear.weight.requires_grad)
    bias_slice = None
    if linear.bias is not None:
        bias_slice = linear.bias.detach()[start:end]
        bias_slice.requires_grad_(linear.bias.requires_grad)
    return _new_linear_from_tensors(weight_slice, bias_slice)


def _shard_geglu_proj_column(linear: nn.Linear, tp_rank: int, tp_size: int) -> nn.Linear:
    if linear.out_features % (2 * tp_size) != 0:
        raise ValueError(f"GEGLU out_features ({linear.out_features}) is not divisible by 2 * tp_size ({2 * tp_size})")
    w_a, w_b = linear.weight.detach().chunk(2, dim=0)
    per_rank = w_a.shape[0] // tp_size
    start = tp_rank * per_rank
    end = start + per_rank
    weight_slice = torch.cat([w_a[start:end, :], w_b[start:end, :]], dim=0)
    weight_slice.requires_grad_(linear.weight.requires_grad)
    bias_slice = None
    if linear.bias is not None:
        b_a, b_b = linear.bias.detach().chunk(2, dim=0)
        bias_slice = torch.cat([b_a[start:end], b_b[start:end]], dim=0)
        bias_slice.requires_grad_(linear.bias.requires_grad)
    return _new_linear_from_tensors(weight_slice, bias_slice)


def _shard_linear_row(
    linear: nn.Linear,
    tp_rank: int,
    tp_size: int,
    tp_group=None,
    *,
    overlap_chunks: int = 1,
) -> TPRowParallelLinear:
    if linear.in_features % tp_size != 0:
        raise ValueError(f"Row-parallel in_features ({linear.in_features}) is not divisible by tp_size ({tp_size})")
    in_per_rank = linear.in_features // tp_size
    start = tp_rank * in_per_rank
    end = start + in_per_rank
    weight_slice = linear.weight.detach()[:, start:end]
    weight_slice.requires_grad_(linear.weight.requires_grad)
    bias_local = None
    if linear.bias is not None:
        # Rank 0 keeps the real bias; peer ranks keep a zero bias tensor of identical shape
        # so torch.compile traces identical SPMD graphs on every TP rank while adding bias once.
        bias_local = linear.bias.detach() if tp_rank == 0 else torch.zeros_like(linear.bias.detach())
        bias_local.requires_grad_(linear.bias.requires_grad)
    sharded = _new_linear_from_tensors(weight_slice, bias_local)
    return TPRowParallelLinear(sharded, tp_group=tp_group, overlap_chunks=overlap_chunks)


def _shard_rmsnorm(norm: nn.RMSNorm, tp_rank: int, tp_size: int, tp_group=None) -> TPRMSNorm:
    shape = norm.normalized_shape
    full_dim = int(shape[0]) if isinstance(shape, (tuple, list)) else int(shape)
    if full_dim % tp_size != 0:
        raise ValueError(f"RMSNorm dimension ({full_dim}) is not divisible by tp_size ({tp_size})")
    dim_per_rank = full_dim // tp_size
    start = tp_rank * dim_per_rank
    end = start + dim_per_rank
    weight_slice = None
    if norm.weight is not None:
        weight_slice = norm.weight.detach()[start:end]
        weight_slice.requires_grad_(norm.weight.requires_grad)
    eps = norm.eps
    if eps is None:
        dtype = norm.weight.dtype if norm.weight is not None else torch.float32
        eps = torch.finfo(dtype).eps
    return TPRMSNorm(full_dim=full_dim, eps=float(eps), weight=weight_slice, tp_group=tp_group)


def _shard_attention_for_tp(
    attn: nn.Module,
    tp_rank: int,
    tp_size: int,
    tp_group=None,
    *,
    merge_qk_norm_allreduce: bool = False,
    row_overlap_chunks: int = 1,
) -> None:
    if getattr(attn, "fused_projections", False) and hasattr(attn, "unfuse_projections"):
        attn.unfuse_projections()
    if hasattr(attn, "fused_projections"):
        attn.fused_projections = False

    if attn.heads % tp_size != 0:
        raise ValueError(f"Attention heads ({attn.heads}) is not divisible by tp_size ({tp_size})")

    attn.to_q = _shard_linear_column(attn.to_q, tp_rank, tp_size)
    attn.to_k = _shard_linear_column(attn.to_k, tp_rank, tp_size)
    attn.to_v = _shard_linear_column(attn.to_v, tp_rank, tp_size)

    if isinstance(attn.norm_q, nn.RMSNorm):
        attn.norm_q = _shard_rmsnorm(attn.norm_q, tp_rank, tp_size, tp_group=tp_group)
    if isinstance(attn.norm_k, nn.RMSNorm):
        attn.norm_k = _shard_rmsnorm(attn.norm_k, tp_rank, tp_size, tp_group=tp_group)

    if getattr(attn, "add_k_proj", None) is not None:
        attn.add_k_proj = _shard_linear_column(attn.add_k_proj, tp_rank, tp_size)
    if getattr(attn, "add_v_proj", None) is not None:
        attn.add_v_proj = _shard_linear_column(attn.add_v_proj, tp_rank, tp_size)
    if getattr(attn, "norm_added_k", None) is not None and isinstance(attn.norm_added_k, nn.RMSNorm):
        attn.norm_added_k = _shard_rmsnorm(attn.norm_added_k, tp_rank, tp_size, tp_group=tp_group)

    attn.to_out[0] = _shard_linear_row(
        attn.to_out[0], tp_rank, tp_size, tp_group=tp_group, overlap_chunks=row_overlap_chunks
    )

    local_heads = attn.heads // tp_size
    attn.heads = local_heads
    if hasattr(attn, "inner_dim") and attn.inner_dim is not None:
        attn.inner_dim = attn.inner_dim // tp_size
    if hasattr(attn, "kv_inner_dim") and attn.kv_inner_dim is not None:
        attn.kv_inner_dim = attn.kv_inner_dim // tp_size

    head_perm = getattr(attn, "head_perm", None)
    if isinstance(head_perm, torch.Tensor):
        attn.head_perm = torch.arange(local_heads, dtype=head_perm.dtype, device=head_perm.device)

    processor = getattr(attn, "processor", None)
    if processor is not None:
        processor.tp_merge_qk_norm_allreduce = bool(merge_qk_norm_allreduce)


def _shard_ffn_for_tp(
    ffn: nn.Module,
    tp_rank: int,
    tp_size: int,
    tp_group=None,
    *,
    row_overlap_chunks: int = 1,
) -> None:
    act = ffn.net[0]
    if isinstance(act, GELU):
        act.proj = _shard_linear_column(act.proj, tp_rank, tp_size)
    elif isinstance(act, GEGLU):
        act.proj = _shard_geglu_proj_column(act.proj, tp_rank, tp_size)
    else:
        raise TypeError(f"Unsupported Wan FFN activation module for TP: {type(act).__name__}")
    ffn.net[2] = _shard_linear_row(ffn.net[2], tp_rank, tp_size, tp_group=tp_group, overlap_chunks=row_overlap_chunks)


def shard_wan_block_for_tp(
    block: nn.Module,
    tp_rank: int,
    tp_size: int,
    tp_group=None,
    *,
    merge_qk_norm_allreduce: bool = False,
    row_overlap_chunks: int = 1,
) -> nn.Module:
    """Shard a single ``WanTransformerBlock`` in-place for tensor parallelism."""
    if tp_size <= 1:
        return block
    if getattr(block, "_xfuser_tp_sharded", False):
        set_wan_block_tp_optimizations(
            block,
            merge_qk_norm_allreduce=merge_qk_norm_allreduce,
            row_overlap_chunks=row_overlap_chunks,
        )
        return block

    _shard_attention_for_tp(
        block.attn1,
        tp_rank,
        tp_size,
        tp_group=tp_group,
        merge_qk_norm_allreduce=merge_qk_norm_allreduce,
        row_overlap_chunks=row_overlap_chunks,
    )
    _shard_attention_for_tp(
        block.attn2,
        tp_rank,
        tp_size,
        tp_group=tp_group,
        merge_qk_norm_allreduce=merge_qk_norm_allreduce,
        row_overlap_chunks=row_overlap_chunks,
    )
    _shard_ffn_for_tp(
        block.ffn,
        tp_rank,
        tp_size,
        tp_group=tp_group,
        row_overlap_chunks=row_overlap_chunks,
    )
    block._xfuser_tp_sharded = True
    return block


def set_wan_block_tp_optimizations(
    block: nn.Module,
    *,
    merge_qk_norm_allreduce: Optional[bool] = None,
    row_overlap_chunks: Optional[int] = None,
) -> bool:
    """Update M4 TP communication optimization toggles on an already-sharded Wan block.

    Returns ``True`` if any setting changed value.
    """
    changed = False
    if merge_qk_norm_allreduce is not None:
        desired_merge = bool(merge_qk_norm_allreduce)
        for attn_name in ("attn1", "attn2"):
            attn = getattr(block, attn_name, None)
            processor = getattr(attn, "processor", None)
            if processor is not None and getattr(processor, "tp_merge_qk_norm_allreduce", None) != desired_merge:
                processor.tp_merge_qk_norm_allreduce = desired_merge
                changed = True
    if row_overlap_chunks is not None:
        if row_overlap_chunks < 1:
            raise ValueError(f"row_overlap_chunks must be >= 1, got {row_overlap_chunks}")
        desired_chunks = int(row_overlap_chunks)
        for module in block.modules():
            if isinstance(module, TPRowParallelLinear) and module.overlap_chunks != desired_chunks:
                module.overlap_chunks = desired_chunks
                changed = True
    return changed


def apply_wan_tensor_parallel(
    transformer: nn.Module,
    tp_rank: Optional[int] = None,
    tp_size: Optional[int] = None,
    tp_group=None,
    *,
    merge_qk_norm_allreduce: bool = False,
    row_overlap_chunks: int = 1,
) -> nn.Module:
    """Shard every block in a Wan transformer in-place for tensor parallelism."""
    if tp_size is None:
        tp_size = get_tensor_model_parallel_world_size()
    if tp_rank is None:
        tp_rank = get_tensor_model_parallel_rank()
    if tp_size <= 1:
        return transformer

    for block in transformer.blocks:
        shard_wan_block_for_tp(
            block,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_group,
            merge_qk_norm_allreduce=merge_qk_norm_allreduce,
            row_overlap_chunks=row_overlap_chunks,
        )
    transformer._xfuser_tp_sharded = True
    return transformer


def set_wan_tp_optimizations(
    transformer: nn.Module,
    *,
    merge_qk_norm_allreduce: Optional[bool] = None,
    row_overlap_chunks: Optional[int] = None,
) -> bool:
    """Update M4 TP communication optimization toggles across every block of a Wan transformer.

    Returns ``True`` if any block setting changed value.
    """
    changed = False
    for block in getattr(transformer, "blocks", ()):
        if set_wan_block_tp_optimizations(
            block,
            merge_qk_norm_allreduce=merge_qk_norm_allreduce,
            row_overlap_chunks=row_overlap_chunks,
        ):
            changed = True
    return changed
